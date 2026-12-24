"""Build a deduplicated, leak-free train/val/test music library index from any folder of stereo audio files.

Fixes vs v1:
  - Applies --exclude regex against the RELATIVE path inside music_dir (so a parent folder containing
    'stella' never accidentally excludes all tracks).
  - Handles flat directories and single-album folders gracefully (falls back to per-track grouping
    with a warning when <3 album groups exist).
  - Supports --min-dur and validates that requested splits are non-empty.

Usage:
    python build_index.py /path/to/music_folder --out index.json --exclude "stella|ksla-0194"
"""
from pathlib import Path
from math import gcd
import argparse
import json
import re
import hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def read_clip_8k(path: Path, start_s: float, dur_s: float = 8.0) -> np.ndarray:
    with sf.SoundFile(str(path)) as f:
        f.seek(int(start_s * f.samplerate))
        data = f.read(int(f.samplerate * dur_s), dtype='float32', always_2d=True)
        if data.shape[1] != 2:
            raise ValueError("Not stereo")
        sr = f.samplerate
    g = gcd(8000, sr)
    return resample_poly(data, 8000 // g, sr // g, axis=0).T.copy()


def scan_track(pack):
    path, root_dir, exclude_re, min_dur = pack
    try:
        rel_str = path.relative_to(root_dir).as_posix()
        if exclude_re and re.search(exclude_re, rel_str.lower()):
            return None
        info = sf.info(str(path))
        if info.channels != 2 or info.duration < min_dur:
            return None
        fp_start = min(12.0, max(0.0, info.duration - 11.0))
        fp_dur = min(10.0, info.duration - fp_start)
        if fp_dur < 8.0:
            return None
        clip = read_clip_8k(path, fp_start, fp_dur)
        if clip.shape[1] < 64000:
            return None
        n_fp = min(80000, (clip.shape[1] // 800) * 800)
        x = clip.mean(0)[:n_fp].reshape(n_fp // 800, 800)
        z = np.log1p(np.abs(np.fft.rfft(x * np.hanning(800)))[:, :400].reshape(x.shape[0], 40, 10).mean(2) * 20.0)
        z = (z - z.mean(0)).ravel()
        if len(z) < 4000:
            z = np.pad(z, (0, 4000 - len(z)))
        else:
            z = z[:4000]
        fp = z / (np.linalg.norm(z) + 1e-7)
        h = hashlib.md5(clip[:, :16000].tobytes()).hexdigest()
        rel_parent = path.parent.relative_to(root_dir).as_posix().lower()
        album = rel_parent if rel_parent != '.' else '__flat__'
        return dict(path=str(path.resolve()), rel_path=rel_str, album=album,
                    duration=float(info.duration), hash=h, fp=fp)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('music_dir', type=str, help='Root folder containing stereo FLAC/WAV/OGG music')
    ap.add_argument('--out', type=str, default='index.json')
    ap.add_argument('--exclude', type=str, default='stella|ksla-0194',
                    help='Regex matched against RELATIVE path inside music_dir')
    ap.add_argument('--min-dur', type=float, default=30.0, help='Minimum track duration in seconds')
    ap.add_argument('--seed', type=int, default=2312)
    ap.add_argument('--workers', type=int, default=6)
    args = ap.parse_args()

    root_dir = Path(args.music_dir).resolve()
    if not root_dir.exists():
        raise FileNotFoundError(f"Music directory not found: {root_dir}")

    exts = {'.flac', '.wav', '.ogg', '.aiff'}
    files = sorted(p for p in root_dir.rglob('*') if p.suffix.lower() in exts)
    print(f"Found {len(files)} audio files under {root_dir.name}. Scanning & fingerprinting...")

    with ThreadPoolExecutor(args.workers) as pool:
        rows = [r for r in pool.map(scan_track, [(p, root_dir, args.exclude, args.min_dur) for p in files]) if r is not None]
    if not rows:
        raise RuntimeError(f"No valid stereo tracks (>={args.min_dur}s) found after --exclude '{args.exclude}'.")

    # Handle flat directory or single-album library cleanly
    distinct_albums = {r['album'] for r in rows}
    if len(distinct_albums) < 3 and len(rows) >= 3:
        print(f"[WARN] Only {len(distinct_albums)} album folder(s) detected; falling back to per-track grouping by audio hash.")
        for r in rows:
            r['album'] = f"track_{r['hash'][:12]}"

    fps = np.stack([r.pop('fp') for r in rows])
    parents = {}

    def root(k):
        while k in parents:
            k = parents[k]
        return k

    def join(a, b):
        ra, rb = root(a), root(b)
        if ra != rb:
            parents[ra] = rb

    for r in rows:
        join(r['hash'], r['album'])
    if len(rows) > 1:
        sim = fps @ fps.T
        for i, j in zip(*np.where(np.triu(sim, 1) > 0.78)):
            join(rows[i]['album'], rows[j]['album'])

    groups = sorted({root(r['album']) for r in rows})
    np.random.default_rng(args.seed).shuffle(groups)
    counts = [0, 0, 0]
    ratios = np.array([8.0, 1.0, 1.0])
    # Guarantee at least 1 group per split if >=3 groups exist
    for idx_g, g in enumerate(groups):
        if idx_g < 3 and len(groups) >= 3:
            sp = idx_g
        else:
            sp = int(np.argmin(np.array(counts) / ratios))
        for r in rows:
            if root(r['album']) == g:
                r.update(split=sp, group=g)
                counts[sp] += 1

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf8')
    print(f"Saved {len(rows)} tracks across {len(groups)} groups -> splits (train/val/test): {counts}")
    if any(c == 0 for c in counts):
        print(f"[WARN] Some split is empty ({counts}). Provide at least 3 distinct tracks/albums for train/val/test.")


if __name__ == '__main__':
    main()
