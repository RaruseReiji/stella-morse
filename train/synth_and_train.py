"""From-scratch synthesis, training, fine-tuning, and exact-resume pipeline for W-NETR Dual U-Net.

Features:
  - Corpus-based word sampling (~58% words + random + confusable, matching internal synth_sep.py)
    when --corpus is provided, plus cross-split exact-string deduplication & target-phrase exclusion.
  - Optional hard-negative background pool (--hard-neg from mine_hard_neg.py).
  - Separate --data-seed and --seed so 3 independent training seeds share one fixed dataset.
  - Atomic cache validation (config + index digest + array shapes + meta lines + completion marker).
  - Unified internal validation selection score:
      sel_score = all_cer + 0.3 * weak_cer + 0.2 * weak_dot_miss_1to1 + 5.0 * neg_sil_fp_pct
    (or --simple-val for fast L1+BCE proxy).
  - Transfer learning / post-training: --init-weights (weights_only=True), --freeze-encoder,
    domain overrides (--hz-range, --dot-range, --leak-range, --snr-range).
  - Exact resumability: saves clean inference-only best.pt separately from full local last.pt
    (model + optimizer + scheduler + epoch + best_score + early_stop + RNG states + data digest).
"""
from pathlib import Path
import sys
import json
import time
import re
import hashlib
import string
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy import signal
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

REL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REL_DIR))

from morse_sep import MORSE_TABLE, demod_stereo_to_1k, pack_lr_res, ParallelDualUNet, WNetCrossBridge
from eval_public import evaluate_dataset
from build_index import read_clip_8k

T_8K = np.arange(64000, dtype=np.float64) / 8000.0
SYNTH_ALGO_VERSION = "v2"
ALPHABET = list(string.ascii_uppercase + string.digits + ',.?')
CONFUSABLE = list('HS5O0BVUILEWFDN')
DEFAULT_EXCLUDE_PHRASES = [
    'EVEN IF HUMANITY DIES OUT',
    'THE MACHINES THEY LEFT BEHIND',
    'WILL CARRY ON THEIR LOVE AND CREATE THE FUTURE',
]


def hash_texts(texts: set[str]) -> str:
    if not texts:
        return 'none'
    h = hashlib.sha256()
    for t in sorted(texts):
        h.update(t.encode('utf8'))
        h.update(b'\n')
    return h.hexdigest()[:16]


def load_and_validate_hard_negs(hard_neg_path: str, rows: list[dict]) -> tuple[list[dict], str]:
    if not hard_neg_path:
        return [], 'none'
    p = Path(hard_neg_path)
    if not p.exists():
        raise FileNotFoundError(f"Hard-negative JSONL not found: {p}")
    hard_negs = [json.loads(l) for l in p.read_text(encoding='utf8').splitlines() if l.strip()]

    train_raw = {str(r['path']) for r in rows if r['split'] == 0}
    non_train_raw = {str(r['path']) for r in rows if r['split'] != 0}
    train_res = {str(Path(r['path']).resolve()) for r in rows if r['split'] == 0}
    non_train_res = {str(Path(r['path']).resolve()) for r in rows if r['split'] != 0}

    h = hashlib.sha256()
    for i, hn in enumerate(hard_negs):
        if 'path' not in hn or 'start' not in hn:
            raise ValueError(f"Hard-negative entry #{i} missing required 'path' or 'start' field.")
        p_raw = str(hn['path'])
        p_res = str(Path(p_raw).resolve())
        if p_raw in non_train_raw or p_res in non_train_res:
            raise ValueError(
                f"Hard-negative entry #{i} belongs to a non-training split (val/test leakage detected): {p_raw}"
            )
        if p_raw not in train_raw and p_res not in train_res:
            raise ValueError(
                f"Hard-negative entry #{i} is not present in split=0 (train) of the current index: {p_raw}"
            )
        h.update(json.dumps(hn, sort_keys=True, ensure_ascii=False).encode('utf8'))
        h.update(b'\n')
    return hard_negs, h.hexdigest()[:16]


def load_corpus_words(corpus_path: str) -> tuple[list[str], str]:
    if not corpus_path:
        return [], 'none'
    p = Path(corpus_path)
    if not p.exists():
        raise FileNotFoundError(f"Corpus path not found: {p}")
    files = sorted(p.rglob('*.txt')) if p.is_dir() else [p]
    words = []
    h = hashlib.sha256()
    for fp in files:
        txt = fp.read_text(encoding='utf8', errors='ignore')
        h.update(txt.encode('utf8', errors='ignore'))
        words.extend(re.findall(r"[A-Za-z]{2,12}", txt.upper()))
    words = sorted(set(words))
    return words, h.hexdigest()[:16]


def sample_message(split_id: int, idx: int, seed_base: int, corpus_words: list[str],
                   dot_lo: float, dot_hi: float, forbidden: set[str], excl_phrases: list[str]) -> dict:
    base_seed = seed_base + split_id * 10000000 + idx
    for attempt in range(30):
        seed = base_seed + attempt * 99991
        rng = np.random.default_rng(seed)
        U = rng.uniform
        m = dict(seed=int(seed), split=split_id, i=idx, text='', events=[])
        if (idx % 5) == 0:
            return m  # 20% pure-music negatives

        mode_r = U()
        if corpus_words and mode_r < 0.58:
            raw = ' '.join(str(rng.choice(corpus_words)) for _ in range(10))
        elif mode_r < 0.80:
            raw = ' '.join(''.join(rng.choice(ALPHABET, size=int(rng.integers(2, 8)))) for _ in range(12))
        else:
            raw = ' '.join(''.join(rng.choice(CONFUSABLE, size=int(rng.integers(2, 8)))) for _ in range(12))

        if dot_lo <= 0.038 and dot_hi >= 0.058 and U() < 0.50:
            u = U(0.038, 0.058)
        else:
            u = float(np.exp(U(np.log(dot_lo), np.log(dot_hi))))
        gap = int(rng.choice([3, 4]))
        drift = U(-0.08, 0.08)
        jitter = U(0.0, 0.07) if U() < 0.80 else 0.0
        length = U(2.5, 7.0) if U() < 0.30 else U(7.0, 8.0)
        pos = U(0.0, 8.0 - length)
        limit = pos + length

        for c in raw:
            unit = u * (1.0 + drift * (pos / 4.0 - 1.0))
            if c == ' ':
                pos += 4.0 * unit
                m['text'] += ' '
                continue
            ev = []
            end = pos
            for mark in MORSE_TABLE[c]:
                end = pos + unit * (1.0 if mark == '.' else 3.0) * float(np.clip(rng.normal(1.0, jitter), 0.84, 1.16))
                ev.append((int(round(pos * 8000)), int(round(end * 8000))))
                pos = end + unit * (1.0 + U(-jitter, jitter))
            if end > limit:
                break
            m['text'] += c
            m['events'] += ev
            pos += (gap - 1) * unit

        txt = m['text'].strip()
        if not txt or txt in forbidden or any(p in txt for p in excl_phrases):
            continue
        m.update(text=txt, u=float(u), gap=gap, drift=float(drift))
        return m
    raise RuntimeError(f"Could not sample unique valid message for split={split_id}, idx={idx}")


def render_sample(pack):
    m, rows, group_ids, hard_negs, dom = pack
    rng = np.random.default_rng(m['seed'] + 950000000)
    U = rng.uniform

    bg = None
    if (not m['text']) and hard_negs and U() < 0.35:
        hn = hard_negs[int(rng.integers(0, len(hard_negs)))]
        try:
            cand = read_clip_8k(Path(hn['path']), float(hn['start']), 8.0).astype(np.float64)
            if cand.shape == (2, 64000) and cand.std() > 0.005:
                bg = cand
        except Exception:
            bg = None

    if bg is None:
        for _ in range(40):
            j = int(rng.choice(group_ids))
            r = rows[j]
            start = U(0.15, max(0.2, r['duration'] - 8.15))
            try:
                cand = read_clip_8k(Path(r['path']), start, 8.0).astype(np.float64)
            except Exception:
                continue
            if cand.shape == (2, 64000) and cand.std() > 0.005:
                bg = cand
                break
        else:
            raise RuntimeError(f"Audio sampling failed for seed {m['seed']}")

    if U() < 0.20:
        bg = bg[::-1].copy()
    bg[0] *= U(0.85, 1.15)
    if U() < 0.35:
        bg[0] = signal.lfilter([U(0.78, 1.15), 0.0, U(-0.15, 0.15)], [1.0], bg[0])
        bg[0] += U(0.02, 0.20) * np.roll(bg[1], int(U(4, 80)))

    hz_lo, hz_hi = dom['hz_range']
    if hz_lo <= 920.0 and hz_hi >= 1120.0 and U() < 0.50:
        f = U(920.0, 1120.0)
    else:
        f = U(hz_lo, hz_hi)
    if U() < 0.25:
        spec = np.abs(np.fft.rfft(bg[1].reshape(80, 800)))[:, 66:142]
        f = float(np.clip((66 + int(np.mean(spec ** 2, axis=0).argmax())) * 10.0 + U(-9.0, 9.0), hz_lo, hz_hi))

    r_int = U()
    if r_int < 0.18:
        env_i = np.interp(T_8K, np.linspace(0, 8, 19), rng.random(19) ** 2)
        a_i = U(0.07, 0.52) * bg.std() * env_i * np.sin(
            2 * np.pi * (f + U(-18, 18)) * T_8K + U(0.1, 1.8) * np.sin(T_8K * U(16, 39))
        )
        bg += np.array([[U(0.0, 1.25)], [1.0]]) * a_i
    elif r_int < 0.34:
        q_p = T_8K % U(0.10, 0.50)
        env_p = (1.0 - np.exp(-q_p / 0.007)) * np.exp(-q_p / U(0.025, 0.25))
        tone_p = env_p * np.sin(2 * np.pi * (f + U(-22, 22)) * T_8K + U(0, 2) * np.sin(U(15, 40) * T_8K))
        bg += np.array([[U(0.05, 1.2)], [1.0]]) * U(0.08, 0.65) * bg.std() * tone_p

    y_ideal = np.zeros(64000, dtype=np.float64)
    tgt_8k = np.zeros((2, 64000), dtype=np.float64)
    snr = None
    if m['text']:
        df_hz = U(-8.0, 8.0) if U() < 0.45 else 0.0
        reset = bool(U() < 0.50)
        phase = 2.0 * np.pi * (f * T_8K + df_hz * T_8K * T_8K / 16.0) + U(0.0, 2.0 * np.pi)
        for a, b in m['events']:
            if b <= a or a < 0 or b > 64000:
                continue
            edge = min(int(U(12, 65)), max(1, (b - a) // 5))
            y_ideal[a:b] = 1.0
            ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, edge))
            y_ideal[a:a + edge] = ramp
            y_ideal[b - edge:b] = ramp[::-1]
            if reset:
                phase[a:b] += U(0.0, 2.0 * np.pi)
        if U() < 0.12:
            fl = int(U(2000, 8000))
            if U() < 0.5:
                y_ideal[:fl] *= np.linspace(0.15, 1.0, fl)
            else:
                y_ideal[-fl:] *= np.linspace(1.0, 0.15, fl)
        tone = y_ideal * np.sin(phase)
        if U() < 0.30:
            delay = int(U(50, 430))
            tone_e = tone.copy()
            tone_e[delay:] += U(0.04, 0.24) * tone[:-delay]
        else:
            tone_e = tone

        snr_lo, snr_hi = dom['snr_range']
        if snr_lo <= -12.0 and snr_hi >= 18.0:
            r_s = U()
            snr = U(-12.0, -5.0) if r_s < 0.35 else (U(-5.0, 6.0) if r_s < 0.80 else U(6.0, 18.0))
        else:
            snr = U(snr_lo, snr_hi)
        filt = signal.butter(3, [max(50.0, f - 60.0), min(3900.0, f + 60.0)], fs=8000, btype='bandpass', output='sos')
        p_bg = max(1e-12, float(np.mean(signal.sosfilt(filt, bg[1])[y_ideal > 0.5] ** 2)))
        p_tn = max(1e-12, float(np.mean(signal.sosfilt(filt, tone_e)[y_ideal > 0.5] ** 2)))
        amp = np.sqrt(p_bg / p_tn * 10.0 ** (snr / 10.0))
        lk_lo, lk_hi = dom['leak_range']
        leak = 0.0 if (lk_lo == 0.0 and U() < 0.20) else U(lk_lo, lk_hi)
        left = leak * (np.roll(tone_e, int(U(1, 6))) if U() < 0.20 else tone_e)
        tgt_8k = amp * np.stack([left, tone_e], axis=0)

    mix_8k = bg + tgt_8k
    peak = max(float(np.abs(mix_8k).max()), 1e-3)
    mix_8k /= peak
    tgt_8k /= peak

    f_demod = float(np.clip(f + (U(-6.0, 6.0) if U() < 0.85 else 0.0), 150.0, 3850.0))
    bb_mix = demod_stereo_to_1k(mix_8k, f_demod)
    bb_tgt = demod_stereo_to_1k(tgt_8k, f_demod)
    x6, scale = pack_lr_res(bb_mix, pan=0.20)
    tgt_n = bb_tgt / scale
    tgt_f16 = np.clip(np.stack([tgt_n[0].real, tgt_n[0].imag, tgt_n[1].real, tgt_n[1].imag], 0), -60000, 60000).astype(np.float16)
    key_u8 = np.round(np.clip(y_ideal, 0.0, 1.0).reshape(1600, 40).mean(1) * 255.0).astype(np.uint8)
    m.update(snr=snr, f=round(float(f), 2), f_demod=round(f_demod, 2))
    return x6.astype(np.float16), tgt_f16, key_u8, m


def _validate_cache(data_dir: Path, split_name: str, expected_sig: dict) -> bool:
    marker = data_dir / f'{split_name}_complete.json'
    if not marker.exists():
        return False
    try:
        got = json.loads(marker.read_text(encoding='utf8'))
        if got != expected_sig:
            return False
        n = expected_sig['n']
        mx = np.load(data_dir / f'{split_name}_mix.npy', mmap_mode='r')
        tg = np.load(data_dir / f'{split_name}_tgt.npy', mmap_mode='r')
        ky = np.load(data_dir / f'{split_name}_key.npy', mmap_mode='r')
        if mx.shape != (n, 6, 8000) or tg.shape != (n, 4, 8000) or ky.shape != (n, 1600):
            return False
        with open(data_dir / f'{split_name}_meta.jsonl', encoding='utf8') as f:
            if sum(1 for _ in f) != n:
                return False
        return True
    except Exception:
        return False


def generate_split(rows, index_digest: str, split_name: str, split_id: int, n: int, data_dir: Path,
                   data_seed: int, corpus_words: list[str], corpus_digest: str, hard_negs: list[dict],
                   hard_neg_digest: str, dom: dict, forbidden_texts: set[str], workers: int,
                   overwrite_cache: bool) -> tuple[set[str], str]:
    data_dir.mkdir(parents=True, exist_ok=True)
    sig = dict(
        synth_version=SYNTH_ALGO_VERSION,
        split=split_name, split_id=split_id, n=n, data_seed=data_seed,
        index_digest=index_digest, corpus_digest=corpus_digest,
        n_hard_negs=len(hard_negs) if split_id == 0 else 0,
        hard_neg_digest=hard_neg_digest if split_id == 0 else 'none',
        excluded_texts_digest=hash_texts(forbidden_texts),
        default_exclude_digest=hash_texts(set(DEFAULT_EXCLUDE_PHRASES)),
        dom=dom,
    )
    sig_hash = hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:16]

    if not overwrite_cache and _validate_cache(data_dir, split_name, sig):
        print(f"[{split_name}] Validated complete cache (sig={sig_hash}, n={n}), reusing.")
        used = {json.loads(l).get('text', '') for l in open(data_dir / f'{split_name}_meta.jsonl', encoding='utf8')}
        used.discard('')
        return used, sig_hash

    if (data_dir / f'{split_name}_mix.npy').exists() and not overwrite_cache:
        raise RuntimeError(
            f"[{split_name}] Existing cache in {data_dir} is incomplete or does not match current "
            f"index/config/seed! Pass --overwrite-cache or use a fresh --data-dir."
        )

    gids = [i for i, r in enumerate(rows) if r['split'] == split_id]
    if not gids:
        raise RuntimeError(f"[{split_name}] No tracks found for split={split_id} in index!")

    # Remove stale marker before writing
    marker = data_dir / f'{split_name}_complete.json'
    if marker.exists():
        marker.unlink()

    msgs = []
    local_used = set()
    for i in range(n):
        m = sample_message(split_id, i, data_seed, corpus_words,
                           dom['dot_range'][0], dom['dot_range'][1],
                           forbidden_texts, DEFAULT_EXCLUDE_PHRASES)
        msgs.append(m)
        if m['text']:
            local_used.add(m['text'])

    mx_mm = np.lib.format.open_memmap(data_dir / f'{split_name}_mix.npy', 'w+', np.float16, (n, 6, 8000))
    tg_mm = np.lib.format.open_memmap(data_dir / f'{split_name}_tgt.npy', 'w+', np.float16, (n, 4, 8000))
    ky_mm = np.lib.format.open_memmap(data_dir / f'{split_name}_key.npy', 'w+', np.uint8, (n, 1600))
    t0 = time.time()
    hn_use = hard_negs if split_id == 0 else []
    with ThreadPoolExecutor(workers) as pool, open(data_dir / f'{split_name}_meta.jsonl', 'w', encoding='utf8') as f:
        for i, (mx, tg, ky, m) in enumerate(pool.map(render_sample, [(m, rows, gids, hn_use, dom) for m in msgs])):
            mx_mm[i], tg_mm[i], ky_mm[i] = mx, tg, ky
            f.write(json.dumps(m) + '\n')
            if (i + 1) % 500 == 0 or (i + 1) == n:
                print(f"[{split_name}] {i + 1}/{n} ({(i + 1) / max(1e-3, time.time() - t0):.1f} samp/s)", flush=True)
    del mx_mm, tg_mm, ky_mm
    marker.write_text(json.dumps(sig, indent=2, sort_keys=True), encoding='utf8')
    return local_used, sig_hash


class SepDataset(Dataset):
    def __init__(self, data_dir: Path, split: str):
        self.mix = np.load(data_dir / f'{split}_mix.npy')
        self.tgt = np.load(data_dir / f'{split}_tgt.npy')
        self.key = np.load(data_dir / f'{split}_key.npy')
        self.meta = [json.loads(l) for l in open(data_dir / f'{split}_meta.jsonl', encoding='utf8')]
        N = len(self.meta)
        self.ew = np.zeros((N, 1600), dtype=np.float32)
        self.unit = np.full(N, 0.047, dtype=np.float32)
        self.is_pos = np.zeros(N, dtype=np.float32)
        self.sw = np.ones(N, dtype=np.float32)
        for i, m in enumerate(self.meta):
            if m.get('text'):
                self.is_pos[i] = 1.0
                self.unit[i] = float(m.get('u', 0.047))
                snr = m.get('snr', 0.0)
                if snr is not None and snr < -5.0:
                    self.sw[i] = 1.4
                elif snr is not None and snr > 8.0:
                    self.sw[i] = 0.75
                for a, b in m.get('events', []):
                    f0, f1 = max(0, a // 40), min(1600, (b + 39) // 40)
                    if f1 > f0:
                        self.ew[i, f0:f1] = 1.0 / (f1 - f0)
            else:
                self.sw[i] = 1.35

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        return (torch.from_numpy(self.mix[i]), torch.from_numpy(self.tgt[i]),
                torch.from_numpy(self.key[i]), torch.from_numpy(self.ew[i]),
                self.unit[i], self.is_pos[i], self.sw[i])


def freeze_encoder_params(model: nn.Module) -> list[str]:
    """Freeze encoder layers (stem, e0..e3, d1..d4) on both U_bg and U_morse for transfer fine-tuning."""
    frozen = []
    enc_prefixes = ('stem.', 'e0.', 'd1.', 'e1.', 'd2.', 'e2.', 'd3.', 'e3.', 'd4.')
    for name, param in model.named_parameters():
        if any(f'.{p}' in name for p in enc_prefixes):
            param.requires_grad = False
            frozen.append(name)
    return frozen


def train(args, data_dir: Path, out_dir: Path, data_digest: str):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_ds = SepDataset(data_dir, 'train')
    eff_batch = min(args.batch, len(tr_ds))
    if eff_batch < args.batch:
        print(f"[WARN] n_train ({len(tr_ds)}) < batch ({args.batch}); using batch={eff_batch} without drop_last.")
    tr_ld = DataLoader(tr_ds, batch_size=eff_batch, shuffle=True, pin_memory=torch.cuda.is_available(),
                       drop_last=(len(tr_ds) >= args.batch))

    dev = torch.device('cuda' if (args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available())) else 'cpu')
    cls = WNetCrossBridge if args.arch == 'wnetr' else ParallelDualUNet
    model = cls('md_res', (32, 64, 112, 160, 208), use_gru=True).to(dev)

    if args.init_weights and args.resume:
        raise ValueError("Specify either --init-weights (warm-start) or --resume (exact resume), not both.")

    if args.init_weights:
        ck = torch.load(args.init_weights, map_location=dev, weights_only=True)
        model.load_state_dict(ck['model'])
        print(f"[Warm-Start] Loaded initial weights from {args.init_weights} (weights_only=True).")

    if args.freeze_encoder:
        frozen = freeze_encoder_params(model)
        print(f"[Freeze Encoder] Froze {len(frozen)} encoder parameter tensors.")

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    start_ep = 1
    best_score = 1e9
    no_improve = 0
    history = []

    if args.resume:
        # Local resume checkpoint contains optimizer/RNG states
        rck = torch.load(args.resume, map_location=dev, weights_only=False)
        if rck.get('data_digest') and rck['data_digest'] != data_digest:
            raise RuntimeError(f"Resume data_digest mismatch: {rck['data_digest']} != {data_digest}")
        saved_arch = rck.get('args', {}).get('arch')
        if saved_arch and saved_arch != args.arch:
            raise ValueError(f"Exact --resume arch mismatch: checkpoint={saved_arch} != current={args.arch}")
        saved_t_max = int(rck.get('scheduler', {}).get('T_max', args.epochs))
        if args.epochs != saved_t_max:
            raise ValueError(
                f"Exact --resume requires matching --epochs ({args.epochs} != saved T_max={saved_t_max}) "
                f"to avoid CosineAnnealingLR learning-rate rebound. For continued/extended training with a "
                f"fresh LR schedule, use --init-weights <best.pt> --epochs <extra_epochs> --lr <new_lr> instead."
            )
        model.load_state_dict(rck['model'])
        opt.load_state_dict(rck['optimizer'])
        sched.load_state_dict(rck['scheduler'])
        start_ep = int(rck['epoch']) + 1
        best_score = float(rck['best_score'])
        no_improve = int(rck.get('no_improve', 0))
        history = list(rck.get('history', []))
        torch.set_rng_state(rck['rng_torch'].cpu())
        np.random.set_state(rck['rng_numpy'])
        if dev.type == 'cuda' and rck.get('rng_cuda') is not None:
            torch.cuda.set_rng_state(rck['rng_cuda'].cpu())
        if start_ep > args.epochs:
            print(f"[Exact Resume] Checkpoint {args.resume} already completed epoch {start_ep - 1}/{args.epochs}; nothing to do.")
            return
        print(f"[Exact Resume] Resumed from {args.resume} at epoch {start_ep}/{args.epochs} (best_score={best_score:.3f}).")

    ch_w = torch.tensor([0.5, 0.5, 1.5, 1.5], device=dev).view(1, 4, 1)
    use_bf16 = (dev.type == 'cuda' and torch.cuda.is_bf16_supported())

    for ep in range(start_ep, args.epochs + 1):
        t0 = time.time()
        model.train()
        tot = 0.0
        for x6, tgt, key, ew, unit_gt, is_pos, sw in tr_ld:
            x6, tgt = x6.to(dev).float(), tgt.to(dev).float()
            key, ew = key.to(dev).float() / 255.0, ew.to(dev)
            unit_gt, is_pos, sw = unit_gt.to(dev), is_pos.to(dev), sw.to(dev)
            bg_gt = x6[:, 0:4] - tgt
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                out = model(x6)
                t_hat = out['tgt']
                al = torch.sqrt(t_hat[:, 0:1].square() + t_hat[:, 1:2].square() + 1e-7)
                ar = torch.sqrt(t_hat[:, 2:3].square() + t_hat[:, 3:4].square() + 1e-7)
                gl = torch.sqrt(tgt[:, 0:1].square() + tgt[:, 1:2].square() + 1e-7)
                gr = torch.sqrt(tgt[:, 2:3].square() + tgt[:, 3:4].square() + 1e-7)
                l_w = (ch_w * (t_hat - tgt).abs()).mean((1, 2))
                l_a = ((al - gl).abs() + (ar - gr).abs()).mean((1, 2)) * 0.5
                l_s = (1.0 - is_pos) * (t_hat.abs().mean((1, 2)) + 0.5 * t_hat.square().mean((1, 2)))
                l_aux = torch.zeros_like(l_w)
                if 'tgt_raw' in out and 'bg_raw' in out:
                    l_aux = 0.5 * (ch_w * (out['tgt_raw'] - tgt).abs()).mean((1, 2)) + 0.5 * (out['bg_raw'] - bg_gt).abs().mean((1, 2))
                k_l = out['key_logit']
                k_p = k_l.sigmoid()
                bce = F.binary_cross_entropy_with_logits(k_l, key, reduction='none')
                l_f = bce.mean(1)
                l_e = (bce * ew).sum(1) / ew.sum(1).clamp_min(1.0)
                l_ed = (k_p.diff(dim=1) - key.diff(dim=1)).abs().mean(1)
                l_r = F.smooth_l1_loss(out['unit_s'].log(), unit_gt.log(), beta=0.08, reduction='none') * is_pos
                loss = (sw * (1.5 * l_w + l_a + l_aux + l_s + l_f + 0.12 * l_e + 0.45 * l_ed + 0.12 * l_r)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 2.0)
            opt.step()
            tot += float(loss.item())
        sched.step()
        tr_loss = tot / max(len(tr_ld), 1)

        # Evaluate using unified internal metric (or --simple-val)
        model.eval()
        if args.simple_val:
            va_ds = SepDataset(data_dir, 'val')
            va_ld = DataLoader(va_ds, batch_size=eff_batch, shuffle=False)
            vtot = 0.0
            with torch.no_grad():
                for x6, tgt, key, *_ in va_ld:
                    x6, tgt, key = x6.to(dev).float(), tgt.to(dev).float(), key.to(dev).float() / 255.0
                    out = model(x6)
                    vtot += float(((out['tgt'] - tgt).abs().mean() + F.binary_cross_entropy_with_logits(out['key_logit'], key)).item())
            score = vtot / max(len(va_ld), 1)
            sep_m = {'simple_val_loss': round(score, 4)}
            summ = None
        else:
            ev = evaluate_dataset([model], data_dir, 'val', dev, batch_size=eff_batch)
            sep_m = ev['sep_metrics']
            score = float(sep_m['sel_score'])
            summ = ev['summary']

        rec = dict(epoch=ep, tr_loss=round(tr_loss, 4), lr=round(sched.get_last_lr()[0], 6),
                   score=round(score, 4), elapsed_s=round(time.time() - t0, 1), **sep_m)
        history.append(rec)
        print(f"Ep {ep:02d}/{args.epochs} | loss={tr_loss:.4f} | score={score:.4f} | sep={sep_m} | t={rec['elapsed_s']}s", flush=True)

        if score < best_score:
            best_score = score
            no_improve = 0
            # Clean inference-only best.pt (weights_only=True safe!)
            torch.save(dict(
                model=model.state_dict(),
                args=dict(arch=args.arch, mode='md_res', scale='large', epochs=args.epochs, seed=args.seed),
                epoch=ep,
                sep_metrics=sep_m,
                sel_score=best_score,
            ), out_dir / 'best.pt')
            if summ is not None:
                summ.to_csv(out_dir / 'best_val_summary.csv', index=False)
        else:
            no_improve += 1

        # Separate local resume checkpoint last.pt
        torch.save(dict(
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            scheduler=sched.state_dict(),
            epoch=ep,
            best_score=best_score,
            no_improve=no_improve,
            history=history,
            args=vars(args),
            data_digest=data_digest,
            rng_torch=torch.get_rng_state(),
            rng_cuda=torch.cuda.get_rng_state() if dev.type == 'cuda' else None,
            rng_numpy=np.random.get_state(),
        ), out_dir / 'last.pt')

        if args.early_stop_patience > 0 and no_improve >= args.early_stop_patience:
            print(f"[Early Stop] No improvement for {no_improve} epochs; stopping at epoch {ep}.")
            break

    with open(out_dir / 'history.jsonl', 'w', encoding='utf8') as f:
        for r in history:
            f.write(json.dumps(r) + '\n')
    print(f"Training complete! Clean inference checkpoint: {out_dir / 'best.pt'} | Local resume state: {out_dir / 'last.pt'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=str, required=True)
    ap.add_argument('--data-dir', type=str, default='data_bb')
    ap.add_argument('--out-dir', type=str, default='runs/wnetr_s42')
    ap.add_argument('--arch', choices=['wnetr', 'parallel'], default='wnetr')
    ap.add_argument('--corpus', type=str, default='', help='Optional local .txt file or folder for ~58%% word sampling')
    ap.add_argument('--hard-neg', type=str, default='', help='Optional hard_neg.jsonl from mine_hard_neg.py')
    ap.add_argument('--n-train', type=int, default=25000)
    ap.add_argument('--n-val', type=int, default=1500)
    ap.add_argument('--n-test', type=int, default=0, help='Optional held-out test split size (split=2)')
    ap.add_argument('--data-seed', type=int, default=51000000, help='Fixed dataset synthesis seed (shared across model seeds)')
    ap.add_argument('--seed', type=int, default=42, help='Model initialization & batch shuffle seed')
    ap.add_argument('--epochs', type=int, default=22)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1.5e-3)
    ap.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    ap.add_argument('--init-weights', type=str, default='', help='Warm-start from pre-trained best.pt (weights_only=True)')
    ap.add_argument('--freeze-encoder', action='store_true', help='Freeze encoder blocks during fine-tuning')
    ap.add_argument('--resume', type=str, default='', help='Exact resume from local last.pt')
    ap.add_argument('--early-stop-patience', type=int, default=0, help='Stop if no val improvement for N epochs (0=disabled)')
    ap.add_argument('--simple-val', action='store_true', help='Use fast L1+BCE proxy instead of full soft-DP selection score')
    ap.add_argument('--hz-range', type=float, nargs=2, default=[620.0, 1450.0])
    ap.add_argument('--dot-range', type=float, nargs=2, default=[0.025, 0.100])
    ap.add_argument('--leak-range', type=float, nargs=2, default=[0.0, 0.45])
    ap.add_argument('--snr-range', type=float, nargs=2, default=[-12.0, 18.0])
    ap.add_argument('--overwrite-cache', action='store_true')
    ap.add_argument('--workers', type=int, default=6)
    args = ap.parse_args()

    idx_path = Path(args.index)
    rows = json.loads(idx_path.read_text(encoding='utf8'))
    index_digest = hashlib.sha256(idx_path.read_bytes()).hexdigest()[:16]
    corpus_words, corpus_digest = load_corpus_words(args.corpus)
    if not corpus_words:
        print("[INFO] No --corpus provided; using simplified random/confusable text sampling.")
    else:
        print(f"[INFO] Loaded {len(corpus_words)} corpus words (digest={corpus_digest}) for ~58% word sampling.")

    hard_negs, hard_neg_digest = load_and_validate_hard_negs(args.hard_neg, rows)
    if hard_negs:
        print(f"[INFO] Loaded {len(hard_negs)} validated split=0 hard negative windows from {args.hard_neg} (digest={hard_neg_digest}).")

    dom = dict(hz_range=args.hz_range, dot_range=args.dot_range, leak_range=args.leak_range, snr_range=args.snr_range)
    data_dir = Path(args.data_dir)
    forbidden = set()
    val_used, h_val = generate_split(rows, index_digest, 'val', 1, args.n_val, data_dir, args.data_seed,
                                     corpus_words, corpus_digest, [], 'none', dom, forbidden, args.workers, args.overwrite_cache)
    forbidden |= val_used
    if args.n_test > 0:
        test_used, _ = generate_split(rows, index_digest, 'test', 2, args.n_test, data_dir, args.data_seed,
                                      corpus_words, corpus_digest, [], 'none', dom, forbidden, args.workers, args.overwrite_cache)
        forbidden |= test_used
    _, h_tr = generate_split(rows, index_digest, 'train', 0, args.n_train, data_dir, args.data_seed,
                             corpus_words, corpus_digest, hard_negs, hard_neg_digest, dom, forbidden, args.workers, args.overwrite_cache)
    data_digest = f"{h_tr}_{h_val}"
    train(args, data_dir, Path(args.out_dir), data_digest)


if __name__ == '__main__':
    main()
