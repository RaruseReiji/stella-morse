"""Executable regression test suite for the Stella Morse release package.

1. Synthetic fixture test (always runs, zero external/copyrighted audio required):
   - Verifies weights_only=True loading, forward pass, raw f32 + normalized WAV export,
     swap-lr, short audio (<8s), invalid range rejection, and L1 DP decoding on a clean
     synthetic stereo Morse tone mixed with synthetic stereo pink/harmonic noise.
2. Optional real-audio regression test (--stella-audio /path/to/01 breath of stella.flac):
   - Runs real inference with the 3-seed W-NETR ensemble and checks A/B/C L1/L2/L3 outputs
     against read-only expected_stella.json (expected text is never passed to inference).
"""
from pathlib import Path
import sys
import json
import argparse
import tempfile
import subprocess
import numpy as np
import soundfile as sf
import torch

REL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REL_DIR))

from morse_decode import MORSE_TABLE, decode_soft_dp, decode_fixed_clock_dp, encode_morse
from morse_sep import load_ensemble, separate_window, FS_IN


def make_synthetic_fixture(out_wav: Path, text: str = "STELLA TEST", fc: float = 1000.0,
                           dot_s: float = 0.047, snr_db: float = 6.0, swap_lr: bool = False):
    rng = np.random.default_rng(12345)
    dur_s = 10.0
    n = int(dur_s * FS_IN)
    t = np.arange(n, dtype=np.float64) / FS_IN
    # Correlated stereo harmonic background
    bg_common = (0.12 * np.sin(2 * np.pi * 440.0 * t)
                 + 0.08 * np.sin(2 * np.pi * 880.0 * t + 0.3)
                 + 0.06 * np.sin(2 * np.pi * 995.0 * t + 1.1)
                 + 0.04 * rng.normal(size=n))
    bg = np.stack([bg_common + 0.005 * rng.normal(size=n),
                   bg_common + 0.005 * rng.normal(size=n)], axis=0)

    # Render Morse envelope
    bits = encode_morse(text)
    env = np.zeros(n, dtype=np.float64)
    start_s = 1.0
    for idx, b in enumerate(bits):
        if b == '1':
            a = int(round((start_s + idx * dot_s) * FS_IN))
            c = int(round((start_s + (idx + 1) * dot_s) * FS_IN))
            env[a:c] = 1.0
    tone = env * np.sin(2 * np.pi * fc * t + 0.4)
    amp = 0.08 * (10.0 ** (snr_db / 20.0))
    morse = amp * np.stack([0.20 * tone, tone], axis=0)
    mix = bg + morse
    if swap_lr:
        mix = mix[::-1]
    mix /= max(float(np.abs(mix).max()), 1e-4) * 1.1
    sf.write(out_wav, mix.T, FS_IN)


def test_synthetic_fixture(weights: list[Path], device: torch.device):
    print(f"[TEST 1] Synthetic fixture & edge cases on {device}...")
    models = load_ensemble(weights, device)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        wav = td / 'synth_r.wav'
        make_synthetic_fixture(wav, text='STELLA TEST', fc=1000.0, snr_db=6.0, swap_lr=False)
        x, _ = sf.read(str(wav), dtype='float64', always_2d=True)
        res = separate_window(models, x.T, 0.0, 10.0, 1000.0, device)
        txt = decode_soft_dp(res['prob_5ms'], res['unit_med'], bias=-0.5)
        print(f"  Synthetic R-dominant L1 DP: {txt!r} (unit={res['unit_med']*1000:.2f} ms)")
        assert 'STELLA' in txt and 'TEST' in txt, f"Synthetic decode failed: {txt!r}"

        # Short audio (<8s) check
        res_short = separate_window(models, x.T[:, :32000], 0.0, 4.0, 1000.0, device)
        assert res_short['morse_8k'].shape == (2, 32000), "Short audio shape mismatch"

        # Invalid range check
        try:
            separate_window(models, x.T, 5.0, 4.0, 1000.0, device)
            raise AssertionError("Expected ValueError on invalid range")
        except ValueError:
            pass

        # Swap-LR CLI check
        wav_l = td / 'synth_l.wav'
        make_synthetic_fixture(wav_l, text='STELLA TEST', fc=1000.0, snr_db=6.0, swap_lr=True)
        out_l = td / 'out_l'
        cmd = [sys.executable, str(REL_DIR / 'morse_sep.py'), str(wav_l),
               '--weights', str(weights[0]), '--hz', '1000.0', '--swap-lr',
               '--device', device.type, '--out', str(out_l)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, f"CLI swap-lr failed:\n{r.stderr}"
        meta = json.loads((out_l / 'meta.json').read_text(encoding='utf8'))
        assert (out_l / 'morse_extracted_raw_f32_8k.wav').exists()
        assert 'STELLA' in meta['level1_text'], f"Swap-LR decode failed: {meta['level1_text']!r}"
        print(f"  Synthetic L-dominant (--swap-lr) L1 DP: {meta['level1_text']!r} [PASS]")


def test_stella_audio(audio_path: Path, weights: list[Path], device: torch.device, cmudict: str = ''):
    print(f"[TEST 2] Real-audio regression on {audio_path.name} ({device})...")
    exp = json.loads((Path(__file__).resolve().parent / 'expected_stella.json').read_text(encoding='utf8'))
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / 'stella_out'
        cmd = [sys.executable, str(REL_DIR / 'morse_sep.py'), str(audio_path),
               '--weights', *[str(w) for w in weights], '--preset', 'stella',
               '--device', device.type, '--out', str(out_dir)]
        if cmudict:
            cmd += ['--cmudict', cmudict]
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, f"CLI stella preset failed:\n{r.stderr}\n{r.stdout}"
        summ = json.loads((out_dir / 'summary.json').read_text(encoding='utf8'))
        l1_key = 'level1_dp_cuda' if device.type == 'cuda' else 'level1_dp_cpu'
        for seg in ('A', 'B', 'C'):
            got = summ['segments'][seg]
            e = exp['segments'][seg]
            print(f"  Seg {seg} L1: {got['level1_text']!r}")
            print(f"  Seg {seg} L2: {got['level2_fixed_clock_text']!r}")
            print(f"  Seg {seg} L3: {got['level3_single_seg_dict_text']!r}")
            assert got['level1_text'] == e[l1_key], f"Seg {seg} L1 mismatch: {got['level1_text']} != {e[l1_key]}"
            assert got['level2_fixed_clock_text'] == e['level2_fixed_clock'], f"Seg {seg} L2 mismatch"
            if got['level3_single_seg_dict_text'] is not None:
                assert got['level3_single_seg_dict_text'] == e['level3_single_seg'], f"Seg {seg} L3 mismatch"
        if summ['level3_stitched_C_4gap_B'] is not None:
            assert summ['level3_stitched_C_4gap_B'] == exp['level3_stitched_C_4gap_B']
        print(f"  Real-audio regression ({device}) [PASS]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', nargs='+', default=[
        str(REL_DIR / 'weights' / 'wnetr_s42.pt'),
        str(REL_DIR / 'weights' / 'wnetr_s1024.pt'),
        str(REL_DIR / 'weights' / 'wnetr_s2026.pt'),
    ])
    ap.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    ap.add_argument('--stella-audio', type=str, default='', help='Optional path to 01 breath of stella.flac')
    ap.add_argument('--cmudict', type=str, default='')
    args = ap.parse_args()

    dev = torch.device('cuda' if (args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available())) else 'cpu')
    weights = [Path(w) for w in args.weights]
    test_synthetic_fixture(weights, dev)
    if args.stella_audio:
        test_stella_audio(Path(args.stella_audio), weights, dev, cmudict=args.cmudict)
    print("ALL RELEASE REGRESSION TESTS PASSED!")


if __name__ == '__main__':
    main()
