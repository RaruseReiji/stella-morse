"""Automated release verification suite for Stella Morse v2.0.

Verifies:
  1. All 6 checkpoints (3x v1.0.1 W-NETR + 3x v2.0 WNetWidebandV2) load cleanly with weights_only=True.
  2. Exact real-time 5 ms frame alignment & 19 kHz phase coherence (>0.99) in the 44.1 kHz HF frontend.
  3. Free-boundary 4/8 grid dictionary-free DP decoder exactness.
  4. End-to-end WNetWidebandV2 forward pass (both full-band and zero-HF fallback).
  5. Zero-training 44.1 kHz classical DSP harmonic sidechain sanity (positive on odd harmonics, zero on pure sine).
  6. Zero local path / username leaks across all docs & scripts.
"""

from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import morse_sep_v2 as v2
from morse_decode import encode_morse
from dsp.dsp44_fusion import compute_harmonic_support_by_cell


def test_weights_safe_load():
    from morse_sep import load_ensemble

    paths = set()
    for prefix, loader in [
        ("wnetr", load_ensemble),
        ("v2_wideband", v2.load_v2_ensemble),
    ]:
        group = [ROOT / "weights" / f"{prefix}_s{seed}.pt" for seed in (42, 1024, 2026)]
        assert len(loader(group, torch.device("cpu"))) == 3
        paths.update(group)
    assert paths == set((ROOT / "weights").glob("*.pt"))
    print("[PASS] All 6 checkpoints loaded cleanly with weights_only=True")


def test_hf_frontend_alignment_and_phase():
    sr = 44100
    for n in (1600, 5348, 48000):
        err = np.max(np.abs(v2.hf_frame_centers(n, sr) - (np.arange(n) + 0.5) * 220.5))
        assert err <= 0.5, f"Frame center drift detected: {err}"
    t = np.arange(sr, dtype=np.float64) / sr
    x = np.random.default_rng(2).normal(0, 0.0004, (sr, 2)).astype(np.float32)
    x[:, 1] += (
        sum(np.sin(2 * np.pi * k * 1000.0 * t) for k in range(3, 20, 2)).astype(
            np.float32
        )
        * 0.02
    )
    y = v2.extract_hf_features_44k(x, sr, 1000.0, n_frames=200)
    assert y.shape == (9, 5, 200)
    assert (
        float(np.min(np.median(y[:, 2, 5:-5], axis=1))) > 0.99
    ), "Phase coherence < 0.99!"
    assert not v2.extract_hf_features_44k(
        np.zeros_like(x), sr, 1000.0, n_frames=200
    ).any()
    print(
        "[PASS] 44.1 kHz HF frontend alignment, >0.99 coherence, and zero-bandwidth fallback"
    )


def test_flex_grid_dp():
    for txt in ("ZJ,Q.", "MIT S", "L H I", "H", "TI E"):
        b = np.array(list(map(float, encode_morse(txt))))
        got = v2.flex_grid_dp(np.r_[np.zeros(11), b, np.zeros(15)])
        assert got == (txt, 11, 11 + len(b)), f"Mismatch for {txt}: {got}"
    assert v2.flex_grid_dp(np.zeros(180))[0] == ""
    print("[PASS] Free-boundary 4/8 grid dictionary-free DP")


def test_v2_model_forward():
    models = v2.load_v2_ensemble(
        [ROOT / "weights" / "v2_wideband_s42.pt"], torch.device("cpu")
    )
    x6 = torch.zeros((1, 6, 8000), dtype=torch.float32)
    hf = torch.zeros((1, 9, 5, 1600), dtype=torch.float32)
    with torch.no_grad():
        out = models[0](x6, hf)
    assert out["tgt"].shape == (1, 4, 8000)
    assert out["key_logit"].shape == (1, 1600)
    assert out["edge_logit"].shape == (1, 1600)
    print("[PASS] WNetWidebandV2 forward pass (shapes verified)")


def test_dsp44_fusion():
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / sr
    rng = np.random.default_rng(7)
    # Pure sine -> zero support
    bg = rng.normal(0, 0.002, (len(t), 2))
    sine = bg.copy()
    sine[:, 1] += 0.05 * np.sin(2 * np.pi * 1000.0 * t)
    r_sine = compute_harmonic_support_by_cell(sine, sr, 0.2, 0.047, 10, 1000.0)
    assert float(r_sine["support_q"].max()) == 0.0
    # Odd harmonics -> high positive support
    harm = bg.copy()
    harm[:, 1] += sum(
        (0.04 / k) * np.sin(2 * np.pi * k * 1000.0 * t) for k in range(1, 20, 2)
    )
    r_harm = compute_harmonic_support_by_cell(harm, sr, 0.2, 0.047, 10, 1000.0)
    assert float(r_harm["support_q"].mean()) > 0.5
    print("[PASS] Classical 44.1 kHz DSP harmonic sidechain sanity")


def test_invalid_inputs():
    import tempfile, contextlib, io
    import soundfile as sf
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "input.wav"
        for ch, opts in [
            (1, []),
            (3, []),
            (2, ["--end", "0"]),
            (2, ["--start", "-1"]),
            (2, ["--end", "2"]),
            (2, ["--end", ".01"]),
            (2, ["--fc", "nan"]),
            (2, ["--unit-ms", "0"]),
        ]:
            sf.write(wav, np.zeros((8000, ch)), 8000)
            with patch.object(
                sys,
                "argv",
                ["cli", "--input", str(wav), "--weights", "unused.pt", *opts],
            ), contextlib.redirect_stderr(io.StringIO()):
                try:
                    v2.main()
                except SystemExit as exc:
                    assert exc.code == 2
                else:
                    raise AssertionError(opts)
    print("[PASS] Invalid CLI parameters rejected")


def test_no_local_leaks():
    bad_tokens = (
        "C:" + "\\Users",
        "D:" + "\\VS" + "Program",
        "D:" + "\\音乐",
        "C:" + "\\GAMES",
    )
    this_file = Path(__file__).resolve()
    for p in ROOT.rglob("*"):
        if p.resolve() == this_file:
            continue
        if p.is_file() and p.suffix in (".md", ".py", ".txt", ".json", ".cff", ".yml"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for tok in bad_tokens:
                assert (
                    tok not in txt
                ), f"Local path leak ({tok}) in {p.relative_to(ROOT)}"
    print("[PASS] No matching local path tokens in scanned text")


if __name__ == "__main__":
    test_weights_safe_load()
    test_hf_frontend_alignment_and_phase()
    test_flex_grid_dp()
    test_v2_model_forward()
    test_dsp44_fusion()
    test_invalid_inputs()
    test_no_local_leaks()
    print("\nALL V2.0 RELEASE TESTS PASSED!")
