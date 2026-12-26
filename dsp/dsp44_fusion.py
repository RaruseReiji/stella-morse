"""Classical paired experiment. No learned parameters. Run from this directory."""

import sys, string
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
from scipy import signal
from scipy.ndimage import uniform_filter1d

D = Path(__file__).resolve().parent
import argparse, subprocess

sys.path[:0] = [str(D), str(D.parent)]
import morse_synth44 as lib
from scipy.ndimage import uniform_filter1d as avg

fs = 6000


def estimate(audio, start, s, h, N, pan=0.22, reg=0.00012):
    a = int(start) - 1
    x = audio[:, a * fs : (int(start + N / s) + 2) * fs]
    y = x * np.exp(-2j * np.pi * h * np.arange(x.shape[1]) / fs)
    z = signal.fftconvolve(y, np.hanning(180)[None, :] / 90, mode="same", axes=1)[
        :, ::6
    ]
    t = start + np.arange(N) / s
    out = []
    for n in (1, 3):
        d = np.arange(-60, 1000 * n / s + 61, 10)
        k = np.round((t - a) * 1000).astype(int)
        A = (
            z[:, np.arange(200, len(z[0]) - 250, 5)[:, None] + d.astype(int)]
            .transpose(1, 0, 2)
            .reshape(-1, 2 * len(d))
        )
        C = (
            avg(A[:, :, None] * A[:, None, :].conj(), 231, axis=0)[(k - 200) // 5]
            + np.eye(A.shape[1]) * reg
        )
        g = np.clip(0.5 + np.minimum(d, n * 1000 / s - d) / 17, 0, 1) * np.exp(
            -0.002j * d
        )
        g = np.r_[g * pan, g]
        w = np.linalg.solve(C, np.tile(g, (len(t), 1))[:, :, None])[:, :, 0].conj()
        Y = z[:, k[:, None] + d.astype(int)].transpose(1, 0, 2).reshape(N, -1)
        v = abs((w * Y).sum(1) / (w @ g))
        out.append(v)
    return t, np.array(out)


from dp import blind
from codebook import encode
from morse_decode import levenshtein_edits

SR = 44100


def low(x, t0, rate, f, n, pan):
    # dsp/verify.py measure and dsp/analysis.py estimate, both on identical 6 kHz inputs
    a = int(t0) - 1
    b = int(t0 + n / rate) + 2
    y = x[:, a * 6000 : b * 6000]
    l, r = signal.fftconvolve(
        y * np.exp(-2j * np.pi * f * np.arange(y.shape[1]) / 6000),
        np.hanning(246)[None, :] / 123,
        mode="same",
        axes=1,
    )[:, ::6]
    ref = l - pan * r
    z = (
        r
        - uniform_filter1d(r * ref.conj(), 501)
        / (uniform_filter1d(abs(ref) ** 2, 501) + 0.000018)
        * ref
    )
    v = np.interp(
        t0 + (np.arange(n) + 0.5) / rate, np.arange(len(z)) / 1000 + a, abs(z)
    )
    tones = estimate(x, t0, rate, f, n, pan, 0.001)[1]
    return v, tones


def high(x, start, rate, fc, n):
    # Native sample positions; compare 5 windows per cell at 9 odd orders to sidebands.
    k = np.arange(3, 20, 2)
    k = k[k * fc < 0.92 * SR / 2]
    c = np.rint(
        (start + (np.arange(n)[:, None] + np.linspace(0.24, 0.76, 5)) / rate) * SR
    ).astype(int)
    ix = np.arange(-441, 441)
    t = c.reshape(-1, 1) + ix
    y = x[t, 1] - x[t, 0]
    bins = (k[:, None] * fc + np.array([0, -250, -200, -150, 150, 200, 250])).ravel()
    w = np.hanning(len(ix))
    z = (np.exp(-2j * np.pi * np.outer(ix / SR, bins)) * w[:, None] / w.sum()).astype(
        "complex64"
    )
    mag = abs(y @ z).reshape(n, 5, len(k), 7)
    noise = np.median(mag[:, :, :, 1:], axis=-1)
    db = 20 * np.log10((mag[:, :, :, 0] + 1e-8) / (noise + 1e-8))
    valid = np.median(noise, axis=(0, 1)) > 10 ** (-105 / 20)
    rel = np.where(valid, np.median(db, axis=1), 0)
    # Reject isolated instruments. Require three coincident peaks, cap each order.
    score = np.mean(np.clip(rel, 0, 22), axis=1)
    q = np.where((rel >= 8).sum(1) >= 3, np.clip((score - 5) / 7, 0, 1), 0)
    return q, score, rel


def add(tones, amp, q):
    z = tones.copy()
    for j, k in enumerate([1, 3]):
        z[j, : len(q) - k + 1] += (
            amp * 0.55 * np.convolve(q, np.ones(k), "valid") / (k**0.6)
        )
    return z


def run(x, y, t, r, f, pan, amp, n):
    v, h = low(y, t, r, f, n, pan)
    q, score, rel = high(x, t, r, f, n)
    words = {}
    for prefix, scale in [
        ("fixed_", amp),
        ("", max(float(np.percentile(v, 75)), 1e-10)),
    ]:
        for label, w in [
            ("low", q * 0),
            ("full", q),
            ("shift", np.roll(q, round(n * 0.37))),
            ("hf2", 2 * q),
            ("shifted2", 2 * np.roll(q, round(n * 0.37))),
        ]:
            words[prefix + label] = blind(v, scale, add(h, scale, w))
    return words, v, q, score, rel


def compute_harmonic_support_by_cell(
    audio_44k, sr, t_start_s, unit_s, n_cells, fc_hz, win_ms=20.0
):
    if sr != SR or win_ms != 20 or audio_44k.ndim != 2 or audio_44k.shape[1] != 2:
        raise ValueError("Expected 44100 Hz stereo, 20 ms windows")
    if not (
        n_cells > 0
        and unit_s > 0
        and 0 < fc_hz < 6000
        and 0 <= t_start_s
        and t_start_s + n_cells * unit_s <= len(audio_44k) / SR
    ):
        raise ValueError("Invalid grid")
    q, _, rel = high(
        np.pad(audio_44k, ((SR, SR), (0, 0))), t_start_s + 1, 1 / unit_s, fc_hz, n_cells
    )
    return dict(excess_db=np.pad(rel, ((0, 0), (0, 9 - rel.shape[1]))), support_q=q)


def original(x, y):
    rows = []
    traces = []
    for s, t, r, f, pan, amp, n in [
        ("A", 22.766, 21.25, 1001, 0.22, 0.034, 234),
        ("B", 137.337, 21.25, 1001, 0.22, 0.034, 462),
        ("C", 216.876, 21.64, 1057, 0.18, 0.052, 218),
    ]:
        for delta in [0, -1, 1]:
            words, v, q, score, rel = run(x, y, t, r, f + delta, pan, amp, n)
            print(s, delta, words, flush=True)
            rows.append(dict(seg=s, delta=delta, scale=np.percentile(v, 75), **words))
            for i in range(n):
                traces.append(
                    dict(
                        seg=s,
                        delta=delta,
                        i=i,
                        t=t + (i + 0.5) / r,
                        low=v[i] / amp,
                        bonus=q[i] * 0.55,
                        db=score[i],
                        **{f"h{k}": z for k, z in zip(range(3, 20, 2), rel[i])},
                    )
                )
    pd.DataFrame(rows).to_csv(out / "dsp_ost.csv", index=False)
    pd.DataFrame(traces).to_csv(out / "dsp_cells.csv", index=False)


def bench(x):
    cfg = {
        "B": {"unit": 0.04706525708958434, "fc": 999.375},
        "C": {"unit": 0.04620347984727786, "fc": 1056.375},
    }
    rng = np.random.default_rng(16124)
    rows = []
    neg = []
    for w in pd.read_csv(D / "windows.csv").itertuples():
        a = round(w.start_s * SR)
        bg = x[a : a + 8 * SR]
        for s in "BC":
            c = cfg[s]
            q, _, _ = high(bg, 1.2, 1 / c["unit"], c["fc"], 110)
            neg.append(
                dict(
                    win=w.win_id,
                    seg=s,
                    active=int((q > 0).sum()),
                    strong=int((q > 0.5).sum()),
                    n=len(q),
                )
            )
        for trial in range(4):
            s = "B" if trial % 2 == 0 else "C"
            c = cfg[s]
            fc = c["fc"]
            u = c["unit"]
            while True:
                ref = " ".join(
                    "".join(rng.choice(list(string.ascii_uppercase), size=4))
                    for _ in range(2)
                )
                bits = list(map(int, encode(ref)))
                if len(bits) < 110:
                    break
            start = rng.uniform(0.6, 7.6 - len(bits) * u)
            seed = rng.integers(1, 1 << 31)
            for snr in [-3, -9]:
                for wf in ["weak_odd", "pure_sine"]:
                    mix = lib.synth_morse_44k(
                        bg,
                        bits,
                        u,
                        start,
                        fc,
                        snr,
                        wf,
                        np.random.default_rng(seed),
                        sr=SR,
                        lr_gain=(0.2, 1.0),
                        indep_val=True,
                    )[0]
                    # 1 s padding for legacy 6 kHz estimator.
                    y = np.pad(
                        signal.resample_poly(mix, 20, 147, axis=0).T,
                        ((0, 0), (6000, 6000)),
                    )
                    xpad = np.pad(mix, ((SR, SR), (0, 0)))
                    words, v, q, score, rel = run(
                        xpad,
                        y,
                        start + 1,
                        1 / u,
                        fc,
                        0.2,
                        0.034 if s == "B" else 0.052,
                        len(bits),
                    )
                    on = np.array(bits, bool)
                    rows.append(
                        dict(
                            win=w.win_id,
                            group=w.bg_group,
                            trial=trial,
                            snr=snr,
                            wave=wf,
                            ref=ref,
                            scale=np.percentile(v, 75),
                            n=len(ref),
                            n_on=on.sum(),
                            n_off=(~on).sum(),
                            gate_on=(q[on] > 0).sum(),
                            gate_off=(q[~on] > 0).sum(),
                            **words,
                            **{
                                k + "_ed": levenshtein_edits(ref, v)
                                for k, v in words.items()
                            },
                        )
                    )
        print(w.win_id, flush=True)
    a = pd.DataFrame(rows)
    a.to_csv(out / "dsp_trials.csv", index=False)
    pd.DataFrame(neg).to_csv(out / "dsp_neg.csv", index=False)
    print(
        a.groupby(["wave", "snr"])[
            [
                "n",
                *[c for c in a if c.endswith("_ed")],
                "n_on",
                "n_off",
                "gate_on",
                "gate_off",
            ]
        ]
        .sum()
        .to_string()
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Classical 44.1 kHz OST preset and paired controls"
    )
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument(
        "--grid",
        nargs=6,
        type=float,
        metavar=("START", "RATE", "HZ", "PAN", "AMP", "CELLS"),
    )
    args = ap.parse_args()
    x, sr = sf.read(args.input, dtype="float32", always_2d=True)
    if sr != SR or x.shape[1] != 2 or not np.isfinite(x).all():
        ap.error("Expected finite stereo 44100 Hz")
    if args.grid:
        t, r, h, p, a, n = args.grid
        if (
            not (
                1 <= t
                and 20 <= r <= 40
                and 620 <= h <= 1450
                and 0 <= p <= 1
                and np.isfinite(a)
                and a > 0
                and (n == 3 or 5 <= n <= 1000)
                and n.is_integer()
                and t + n / r + 1 <= len(x) / SR
            )
            or args.benchmark
        ):
            ap.error(
                "Invalid grid or insufficient context (+/-1 s), use benchmark only with preset"
            )
    elif len(x) < 229 * SR:
        ap.error("OST preset requires the full track")
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            str(args.input),
            "-vn",
            "-ar",
            "6000",
            "-f",
            "f32le",
            "-",
        ]
    )
    y = np.frombuffer(raw, "<f4").reshape(-1, 2).T
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    if args.grid:
        y = np.pad(y, ((0, 0), (0, 12000)))
        words, v, q, db, _ = run(x, y, t, r, h, p, a, int(n))
        print(words)
        pd.DataFrame([words]).to_csv(out / "custom.csv", index=False)
        pd.DataFrame(dict(low=v, support=q, db=db)).to_csv(
            out / "cells.csv", index=False
        )
    else:
        original(x, y)
        if args.benchmark:
            bench(x)
