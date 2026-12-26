"""Phase 8F. RAM-only synthetic training, transfer and held-out tests."""

from pathlib import Path
import sys, argparse, json, math, hashlib
from concurrent.futures import ThreadPoolExecutor
from math import gcd
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import morse_synth44 as lib
from morse_sep_v2 import (
    WNetWidebandV2,
    load_v2_ensemble,
    extract_hf_features_44k,
    demod_stereo_to_1k,
    pack_lr_res,
    FS_IN,
)
from morse_decode import MORSE_TABLE, decode_soft_dp_detailed, levenshtein_edits

N_FRAMES = 1600
SR_44K = 44100
N_44K = 8 * SR_44K
ALPHABET = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
CONFUSABLE = list("EISH5TMO0ANRWKUDG")


def _worker_synth_release(batch_args):
    """Exact v1.0.1-generalized 44.1 kHz synthesis with common demodulation error."""
    out = []
    g8 = gcd(SR_44K, FS_IN)
    t44 = np.arange(N_44K, dtype=np.float64) / SR_44K
    nyq = SR_44K / 2.0

    for seed, path_str, dur in batch_args:
        rng = np.random.Generator(np.random.PCG64(seed))
        U = rng.uniform

        try:
            info = sf.info(path_str)
            sr = info.samplerate
            if sr < 44100 or info.channels != 2:
                raise ValueError(path_str)
            ts = float(U(0.5, max(0.6, dur - 8.5)))
            bg, _ = sf.read(
                path_str,
                start=int(round(ts * sr)),
                frames=int(round(8.0 * sr)),
                dtype="float32",
            )
            if sr != SR_44K:
                g = gcd(sr, SR_44K)
                bg = signal.resample_poly(bg, SR_44K // g, sr // g, axis=0).astype(
                    np.float32
                )
            bg = (
                bg[:N_44K].astype(np.float64)
                if len(bg) >= N_44K
                else np.pad(bg.astype(np.float64), ((0, N_44K - len(bg)), (0, 0)))
            )
        except Exception:
            raise

        # v1.0.1 background stereo augmentations
        if U() < 0.20:
            bg = bg[:, ::-1].copy()
        bg[:, 0] *= float(U(0.85, 1.15))
        if U() < 0.35:
            bg[:, 0] = signal.lfilter(
                [float(U(0.78, 1.15)), 0.0, float(U(-0.15, 0.15))], [1.0], bg[:, 0]
            )
            bg[:, 0] += float(U(0.02, 0.20)) * np.roll(bg[:, 1], int(U(20, 440)))

        # Carrier frequency: exact v1.0.1 range 620 - 1450 Hz (50% in 920-1120, 50% full, 25% peak-snapped)
        hz_lo, hz_hi = 620.0, 1450.0
        fc = float(U(920.0, 1120.0)) if U() < 0.50 else float(U(hz_lo, hz_hi))
        if U() < 0.25:
            f_p, P_p = signal.welch(bg[:, 1], fs=SR_44K, nperseg=4096)
            m_p = (f_p >= 650.0) & (f_p <= 1420.0)
            if np.any(m_p):
                fc = float(
                    np.clip(
                        float(f_p[m_p][int(np.argmax(P_p[m_p]))]) + U(-9.0, 9.0),
                        hz_lo,
                        hz_hi,
                    )
                )

        # v1.0.1 narrowband music interferers (18% vibrato, 16% pulsed tone)
        bg_std = float(bg.std()) + 1e-6
        r_int = U()
        if r_int < 0.18:
            env_i = np.interp(t44, np.linspace(0, 8, 19), rng.random(19) ** 2)
            a_i = (
                float(U(0.07, 0.52))
                * bg_std
                * env_i
                * np.sin(
                    2 * np.pi * (fc + U(-18, 18)) * t44
                    + U(0.1, 1.8) * np.sin(t44 * U(16, 39))
                )
            )
            bg[:, 0] += float(U(0.0, 1.25)) * a_i
            bg[:, 1] += a_i
        elif r_int < 0.34:
            q_p = t44 % float(U(0.10, 0.50))
            env_p = (1.0 - np.exp(-q_p / 0.007)) * np.exp(-q_p / float(U(0.025, 0.25)))
            tone_p = env_p * np.sin(
                2 * np.pi * (fc + U(-22, 22)) * t44 + U(0, 2) * np.sin(U(15, 40) * t44)
            )
            amp_p = float(U(0.08, 0.65)) * bg_std
            bg[:, 0] += float(U(0.05, 1.2)) * amp_p * tone_p
            bg[:, 1] += amp_p * tone_p

        # 18% pure-music negatives
        is_pos = U() >= 0.18
        y_ideal = np.zeros(N_44K, dtype=np.float64)
        morse_st = np.zeros((N_44K, 2), dtype=np.float64)

        if is_pos:
            src = ALPHABET if U() < 0.70 else CONFUSABLE
            raw = " ".join(
                "".join(rng.choice(src, size=int(rng.integers(2, 7))))
                for _ in range(10)
            )
            u_dot = (
                float(U(0.038, 0.058))
                if U() < 0.55
                else float(np.exp(U(np.log(0.025), np.log(0.100))))
            )
            gap_dots = int(rng.choice([3, 4]))
            speed_drift = float(U(-0.08, 0.08))
            jitter = float(U(0.0, 0.07)) if U() < 0.80 else 0.0

            if U() < 0.25:
                pos = float(U(0.05, 0.35))
                limit = float(U(4.0, 7.85))
            else:
                length = float(U(2.5, 7.0)) if U() < 0.30 else float(U(6.5, 7.9))
                pos = float(U(0.05, max(0.06, 7.95 - length)))
                limit = min(7.95, pos + length)

            events = []
            for ch in raw:
                unit = u_dot * (1.0 + speed_drift * (pos / 4.0 - 1.0))
                if ch == " ":
                    pos += 4.0 * unit
                    continue
                ev_c = []
                end = pos
                for mark in MORSE_TABLE[ch]:
                    end = pos + unit * (1.0 if mark == "." else 3.0) * float(
                        np.clip(rng.normal(1.0, jitter), 0.84, 1.16)
                    )
                    ev_c.append((int(round(pos * SR_44K)), int(round(end * SR_44K))))
                    pos = end + unit * (1.0 + float(U(-jitter, jitter)))
                if end > limit:
                    break
                events.extend(ev_c)
                pos += (gap_dots - 1) * unit
            if not events:
                is_pos = False

        if is_pos:
            # Intra-window subtle drift (+/-4 Hz) + 50% per-pulse phase reset
            df_intra = float(U(-4.0, 4.0)) if U() < 0.40 else 0.0
            reset = bool(U() < 0.50)
            phase = 2.0 * np.pi * (fc * t44 + df_intra * t44 * t44 / 16.0) + float(
                U(0.0, 2.0 * np.pi)
            )

            for a, b in events:
                a = max(0, min(N_44K - 1, a))
                b = max(a + 1, min(N_44K, b))
                edge = min(int(U(66, 320)), max(1, (b - a) // 5))
                y_ideal[a:b] = 1.0
                ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, edge))
                y_ideal[a : a + edge] = ramp
                y_ideal[b - edge : b] = ramp[::-1]
                if reset:
                    phase[a:b] += float(U(0.0, 2.0 * np.pi))

            if U() < 0.12:
                fl = int(U(11000, 44000))
                if U() < 0.5:
                    y_ideal[:fl] *= np.linspace(0.15, 1.0, fl)
                else:
                    y_ideal[-fl:] *= np.linspace(1.0, 0.15, fl)

            # 30% pure_sine, 30% weak_odd, 12% strong_odd, 8% sawtooth, 20% lowpass
            r_wf = U()
            wf = (
                "pure_sine"
                if r_wf < 0.30
                else (
                    "weak_odd"
                    if r_wf < 0.60
                    else (
                        "strong_odd"
                        if r_wf < 0.72
                        else "sawtooth" if r_wf < 0.80 else "lowpass"
                    )
                )
            )
            full_sig = y_ideal * np.sin(phase)
            max_f = 0.92 * nyq
            if wf != "pure_sine":
                ks = (
                    list(range(2, 20))
                    if wf == "sawtooth"
                    else [3, 5, 7, 9, 11, 13, 15, 17, 19]
                )
                if wf == "strong_odd":
                    slope, off_db = float(U(14.0, 22.0)), float(U(-10.0, -5.0))
                else:
                    slope, off_db = float(U(20.0, 30.0)), float(U(-22.0, -15.0))
                for k in ks:
                    if k * fc >= max_f:
                        break
                    rel_db = (
                        off_db - slope * np.log10(max(k, 2) / 3.0) + float(U(-2.5, 2.5))
                    )
                    amp_k = 10.0 ** (rel_db / 20.0)
                    ph_off = float(U(0.0, 2.0 * np.pi)) if U() < 0.35 else 0.0
                    full_sig += amp_k * y_ideal * np.sin(k * phase + ph_off)
                if wf == "lowpass":
                    cut = float(U(3500.0, 11000.0))
                    sos_lp = signal.butter(4, cut / nyq, btype="low", output="sos")
                    full_sig = signal.sosfiltfilt(sos_lp, full_sig)

            if U() < 0.30:
                delay = int(U(260, 2380))
                tone_e = full_sig.copy()
                tone_e[delay:] += float(U(0.04, 0.24)) * full_sig[:-delay]
            else:
                tone_e = full_sig

            # Exact v1.0.1 3-tier SNR (-12 to +18 dB)
            r_s = U()
            snr = float(
                U(-12.0, -5.0)
                if r_s < 0.38
                else (U(-5.0, 6.0) if r_s < 0.82 else U(6.0, 18.0))
            )
            sos_f1 = signal.butter(
                3,
                [max(50.0, fc - 60.0) / nyq, min(nyq - 50.0, fc + 60.0) / nyq],
                btype="band",
                output="sos",
            )
            mask_on = y_ideal > 0.5
            if not np.any(mask_on):
                mask_on = np.ones(N_44K, dtype=bool)
            p_bg = max(
                1e-12, float(np.mean(signal.sosfilt(sos_f1, bg[:, 1])[mask_on] ** 2))
            )
            p_tn = max(
                1e-12, float(np.mean(signal.sosfilt(sos_f1, tone_e)[mask_on] ** 2))
            )
            amp = float(np.sqrt(p_bg / p_tn * (10.0 ** (snr / 10.0))))

            leak = 0.0 if U() < 0.20 else float(U(0.0, 0.45))
            left = leak * (np.roll(tone_e, int(U(5, 33))) if U() < 0.20 else tone_e)
            morse_st = amp * np.stack([left, tone_e], axis=1)

        mix = (bg + morse_st).astype(np.float32)

        # 30% periodic 15-20 kHz broadband hi-hat transient stress
        if U() < 0.30:
            period_s = float(U(0.070, 0.110))
            t_c = float(U(0.0, period_s))
            clen = int(0.005 * SR_44K)
            sos_hh = signal.butter(
                4, [15000.0 / nyq, 20000.0 / nyq], btype="band", output="sos"
            )
            hh_win = np.hanning(clen)
            hh_amp = float(U(0.003, 0.018))
            while t_c < 7.98:
                i0 = int(t_c * SR_44K)
                burst = (
                    signal.sosfiltfilt(sos_hh, rng.standard_normal(clen))
                    * hh_win
                    * hh_amp
                )
                mix[i0 : i0 + clen, 0] += (burst * 0.7).astype(np.float32)
                mix[i0 : i0 + clen, 1] += burst.astype(np.float32)
                t_c += period_s

        peak = max(float(np.abs(mix).max()), 1e-3)
        mix /= peak
        morse_st = (morse_st / peak).astype(np.float32)

        off_rng = np.random.default_rng(seed + 987564)
        fc += float(off_rng.uniform(-6, 6)) if off_rng.random() < 0.75 else 0.0
        feats_hf = extract_hf_features_44k(mix, SR_44K, fc, 1600).astype(np.float16)
        mix_8k = signal.resample_poly(mix, FS_IN // g8, SR_44K // g8, axis=0).astype(
            np.float32
        )
        mix_8k = (
            mix_8k[:64000]
            if len(mix_8k) >= 64000
            else np.pad(mix_8k, ((0, 64000 - len(mix_8k)), (0, 0)))
        )
        bb_mix = demod_stereo_to_1k(mix_8k.T, fc)
        x6, scale = pack_lr_res(bb_mix, pan=0.20)

        if is_pos:
            tgt_8k = signal.resample_poly(
                morse_st, FS_IN // g8, SR_44K // g8, axis=0
            ).astype(np.float32)
            tgt_8k = (
                tgt_8k[:64000]
                if len(tgt_8k) >= 64000
                else np.pad(tgt_8k, ((0, 64000 - len(tgt_8k)), (0, 0)))
            )
            bb_tgt = demod_stereo_to_1k(tgt_8k.T, fc)
            tgt4 = np.clip(
                np.stack(
                    [bb_tgt[0].real, bb_tgt[0].imag, bb_tgt[1].real, bb_tgt[1].imag],
                    axis=0,
                )
                / max(float(scale), 1e-6),
                -60000,
                60000,
            ).astype(np.float16)
            c_idx = np.clip(
                np.round((np.arange(N_FRAMES) + 0.5) * (N_44K / N_FRAMES)).astype(int),
                0,
                N_44K - 1,
            )
            key_gt = (y_ideal[c_idx] > 0.35).astype(np.uint8)
            diff_k = np.abs(np.diff(key_gt.astype(np.int8), prepend=key_gt[0]))
            edge_gt = np.clip(diff_k + np.roll(diff_k, -1), 0, 1).astype(np.uint8)
        else:
            tgt4 = np.zeros((4, 8000), dtype=np.float16)
            key_gt = np.zeros(N_FRAMES, dtype=np.uint8)
            edge_gt = np.zeros(N_FRAMES, dtype=np.uint8)

        out.append((x6.astype(np.float16), tgt4, feats_hf, key_gt, edge_gt))
    return out


def rand_non_english_string(rng: np.random.Generator, n_words: int = 2) -> str:
    """Sample random non-English strings (avoiding any Stella target words)."""
    words = []
    for _ in range(n_words):
        L = int(rng.integers(3, 6))
        words.append("".join(rng.choice(ALPHABET, size=L)))
    return " ".join(words)


def make_s_eval_specs(index, s_half: str, seed: int):
    """Build comprehensive evaluation suite on S_dev or S_accept (20 independent groups):
    - Random non-English strings (20 groups x 2 wins x 4 waveforms @ -7 dB weak SNR = 160 trials)
    - Paired R/H single-cell (20 groups x 2 waveforms {weak_odd, pure_sine} @ -6 dB = 80 trials)
    - Paired IND/END standard (20 groups x weak_odd @ -6 dB = 40 trials)
    - Pure-music negatives (20 groups x 2 non-overlapping 8s windows = 40 windows = 320s)
    """
    dfS = index
    sub = dfS[dfS["s_half"] == s_half].reset_index(drop=True)
    rng = np.random.Generator(np.random.PCG64(seed))

    # Build R/H single-cell bits
    bits_R = lib.text_to_bits("CARRY")
    r_start = len(lib.text_to_bits("CA")) + 3
    bits_H = list(bits_R)
    bits_H[r_start + 3] = 0
    rh_cell = r_start + 3

    bits_IND = lib.text_to_bits("IND WILL")
    bits_END = lib.text_to_bits("END WILL")

    specs = []
    meta = []
    for gi, row in sub.iterrows():
        gid = row["group_id"]
        path_str = row["path"]
        dur = float(row["duration"])
        t1 = float(row["win_start_s"])
        t2 = t1 + 45.0 if (t1 + 45.0 + 9.0 < dur) else max(5.0, t1 - 45.0)
        if abs(t2 - t1) < 12.0:
            t2 = max(4.0, min(dur - 9.0, dur * 0.65))
        t1 = max(2.0, min(dur - 9.0, t1))
        t2 = max(2.0, min(dur - 9.0, t2))

        if abs(t2 - t1) < 8:
            t1, t2 = 0.0, dur - 8
        fc_base = 1000.5 if gi % 2 == 0 else 1056.4
        unit_s = 0.047059
        start_s = 1.40

        # 1. Random non-English strings across 4 waveforms (2 windows per group, weak SNR -7 dB)
        for wi, ts in enumerate((t1, t2)):
            text = rand_non_english_string(rng, n_words=2)
            bits = lib.text_to_bits(text)
            lr_g = (float(rng.uniform(0.25, 0.45)), 1.0)
            s_pair = int(rng.integers(0, 1 << 31))
            for wf in ("weak_odd", "strong_odd", "pure_sine", "lowpass_degraded"):
                specs.append(
                    (
                        s_pair,
                        path_str,
                        ts,
                        text,
                        bits,
                        unit_s,
                        start_s,
                        fc_base,
                        -7.0,
                        wf,
                        lr_g,
                        True,
                        True,
                    )
                )
                meta.append(
                    dict(
                        task="cer_weak",
                        group_id=gid,
                        win_idx=wi,
                        waveform=wf,
                        text=text,
                        unit_s=unit_s,
                        start_s=start_s,
                        target_cell=-1,
                        cond="pos",
                    )
                )

        # 2. Paired R/H single-cell (weak_odd & pure_sine @ -6 dB)
        s_rh = int(rng.integers(0, 1 << 31))
        lr_g = (float(rng.uniform(0.25, 0.45)), 1.0)
        for wf in ("weak_odd", "pure_sine"):
            for cond, b_seq in (("R", bits_R), ("H", bits_H)):
                specs.append(
                    (
                        s_rh,
                        path_str,
                        t1,
                        "CARRY" if cond == "R" else "CAHRY",
                        b_seq,
                        unit_s,
                        start_s,
                        fc_base,
                        -6.0,
                        wf,
                        lr_g,
                        True,
                        True,
                    )
                )
                meta.append(
                    dict(
                        task="rh_pair",
                        group_id=gid,
                        win_idx=0,
                        waveform=wf,
                        text=cond,
                        unit_s=unit_s,
                        start_s=start_s,
                        target_cell=rh_cell,
                        cond=cond,
                    )
                )

        # 3. Paired IND/END standard (weak_odd @ -6 dB)
        s_ie = int(rng.integers(0, 1 << 31))
        for cond, b_seq in (("IND", bits_IND), ("END", bits_END)):
            specs.append(
                (
                    s_ie,
                    path_str,
                    t2,
                    cond + " WILL",
                    b_seq,
                    unit_s,
                    start_s,
                    fc_base,
                    -6.0,
                    "weak_odd",
                    lr_g,
                    True,
                    True,
                )
            )
            meta.append(
                dict(
                    task="ind_end",
                    group_id=gid,
                    win_idx=1,
                    waveform="weak_odd",
                    text=cond + " WILL",
                    unit_s=unit_s,
                    start_s=start_s,
                    target_cell=-1,
                    cond=cond,
                )
            )

        # 4. Pure-music negatives (2 non-overlapping 8s windows per group -> 320s deduplicated duration)
        for wi, ts in enumerate((t1, t2)):
            specs.append(
                (
                    int(rng.integers(0, 1 << 31)),
                    path_str,
                    ts,
                    "",
                    [],
                    unit_s,
                    start_s,
                    fc_base,
                    -99.0,
                    "neg",
                    (0.35, 1.0),
                    False,
                    True,
                )
            )
            meta.append(
                dict(
                    task="pure_neg",
                    group_id=gid,
                    win_idx=wi,
                    waveform="neg",
                    text="",
                    unit_s=unit_s,
                    start_s=start_s,
                    target_cell=-1,
                    cond="neg",
                )
            )

    return specs, pd.DataFrame(meta)


def count_merged_fa_events(
    prob_5ms: np.ndarray,
    thr: float = 0.5,
    min_dur_ms: float = 35.0,
    merge_gap_ms: float = 500.0,
) -> int:
    """Count merged alarm events (NOT non-empty windows!) on a pure-music clip."""
    above = prob_5ms > thr
    min_f = int(round(min_dur_ms / 5.0))
    gap_f = int(round(merge_gap_ms / 5.0))
    # Find runs >= min_f
    events = []
    i, n = 0, len(above)
    while i < n:
        if above[i]:
            j = i
            while j < n and above[j]:
                j += 1
            if j - i >= min_f:
                if events and (i - events[-1][1]) <= gap_f:
                    events[-1] = (events[-1][0], j)
                else:
                    events.append((i, j))
            i = j
        else:
            i += 1
    return len(events)


def eval_predictions(logits_pred: np.ndarray, meta_df: pd.DataFrame):
    """Compute all 8B1 metrics from predicted 5ms logits [N, 1600]."""
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits_pred.astype(np.float64), -20.0, 20.0)))
    per_sample = []

    for i, row in meta_df.iterrows():
        p = probs[i]
        task = row["task"]
        if task == "cer_weak":
            dec = decode_soft_dp_detailed(
                p.astype(np.float32), unit_s=float(row["unit_s"])
            )
            pred_txt = dec["text"] if isinstance(dec, dict) else str(dec)
            ref = str(row["text"])
            ed = levenshtein_edits(ref, pred_txt)
            per_sample.append(
                dict(
                    idx=i,
                    task=task,
                    group_id=row["group_id"],
                    waveform=row["waveform"],
                    edits=ed,
                    ref_len=len(ref),
                    pred=pred_txt,
                )
            )
        elif task == "rh_pair":
            ci = int(row["target_cell"])
            tc = float(row["start_s"]) + (ci + 0.5) * float(row["unit_s"])
            f0 = max(0, int(round((tc - 0.3 * float(row["unit_s"])) / 0.005)))
            f1 = min(len(p), int(round((tc + 0.3 * float(row["unit_s"])) / 0.005)) + 1)
            cell_p = float(np.mean(p[f0:f1]))
            per_sample.append(
                dict(
                    idx=i,
                    task=task,
                    group_id=row["group_id"],
                    waveform=row["waveform"],
                    cond=row["cond"],
                    cell_p=cell_p,
                    pred_on=int(cell_p >= 0.5),
                )
            )
        elif task == "ind_end":
            dec = decode_soft_dp_detailed(
                p.astype(np.float32), unit_s=float(row["unit_s"])
            )
            pred_txt = (dec["text"] if isinstance(dec, dict) else str(dec)).strip()
            first_w = pred_txt.split()[0] if pred_txt else ""
            per_sample.append(
                dict(
                    idx=i,
                    task=task,
                    group_id=row["group_id"],
                    cond=row["cond"],
                    first_word=first_w,
                    is_ind=int(first_w == "IND"),
                    is_end=int(first_w == "END"),
                )
            )
        elif task == "pure_neg":
            n_ev = count_merged_fa_events(p, thr=0.5)
            per_sample.append(
                dict(
                    idx=i, task=task, group_id=row["group_id"], n_events=n_ev, dur_s=8.0
                )
            )

    df_p = pd.DataFrame(per_sample)
    metrics = {}
    cer_df = df_p[df_p["task"] == "cer_weak"]
    if "rh_pair" not in set(df_p.task):
        metrics["cer"] = float(cer_df.edits.sum() / cer_df.ref_len.sum())
        for col in ["fc", "unit_s", "waveform"]:
            for label, g in cer_df.groupby(meta_df[col]):
                metrics[f"cer_{col}_{label}"] = float(g.edits.sum() / g.ref_len.sum())
        return metrics, df_p
    for wf in ("weak_odd", "strong_odd", "pure_sine", "lowpass_degraded"):
        sub = cer_df[cer_df["waveform"] == wf]
        metrics[f"cer_{wf}"] = float(sub["edits"].sum() / max(1, sub["ref_len"].sum()))
    sub_h = cer_df[cer_df["waveform"].isin(["weak_odd", "strong_odd"])]
    metrics["cer_weak_harm"] = float(
        sub_h["edits"].sum() / max(1, sub_h["ref_len"].sum())
    )

    rh_df = df_p[(df_p["task"] == "rh_pair") & (df_p["waveform"] == "weak_odd")]
    metrics["rh_R_to_H_miss"] = float(
        1.0 - rh_df[rh_df["cond"] == "R"]["pred_on"].mean()
    )
    metrics["rh_H_to_R_false_fill"] = float(
        rh_df[rh_df["cond"] == "H"]["pred_on"].mean()
    )

    ie_df = df_p[df_p["task"] == "ind_end"]
    metrics["ind_true_rate"] = float(ie_df[ie_df["cond"] == "IND"]["is_ind"].mean())
    metrics["end_false_ind_rate"] = float(
        ie_df[ie_df["cond"] == "END"]["is_ind"].mean()
    )

    neg_df = df_p[df_p["task"] == "pure_neg"]
    tot_h = float(neg_df["dur_s"].sum()) / 3600.0
    metrics["neg_events"] = int(neg_df["n_events"].sum())
    metrics["neg_fa_per_hr"] = float(neg_df["n_events"].sum() / max(1e-6, tot_h))
    return metrics, df_p


def settings(index, split):
    if split in ("dev", "accept"):
        specs, meta = make_s_eval_specs(
            index, "S_" + split, seed=82101 if split == "dev" else 82102
        )
        for i, a in enumerate(specs):
            if len(a[4]) * a[5] + a[6] > 7.99:
                assert meta.loc[i, "task"] == "cer_weak"
                text = a[3][:-1]
                while len(lib.text_to_bits(text)) * a[5] + a[6] > 7.99:
                    text = text[:-1]
                meta.loc[i, "text"] = text
                specs[i] = (*a[:3], text, lib.text_to_bits(text), *a[5:])
        return specs, meta
    assert split == "wide"
    specs, meta = settings(index, "accept")
    rng = np.random.default_rng(811294)
    jobs, labels = [], []
    for j, g in enumerate(meta.group_id.unique()):
        a = specs[meta[meta.group_id == g].index[0]]
        while True:
            text = rand_non_english_string(rng, n_words=2)
            bits = lib.text_to_bits(text)
            if len(bits) <= 85:
                break
        for fc in (700, 1000, 1350):
            for unit in (0.035, 0.047059, 0.068):
                for wave in ("weak_odd", "pure_sine"):
                    jobs.append(
                        (
                            178400 + j,
                            a[1],
                            a[2],
                            text,
                            bits,
                            unit,
                            1.0,
                            fc,
                            -7.0,
                            wave,
                            (0.25, 1.0),
                            True,
                            True,
                        )
                    )
                    labels.append(
                        dict(
                            group_id=g,
                            waveform=wave,
                            unit_s=unit,
                            text=text,
                            fc=fc,
                            task="cer_weak",
                        )
                    )
    return jobs, pd.DataFrame(labels)


def mixture(a):
    sd, path, ts, text, bits, unit, start, fc, snr, wf, lr, pos, indep = a
    sr = sf.info(path).samplerate
    bg, _ = sf.read(path, start=round(ts * sr), frames=8 * sr, dtype="float32")
    assert bg.shape == (8 * sr, 2)
    if sr != 44100:
        g = gcd(sr, 44100)
        bg = signal.resample_poly(bg, 44100 // g, sr // g, axis=0)
    if not pos:
        return bg
    assert len(bits) * unit + start <= 8
    mix = lib.synth_morse_44k(
        bg,
        bits,
        unit,
        start,
        fc,
        snr,
        "weak_odd" if wf == "lowpass_degraded" else wf,
        np.random.default_rng(sd),
        sr=44100,
        lr_gain=lr,
        indep_val=True,
    )[0]
    if wf == "lowpass_degraded":
        mix = signal.sosfiltfilt(
            signal.butter(8, 3500, fs=44100, output="sos"), mix, axis=0
        ).astype("f")
    return mix


def encode(mix, fc):
    bb = demod_stereo_to_1k(signal.resample_poly(mix, 80, 441, axis=0).T, fc)
    h = extract_hf_features_44k(mix, 44100, fc, 1600)
    return pack_lr_res(bb)[0].astype("e"), h.astype("e")


def write_json(file, obj):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )
    tmp.replace(file)


def save(file, **kw):
    tmp = file.with_suffix(".tmp")
    torch.save(kw, tmp)
    tmp.replace(file)


def new():
    return WNetWidebandV2(channels=(32, 64, 96, 128, 192), hf_dim=48, use_gru=True).to(
        DEV
    )


@torch.inference_mode()
def infer(models, x, h, zero=False, batch=32):
    logits = []
    for i in range(0, len(x), batch):
        xt = torch.as_tensor(x[i : i + batch], device=DEV, dtype=torch.float)
        ht = torch.as_tensor(h[i : i + batch], device=DEV, dtype=torch.float)
        if zero:
            ht = torch.zeros_like(ht)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
            logits.append(
                torch.stack([m(xt, ht)["key_logit"].float() for m in models])
                .mean(0)
                .cpu()
                .numpy()
            )
    result = np.concatenate(logits)
    assert np.isfinite(result).all()
    return result


def measure(models, data, batch):
    x, h, meta = data
    metrics, df = eval_predictions(infer(models, x, h, batch=batch), meta)
    assert all(math.isfinite(z) for z in metrics.values())
    return metrics


def score(pair):
    a, b = pair
    return float(
        np.mean([z["cer_weak_harm"] + 0.7 * z["cer_pure_sine"] for z in pair])
        + 0.2 * max(z["rh_H_to_R_false_fill"] for z in pair)
        + 0.004 * a["neg_events"]
    )


def loss_step(m, buf, windows):
    x, t, h, k, e = [z.float() for z in buf]
    phi = torch.rand((len(x), 1, 1), device=DEV) * 6.283185307179586
    cs, sn = torch.cos(phi), torch.sin(phi)

    def rotate(z):
        a, b = z[:, ::2], z[:, 1::2]
        return torch.stack([a * cs - b * sn, b * cs + a * sn], dim=2).flatten(1, 2)

    x, t = rotate(x), rotate(t)
    h = h.masked_fill(
        (torch.rand(len(x), 1, 1, 1, device=DEV) < 0.45)
        | (torch.rand(len(x), 9, 1, 1, device=DEV) < 0.20),
        0.0,
    )
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
        out = m(x, h)
        pred = out["tgt"].float()

        def stft(z, n, w):
            return torch.stft(
                torch.complex(z[:, 0::2], z[:, 1::2]).flatten(0, 1),
                n,
                hop_length=n // 4,
                window=w,
                return_complex=True,
            ).abs()

        mag = (
            sum(F.l1_loss(stft(pred, n, w), stft(t, n, w)) for n, w in windows.items())
            * 0.5
        )
        loss = (
            0.4 * F.l1_loss(pred, t)
            + 0.15 * mag
            + F.binary_cross_entropy_with_logits(out["key_logit"], k)
            + 0.15 * F.binary_cross_entropy_with_logits(out["edge_logit"], e)
        )
    loss.backward()
    return loss.detach()


def make_index(root, output, groups):
    # Split by album directory, deduplicate exact files before assigning roles.
    tracks, seen = {}, set()
    for p in sorted(root.resolve().rglob("*")):
        if p.suffix.lower() not in (".wav", ".flac", ".aiff", ".wv") or not p.is_file():
            continue
        if any(
            k in str(p.relative_to(root.resolve())).lower()
            for k in ("stella", "ステラ", "ksla-0194")
        ):
            continue
        try:
            info = sf.info(p)
        except RuntimeError:
            continue
        if info.channels != 2 or info.samplerate < 44100 or info.duration < 16:
            continue
        with p.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        tracks.setdefault(p.parent, []).append((str(p), info.duration))
    if len(tracks) < 2 * groups + 1:
        raise ValueError("Need at least 2*groups+1 distinct music directories")
    rng = np.random.default_rng(87001)
    rows = []
    for i, key in enumerate(rng.permutation(list(tracks))):
        role = "S_dev" if i < groups else "S_accept" if i < 2 * groups else "train"
        pool = tracks[key]
        if role != "train":
            pool = [pool[int(rng.integers(len(pool)))]]
        for path, duration in pool:
            rows.append(
                dict(
                    path=path,
                    duration=duration,
                    group_id=i,
                    s_half=role,
                    win_start_s=2.0,
                )
            )
    output.parent.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(output, index=False, mode="x")
    print(len(rows), "indexed tracks", len(tracks), "directories")


def read_index(path):
    df = pd.read_csv(path, dtype={"group_id": str})
    if df.empty or df[["path", "group_id", "s_half"]].isna().any().any():
        raise ValueError("Empty index or missing identifiers")
    df["path"] = [str((path.parent / p).resolve(strict=True)) for p in df.path]
    if df.path.duplicated().any() or df.groupby("group_id").s_half.nunique().max() != 1:
        raise ValueError("Repeated path or group leakage")
    if not set(df.s_half) <= {"train", "S_dev", "S_accept"}:
        raise ValueError("Unknown split")
    if df.loc[df.s_half != "train", "group_id"].duplicated().any():
        raise ValueError("Use one evaluation track per group")
    for row in df.itertuples():
        info = sf.info(row.path)
        if (
            info.channels != 2
            or info.samplerate < 44100
            or info.duration < 16
            or not abs(info.duration - row.duration) < 0.05
            or not np.isfinite(row.win_start_s)
        ):
            raise ValueError("Check stereo, duration and sample rate: " + row.path)
    return df


def synthesize(df, n, workers):
    tracks = list(df[df.s_half == "train"].itertuples())
    if not tracks:
        raise ValueError("Missing training tracks")
    rng = np.random.default_rng(87001)

    def item():
        seed = int(rng.integers(0, 1 << 31))
        row = tracks[int(rng.integers(len(tracks)))]
        return seed, row.path, row.duration

    items = [item() for _ in range(n)]
    sample = _worker_synth_release(items[:1])[0]
    arrays = [np.empty((n, *v.shape), dtype=v.dtype) for v in sample]
    print(
        "RAM for training samples (GB)", sum(v.nbytes for v in arrays) / 1e9, flush=True
    )

    def fill(i):
        values = sample if i == 0 else _worker_synth_release([items[i]])[0]
        for a, v in zip(arrays, values, strict=True):
            if not np.isfinite(v).all():
                raise ValueError(f"Nonfinite training sample {i}")
            a[i] = v

    with ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(fill, range(n)), 1):
            if i % 500 == 0:
                print("Prepared", i, flush=True)
    return [torch.from_numpy(a) for a in arrays]


def validation(df, split, workers, offsets):
    if ("S_accept" if split == "wide" else "S_" + split) not in set(df.s_half):
        raise ValueError("Missing " + split + " data")
    specs, meta = settings(df, split)

    def pair(spec):
        mix = mixture(spec)
        return [encode(mix, spec[7] + d) for d in offsets]

    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(pair, specs))
    result = []
    for conditions in zip(*rows):
        x, h = map(np.stack, zip(*conditions))
        if not np.isfinite(x).all() or not np.isfinite(h).all():
            raise ValueError("Nonfinite validation data")
        result.append((x, h, meta))
    return result


def fit(args, seed, data, val, signature):
    torch.manual_seed(87000 + seed)
    model = new()
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=True)
        model.load_state_dict(ck.get("model", ck), strict=True)
    if args.heads_only:
        for name, param in model.named_parameters():
            param.requires_grad_(
                name.startswith(("key_trunk.", "key_head.", "edge_head."))
            )
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        params, lr=args.lr, weight_decay=1e-4, fused=DEV.type == "cuda"
    )
    windows = {n: torch.hann_window(n, device=DEV) for n in (64, 256)}
    best, history = math.inf, []
    last = args.out / f"last_s{seed}.pt"
    final = args.out / f"v2_wideband_s{seed}.pt"
    if args.resume and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        if ck["signature"] != signature or not final.exists():
            raise ValueError("Run changed or best weights missing")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        history, best = ck["history"], ck["best"]
        torch.set_rng_state(ck["rng"])
        if DEV.type == "cuda":
            torch.cuda.set_rng_state(ck["cu"])
    for ep in range(len(history) + 1, args.epochs + 1):
        factor = (
            ep / 2
            if ep <= 2
            else 0.02 + 0.49 * (1 + math.cos(math.pi * (ep - 2) / (args.epochs - 2)))
        )
        opt.param_groups[0]["lr"] = lr = args.lr * factor
        model.train()
        perm = torch.randperm(
            args.samples,
            generator=torch.Generator().manual_seed(87000 + seed * 31 + ep),
        )
        total = 0.0
        for idx in perm.split(args.batch):
            buf = [a.index_select(0, idx).to(DEV) for a in data]
            opt.zero_grad(set_to_none=True)
            loss = loss_step(model, buf, windows)
            torch.nn.utils.clip_grad_norm_(params, 2.0, error_if_nonfinite=True)
            opt.step()
            total += float(loss) * len(idx)
        row = dict(seed=seed, epoch=ep, lr=lr, loss=total / args.samples)
        history.append(row)
        if ep % 4 == 0 or ep >= 24 or ep == args.epochs:
            pair = [measure([model.eval()], v, args.batch) for v in val]
            sc = score(pair)
            row.update(score=sc, dev=pair)
            if sc < best:
                best = sc
                save(
                    final,
                    model=model.state_dict(),
                    seed=seed,
                    epoch=ep,
                    score=sc,
                    version="8F",
                    signature=signature,
                )
            save(
                last,
                model=model.state_dict(),
                opt=opt.state_dict(),
                history=history,
                best=best,
                signature=signature,
                rng=torch.get_rng_state(),
                cu=torch.cuda.get_rng_state() if DEV.type == "cuda" else None,
            )
        write_json(args.out / f"history_s{seed}.json", history)
        print(seed, ep, row["loss"], "best", best, flush=True)


def main():
    global DEV, AMP
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    build = sub.add_parser("index")
    build.add_argument("--music-root", required=True, type=Path)
    build.add_argument("--groups", type=int, default=20)
    train = sub.add_parser("train")
    test = sub.add_parser("eval")
    for p in (build, train, test):
        p.add_argument("--index", type=Path, required=True)
    for p in (train, test):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument(
            "--device",
            choices=["cpu", "cuda"],
            default="cuda" if torch.cuda.is_available() else "cpu",
        )
        p.add_argument("--workers", type=int, default=4)
    train.add_argument("--seeds", nargs="+", type=int, default=[42, 1024, 2026])
    train.add_argument("--samples", type=int, default=20000)
    train.add_argument("--epochs", type=int, default=28)
    train.add_argument("--batch", type=int, default=32)
    train.add_argument("--lr", type=float)
    train.add_argument("--init", type=Path)
    train.add_argument("--heads-only", action="store_true")
    train.add_argument("--resume", action="store_true")
    test.add_argument("--batch", type=int, default=32)
    test.add_argument("--weights", nargs="+", type=Path, required=True)
    test.add_argument("--split", choices=["accept", "dev", "wide"], default="accept")
    test.add_argument("--zero-hf", action="store_true")
    test.add_argument("--offsets", type=float, nargs="+", default=[0.0, 2.5])
    args = ap.parse_args()
    if args.cmd == "index":
        if args.groups < 1:
            ap.error("groups must be positive")
        return make_index(args.music_root, args.index, args.groups)
    DEV = torch.device(args.device)
    AMP = DEV.type == "cuda" and torch.cuda.is_bf16_supported()
    if args.workers < 1 or args.batch < 1:
        ap.error("workers and batch must be positive")
    df = read_index(args.index)
    if args.cmd == "train":
        if args.lr is None:
            args.lr = 0.00015 if args.init else 0.0015
        if (
            not 0 < args.lr < 1
            or min(args.samples, args.batch, args.epochs) < 1
            or len(set(args.seeds)) != len(args.seeds)
            or (args.heads_only and not args.init)
        ):
            ap.error("Check training options. Heads-only requires --init")
    elif not all(-100 <= d <= 100 for d in args.offsets):
        ap.error("Invalid offsets")
    config = {
        k: str(v)
        for k, v in vars(args).items()
        if k not in ("out", "resume", "init", "index", "weights")
    }
    config["index_sha256"] = hashlib.sha256(args.index.read_bytes()).hexdigest()
    config["model_sha256"] = [
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (
            args.weights if args.cmd == "eval" else [args.init] if args.init else []
        )
    ]
    config["source"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            Path(__file__),
            *(
                ROOT / n
                for n in (
                    "morse_sep.py",
                    "morse_sep_v2.py",
                    "morse_decode.py",
                    "morse_synth44.py",
                )
            ),
        ]
    }
    config["torch"] = str(torch.__version__)
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if getattr(args, "resume", False):
        if json.loads((args.out / "run.json").read_text()) != config:
            ap.error("Run configuration mismatch")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out / "run.json", config)
    if args.cmd == "eval":
        models = load_v2_ensemble(args.weights, DEV)
        summary = []
        for d, (x, h, meta) in zip(
            args.offsets, validation(df, args.split, args.workers, args.offsets)
        ):
            metrics, rows = eval_predictions(
                infer(models, x, h, args.zero_hf, args.batch), meta
            )
            rows["offset"] = d
            rows["ref"] = meta.text
            rows["unit_s"] = meta.unit_s
            if "fc" in meta:
                rows["fc"] = meta.fc
            rows.to_csv(args.out / f"trials_{d:g}.csv", index=False)
            summary.append(dict(offset=d, **metrics))
            print(summary[-1], flush=True)
        write_json(args.out / "metrics.json", summary)
        return
    val = validation(df, "dev", args.workers, [0.0, 2.5])
    data = synthesize(df, args.samples, args.workers)
    for seed in args.seeds:
        fit(args, seed, data, val, signature)


if __name__ == "__main__":
    main()
