"""Seeded injection used for held-out evaluation and DSP controls."""

import numpy as np
from scipy import signal
from morse_decode import MORSE_TABLE

SR_44K = 44100


def build_key_envelope_44k(
    bits: list[int],
    unit_s: float,
    start_s: float,
    n_samp: int,
    sr: int = SR_44K,
    rise_ms: float = 2.0,
):
    """Generate smooth raised-cosine key envelope at 44.1 kHz from binary cell list."""
    env = np.zeros(n_samp, dtype=np.float64)
    rise_n = max(4, int(round(rise_ms * 1e-3 * sr)))
    ramp_up = 0.5 * (1.0 - np.cos(np.pi * np.arange(rise_n) / rise_n))
    ramp_dn = ramp_up[::-1]

    # Merge contiguous 1-cells into pulses
    i = 0
    pulses = []
    while i < len(bits):
        if bits[i] == 1:
            j = i
            while j < len(bits) and bits[j] == 1:
                j += 1
            s0 = int(round((start_s + i * unit_s) * sr))
            s1 = int(round((start_s + j * unit_s) * sr))
            if s0 < n_samp and s1 > 0:
                s0c, s1c = max(0, s0), min(n_samp, s1)
                if s1c - s0c > 2 * rise_n:
                    env[s0c:s1c] = 1.0
                    env[s0c : s0c + rise_n] = ramp_up
                    env[s1c - rise_n : s1c] = ramp_dn
                else:
                    env[s0c:s1c] = np.hanning(s1c - s0c)
                pulses.append((i, j, s0c, s1c))
            i = j
        else:
            i += 1
    return env, pulses


def text_to_bits(text: str) -> list[int]:
    """Convert uppercase ASCII text to binary Morse cell sequence (1=key down, 0=gap)."""
    words = text.strip().upper().split()
    bits = []
    for wi, w in enumerate(words):
        if wi > 0:
            bits.extend([0] * 7)
        for ci, ch in enumerate(w):
            code = MORSE_TABLE.get(ch)
            if not code:
                continue
            if ci > 0:
                bits.extend([0] * 3)
            for si, sym in enumerate(code):
                if si > 0:
                    bits.append(0)
                bits.extend([1] if sym == "." else [1, 1, 1])
    return bits


def synth_morse_44k(
    bg_44k: np.ndarray,
    bits: list[int],
    unit_s: float,
    start_s: float,
    fc_hz: float,
    snr_db: float,
    waveform: str,
    rng: np.random.Generator,
    sr: int = SR_44K,
    shared_calib_mask: np.ndarray | None = None,
    phase0: float | None = None,
    lr_gain: tuple[float, float] = (0.35, 1.0),
    indep_val: bool = False,
):
    """Synthesize band-limited 44.1 kHz Morse + bg_44k with EXACT fundamental-only SNR calibration.

    Gain is set before adding harmonics and transients. Harmonic centers
    are restricted to 92 percent of Nyquist. Different masks or waveforms
    may yield different measured in-band power in the final mix.
    """
    n_samp = len(bg_44k)
    t = np.arange(n_samp, dtype=np.float64) / sr
    rise_ms = (
        float(rng.uniform(1.5, 4.0)) if indep_val else float(rng.uniform(1.0, 3.0))
    )
    env, pulses = build_key_envelope_44k(
        bits, unit_s, start_s, n_samp, sr=sr, rise_ms=rise_ms
    )

    if phase0 is None:
        phase0 = float(rng.uniform(0.0, 2.0 * np.pi))

    # Fundamental component (k=1)
    f1_sig = env * np.cos(2.0 * np.pi * fc_hz * t + phase0)

    # Calibrate gain strictly on fundamental in fc +/- 120 Hz on shared_calib_mask (or env > 0.5)
    nyq = sr / 2.0
    sos_f1 = signal.butter(
        4,
        [max(50.0, fc_hz - 120.0) / nyq, min(nyq - 50.0, fc_hz + 120.0) / nyq],
        btype="band",
        output="sos",
    )
    bg_r_f1 = signal.sosfiltfilt(sos_f1, bg_44k[:, 1].astype(np.float64))
    mask = shared_calib_mask if shared_calib_mask is not None else (env > 0.5)
    if not np.any(mask):
        mask = np.ones(n_samp, dtype=bool)
    bg_rms = float(np.sqrt(np.mean(bg_r_f1[mask] ** 2)) + 1e-9)
    f1_rms = float(np.sqrt(np.mean(f1_sig[mask] ** 2)) + 1e-9)
    gain = (bg_rms * (10.0 ** (snr_db / 20.0))) / f1_rms

    # Build harmonic sum (always includes k=1 at amplitude 1.0)
    full_sig = f1_sig.copy()
    max_f = 0.92 * nyq

    if waveform in ("weak_odd", "strong_odd", "lowpass_degraded", "sawtooth_stress"):
        if waveform == "sawtooth_stress":
            ks = list(range(2, 20))
        else:
            ks = [3, 5, 7, 9, 11, 13, 15, 17, 19]
        # Rolloff slope (dB relative to k=1)
        if waveform == "strong_odd":
            # ~ -18 dB at k=3, -24 dB at k=5, -42 dB at k=19
            base_slope = float(rng.uniform(15.0, 22.0)) if indep_val else 18.0
            offset_db = float(rng.uniform(-10.0, -6.0)) if indep_val else -8.0
        else:
            # weak_odd / lowpass_degraded: matches OST regime (-30 to -36 dB at k=5, -55 to -62 dB at k=19)
            base_slope = float(rng.uniform(22.0, 30.0)) if indep_val else 25.0
            offset_db = float(rng.uniform(-22.0, -16.0)) if indep_val else -19.0

        for k in ks:
            fk = k * fc_hz
            if fk >= max_f:
                break
            rel_db = offset_db - base_slope * np.log10(k / 3.0)
            if indep_val:
                rel_db += float(rng.uniform(-3.0, 3.0))
            amp_k = 10.0 ** (rel_db / 20.0)
            ph_k = float(rng.uniform(0.0, 2.0 * np.pi)) if indep_val else (k * phase0)
            full_sig += amp_k * env * np.cos(2.0 * np.pi * fk * t + ph_k)

        if waveform == "lowpass_degraded":
            cutoff = float(rng.uniform(3500.0, 11000.0))
            sos_lp = signal.butter(4, cutoff / nyq, btype="low", output="sos")
            full_sig = signal.sosfiltfilt(sos_lp, full_sig)

    gL, gR = lr_gain
    morse_st = np.stack([gL * gain * full_sig, gR * gain * full_sig], axis=1).astype(
        np.float32
    )
    mix = bg_44k.astype(np.float32) + morse_st

    # Optional periodic broadband hi-hat transient (independent validation stress)
    if indep_val and rng.random() < 0.35:
        period_s = float(rng.uniform(0.075, 0.095))
        t_click = float(rng.uniform(0.0, period_s))
        click_len = int(0.005 * sr)
        while t_click < n_samp / sr - 0.01:
            idx = int(t_click * sr)
            noise = rng.standard_normal(click_len)
            sos_hh = signal.butter(
                4, [15000.0 / nyq, 20000.0 / nyq], btype="band", output="sos"
            )
            burst = (
                signal.sosfiltfilt(sos_hh, noise)
                * np.hanning(click_len)
                * float(rng.uniform(0.003, 0.015))
            )
            mix[idx : idx + click_len, 0] += burst.astype(np.float32) * 0.7
            mix[idx : idx + click_len, 1] += burst.astype(np.float32) * 1.0
            t_click += period_s

    return mix, env.astype(np.float32), pulses
