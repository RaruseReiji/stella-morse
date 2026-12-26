"""Standalone Wideband Multi-Harmonic Morse-in-Music Separator & Decoder CLI (v2.0).

Architecture: WNetWidebandV2 (6.28M params/seed, 3-seed ensemble)
  - 1 kHz Complex-Baseband Dual U-Net (u_bg + u_morse + 4x Concat-GLU Cross-Branch Bridges)
  - 44.1 kHz High-Odd-Harmonic Order-Shared Encoder (k = 3, 5, 7, 9, 11, 13, 15, 17, 19)
    with exact real-time 5 ms frame centers (220.5 samples @ 44.1 kHz) and phase compensation
  - Dual-point gated fusion (decoder mid-level dm2 + 5 ms joint keying/edge head)
  - Automatic graceful fallback (HF path strictly zeroed) when input audio lacks high-band bandwidth

Decoders (all dictionary-free, no English language model):
  - Level 1 (Blind Soft DP): variable-duration dynamic programming
  - Level 1.5 (Free-Boundary 4/8 Grid DP): phase-estimated or supplied grid allowing blank prefix/suffix
"""

from __future__ import annotations

import argparse
from math import gcd
from pathlib import Path
from string import ascii_uppercase
import json

import numpy as np
import soundfile as sf
from scipy import fft, signal
import torch
import torch.nn as nn
import torch.nn.functional as F

from morse_sep import (
    UNet1DBackbone,
    build_input,
    demod_stereo_to_1k,
    pack_lr_res,
    upconvert_1k_to_8k,
    FS_IN,
)
from morse_decode import decode_soft_dp_detailed, decode_fixed_clock_dp, encode_morse

SR_44K = 44100


# =============================================================================
# 1. Exact Real-Time 44.1 kHz High-Odd-Harmonic Frontend (8F Aligned)
# =============================================================================
def hf_frame_centers(n_frames: int, sr: int = SR_44K) -> np.ndarray:
    """Exact real-time 5 ms frame centers (no integer-hop drift over long segments)."""
    return np.rint((np.arange(n_frames) + 0.5) * sr / 200.0).astype(np.int64)


def extract_hf_features_44k(
    audio_st: np.ndarray, sr: int, fc_hz: float, n_frames: int
) -> np.ndarray:
    """Extract [9, 5, n_frames] high odd-harmonic features (k=3..19) from stereo audio.

    Channels per harmonic order:
      0: narrowband dB excess of (R - L) vs +/-150,200,250 Hz sideband median
      1: stereo log(R / L) amplitude ratio (normalized)
      2: 15 ms phase-compensated complex coherence
      3: bandwidth validity flag in {0, 1}
      4: broadband 18-20 kHz hi-hat transient indicator in [0, 1]
    If sr < 22050, returns zeros (triggers hard bandwidth gate -> pure 1 kHz fallback).
    """
    source_sr = sr
    if sr < 22050:
        return np.zeros((9, 5, n_frames), dtype=np.float32)
    if sr != SR_44K:
        g = gcd(sr, SR_44K)
        audio_st = signal.resample_poly(audio_st, SR_44K // g, sr // g, axis=0).astype(
            np.float32
        )
        sr = SR_44K

    mid = hf_frame_centers(n_frames, sr)
    nfft = 4096
    f = fft.rfftfreq(nfft, 1.0 / sr)
    trans = np.flatnonzero(
        ((f >= 18200) & (f <= 18800)) | ((f >= 19300) & (f <= 19800))
    )
    freqs = np.arange(3, 20, 2, dtype=np.float64) * float(fc_hz)
    ok = freqs < 0.92 * (min(source_sr, sr) / 2.0)
    if not np.any(ok):
        return np.zeros((9, 5, n_frames), dtype=np.float32)

    bins = np.rint(freqs[ok, None] / f[1] + np.array([-1, 0, 1])).astype(int)
    sb = np.rint(
        (freqs[ok, None] + np.array([-250, -200, -150, 150, 200, 250])) / f[1]
    ).astype(int)
    idx = np.r_[trans, bins.ravel(), sb.ravel()]

    w = signal.windows.hann(882, sym=False).astype(np.float32)
    w /= w.sum()
    pad_r = max(441, int(mid[-1]) - len(audio_st) + 443)
    padded = np.pad(audio_st.astype(np.float32, copy=False), ((441, pad_r), (0, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, 882, axis=0)

    z = np.empty((n_frames, 2, len(idx)), dtype=np.complex64)
    for i in range(0, n_frames, 96):
        z[i : i + 96] = fft.rfft(
            frames[mid[i : i + 96]] * w, n=nfft, axis=-1, workers=1
        )[:, :, idx]

    d = z[:, 1] - z[:, 0]
    hh = np.median(np.abs(d[:, : len(trans)]), axis=1)
    hi = np.clip(np.log10((hh + 1e-12) / (np.median(hh) + 1e-9)), 0.0, 1.0)

    a = len(trans)
    b = a + bins.size
    q = d[:, a:b].reshape(n_frames, -1, 3)
    lr = np.max(np.abs(z[:, :, a:b].reshape(n_frames, 2, -1, 3)), axis=3)
    floor = np.median(np.abs(d[:, b:].reshape(n_frames, -1, 6)), axis=2) + 1e-12
    valid = np.median(floor, axis=0) > 10.0 ** (-105.0 / 20.0)

    rot = q[:, :, 1] * np.exp(-2j * np.pi * (mid[:, None] / sr) * freqs[ok])

    def _smooth3(x):
        px = np.pad(x, ((1, 1), (0, 0)))
        return px[:-2] + px[1:-1] + px[2:]

    coh = np.abs(_smooth3(rot)) / (_smooth3(np.abs(rot)) + 1e-12)

    out = np.zeros((9, 5, n_frames), dtype=np.float32)
    out[ok, 0] = np.clip(
        2.0 * np.log10((np.abs(q).max(axis=2) + 1e-12) / floor), -3.0, 5.0
    ).T
    out[ok, 1] = np.clip(
        np.log((lr[:, 1] + 1e-9) / (lr[:, 0] + 1e-9)) / 3.0, -1.0, 1.0
    ).T
    out[ok, 2] = coh.T
    out[ok, 3] = valid[:, None]
    out[ok, 4] = hi
    out *= out[:, 3:4].copy()
    return out


# =============================================================================
# 2. WNetWidebandV2 Network Architecture (6,280,059 Params)
# =============================================================================
class ConcatGLUBridge(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.mul_gate = nn.Sequential(
            nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv1d(ch, ch, 1)
        )
        self.glu_proj = nn.Sequential(nn.Conv1d(ch * 2, ch * 2, 1))
        self.out_proj = nn.Conv1d(ch, ch, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, m_feat: torch.Tensor, db_feat: torch.Tensor) -> torch.Tensor:
        g = torch.tanh(self.mul_gate(db_feat))
        a, b = self.glu_proj(torch.cat([m_feat, db_feat], dim=1)).chunk(2, dim=1)
        return m_feat * (1.0 + g) + self.out_proj(a * torch.sigmoid(b))


class DilatedResBlock1d(nn.Module):
    def __init__(self, ch: int, k: int = 7, dilation: int = 1):
        super().__init__()
        pad = (k // 2) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation),
            nn.GroupNorm(4, ch),
            nn.GELU(),
            nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation),
            nn.GroupNorm(4, ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.net(x))


class HighBandOrderEncoder(nn.Module):
    def __init__(self, n_feat: int = 5, hf_dim: int = 48):
        super().__init__()
        self.hf_dim = hf_dim
        self.in_proj = nn.Sequential(
            nn.Conv1d(n_feat, hf_dim, kernel_size=7, padding=3),
            nn.GroupNorm(4, hf_dim),
            nn.GELU(),
        )
        self.b1 = DilatedResBlock1d(hf_dim, k=7, dilation=2)
        self.b2 = DilatedResBlock1d(hf_dim, k=7, dilation=4)
        self.order_attn = nn.Conv1d(hf_dim, 1, kernel_size=1)
        self.post = DilatedResBlock1d(hf_dim, k=5, dilation=1)

    def forward(self, feats_hf: torch.Tensor):
        B, K, C, T = feats_hf.shape
        valid = feats_hf[:, :, 3:4, :]
        h = self.b2(self.b1(self.in_proj(feats_hf.reshape(B * K, C, T))))
        att = self.order_attn(h).view(B, K, 1, T).masked_fill(valid < 0.5, -1e4)
        w = torch.softmax(att, dim=1) * valid
        w = w / (w.sum(dim=1, keepdim=True) + 1e-6)
        h_agg = self.post((h.view(B, K, self.hf_dim, T) * w).sum(dim=1))
        any_valid = (valid.sum(dim=1) > 0.5).float()
        return h_agg * any_valid, any_valid


class WNetWidebandV2(nn.Module):
    def __init__(
        self, channels=(32, 64, 96, 128, 192), hf_dim: int = 48, use_gru: bool = True
    ):
        super().__init__()
        self.channels = list(channels)
        self.hf_dim = hf_dim
        c0, c1, c2, c3, c4 = channels

        self.u_bg = UNet1DBackbone(6, channels, use_gru)
        self.u_morse = UNet1DBackbone(6, channels, use_gru)

        self.bridge3 = ConcatGLUBridge(c3)
        self.bridge2 = ConcatGLUBridge(c2)
        self.bridge1 = ConcatGLUBridge(c1)
        self.bridge0 = ConcatGLUBridge(c0)

        self.bg_head = nn.Conv1d(c0, 4, 1)
        self.morse_head = nn.Conv1d(c0, 4, 1)

        self.hf_enc = HighBandOrderEncoder(n_feat=5, hf_dim=hf_dim)
        self.hf_to_d2 = nn.Sequential(
            nn.Conv1d(hf_dim, c2, kernel_size=1), nn.GroupNorm(8, c2), nn.GELU()
        )
        self.hf_d2_gate = nn.Conv1d(c2 + hf_dim, c2, kernel_size=1)
        nn.init.zeros_(self.hf_d2_gate.weight)
        nn.init.zeros_(self.hf_d2_gate.bias)

        self.low_pool = nn.AvgPool1d(kernel_size=5, stride=5)
        self.key_trunk = nn.Sequential(
            nn.Conv1d(c0 + 4 + hf_dim + 1, 96, kernel_size=5, padding=2),
            nn.GroupNorm(8, 96),
            nn.GELU(),
            DilatedResBlock1d(96, k=5, dilation=1),
            DilatedResBlock1d(96, k=5, dilation=2),
        )
        self.key_head = nn.Conv1d(96, 1, kernel_size=3, padding=1)
        self.edge_head = nn.Conv1d(96, 1, kernel_size=3, padding=1)

    @staticmethod
    def _encode(u: UNet1DBackbone, x: torch.Tensor):
        s0 = u.e0(u.stem(x))
        s1 = u.e1(u.d1(s0))
        s2 = u.e2(u.d2(s1))
        s3 = u.e3(u.d3(s2))
        b = u.bot(u.d4(s3))
        if u.use_gru:
            g_out, _ = u.bot_gru(u.bot_norm(b).transpose(1, 2))
            b = b + u.bot_proj(g_out.transpose(1, 2))
        return s0, s1, s2, s3, b

    def forward(self, x6: torch.Tensor, feats_hf: torch.Tensor):
        inp = build_input(x6, "md_res")
        ub = self.u_bg
        sb0, sb1, sb2, sb3, bb = self._encode(ub, inp)
        db3 = ub.r3(
            ub.u3(
                torch.cat(
                    [
                        F.interpolate(
                            bb, size=sb3.shape[-1], mode="linear", align_corners=False
                        ),
                        sb3,
                    ],
                    dim=1,
                )
            )
        )
        db2 = ub.r2(
            ub.u2(
                torch.cat(
                    [
                        F.interpolate(
                            db3, size=sb2.shape[-1], mode="linear", align_corners=False
                        ),
                        sb2,
                    ],
                    dim=1,
                )
            )
        )
        db1 = ub.r1(
            ub.u1(
                torch.cat(
                    [
                        F.interpolate(
                            db2, size=sb1.shape[-1], mode="linear", align_corners=False
                        ),
                        sb1,
                    ],
                    dim=1,
                )
            )
        )
        db0 = ub.r0(
            ub.u0(
                torch.cat(
                    [
                        F.interpolate(
                            db1, size=sb0.shape[-1], mode="linear", align_corners=False
                        ),
                        sb0,
                    ],
                    dim=1,
                )
            )
        )
        bg_raw = self.bg_head(db0)

        h_hf, any_valid = self.hf_enc(feats_hf)

        um = self.u_morse
        sm0, sm1, sm2, sm3, bm = self._encode(um, inp)
        dm3 = um.r3(
            um.u3(
                torch.cat(
                    [
                        F.interpolate(
                            bm, size=sm3.shape[-1], mode="linear", align_corners=False
                        ),
                        self.bridge3(sm3, db3),
                    ],
                    dim=1,
                )
            )
        )
        dm2 = um.r2(
            um.u2(
                torch.cat(
                    [
                        F.interpolate(
                            dm3, size=sm2.shape[-1], mode="linear", align_corners=False
                        ),
                        self.bridge2(sm2, db2),
                    ],
                    dim=1,
                )
            )
        )

        h_hf_d2 = F.interpolate(
            h_hf, size=dm2.shape[-1], mode="linear", align_corners=False
        )
        av_d2 = F.interpolate(any_valid, size=dm2.shape[-1], mode="nearest")
        gate_d2 = (
            torch.sigmoid(self.hf_d2_gate(torch.cat([dm2, h_hf_d2], dim=1))) * av_d2
        )
        dm2 = dm2 + gate_d2 * self.hf_to_d2(h_hf_d2)

        dm1 = um.r1(
            um.u1(
                torch.cat(
                    [
                        F.interpolate(
                            dm2, size=sm1.shape[-1], mode="linear", align_corners=False
                        ),
                        self.bridge1(sm1, db1),
                    ],
                    dim=1,
                )
            )
        )
        dm0 = um.r0(
            um.u0(
                torch.cat(
                    [
                        F.interpolate(
                            dm1, size=sm0.shape[-1], mode="linear", align_corners=False
                        ),
                        self.bridge0(sm0, db0),
                    ],
                    dim=1,
                )
            )
        )
        tgt_raw = self.morse_head(dm0)

        res = x6[:, 0:4] - (tgt_raw + bg_raw)
        tgt_proj = tgt_raw + 0.5 * res

        low_feat = self.low_pool(dm0)
        tgt_5ms = self.low_pool(tgt_proj)
        if h_hf.shape[-1] != low_feat.shape[-1]:
            h_hf = F.interpolate(
                h_hf, size=low_feat.shape[-1], mode="linear", align_corners=False
            )
            any_valid = F.interpolate(
                any_valid, size=low_feat.shape[-1], mode="nearest"
            )

        kf = self.key_trunk(torch.cat([low_feat, tgt_5ms, h_hf, any_valid], dim=1))
        return dict(
            tgt=tgt_proj,
            bg=bg_raw,
            key_logit=self.key_head(kf).squeeze(1),
            edge_logit=self.edge_head(kf).squeeze(1),
        )


# =============================================================================
# 3. Free-Boundary 4/8 Grid Dictionary-Free Decoder (P2)
# =============================================================================
_GRID_CODES = {
    k: np.array(list(map(int, encode_morse(k)))) for k in ascii_uppercase + ",."
}


def estimate_grid_phase(prob_5ms: np.ndarray, unit_s: float) -> float:
    """Estimate cell-grid phase offset (seconds) from keying transitions."""
    t = np.arange(1, len(prob_5ms), dtype=np.float64) * 0.005
    phase = (
        np.angle(
            np.sum(np.abs(np.diff(prob_5ms)) ** 2 * np.exp(2j * np.pi * t / unit_s))
        )
        * unit_s
        / (2.0 * np.pi)
    )
    return float(phase % unit_s)


def flex_grid_dp(cell_probs: np.ndarray) -> tuple[str, int, int]:
    """Dictionary-free DP on a 4-dot letter-gap / 8-dot word-gap grid allowing free blank prefix/suffix."""
    v = np.asarray(cell_probs, dtype=np.float64)
    n = len(v)
    z = np.log(np.clip(v, 0.01, 0.99) / np.clip(1.0 - v, 0.01, 0.99))
    score = {
        k: np.correlate(z, b, "valid") for k, b in _GRID_CODES.items() if len(b) <= n
    }
    dp = [(0.0, "", 0)] * (n + 1)
    best = (0.0, "", 0, 0)
    for i in range(n):
        prefix = (0.0, "", i)
        for g in (4, 8):
            if i >= g and dp[i - g][0] > prefix[0]:
                sc, txt, l0 = dp[i - g]
                prefix = (sc, txt + (" " if g == 8 else ""), l0)
        for ch, arr in score.items():
            if i >= len(arr):
                continue
            j = i + len(_GRID_CODES[ch])
            val = prefix[0] + float(arr[i])
            if val > dp[j][0]:
                dp[j] = (val, prefix[1] + ch, prefix[2])
                if val > best[0]:
                    best = (val, dp[j][1], dp[j][2], j)
    return best[1], best[2], best[3]


# =============================================================================
# 4. Safe Ensemble Loader & Sliding-Window Inference
# =============================================================================
def load_v2_ensemble(
    weight_paths: list[Path], device: torch.device
) -> list[WNetWidebandV2]:
    models = []
    for p in weight_paths:
        ck = torch.load(p, map_location=device, weights_only=True)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        m = WNetWidebandV2(channels=(32, 64, 96, 128, 192), hf_dim=48, use_gru=True).to(
            device
        )
        m.load_state_dict(sd, strict=True)
        m.eval()
        models.append(m)
    return models


@torch.no_grad()
def separate_wideband_segment(
    models: list[WNetWidebandV2],
    audio_st: np.ndarray,
    sr: int,
    fc_hz: float,
    device: torch.device,
    win_s: float = 8.0,
    hop_s: float = 2.0,
    zero_hf: bool = False,
    low_8k=None,
):
    """Run sliding-window wideband inference on stereo segment audio_st [N, 2]."""
    if (
        not models
        or audio_st.ndim != 2
        or audio_st.shape[1] != 2
        or sr < 8000
        or len(audio_st) < sr * 0.1
        or not np.isfinite(audio_st).all()
        or not 620 <= fc_hz <= 1450
        or win_s != 8
        or not 0.005 <= hop_s <= win_s
    ):
        raise ValueError("Invalid stereo input, model, frequency or window")

    g8 = gcd(sr, FS_IN)
    seg_8k = (
        low_8k
        if low_8k is not None
        else signal.resample_poly(audio_st, FS_IN // g8, sr // g8, axis=0).astype(
            np.float32
        )
    )
    seg_8k_2n = seg_8k.T
    n_5ms = round(len(seg_8k) / 40)

    hf_full = (
        np.zeros((9, 5, n_5ms), dtype=np.float32)
        if zero_hf
        else extract_hf_features_44k(audio_st, sr, fc_hz, n_frames=n_5ms)
    )

    win_n = int(round(win_s * FS_IN))

    win_f = int(round(win_s / 0.005))
    taper = np.ones(win_f, dtype=np.float64)
    edge = min(200, win_f // 4)
    taper[:edge] = np.linspace(0.05, 1.0, edge)
    taper[-edge:] = np.linspace(1.0, 0.05, edge)

    logit_acc = np.zeros(n_5ms, dtype=np.float64)
    w_acc = np.zeros(n_5ms, dtype=np.float64)

    starts = list(range(0, max(1, n_5ms - win_f + 1), round(hop_s * 200)))
    if starts[-1] + win_f < n_5ms:
        starts.append(n_5ms - win_f)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for f0 in starts:
        s0 = f0 * 40
        seg = seg_8k_2n[:, s0 : s0 + win_n]
        if seg.shape[1] < win_n:
            seg = np.pad(seg, ((0, 0), (0, win_n - seg.shape[1])))
        bb = demod_stereo_to_1k(seg, fc_hz)
        x6, _ = pack_lr_res(bb, pan=0.20)

        hf_w = hf_full[:, :, f0 : f0 + win_f]
        if hf_w.shape[2] < win_f:
            hf_w = np.pad(hf_w, ((0, 0), (0, 0), (0, win_f - hf_w.shape[2])))

        xt = torch.from_numpy(x6[None, ...]).to(device)
        ht = torch.from_numpy(hf_w[None, ...]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            lm = np.mean(
                [m(xt, ht)["key_logit"][0].float().cpu().numpy() for m in models],
                axis=0,
            )

        f1 = min(n_5ms, f0 + len(lm))
        L = f1 - f0
        logit_acc[f0:f1] += lm[:L] * taper[:L]
        w_acc[f0:f1] += taper[:L]

    logit_5ms = (logit_acc / np.maximum(w_acc, 1e-6)).astype(np.float32)
    prob_5ms = 1.0 / (1.0 + np.exp(-np.clip(logit_5ms, -20.0, 20.0)))
    return dict(logit_5ms=logit_5ms, prob_5ms=prob_5ms.astype(np.float32))


def main():
    ap = argparse.ArgumentParser(
        description="Stella Morse v2.0 Wideband Multi-Harmonic CLI"
    )
    ap.add_argument(
        "--input", type=Path, required=True, help="Input stereo audio file (FLAC/WAV)"
    )
    ap.add_argument(
        "--weights",
        type=Path,
        nargs="+",
        required=True,
        help="One or more v2_wideband_s*.pt checkpoints",
    )
    ap.add_argument("--start", type=float, default=0.0, help="Start time in seconds")
    ap.add_argument("--end", type=float, default=None, help="End time in seconds")
    ap.add_argument(
        "--fc", type=float, default=1000.0, help="Carrier frequency in Hz (620-1450 Hz)"
    )
    ap.add_argument(
        "--unit-ms", type=float, default=47.06, help="Dot duration in ms (25-100 ms)"
    )
    ap.add_argument(
        "--zero-hf",
        action="store_true",
        help="Disable high-band harmonics (pure 1 kHz ablation)",
    )
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--swap-lr", action="store_true")
    ap.add_argument(
        "--grid-origin", type=float, help="Optional absolute time of cell 0 (s)"
    )
    ap.add_argument("--cells-csv", type=Path)
    args = ap.parse_args()
    if args.grid_origin is not None and not (0 <= args.grid_origin <= 1e7):
        ap.error("Invalid grid origin")

    dev = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        or args.device == "cuda"
        else "cpu"
    )
    audio, sr = sf.read(str(args.input), dtype="float32")
    if audio.ndim != 2 or audio.shape[1] != 2 or sr < 8000:
        ap.error("Expected stereo input at >= 8000 Hz")
    end = len(audio) / sr if args.end is None else args.end
    if not (
        0 <= args.start < end <= len(audio) / sr
        and end - args.start >= 0.1
        and 620 <= args.fc <= 1450
        and 25 <= args.unit_ms <= 100
        and np.isfinite(audio).all()
    ):
        ap.error(
            "Check finite audio, interval (>=0.1 s), carrier (620-1450) and unit (25-100 ms)"
        )
    if args.swap_lr:
        audio = audio[:, ::-1].copy()
    i0, i1 = round(args.start * sr), round(end * sr)
    g = gcd(sr, FS_IN)
    low = signal.resample_poly(audio, FS_IN // g, sr // g, axis=0)[
        round(args.start * FS_IN) : round(end * FS_IN)
    ]
    seg = audio[i0:i1]

    models = load_v2_ensemble(args.weights, dev)
    res = separate_wideband_segment(
        models, seg, sr, args.fc, dev, zero_hf=args.zero_hf, low_8k=low
    )
    p = res["prob_5ms"]
    unit_s = args.unit_ms / 1000.0

    l1_txt = decode_soft_dp_detailed(p, unit_s=unit_s)["text"]
    phi = estimate_grid_phase(p, unit_s)
    t_5ms = (np.arange(len(p)) + 0.5) * 0.005
    if args.grid_origin is not None:
        phi = args.grid_origin - args.start
    ids = np.arange(
        np.ceil(-phi / unit_s - 0.5),
        np.floor((len(p) * 0.005 - phi) / unit_s - 0.5) + 1,
    )
    cell_t = phi + (ids + 0.5) * unit_s
    i = np.searchsorted(t_5ms, cell_t - 0.3 * unit_s)
    j = np.searchsorted(t_5ms, cell_t + 0.3 * unit_s)
    acc = np.r_[0.0, np.cumsum(p, dtype=float)]
    cell_p = (acc[j] - acc[i]) / np.maximum(j - i, 1)
    if args.cells_csv:
        np.savetxt(
            args.cells_csv,
            np.c_[ids, cell_t + args.start, cell_p],
            delimiter=",",
            header="cell,time_s,key_score",
            comments="",
            fmt=["%d", "%.9f", "%.8f"],
        )
    grid_txt, g0, g1 = flex_grid_dp(cell_p)

    out = dict(
        input=args.input.name,
        sr=sr,
        start_s=args.start,
        end_s=i1 / sr,
        fc_hz=args.fc,
        unit_ms=args.unit_ms,
        swap_lr=args.swap_lr,
        grid_origin_s=phi + args.start,
        zero_hf=args.zero_hf,
        l1_blind_dp=l1_txt,
        flex_grid_dp=grid_txt,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if args.out_json is not None:
        args.out_json.write_text(
            json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
