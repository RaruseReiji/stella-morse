"""Standalone inference & separation CLI for Stereo Morse-in-Music (1 kHz Complex-Baseband W-NETR Dual U-Net).

Supports:
  - Single checkpoint or multi-seed ensemble (--weights ckpt1.pt [ckpt2.pt ...])
  - Safe checkpoint loading with weights_only=True and schema verification
  - Automatic CUDA / CPU execution with BF16 capability fallback (--device auto|cuda|cpu)
  - General stereo audio files (FLAC/WAV/OGG) at arbitrary carrier Hz (--hz)
  - Left-channel dominant Morse via --swap-lr
  - Unified L1 (semi-Markov soft-duration DP, matching internal stage3/soft.py; plus --decoder simple),
    L2 (fixed-clock dictionary-free DP), and optional L3 (CMUdict single-segment & C+4-gap+B stitched lattice)
  - Built-in --preset stella mode to reproduce segments A, B, C of '01 breath of stella.flac'

Outputs per segment:
  - *_morse_extracted_raw_f32_8k.wav : raw physical-scale separated stereo Morse (8 kHz IEEE float32)
  - *_morse_extracted_8k.wav         : peak-normalized (0.9/orig_peak) separated stereo Morse (8 kHz)
  - *_morse_R_normalized_8k.wav      : peak-normalized (0.85/max) mono R-channel Morse for ear verification
  - *_accompaniment_residual_8k.wav  : peak-normalized (0.9/orig_peak) original 8 kHz minus separated Morse
  - *_prob_5ms.npy                   : 5 ms (200 Hz) soft keying probability curve
  - *_meta.json                      : complete provenance, timing, scaling, and L1/L2/L3 decoding metadata
"""
from pathlib import Path
from math import gcd
import argparse
import csv
import json
import numpy as np
import soundfile as sf
from scipy import signal
from scipy.ndimage import uniform_filter1d
import torch
import torch.nn as nn
import torch.nn.functional as F

from morse_decode import (
    MORSE_TABLE,
    INV_MORSE,
    encode_morse,
    decode_soft_dp,
    decode_soft_dp_detailed,
    decode_simple_threshold,
    decode_fixed_clock_dp,
    load_cmudict,
    decode_lexicon_lattice,
)

# Backwards-compatible alias for external scripts that imported decode_blind_soft
decode_blind_soft = decode_soft_dp

# ---------------------------------------------------------------------------
# 1. Narrowband 1 kHz Complex-Baseband Frontend (Approximate Round-Trip)
# ---------------------------------------------------------------------------
FS_IN = 8000
DECIM = 8
BW_HZ = 120.0
NUMTAPS = 193  # 192nd-order linear-phase FIR
_H_LP = signal.firwin(NUMTAPS, BW_HZ / (FS_IN / 2.0), window=('kaiser', 6.0)).astype(np.float64)


def load_audio_8k(path: Path, swap_lr: bool = False) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype='float64', always_2d=True)
    if audio.shape[1] != 2:
        raise ValueError(f"Expected stereo audio (2 channels), got {audio.shape[1]}")
    if audio.shape[0] == 0:
        raise ValueError(f"Audio file is empty: {path}")
    audio = audio.T
    if swap_lr:
        audio = audio[::-1].copy()
    if sr != FS_IN:
        g = gcd(FS_IN, sr)
        audio = signal.resample_poly(audio, FS_IN // g, sr // g, axis=1)
    return audio.astype(np.float64), int(sr)


def demod_stereo_to_1k(x_8k: np.ndarray, fc: float) -> np.ndarray:
    if not (BW_HZ < fc < FS_IN / 2.0 - BW_HZ):
        raise ValueError(f"Carrier frequency fc={fc:.2f} Hz must be in ({BW_HZ}, {FS_IN/2 - BW_HZ}) Hz for 8 kHz processing.")
    t = np.arange(x_8k.shape[1], dtype=np.float64) / FS_IN
    osc = np.exp(-2j * np.pi * fc * t)
    bb = x_8k * osc[None, :]
    bb_lp = signal.fftconvolve(bb, _H_LP[None, :], mode='same', axes=1)
    return (2.0 * bb_lp[:, ::DECIM]).astype(np.complex64)


def upconvert_1k_to_8k(bb_1k: np.ndarray, fc: float) -> np.ndarray:
    n_out = bb_1k.shape[1] * DECIM
    up = np.zeros((2, n_out), dtype=np.complex128)
    up[:, ::DECIM] = bb_1k.astype(np.complex128)
    interp = signal.fftconvolve(up, (DECIM * _H_LP)[None, :], mode='same', axes=1)
    t = np.arange(n_out, dtype=np.float64) / FS_IN
    osc = np.exp(2j * np.pi * fc * t)
    return np.real(interp * osc[None, :]).astype(np.float32)


def pack_lr_res(bb_lr: np.ndarray, pan: float = 0.20) -> tuple[np.ndarray, float]:
    scale = float(np.sqrt(np.mean(np.abs(bb_lr) ** 2)) + 1e-6)
    lr = (bb_lr / scale).astype(np.complex128)
    q = lr[0] - pan * lr[1]
    rq = lr[1] * q.conj()
    num = uniform_filter1d(rq.real, 501) + 1j * uniform_filter1d(rq.imag, 501)
    den = uniform_filter1d(np.abs(q) ** 2, 501) + 1e-4
    z = lr[1] - (num / den) * q
    arr = np.stack([lr[0].real, lr[0].imag, lr[1].real, lr[1].imag, z.real, z.imag], axis=0)
    return arr.astype(np.float32), scale


# ---------------------------------------------------------------------------
# 2. Neural Separation Architectures
# ---------------------------------------------------------------------------
def build_input(x6: torch.Tensor, mode: str) -> torch.Tensor:
    L, R = x6[:, 0:2], x6[:, 2:4]
    if mode == 'lr':
        return x6[:, 0:4]
    M_sig, D_sig = 0.5 * (R + L), 0.5 * (R - L)
    if mode == 'md':
        return torch.cat([M_sig, D_sig], dim=1)
    return torch.cat([M_sig, D_sig, x6[:, 4:6]], dim=1)


class ResBlock1d(nn.Module):
    def __init__(self, ch: int, k: int = 5, dilation: int = 1, groups: int = 8):
        super().__init__()
        pad = (k - 1) * dilation // 2
        g = min(groups, ch)
        while ch % g != 0:
            g -= 1
        self.net = nn.Sequential(
            nn.GroupNorm(g, ch), nn.SiLU(),
            nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation),
            nn.GroupNorm(g, ch), nn.SiLU(),
            nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class UNet1DBackbone(nn.Module):
    def __init__(self, in_ch: int, channels, use_gru: bool = False):
        super().__init__()
        c0, c1, c2, c3, c4 = channels
        self.stem = nn.Conv1d(in_ch, c0, 7, padding=3)
        self.e0 = ResBlock1d(c0, k=5)
        self.d1 = nn.Conv1d(c0, c1, 4, stride=2, padding=1)
        self.e1 = ResBlock1d(c1, k=5)
        self.d2 = nn.Conv1d(c1, c2, 4, stride=2, padding=1)
        self.e2 = ResBlock1d(c2, k=5)
        self.d3 = nn.Conv1d(c2, c3, 4, stride=2, padding=1)
        self.e3 = ResBlock1d(c3, k=5)
        self.d4 = nn.Conv1d(c3, c4, 4, stride=2, padding=1)
        self.bot = nn.Sequential(
            ResBlock1d(c4, k=5, dilation=1),
            ResBlock1d(c4, k=5, dilation=2),
            ResBlock1d(c4, k=5, dilation=4),
            ResBlock1d(c4, k=5, dilation=8),
        )
        self.use_gru = use_gru
        if use_gru:
            g_hid = c4 // 2
            self.bot_norm = nn.GroupNorm(8, c4)
            self.bot_gru = nn.GRU(c4, g_hid, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
            self.bot_proj = nn.Conv1d(2 * g_hid, c4, 1)

        self.u3 = nn.Conv1d(c4 + c3, c3, 3, padding=1)
        self.r3 = ResBlock1d(c3, k=5)
        self.u2 = nn.Conv1d(c3 + c2, c2, 3, padding=1)
        self.r2 = ResBlock1d(c2, k=5)
        self.u1 = nn.Conv1d(c2 + c1, c1, 3, padding=1)
        self.r1 = ResBlock1d(c1, k=5)
        self.u0 = nn.Conv1d(c1 + c0, c0, 3, padding=1)
        self.r0 = ResBlock1d(c0, k=5)
        self.out_ch = c0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.e0(self.stem(x))
        s1 = self.e1(self.d1(s0))
        s2 = self.e2(self.d2(s1))
        s3 = self.e3(self.d3(s2))
        b = self.bot(self.d4(s3))
        if self.use_gru:
            g_out, _ = self.bot_gru(self.bot_norm(b).transpose(1, 2))
            b = b + self.bot_proj(g_out.transpose(1, 2))
        x = self.r3(self.u3(torch.cat([F.interpolate(b, size=s3.shape[-1], mode='linear', align_corners=False), s3], dim=1)))
        x = self.r2(self.u2(torch.cat([F.interpolate(x, size=s2.shape[-1], mode='linear', align_corners=False), s2], dim=1)))
        x = self.r1(self.u1(torch.cat([F.interpolate(x, size=s1.shape[-1], mode='linear', align_corners=False), s1], dim=1)))
        x = self.r0(self.u0(torch.cat([F.interpolate(x, size=s0.shape[-1], mode='linear', align_corners=False), s0], dim=1)))
        return x


class KeyingHead(nn.Module):
    def __init__(self, feat_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(feat_ch + 6, 48, 5, padding=2),
            nn.GroupNorm(8, 48), nn.SiLU(),
            ResBlock1d(48, k=5),
            nn.Conv1d(48, 2, 3, padding=1),
        )

    def forward(self, feat: torch.Tensor, tgt_bb: torch.Tensor):
        amp_l = torch.sqrt(tgt_bb[:, 0:1].square() + tgt_bb[:, 1:2].square() + 1e-8)
        amp_r = torch.sqrt(tgt_bb[:, 2:3].square() + tgt_bb[:, 3:4].square() + 1e-8)
        h5 = F.avg_pool1d(torch.cat([feat, tgt_bb, amp_l, amp_r], dim=1), kernel_size=5, stride=5)
        out = self.net(h5)
        key_logit = out[:, 0]
        w = key_logit.sigmoid()
        w_norm = w / w.sum(dim=1, keepdim=True).clamp_min(1e-4)
        unit_s = 0.047 * torch.exp((out[:, 1] * w_norm).sum(dim=1).clamp(-1.2, 1.2))
        return key_logit, unit_s


class SingleUNet(nn.Module):
    def __init__(self, mode: str, channels, use_gru: bool):
        super().__init__()
        self.mode = mode
        self.backbone = UNet1DBackbone(6 if mode == 'md_res' else 4, channels, use_gru)
        self.wave_head = nn.Conv1d(self.backbone.out_ch, 4, 3, padding=1)
        self.key_head = KeyingHead(self.backbone.out_ch)

    def forward(self, x6: torch.Tensor) -> dict:
        feat = self.backbone(build_input(x6, self.mode))
        tgt = self.wave_head(feat)
        k, u = self.key_head(feat, tgt)
        return dict(tgt=tgt, key_logit=k, unit_s=u)


class ParallelDualUNet(nn.Module):
    def __init__(self, mode: str, channels, use_gru: bool):
        super().__init__()
        self.mode = mode
        in_ch = 6 if mode == 'md_res' else 4
        self.u_morse = UNet1DBackbone(in_ch, channels, use_gru)
        self.u_bg = UNet1DBackbone(in_ch, channels, use_gru)
        self.morse_head = nn.Conv1d(self.u_morse.out_ch, 4, 3, padding=1)
        self.bg_head = nn.Conv1d(self.u_bg.out_ch, 4, 3, padding=1)
        self.key_head = KeyingHead(self.u_morse.out_ch)

    def forward(self, x6: torch.Tensor) -> dict:
        inp = build_input(x6, self.mode)
        f_m, f_b = self.u_morse(inp), self.u_bg(inp)
        tgt_raw, bg_raw = self.morse_head(f_m), self.bg_head(f_b)
        res = x6[:, 0:4] - (tgt_raw + bg_raw)
        tgt_proj = tgt_raw + 0.5 * res
        k, u = self.key_head(f_m, tgt_proj)
        return dict(tgt=tgt_proj, tgt_raw=tgt_raw, bg_raw=bg_raw, key_logit=k, unit_s=u)


class CascadedDualUNet(nn.Module):
    def __init__(self, mode: str, channels, use_gru: bool):
        super().__init__()
        self.mode = mode
        in_ch = 6 if mode == 'md_res' else 4
        self.u_bg = UNet1DBackbone(in_ch, channels, use_gru)
        self.bg_head = nn.Conv1d(self.u_bg.out_ch, 4, 3, padding=1)
        self.u_morse = UNet1DBackbone(in_ch + 8, channels, use_gru)
        self.morse_head = nn.Conv1d(self.u_morse.out_ch, 4, 3, padding=1)
        self.key_head = KeyingHead(self.u_morse.out_ch)

    def forward(self, x6: torch.Tensor) -> dict:
        inp = build_input(x6, self.mode)
        bg_hat = self.bg_head(self.u_bg(inp))
        f_m = self.u_morse(torch.cat([inp, bg_hat, x6[:, 0:4] - bg_hat], dim=1))
        tgt = self.morse_head(f_m)
        k, u = self.key_head(f_m, tgt)
        return dict(tgt=tgt, key_logit=k, unit_s=u)


class WNetCrossBridge(nn.Module):
    """W-NETR-inspired Cross-Bridge Dual U-Net + BiGRU with per-scale tanh feature modulation
    from U_bg's decoder into U_morse's decoder skips, plus Mixture Consistency Projection.
    """
    def __init__(self, mode: str, channels, use_gru: bool):
        super().__init__()
        self.mode = mode
        in_ch = 6 if mode == 'md_res' else 4
        c0, c1, c2, c3, c4 = channels
        self.u_bg = UNet1DBackbone(in_ch, channels, use_gru)
        self.u_morse = UNet1DBackbone(in_ch, channels, use_gru)
        self.bridge3 = nn.Sequential(nn.GroupNorm(8, c3), nn.Conv1d(c3, c3, 1))
        self.bridge2 = nn.Sequential(nn.GroupNorm(8, c2), nn.Conv1d(c2, c2, 1))
        self.bridge1 = nn.Sequential(nn.GroupNorm(8, c1), nn.Conv1d(c1, c1, 1))
        self.bridge0 = nn.Sequential(nn.GroupNorm(8, c0), nn.Conv1d(c0, c0, 1))
        self.bg_head = nn.Conv1d(c0, 4, 3, padding=1)
        self.morse_head = nn.Conv1d(c0, 4, 3, padding=1)
        self.key_head = KeyingHead(c0)

    def _encode(self, u: UNet1DBackbone, x: torch.Tensor):
        s0 = u.e0(u.stem(x))
        s1 = u.e1(u.d1(s0))
        s2 = u.e2(u.d2(s1))
        s3 = u.e3(u.d3(s2))
        b = u.bot(u.d4(s3))
        if u.use_gru:
            g_out, _ = u.bot_gru(u.bot_norm(b).transpose(1, 2))
            b = b + u.bot_proj(g_out.transpose(1, 2))
        return s0, s1, s2, s3, b

    def forward(self, x6: torch.Tensor) -> dict:
        inp = build_input(x6, self.mode)
        b0, b1, b2, b3, bb = self._encode(self.u_bg, inp)
        db3 = self.u_bg.r3(self.u_bg.u3(torch.cat([F.interpolate(bb, size=b3.shape[-1], mode='linear', align_corners=False), b3], dim=1)))
        db2 = self.u_bg.r2(self.u_bg.u2(torch.cat([F.interpolate(db3, size=b2.shape[-1], mode='linear', align_corners=False), b2], dim=1)))
        db1 = self.u_bg.r1(self.u_bg.u1(torch.cat([F.interpolate(db2, size=b1.shape[-1], mode='linear', align_corners=False), b1], dim=1)))
        db0 = self.u_bg.r0(self.u_bg.u0(torch.cat([F.interpolate(db1, size=b0.shape[-1], mode='linear', align_corners=False), b0], dim=1)))
        bg_raw = self.bg_head(db0)

        m0, m1, m2, m3, bm = self._encode(self.u_morse, inp)
        m3_c = m3 - torch.tanh(self.bridge3(db3))
        dm3 = self.u_morse.r3(self.u_morse.u3(torch.cat([F.interpolate(bm, size=m3.shape[-1], mode='linear', align_corners=False), m3_c], dim=1)))
        m2_c = m2 - torch.tanh(self.bridge2(db2))
        dm2 = self.u_morse.r2(self.u_morse.u2(torch.cat([F.interpolate(dm3, size=m2.shape[-1], mode='linear', align_corners=False), m2_c], dim=1)))
        m1_c = m1 - torch.tanh(self.bridge1(db1))
        dm1 = self.u_morse.r1(self.u_morse.u1(torch.cat([F.interpolate(dm2, size=m1.shape[-1], mode='linear', align_corners=False), m1_c], dim=1)))
        m0_c = m0 - torch.tanh(self.bridge0(db0))
        dm0 = self.u_morse.r0(self.u_morse.u0(torch.cat([F.interpolate(dm1, size=m0.shape[-1], mode='linear', align_corners=False), m0_c], dim=1)))
        tgt_raw = self.morse_head(dm0)

        res = x6[:, 0:4] - (tgt_raw + bg_raw)
        tgt_proj = tgt_raw + 0.5 * res
        k, u = self.key_head(dm0, tgt_proj)
        return dict(tgt=tgt_proj, tgt_raw=tgt_raw, bg_raw=bg_raw, key_logit=k, unit_s=u)


def build_model_from_args(a: dict) -> nn.Module:
    arch = a.get('arch', 'wnetr')
    mode = a.get('mode', 'md_res')
    scale = a.get('scale', 'large')
    if arch not in ('single', 'parallel', 'cascade', 'wnetr'):
        raise ValueError(f"Unsupported checkpoint arch: {arch}")
    if mode not in ('lr', 'md', 'md_res'):
        raise ValueError(f"Unsupported checkpoint mode: {mode}")
    if scale not in ('small', 'large'):
        raise ValueError(f"Unsupported checkpoint scale: {scale}")
    ch_s, ch_d, gru = ((48, 96, 160, 224, 288), (32, 64, 112, 160, 208), True) if scale == 'large' \
        else ((24, 48, 80, 112, 144), (18, 36, 56, 80, 104), False)
    cls = {'single': SingleUNet, 'parallel': ParallelDualUNet, 'cascade': CascadedDualUNet, 'wnetr': WNetCrossBridge}[arch]
    return cls(mode, ch_s if arch == 'single' else ch_d, gru)


def load_ensemble(weight_paths: list[Path], device: torch.device) -> list[nn.Module]:
    models = []
    for p in weight_paths:
        ckpt = torch.load(p, map_location=device, weights_only=True)
        if not isinstance(ckpt, dict) or 'model' not in ckpt or 'args' not in ckpt:
            raise ValueError(f"Invalid checkpoint structure in {p}: expected dict with 'model' and 'args'.")
        m = build_model_from_args(ckpt['args']).to(device)
        m.load_state_dict(ckpt['model'])
        m.eval()
        models.append(m)
    return models


@torch.no_grad()
def separate_window(models: list[nn.Module], stereo_8k: np.ndarray, t0: float, t1: float,
                    fc: float, device: torch.device, win_s: float = 8.0, hop_s: float = 2.0):
    dur_s = stereo_8k.shape[1] / FS_IN
    if t1 <= t0 or t0 < 0.0 or t0 >= dur_s:
        raise ValueError(f"Invalid time range [{t0:.3f}, {t1:.3f}] s for audio duration {dur_s:.3f} s.")
    i0 = max(0, int(round(t0 * FS_IN)))
    i1 = min(stereo_8k.shape[1], int(round(t1 * FS_IN)))
    i1 = i0 + ((i1 - i0) // 40) * 40  # multiple of 5 ms (40 samples @ 8 kHz)
    if i1 <= i0:
        raise ValueError(f"Selected segment [{t0:.3f}, {t1:.3f}] s is too short (<5 ms).")
    x_seg = stereo_8k[:, i0:i1]
    t_start = i0 / FS_IN

    bb_full = demod_stereo_to_1k(x_seg, fc)
    N_1k = bb_full.shape[1]
    N_5ms = N_1k // 5
    W1k, H1k, W5 = int(win_s * 1000), int(hop_s * 1000), int(win_s * 200)
    w_1k = np.maximum(np.hanning(W1k), 1e-4)
    w_5ms = np.maximum(np.hanning(W5), 1e-4)

    tgt_acc = np.zeros((2, N_1k), dtype=np.complex128)
    w_acc_1k = np.zeros(N_1k, dtype=np.float64)
    prob_acc = np.zeros(N_5ms, dtype=np.float64)
    w_acc_5ms = np.zeros(N_5ms, dtype=np.float64)
    units = []

    starts = list(range(0, max(1, N_1k - W1k + 1), H1k))
    if starts[-1] + W1k < N_1k:
        last_s = max(0, ((N_1k - W1k) // 5) * 5)  # align to 5 ms boundary
        if last_s != starts[-1]:
            starts.append(last_s)

    use_bf16 = (device.type == 'cuda' and torch.cuda.is_bf16_supported())
    for s in starts:
        chunk = bb_full[:, s:s + W1k]
        if chunk.shape[1] < W1k:
            pad = np.zeros((2, W1k), dtype=np.complex64)
            pad[:, :chunk.shape[1]] = chunk
            chunk = pad
        x6, scale = pack_lr_res(chunk, pan=0.20)
        xb = torch.from_numpy(x6).unsqueeze(0).to(device)

        tgt_sum = np.zeros((4, W1k), dtype=np.float64)
        prob_sum = np.zeros(W5, dtype=np.float64)
        u_vals = []
        for m in models:
            if use_bf16:
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    out = m(xb)
            else:
                out = m(xb)
            tgt_sum += out['tgt'][0].float().cpu().numpy()
            prob_sum += out['key_logit'][0].sigmoid().float().cpu().numpy()
            u_vals.append(float(out['unit_s'][0].float().cpu().item()))

        tgt_n = tgt_sum / len(models)
        p5 = prob_sum / len(models)
        units.append(float(np.median(u_vals)))

        tgt_c = np.stack([tgt_n[0] + 1j * tgt_n[1], tgt_n[2] + 1j * tgt_n[3]], axis=0) * scale
        v1 = min(W1k, N_1k - s)
        tgt_acc[:, s:s + v1] += tgt_c[:, :v1] * w_1k[:v1]
        w_acc_1k[s:s + v1] += w_1k[:v1]

        s5 = s // 5
        v5 = min(W5, N_5ms - s5)
        prob_acc[s5:s5 + v5] += p5[:v5] * w_5ms[:v5]
        w_acc_5ms[s5:s5 + v5] += w_5ms[:v5]

    tgt_bb = (tgt_acc / np.maximum(w_acc_1k, 1e-6)[None, :]).astype(np.complex64)
    prob_5ms = (prob_acc / np.maximum(w_acc_5ms, 1e-6)).astype(np.float32)
    morse_8k = upconvert_1k_to_8k(tgt_bb, fc)
    bg_8k = x_seg.astype(np.float32) - morse_8k
    t_5ms = t_start + (np.arange(N_5ms) + 0.5) / 200.0
    return dict(
        orig_8k=x_seg.astype(np.float32),
        morse_8k=morse_8k,
        bg_8k=bg_8k,
        prob_5ms=prob_5ms,
        t_5ms=t_5ms,
        t_start_s=float(t_start),
        t_end_s=float(i1 / FS_IN),
        window_starts_1k=starts,
        unit_med=float(np.median(units)),
        dtype='bfloat16' if use_bf16 else 'float32',
    )


STELLA_PRESET = [
    ('A', 22.766, 21.25, 234, 1000.63),
    ('B', 137.337, 21.25, 462, 1000.53),
    ('C', 216.876, 21.64, 218, 1056.46),
]


def _write_segment_outputs(out_dir: Path, prefix: str, res: dict, meta: dict, cells: list[dict] | None = None):
    orig = res['orig_8k']
    morse = res['morse_8k']
    bg = res['bg_8k']
    orig_peak = max(float(np.abs(orig).max()), 1e-4)
    m_r = morse[1]
    r_peak = max(float(np.abs(m_r).max()), 1e-4)

    # Raw physical-scale float32 WAV (no peak rescaling)
    sf.write(out_dir / f'{prefix}morse_extracted_raw_f32_8k.wav', morse.T, FS_IN, subtype='FLOAT')
    # Playable peak-normalized WAVs (scale explicitly logged in meta)
    sf.write(out_dir / f'{prefix}morse_extracted_8k.wav', morse.T / orig_peak * 0.9, FS_IN)
    sf.write(out_dir / f'{prefix}morse_R_normalized_8k.wav', m_r / r_peak * 0.85, FS_IN)
    sf.write(out_dir / f'{prefix}accompaniment_residual_8k.wav', bg.T / orig_peak * 0.9, FS_IN)
    np.save(out_dir / f'{prefix}prob_5ms.npy', res['prob_5ms'])

    meta.update(
        orig_peak=orig_peak,
        playable_stereo_scale=0.9 / orig_peak,
        raw_morse_r_peak=r_peak,
        playable_r_norm_scale=0.85 / r_peak,
        fs_proc_hz=FS_IN,
        t_start_s=res['t_start_s'],
        t_end_s=res['t_end_s'],
        window_starts_1k=res['window_starts_1k'],
        merge_method='hann_overlap_add_8s_hop2s_mean_ensemble',
        unit_s=res['unit_med'],
        inference_dtype=res['dtype'],
    )
    (out_dir / f'{prefix}meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf8')
    if cells is not None:
        with open(out_dir / f'{prefix}cells.csv', 'w', newline='', encoding='utf8') as f:
            w = csv.DictWriter(f, fieldnames=['index0', 'center_s', 'prob'])
            w.writeheader()
            w.writerows(cells)


def main():
    ap = argparse.ArgumentParser(description='Standalone Stereo Morse-in-Music Separator & Decoder')
    ap.add_argument('audio', type=str, help='Path to stereo audio file (FLAC/WAV/OGG)')
    ap.add_argument('--weights', nargs='+', required=True, help='One or more checkpoint .pt files (ensemble if >1)')
    ap.add_argument('--out', type=str, default='morse_out', help='Output directory for WAVs, probabilities & JSON')
    ap.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    ap.add_argument('--swap-lr', action='store_true', help='Swap L/R if Morse is on the Left channel')
    ap.add_argument('--decoder', choices=['dp', 'simple'], default='dp',
                    help='Level 1 decoder: dp (exact semi-Markov soft-duration DP, default) or simple (threshold)')
    ap.add_argument('--decode-bias', type=float, default=-0.5, help='Logit bias for Level 1 decoder (default -0.5)')
    ap.add_argument('--cmudict', type=str, default='', help='Optional path to cmudict.dict or cmudict-1.1.3 .whl for Level 3')
    ap.add_argument('--preset', choices=['stella', 'custom'], default='custom')
    ap.add_argument('--start', type=float, default=0.0, help='Start time in seconds (custom mode)')
    ap.add_argument('--end', type=float, default=0.0, help='End time in seconds, 0=full track (custom mode)')
    ap.add_argument('--hz', type=float, default=1000.0, help='Carrier frequency in Hz (custom mode)')
    args = ap.parse_args()

    dev = torch.device('cuda' if (args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available())) else 'cpu')
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {dev} | Ensemble size: {len(args.weights)} | L1 Decoder: {args.decoder} (bias={args.decode_bias})")

    models = load_ensemble([Path(p) for p in args.weights], dev)
    stereo_8k, sr_orig = load_audio_8k(Path(args.audio), swap_lr=args.swap_lr)
    dur_s = stereo_8k.shape[1] / FS_IN

    cmu_by_len, cmu_info = load_cmudict(args.cmudict or None)
    if cmu_by_len is not None:
        print(f"Level 3 CMUdict: loaded ({cmu_info})")
    else:
        print(f"Level 3 CMUdict: skipped ({cmu_info})")

    summary = {
        'audio_name': Path(args.audio).name,
        'orig_sr_hz': sr_orig,
        'duration_s': round(dur_s, 4),
        'device': str(dev),
        'swap_lr': bool(args.swap_lr),
        'decoder': args.decoder,
        'decode_bias': args.decode_bias,
        'weights': [Path(w).name for w in args.weights],
        'cmudict': cmu_info if cmu_by_len is not None else None,
        'segments': {},
    }

    if args.preset == 'stella':
        seg_p = {}
        for seg, start, rate, n_cells, fc in STELLA_PRESET:
            t0, t1 = max(0.0, start - 2.5), min(dur_s, start + n_cells / rate + 2.5)
            res = separate_window(models, stereo_8k, t0, t1, fc, dev)

            if args.decoder == 'dp':
                l1_det = decode_soft_dp_detailed(res['prob_5ms'], res['unit_med'], bias=args.decode_bias)
                l1_txt = l1_det['text']
                l1_unk = l1_det['question_marks_and_unknowns']
            else:
                l1_txt = decode_simple_threshold(res['prob_5ms'], res['unit_med'], bias=args.decode_bias)
                l1_unk = []

            u = start + (np.arange(n_cells) + 0.5) / rate
            p_cell = np.interp(u, res['t_5ms'], res['prob_5ms'])
            seg_p[seg] = p_cell
            l2_txt = decode_fixed_clock_dp(p_cell)

            if cmu_by_len is not None:
                l3_txt = ' '.join(j[2] for j in decode_lexicon_lattice(p_cell, cmu_by_len, fragments=True))
            else:
                l3_txt = None

            cells_rows = [{'index0': int(i), 'center_s': round(float(u[i]), 6), 'prob': round(float(p_cell[i]), 6)}
                          for i in range(n_cells)]
            meta = {
                'segment': seg,
                'carrier_hz': fc,
                'clock_start_s': start,
                'clock_rate_hz': rate,
                'n_cells': n_cells,
                'swap_lr': bool(args.swap_lr),
                'decoder': args.decoder,
                'decode_bias': args.decode_bias,
                'level1_text': l1_txt,
                'level1_question_marks_and_unknowns': l1_unk,
                'level2_fixed_clock_text': l2_txt,
                'level3_single_seg_dict_text': l3_txt,
            }
            _write_segment_outputs(out_dir, f'seg{seg}_', res, meta, cells=cells_rows)
            summary['segments'][seg] = meta

            print(f"\n[Seg {seg} | fc={fc:.2f} Hz | unit={res['unit_med']*1000:.2f} ms]")
            print(f"  Level 1 ({args.decoder}, no clock, no dict) : {l1_txt}")
            print(f"  Level 2 (fixed-clock, no dict)  : {l2_txt}")
            if l3_txt is not None:
                print(f"  Level 3 (CMUdict single-seg)    : {l3_txt}")
            else:
                print("  Level 3 (CMUdict single-seg)    : [SKIPPED — CMUdict unavailable]")

        if cmu_by_len is not None and 'C' in seg_p and 'B' in seg_p:
            # Explicit hypothesis: C followed by 4 assumed blank cells then B
            joined_p = np.r_[seg_p['C'], np.zeros(4), seg_p['B']]
            stitched = ' '.join(j[2] for j in decode_lexicon_lattice(joined_p, cmu_by_len, fragments=False))
            summary['level3_stitched_C_4gap_B'] = stitched
            print(f"\n[Level 3 Stitched: C + 4 assumed blank cells + B (CMUdict)]\n  {stitched}")
        else:
            summary['level3_stitched_C_4gap_B'] = None
    else:
        t0 = max(0.0, args.start)
        t1 = dur_s if args.end <= 0 else min(dur_s, args.end)
        res = separate_window(models, stereo_8k, t0, t1, args.hz, dev)
        if args.decoder == 'dp':
            l1_det = decode_soft_dp_detailed(res['prob_5ms'], res['unit_med'], bias=args.decode_bias)
            l1_txt = l1_det['text']
            l1_unk = l1_det['question_marks_and_unknowns']
        else:
            l1_txt = decode_simple_threshold(res['prob_5ms'], res['unit_med'], bias=args.decode_bias)
            l1_unk = []
        meta = {
            'segment': 'custom',
            'carrier_hz': args.hz,
            'swap_lr': bool(args.swap_lr),
            'decoder': args.decoder,
            'decode_bias': args.decode_bias,
            'level1_text': l1_txt,
            'level1_question_marks_and_unknowns': l1_unk,
        }
        _write_segment_outputs(out_dir, '', res, meta)
        summary['segments']['custom'] = meta
        print(f"\n[Custom {t0:.2f}..{t1:.2f}s | fc={args.hz:.2f} Hz | unit={res['unit_med']*1000:.2f} ms]")
        print(f"  Level 1 ({args.decoder}, no clock, no dict): {l1_txt}")

    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf8')
    print(f"\nDone! Outputs written to {out_dir.resolve()}")


if __name__ == '__main__':
    main()
