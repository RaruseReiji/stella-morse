# Technical Specification: 1 kHz Complex-Baseband Cross-Bridge Dual U-Net + BiGRU

> **Language**: English | [中文技术规范 (Chinese)](TECHNICAL_v1_zh.md) · [v2.0 Wideband Report](TECHNICAL.md)  
> **Repository**: [`https://github.com/RaruseReiji/stella-morse`](https://github.com/RaruseReiji/stella-morse)

## 1. Narrowband 1 kHz Complex-Baseband Frontend

1. Stereo audio is resampled to $f_s = 8000\text{ Hz}$ (`[2, 64000]` for an 8 s window).
2. Both channels are co-phase demodulated by the same local oscillator $\exp(-j 2\pi f_c t)$, low-pass filtered with a **193-tap (192nd-order) linear-phase Kaiser FIR filter** ($\beta=6.0$, cutoff $120\text{ Hz}$), scaled by $2.0$, and decimated $8\times$ to **1 kHz complex baseband** (`[2, 8000]`, 1 ms temporal resolution).
   * Measured in-band linearity error: $\max|\mathcal{D}(b+s) - (\mathcal{D}(b)+\mathcal{D}(s))| = 8.43\times 10^{-8}$.
   * Measured **approximate round-trip narrowband reconstruction** NRMSE ($\mathcal{D}\to\mathcal{U}$ on an in-band signal): $3.82\times 10^{-5}$. *(Note: 8 kHz resampling, 120 Hz low-pass filtering, and decimation discard out-of-band audio; reconstruction is approximate within the selected ±120 Hz narrow band, not full-band lossless.)*
3. A single scalar RMS across both stereo channels normalizes the window while preserving stereo panning cues. We form common-mode $M=(R+L)/2$, differential-mode $D=(R-L)/2$, and a 501 ms sliding adaptive complex stereo residual $z = R - \alpha (L - 0.2 R)$, stacked as real/imag channels into **`[B, 6, 8000]`** (`md_res`).

## 2. W-NETR-Inspired Cross-Bridge Dual U-Net + BiGRU (`wnetr`, 7.27M Params)

Inspired by the dual-branch "W"-shaped topology of **One-Dimensional W-NETR for Non-Invasive Single Channel Fetal ECG Extraction** ([PubMed 37043321](https://pubmed.ncbi.nlm.nih.gov/37043321/)) and **Mixture Consistency Projection** ([arXiv:1811.08521](https://arxiv.org/abs/1811.08521)). Instead of the original paper's Transformer encoder, our bottleneck uses dilated 1D convolutions + a 2-layer Bidirectional GRU (code name `wnetr`):

* **Left Branch (`U_bg`, ~3.6M)** and **Right Branch (`U_morse`, ~3.6M)**: two 4-stage 1D Residual U-Nets (`1ms → 2ms → 4ms → 8ms → 16ms`, channels `32 / 64 / 112 / 160 / 208`, GroupNorm + SiLU + kernel 5). Each 16 ms bottleneck (500 steps = 8 s) contains 4 dilated residual conv blocks (`dilation = 1, 2, 4, 8`) followed by a 2-layer BiGRU (hidden `104×2`).
* **4× Per-Scale Cross-Branch `tanh` Feature Modulation Bridges (`+44k` params)**: at every decoder scale $k \in \{3, 2, 1, 0\}$ (`8ms, 4ms, 2ms, 1ms`), `U_bg`'s decoder feature $db_k$ is projected via `GroupNorm → Conv1×1 → tanh` and subtracted from `U_morse`'s encoder skip $m_k$:
  $$m_k^{\text{mod}} = m_k - \tanh\big(\text{Conv}_{1\times 1}(\text{GN}(db_k))\big)$$
  Because `tanh` is signed, this acts as bounded signed feature modulation across scales.
* **Mixture Consistency Projection**: $\Delta = X_{LR} - (\hat{T}_{\text{raw}} + \hat{B}_{\text{raw}})$, $\hat{T} = \hat{T}_{\text{raw}} + 0.5\Delta$, $\hat{B} = \hat{B}_{\text{raw}} + 0.5\Delta$, enforcing exact in-band additivity $\hat{T} + \hat{B} = X_{LR}$.
* **Shared Representation Caveat**: `KeyingHead` takes `U_morse`'s decoder features `dm0`, $\hat{T}$, and $|\hat{T}_{L,R}|$. Therefore, the separated audio WAV and the decoded text are **correlated outputs of the same network**, not two statistically independent verifications.

## 3. From Separated Audio to Morse Text: Output Pipeline & Decoding Levels

### 3.1 Direct Physical Outputs (8 kHz Band-Limited Audio)
During inference (`morse_sep.py`), overlapping 8 s windows (2 s hop, Hann overlap-add with 5 ms-aligned trailing windows) are averaged across the 3-seed ensemble, rescaled by the original RMS, $8\times$ interpolated, and upconverted via $\text{Re}(\cdot \times \exp(+j 2\pi f_c t))$:
* `*_morse_extracted_raw_f32_8k.wav`: raw physical-scale separated stereo Morse (IEEE float32, no peak normalization).
* `*_morse_extracted_8k.wav`: playable stereo Morse scaled by `0.9 / orig_peak` (logged in `*_meta.json`).
* `*_morse_R_normalized_8k.wav`: playable mono R-channel Morse scaled by `0.85 / max(|R|)` for ear verification.
* `*_accompaniment_residual_8k.wav`: `orig_8k - morse_8k`, scaled by `0.9 / orig_peak`.

### 3.2 Keying Probability Head (`KeyingHead`)
`KeyingHead` applies $5\times$ average pooling to `[dm0, T_hat, |T_hat_L|, |T_hat_R|]` to reach **200 Hz (5 ms)** and predicts continuous keying probabilities `prob_5ms` and dot duration `unit_s`. *(External CW decoders can also be applied directly to the exported Morse WAVs.)*

### 3.3 Decoding Levels (Level 1 vs. Level 2 vs. Level 3)

| Level | Name | Inputs Used | External Priors | How It Works | Notes / Limitations |
|---|---|---|---|---|---|
| **Level 1 (`dp`, default)** | **Free-Duration Soft DP** (`morse_decode.py:decode_soft_dp`) | `prob_5ms`, predicted `unit_s`, `bias=-0.5` | Segment window & carrier Hz only (**no clock grid, no dictionary**) | Semi-Markov Viterbi DP over 5 ms log-odds, comparing 3/7 and 4/8 gap hypotheses (`stage3/soft.py` exact port). Records raw dot/dash patterns for every emitted `?` to separate unknown codes from valid `?` (`..--..`). | Allows slight mark/gap duration flexibility; sensitive to carrier/window perturbations on weak passages. *(A legacy binary threshold baseline is also available via `--decoder simple`.)* |
| **Level 2** | **Fixed-Clock DP** (`decode_fixed_clock_dp`) | `prob_5ms` + reference `(start_s, rate_hz, n_cells)` | **Uniform clock grid** (**no dictionary**) | Samples `prob_5ms` at each cell center and runs DP over legal Morse characters with 4/8-cell gaps. | Removes timing drift while remaining dictionary-free. Because each cell is compressed to a single center value, a narrow dip right at a cell center can split a letter (e.g., `WILL → WIL D`). |
| **Level 3** | **Optional CMUdict Lattice** (`decode_lexicon_lattice`) | Cell probabilities + external `cmudict` | **English vocabulary** (+ optional `C + 4 assumed blank cells + B` stitch) | Word-level DP (`stage4a/words4.py` exact port) allowing incomplete edge fragments (`fragments=True`) or full words across the stitched C→B sequence (`fragments=False`). | Used only for linguistic cross-check. Skipped cleanly with an explicit message if CMUdict is unavailable. |

## 4. Training & Model Selection Protocol

* **Internal Training Set (`train25k`)**: 25,000 train (1,459 tracks, album/MD5/fingerprint isolated, target track & KSLA-0194 excluded) + 1,500 split-stem val (189 tracks), 20% pure-music negatives (including 414 hard `split=0` backgrounds), ~58% corpus words + random + confusable strings, cross-split exact-string dedup (0 full-string overlap with val/test/regression sets; note that short substrings such as `BEHIND` [32×] or `WILL` [43×] can naturally occur in corpus phrases).
* **Sampling Ranges**: carrier 620–1450 Hz (50% in 920–1120 Hz), dot 25–100 ms (50% in 38–58 ms), ±8 Hz drift, 50/50 phase reset/continuous, ±6 Hz demod offset, 0–0.45 left leakage, echo, sustained/periodic interference, SNR −12..+18 dB. *(These are training sampling distributions, not uniform accuracy guarantees across every corner of the parameter box.)*
* **Exact Selection Metric**: `sel_score = all_cer + 0.3 * weak_cer + 0.2 * weak_dot_miss_1to1 + 5.0 * neg_sil_fp_pct` (all in percentage points; lower is better). Note that `neg_sil_fp_pct` is the **mean frame false-positive percentage** on pure-music windows, NOT the per-window event count.
* **Public Training Parity**: `train/synth_and_train.py` implements the same corpus sampling (`--corpus`), cross-split dedup, hard-negative injection (`--hard-neg`), separate `--data-seed` / `--seed`, exact selection score, `--init-weights` / `--freeze-encoder` warm-start, and `--resume last.pt` exact state restoration.

## 5. Verified Benchmarks (Auto-Audited from Checkpoints & Paired v2 Replay)

### 5.1 Internal Frozen `stage3/val` (3,000 windows, Stage 3 automatic Hz) & Split-Stem Val (1,500 windows, known/offset Hz)

| Model | Params | Best/Total Ep | `stage3/val` ALL CER | Weak CER | Weak Dash-Split | Clean CER | Neg Events/win | Neg Frame FP % | Split-Val R-ch SI-SDR (gain) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prior 4B Baseline | 472k | — | 20.15% | 57.58% | — | 0.69% | 0.681 | — | — |
| `SingleUNet` (`lr`, small) | 1.58M | 22/24 | 18.30% | 53.46% | — | 0.60% | 0.779 | 0.57% | +8.47 dB (+15.77) |
| `SingleUNet` (`md`, small) | 1.58M | 22/24 | 17.96% | 53.35% | — | 0.44% | 0.705 | 0.50% | +8.54 dB (+15.85) |
| `SingleUNet` (`md_res`, small) | 1.58M | 20/24 | 17.60% | 53.65% | — | 0.44% | 0.707 | 0.48% | +8.36 dB (+15.66) |
| `SingleUNet` (`md_res`, large) | 7.06M | 18/18 | 16.26% | 50.16% | — | 0.34% | 1.225 | 0.90% | +9.79 dB (+17.10) |
| `CascadedDualUNet` (large) | 7.23M | 18/18 | 15.99% | 49.82% | — | 0.18% | 0.884 | 0.64% | +9.62 dB (+16.93) |
| `ParallelDualUNet` `s42` | 7.23M | 18/18 | 14.95% | 47.50% | 7.04% | 0.16% | 0.636 | 0.44% | +10.39 dB (+17.69) |
| `ParallelDualUNet` `s1024` | 7.23M | 22/22 | 14.22% | 46.35% | 6.28% | 0.10% | 0.741 | 0.55% | +10.62 dB (+17.92) |
| `ParallelDualUNet` `s2026` | 7.23M | 22/22 | 14.41% | 46.23% | 6.35% | 0.15% | 0.723 | 0.51% | +10.26 dB (+17.57) |
| `ParallelDualUNet` 3-Seed Ens | 3×7.23M | — | **13.50%** | **44.16%** | 5.82% | 0.11% | 0.409 | — | +11.03 dB (+18.34) |
| `WNetCrossBridge` `s42` | 7.27M | 22/22 | 14.25% | 45.87% | 5.72% | 0.17% | 0.799 | 0.64% | +10.53 dB (+17.83) |
| `WNetCrossBridge` `s1024` | 7.27M | **20/22** | 14.50% | 46.29% | 6.16% | 0.15% | 0.463 | 0.33% | +10.48 dB (+17.79) |
| `WNetCrossBridge` `s2026` | 7.27M | 22/22 | 14.52% | 46.44% | 5.74% | 0.16% | 0.553 | 0.42% | +10.61 dB (+17.91) |
| **`WNetCrossBridge` 3-Seed Ens (Default)** | **3×7.27M** | — | 13.60% | 44.32% | **4.84%** | **0.08%** | **0.344** | **0.27%** | **+11.36 dB (+18.66)** |

*Split-stem validation non-fitted right-channel complex SNR: `11.89 dB` (`parallel_ens3`) → `12.24 dB` (`wnetr_ens3`); 300 pure-music negative normalized residual power: `−46.52 dB` → `−46.75 dB`.*

### 5.2 Out-of-Training 344-Track Regression Set (Paired v2 Replay, 3,000 Positives, Single-View Stage 3 Hz)

All 3,000 positive mixes were reconstructed with the exact `stage3/synth.render` pipeline (preserving channel swap, gain, all 643 extra interferences, echoes, and int16 quantization) and demodulated at single-view Stage 3 predicted Hz (no gate, no clock, no dictionary):

| Model & L1 Decoder | ALL CER (3,000) | Weak CER (474) | Mid CER (1,556) | Clean CER (970) | Weak Dash-Split |
|---|---:|---:|---:|---:|---:|
| Prior 4B (ungated `rawB`) | 23.28% | 66.00% | 24.21% | 0.95% | — |
| `parallel_ens3` (L1 soft DP) | 15.89% | 52.57% | **14.50%** | **0.24%** | 5.86% |
| **`wnetr_ens3` (L1 soft DP, Default)** | **15.86%** | **52.13%** | 14.57% | 0.25% | **4.97%** |
| `parallel_ens3` (`--decoder simple`) | 16.84% | 54.25% | 15.79% | 0.27% | — |
| `wnetr_ens3` (`--decoder simple`) | 17.22% | 55.01% | 16.24% | 0.34% | — |

* **Track-level paired bootstrap (5,000 resamples, `wnetr_ens3` minus `parallel_ens3`)**: Total CER Δ = `−0.032 pp` (95% CI `[−0.287, +0.223]`, statistically tied); Weak CER Δ = `−0.447 pp` (95% CI `[−1.539, +0.625]`); **Weak Dash-Split Δ = `−0.891 pp` (95% CI `[−1.457, −0.326]`)**.
* **Natural music diagnostics**: On 1,500 simple random 8 s windows (3.33 hours, covering 327 of 344 tracks; 3 windows overlap the 50-window 4B hard-FP replay set), `wnetr_ens3` gives `0.576%` mean frame FP and `13.80 win/hr` under a simple unmerged `>=0.3s & >=2 chars` activity gate (not directly comparable to 4B's merged `1.39 seg/hr` detector). For whole-library sweeps, pair this separator with a calibrated existence gate.
* **Note on carrier Hz provenance**: The tables above use Stage 3's automatic single-view Hz (from internal workspace evaluation). The public `eval_public.py` evaluates without legacy Stage 3 weights using known/offset-demodulated Hz (`f_demod = f ± 6 Hz`).

## 6. Generalization Scope, Fine-Tuning & Mono / Center-Panned Audio

* **Out-of-the-box suitability**: Stereo polyphonic music with panned narrowband Morse (`R`-dominant with `0–0.45` `L` leakage, or `L`-dominant via `--swap-lr`), carrier in the 620–1450 Hz training range (highest density 920–1120 Hz, tolerates ±5 Hz tuning offset), dot 25–100 ms (highest density 38–58 ms), in-band SNR −12..+18 dB.
* **Post-training / fine-tuning (experimental starting point)**: Initialize with `--init-weights weights/wnetr_s42.pt`, optionally pass `--freeze-encoder`, set domain overrides (`--hz-range`, `--dot-range`, `--leak-range`, `--snr-range`), and tune learning rate (e.g., `1e-4` to `3e-4`) and epochs on your own validation split. For general non-Morse OOK/beacon/CW tasks, the complex-baseband separator can serve as an experimental starting point, while the Morse codebook, gap ratios, speed head, and lexicon lattice must be adapted to the target protocol.
* **Mono or Center-Panned (`L = R`) Audio**: **Not suitable with the released `md_res` weights** (since $D = (R-L)/2 \equiv 0$ and $z \approx 0$ when $L = R$). No pre-trained mono checkpoint exists in this repository. Adapting to mono requires changing the input from 6 channels to 2 channels (`[Re(X), Im(X)]`), waveform output heads from 4 to 2 channels, Mixture Consistency Projection to 2 channels, and `KeyingHead` to single-channel amplitude (or training a 6-channel model with 30–50% `leak = 1.0` stereo-dropout augmentation). These mono variants remain untested experimental directions.

## 7. Reference Audio & Prior Community Work

* **Reference CD / EAC Identifiers**: Key Sounds Label — *Stella of The End (終のステラ) Original Soundtrack* (`KSLA-0194`, 30-track Audio CD), Track 1 (`01 breath of stella`, 44.1 kHz / 16-bit stereo): TOC `0:00.00`, Length `3:55.35` (Sectors `0–17659`), EAC Copy CRC `9545D3A8`, AccurateRip v2 `[E0A06BE6]` (confidence 6), Peak `96.4%`.
* **Prior Community Decoding**:
  * カデミ (`@Cadimina_`, 2022-10-02), archived on [BLANK COIN p.9](https://blankcoin.com/?p=10144&page=9), decoded the OP outro's first 11 letters as `THEMACHINES` (matching our Segment C `216.876 s+`).
  * 京美同 ([kuvnlovers.hatenablog.com, 2023-01-27](https://kuvnlovers.hatenablog.com/entry/2023/01/27/192542)) noted the outro Morse without a full decode.
  * Distinct from the promotional English tagline (*"Even if humanity dies, the machines we have created will inherit our love and create the future."*, also seen in Bilibili `BV1sN411U79g`): acoustic measurements on the OST confirm `DIES OUT` (not `DIES`), `THEY` (not `WE`), and `CARRY ON THEIR` (not `INHERIT OUR`).

## 8. References

1. **One-Dimensional W-NETR for Non-Invasive Single Channel Fetal ECG Extraction** — [PubMed 37043321](https://pubmed.ncbi.nlm.nih.gov/37043321/)
2. **Differentiable Consistency Constraints for Improved Deep Speech Enhancement (Mixture Consistency)** — Wisdom et al., [arXiv:1811.08521](https://arxiv.org/abs/1811.08521)
3. **DCCRN: Deep Complex Convolution Recurrent Network** — Hu et al., [arXiv:2008.00264](https://arxiv.org/abs/2008.00264)
4. **Hybrid Transformers for Music Source Separation (HT Demucs)** — Rouard et al., [arXiv:2211.08553](https://arxiv.org/abs/2211.08553)
5. **Dual-Domain Cascaded U-Net** — [arXiv:1911.01458](https://arxiv.org/abs/1911.01458)
