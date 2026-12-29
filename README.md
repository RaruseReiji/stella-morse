# Stella Morse — Stereo Morse-in-Music Separator & Wideband Multi-Harmonic Decoder (v2.0 + v1.0.1)

> **Language**: English | [中文文档 (Chinese)](README_zh.md)  
> **Technical Reports**: [Phase 2 (v2.0 Wideband & Audit)](TECHNICAL.md) · [Phase 1 (v1.0.1 Baseband Foundation)](TECHNICAL_v1.md) · [Training & Reproduction Guide](REPRODUCE.md)  
> **Full Blog Write-up (Chinese)**: [GitHub Readable Edition (`blog/README.md`)](blog/README.md) · [Original Blog Post](https://blog.rarusereiji.org/article/10) · [CAdES-B-LT Signed Archive (`blog/BLOG_RELEASE.md`)](blog/BLOG_RELEASE.md)  
> **License**: [`MITNC-1.1` (`LicenseRef-MITNC-1.1`)](LICENSE) — MIT + No Capture source-available license (not OSI-approved MIT). See [License & Third-Party Notices](#license--third-party-notices).

Standalone, reproducible release package for extracting and decoding narrowband Morse code (CW) embedded inside polyphonic stereo music. This repository preserves **both research stages side by side**:

1. **Phase 1 (`v1.0.1` foundation — 1 kHz Complex-Baseband W-NETR Dual U-Net, `7.27M`/seed)**: Separates narrowband stereo Morse from polyphonic accompaniment, exporting **playable / raw float32 separated Morse & residual accompaniment WAVs** plus **5 ms keying probabilities** with unified multi-level decoders (L1 soft-duration DP, L2 fixed-clock DP, optional L3 CMUdict lattice).
2. **Phase 2 (`v2.0` wideband upgrade — `8F` Multi-Harmonic `WNetWidebandV2`, `6.28M`/seed + 44.1 kHz Classical DSP Fusion)**: Extends decoding to native **44.1 kHz** by fusing the 1 kHz complex baseband with odd harmonics (`k = 3..19`, up to 19 kHz) via Concat-GLU bridges and exact real-time frame/phase alignment, reducing matched weak-signal harmonic CER (combined weak and strong odd harmonics: `17.26%` / `7.95%`) from **29.32% to 12.60%** (pure sine: `29.32% → 30.14%`), alongside a dictionary-free 4/8-grid decoder and zero-training 44.1 kHz DSP harmonic sidechain.

![WNetWidebandV2 Architecture (v2.0)](arch_diagrams/arch_4_v2_wideband_wnetr.svg)

<details>
<summary>View Phase 1 (v1.0.1) 1 kHz Complex-Baseband W-NETR Cross-Bridge Architecture</summary>

![W-NETR-Inspired Cross-Bridge Dual U-Net Architecture (v1.0.1)](architecture.svg)

</details>

## Summary of *breath of stella* Verification

Best overall linguistic reconstruction (reordering recorded segments `A → C → B` and joining `BEH + IND` into `BEHIND`):

> **EVEN IF HUMANITY DIES OUT,**  
> **THE MACHINES THEY LEFT BEHIND WILL CARRY ON THEIR LOVE AND CREATE THE FUTURE.**

Reference dictionary-free conditional outputs (no English lexicon; given segment bounds, carrier, and dot length):

* **`v2.0` (`8F` 3-seed wideband ensemble, free-boundary 4/8-grid DP)**:
  * Seg A: `VEN IF HUMANITY DIES OUT,`
  * Seg B: `IND WILL CARRY ON THEIR LOVE AND CREATE TI E FUTURE.` *(see [`TECHNICAL.md` §2.4](TECHNICAL.md) for the `THE` vs `TI E` missing-dot forensic analysis)*
  * Seg C: `HE MACHINES THEY LEFT BEH`
* **`v1.0.1` (`wnetr_ens3` 3-seed baseband ensemble, `--preset stella --decoder dp`)**:
  * Seg A: L1 `EVEN IF HUMANITY DIES OUT?` | L2 `EVEN IF HUMANITY DIES OUT,` | L3 `EVEN IF HUMANITY DIES OUT,`
  * Seg B: L1 `IND WILL CARRY ON THEIR LOVE AND CREATE THE FUTUREAK` (CUDA `bf16`) / `...CAHRY...` (CPU `fp32`) | L2 `IND WIR D CAHRY ON THEIR LOVE AND CREATE THE FUTURE.`
  * Seg C: L1 `HE MACUINES THEY LEFT BEH` | L2 `IHE MACHINES THEY LEFT BEH`

![Full A/B/C Spectrogram Separation & Keying Comparison (Original vs v1.0.1 W-NETR vs v2.0 8F)](assets/stella_abc_sep_compare_light.png)

## Package Contents

* **v2.0 Wideband Inference & Verification**:
  * `morse_sep_v2.py` — Standalone `v2.0` wideband multi-harmonic CLI (`WNetWidebandV2`, exact 220.5-sample 5 ms frontend, `--zero-hf` ablation, `--grid-origin`, `--cells-csv`, L1 variable-duration DP & free-boundary 4/8-grid DP).
  * `morse_synth44.py` — 44.1 kHz multi-harmonic stereo Morse synthesizer for training and benchmarks.
  * `dsp/dsp44_fusion.py` & `dsp/windows.csv` — Zero-training 44.1 kHz odd-harmonic sidechain fusion and shifted-timing benchmark.
  * `paired_counts.csv` & `recheck_counts.py` — Anonymized per-trial edit counts and bootstrap recomputation script for the 6-system comparison in `TECHNICAL.md`.
* **v1.0.1 Baseband Separation & Decoding (Preserved in Full)**:
  * `morse_sep.py` — Standalone 1 kHz baseband separation & WAV export CLI (`--preset stella`, CUDA/CPU, `weights_only=True`).
  * `morse_decode.py` — Unified Morse codebook and L1/L2/L3 decoders.
  * `eval_public.py` — Public quantitative evaluator for `v1.0.1` baseband models.
  * `dsp/` — Classical DSP baseline (`scan.py`, `verify.py`, `analysis.py`, `dp.py`, `lexicon.py`, `base.py`, `codebook.py`).
* **Weights (`weights/`)**:
  * `v2_wideband_s{42,1024,2026}.pt` — 3-seed `v2.0` (`8F`) wideband checkpoints (`6.28M` params each).
  * `wnetr_s{42,1024,2026}.pt` — 3-seed `v1.0.1` (`wnetr`) baseband checkpoints (`7.27M` params each).
  * `SHA256SUMS.txt` — Weight integrity manifest. *(The optional unbridged `parallel_s*.pt` baseline weights remain archived at tag [`v1.0.1`](https://github.com/RaruseReiji/stella-morse/releases/tag/v1.0.1).)*
* **Training & Reproduction (`train/` & `REPRODUCE.md`)**:
  * `train/train_v2.py` — End-to-end `v2.0` indexing, from-scratch training, resume, transfer fine-tuning (`--init`, `--heads-only`), and held-out evaluation.
  * `train/{build_index.py,mine_hard_neg.py,synth_and_train.py}` — Complete `v1.0.1` baseband training and hard-negative mining pipeline.
* **Tests & Documentation**:
  * `tests/` — `test_release_v2.py`, `test_release.py`, `test_pipeline.py`, `check_dsp44.py`, `expected_stella.json`.
  * [`TECHNICAL.md`](TECHNICAL.md) / [`TECHNICAL_zh.md`](TECHNICAL_zh.md) — Phase 2 (`v2.0`) wideband, harmonic forensics, `THE`/`TI E` analysis, and 6-system benchmark.
  * [`TECHNICAL_v1.md`](TECHNICAL_v1.md) / [`TECHNICAL_v1_zh.md`](TECHNICAL_v1_zh.md) — Phase 1 (`v1.0.1`) full architecture specification, L1/L2/L3 walkthrough, and 344-track regression benchmarks.
  * [`REPRODUCE.md`](REPRODUCE.md) — Step-by-step `v2.0` training, fine-tuning, evaluation, and DSP reproduction commands.
  * [`blog/`](blog/README.md) — Full Chinese research narrative ([GitHub edition](blog/README.md) with local figures, plus the untouched CAdES-B-LT signed original [`BLOG_RELEASE.md`](blog/BLOG_RELEASE.md) + `.p7s` / `.sig.json`).
  * `arch_diagrams/`, `architecture.svg`, `assets/` — All Phase 1 and Phase 2 diagrams and quantitative figures.

## Installation

```bash
pip install -r requirements.txt
# Optional: enable Level 3 CMUdict lexicon lattice (and dsp/lexicon.py word ranking)
pip install cmudict==1.1.3
```

## Quickstart

### 1. Run Self-Checks (No Copyrighted Audio Required)

```bash
python tests/test_release_v2.py
python tests/test_release.py --device cpu
python tests/test_pipeline.py cpu
python recheck_counts.py
```

### 2. Reproduce *breath of stella* (Supply Your Own Legal Copy)

Provide your own 44.1 kHz / 16-bit stereo FLAC/WAV copy of **Key Sounds Label — *Stella of The End (終のステラ) Original Soundtrack* (`KSLA-0194`)**, Track 1 (`01 breath of stella`), with original leading silence intact:

* **Reference CD / EAC identifiers** (30-track official CD, AccurateRip-verified):
  * Track 1 TOC: Start `0:00.00`, Length **`3:55.35`** (Sectors `0–17659`)
  * EAC Copy CRC: **`9545D3A8`** · AccurateRip v2 ID: **`[E0A06BE6]`** (confidence 6) · Peak Level: `96.4%`

**A. `v2.0` Wideband Multi-Harmonic Ensemble (`morse_sep_v2.py`):**

```bash
# Example: Segment B (add --zero-hf for fixed-weight high-band ablation)
python morse_sep_v2.py \
  --input "/path/to/01 breath of stella.flac" \
  --weights weights/v2_wideband_s42.pt weights/v2_wideband_s1024.pt weights/v2_wideband_s2026.pt \
  --start 136.837 --end 161.740 --fc 1000 --unit-ms 47.065257 --out-json segB_v2.json
```

*(See [`TECHNICAL.md` §1](TECHNICAL.md) for all three segments A/B/C and per-cell CSV export.)*

**B. `v1.0.1` Baseband Separation & Playable WAV Export (`morse_sep.py`):**

```bash
python morse_sep.py "/path/to/01 breath of stella.flac" \
  --weights weights/wnetr_s42.pt weights/wnetr_s1024.pt weights/wnetr_s2026.pt \
  --preset stella --out stella_out_wnetr_ens3
```

*(Exports separated Morse WAVs, residual accompaniment WAVs, `prob_5ms.npy`, and L1/L2/L3 transcripts. Add `--swap-lr` for left-dominant Morse or `--device cpu` without GPU.)*

### 3. Classical DSP Baselines (`dsp/`)

Requires `ffmpeg` on `PATH`:

```bash
# Phase 1 classical 6 kHz scan + adaptive cancellation + MVDR
export STELLA="/path/to/01 breath of stella.flac"   # PowerShell: $env:STELLA = "..."
(cd dsp && python scan.py && python verify.py)

# Phase 2 44.1 kHz odd-harmonic sidechain fusion + shifted-timing control
python dsp/dsp44_fusion.py --input "/path/to/01 breath of stella.flac" --out runs/dsp --benchmark
```

### 4. Training, Fine-Tuning & Evaluation (Bring Your Own Music Library)

* **`v2.0` Wideband (`train/train_v2.py`)**: Full commands for album-grouped indexing, from-scratch training, `--init` / `--heads-only` transfer, `--resume`, and offset/wide stress evaluation are documented in [`REPRODUCE.md`](REPRODUCE.md).
* **`v1.0.1` Baseband (`train/synth_and_train.py`)**: Legacy 1 kHz baseband synthesis, hard-negative mining (`mine_hard_neg.py`), and `eval_public.py` are preserved in full; see [`TECHNICAL_v1.md`](TECHNICAL_v1.md).

## Reproducibility Scope

| Reproducibility Target | Status |
| :--- | :--- |
| Reproduce `v2.0` (`8F`) & `v1.0.1` (`wnetr`) conditional decodes with your own FLAC | **Complete** (`morse_sep_v2.py`, `morse_sep.py`, `tests/test_release.py`) |
| Recompute 6-system paired CER & bootstrap intervals without private audio | **Complete** (`python recheck_counts.py` on `paired_counts.csv`) |
| Reproduce classical 6 kHz DSP & 44.1 kHz harmonic fusion with your own FLAC | **Complete** (`dsp/scan.py`, `dsp/verify.py`, `dsp/dsp44_fusion.py`) |
| Train, fine-tune, and evaluate on your own lossless stereo library | **Complete pipeline provided** (`train/train_v2.py` & `train/synth_and_train.py`) |
| Exact private-library historical benchmark numbers | **Bounded** by private music library (non-redistributable) |

## Prior Community Work & Tagline Distinction

* **カデミ (`@Cadimina_`, 2022-10-02)**: Early Japanese community post archived on [BLANK COIN (*終のステラ* impressions p.9)](https://blankcoin.com/?p=10144&page=9) transcribed the OP outro Morse as `THEMACHINES` (`- .... . -- .- -.-. .... .. -. . ...`), matching the first 11 letters of Segment C (`216.876 s+`).
* **京美同 event note (2023-01-27)**: Mentioned the outro Morse code in [kuvnlovers.hatenablog.com](https://kuvnlovers.hatenablog.com/entry/2023/01/27/192542) without a full transcription.
* **Official/promotional English tagline vs. recorded Morse**: Promotional materials (e.g. Bilibili `BV1sN411U79g`) use *"Even if humanity dies, the machines we have created will inherit our love and create the future."* Acoustic measurements on the OST recording show distinct wording (`DIES OUT` vs `DIES`, `THEY` vs `WE`, `CARRY ON THEIR` vs `INHERIT OUR`).

## Release Integrity & Digital Signatures (CAdES-B-LT)

Both the weights manifest ([`weights/SHA256SUMS.txt`](weights/SHA256SUMS.txt)) and the full release manifest ([`RELEASE_SHA256SUMS.txt`](RELEASE_SHA256SUMS.txt)) are signed with detached **CAdES-B-LT** signatures (`.p7s` + `.sig.json`) using `RaruseReiji`'s personal `code-signer` PKI identity with RFC 3161 trusted timestamps.

* **Public PKI & Root CA**: [`https://rarusereiji.org/pki/`](https://rarusereiji.org/pki/) (Root CA SHA-256: `5E:4F:16:C2:7C:3A:25:BF:5F:79:8A:CB:87:BB:35:6D:79:2A:F1:1D:20:98:2E:13:8F:00:2C:2E:F1:46:86:17`)
* **Verifier & instructions**: [`https://blog.rarusereiji.org/article/8`](https://blog.rarusereiji.org/article/8)
* **Independent OpenSSL + SHA-256 verification**:
  ```bash
  openssl cms -verify -binary -inform DER -in RELEASE_SHA256SUMS.txt.p7s -content RELEASE_SHA256SUMS.txt -CAfile root-ca.pem -purpose any -out /dev/null
  sha256sum -c RELEASE_SHA256SUMS.txt
  ```

## License & Third-Party Notices

* **Own code, model weights, figures, and documentation (`v2.0+`)**: `Copyright (c) 2026 RaruseReiji`, licensed under **MIT + No Capture License (`MITNC-1.1`, SPDX: `LicenseRef-MITNC-1.1`)**, full text in [`LICENSE`](LICENSE) (source-available custom license, not OSI-approved MIT; the archived [`v1.0.1`](https://github.com/RaruseReiji/stella-morse/releases/tag/v1.0.1) release remains under `MITNC-1.0`).
* **Third-party libraries**: PyTorch, NumPy, SciPy, soundfile, pandas, Matplotlib, Numba, and FFmpeg remain under their respective licenses.
* **CMUdict (`cmudict-1.1.3`)**: Optional external pronunciation dictionary, not bundled; install separately under its BSD-2-Clause license.
* **Audio recordings**: No copyrighted music tracks or audio clips are included in this package; users must supply their own legally obtained audio.
