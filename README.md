# Stella Morse — 1 kHz Complex-Baseband Cross-Bridge Dual U-Net Separator & Decoder

> **Language**: English | [中文文档 (Chinese)](README_zh.md)  
> **License**: [`MITNC-1.0` (`LicenseRef-MITNC-1.0`)](LICENSE) — source-available custom license (MIT-style terms excluding Anthropic, PBC; not OSI-approved MIT). See [License & Third-Party Notices](#license--third-party-notices).

Standalone release package for extracting narrowband stereo Morse code (CW) embedded inside polyphonic music, outputting both **playable / raw float32 separated Morse & residual accompaniment WAVs** and **5 ms soft keying probabilities** with unified multi-level decoders (L1 soft-duration DP, L2 fixed-clock DP, optional L3 CMUdict lattice).

![W-NETR-Inspired Cross-Bridge Dual U-Net Architecture](architecture.svg)

## Package Contents

* `morse_sep.py` — Standalone inference & separation CLI (CUDA with BF16 fallback & CPU, `weights_only=True`, single model or multi-seed ensemble).
* `morse_decode.py` — Standalone Morse codebook and decoders: Level 1 semi-Markov soft-duration DP (`--decoder dp`, default, matching internal `stage3/soft.py`), Level 1 simple threshold baseline (`--decoder simple`), Level 2 fixed-clock dictionary-free DP, and optional Level 3 CMUdict word lattice (single-segment & C+4-gap+B stitched).
* `eval_public.py` — Public self-contained quantitative evaluator (known/offset-demodulated Hz) computing CER, 1-to-1 dot miss, dash-split, negative frame FP %, negative events/window, right-channel complex baseband SI-SDR, and the exact model selection score.
* `weights/` — Default 3-seed **W-NETR-inspired Cross-Bridge Dual U-Net + BiGRU (`wnetr`, 7.27M params each)** checkpoints (`wnetr_s42.pt`, `wnetr_s1024.pt`, `wnetr_s2026.pt`) + optional unbridged **`ParallelDualUNet` (`parallel`, 7.23M params each)** baseline checkpoints (`parallel_s42.pt`, `parallel_s1024.pt`, `parallel_s2026.pt`) + `SHA256SUMS.txt`.
* `dsp/` — Traditional DSP baseline scripts (`scan.py`, `verify.py`, `analysis.py`, `dp.py`, `lexicon.py`, `base.py`, `codebook.py`).
* `train/` — Self-contained from-scratch synthesis, training, hard-negative mining, fine-tuning (`--init-weights`, `--freeze-encoder`), and exact-resume (`--resume last.pt`) pipeline (`build_index.py`, `synth_and_train.py`, `mine_hard_neg.py`).
* `tests/` — Executable regression suite (`test_release.py`, `expected_stella.json`) with a public synthetic fixture (no copyrighted audio required) and optional real-audio check.
* [`TECHNICAL.md`](TECHNICAL.md) / [`TECHNICAL_zh.md`](TECHNICAL_zh.md) — Full technical specification, paired regression benchmarks, audio-to-text & L1/L2/L3 decoding walkthrough, generalization bounds, and fine-tuning / mono adaptation guide.
* `assets/` — Publishable diagnostic and separation figures (`timing.png`, `phase0_contested_spots.png`, `contested_spots_sep.png`).
* `LICENSE` — Full official `MITNC-1.0` text.

## Installation

```bash
pip install -r requirements.txt
# Optional: enable Level 3 CMUdict lexicon lattice (and dsp/lexicon.py word ranking)
pip install cmudict==1.1.3
```

## Quickstart (Inference & Verification)

### 1. Reproduce *breath of stella* (3-Seed `wnetr` Ensemble or Optional `parallel` Baseline)

Provide your own legal stereo FLAC/WAV copy of **Key Sounds Label — *Stella of The End (終のステラ) Original Soundtrack* (`KSLA-0194`)**, Track 1 (`01 breath of stella`, 44.1 kHz / 16-bit stereo):

* **Reference CD / EAC disc identifiers** (official 30-track CD, AccurateRip-verified):
  * Track 1 TOC: Start `0:00.00`, Length **`3:55.35`** (Sectors `0–17659`)
  * EAC Copy CRC: **`9545D3A8`** · AccurateRip v2 ID: **`[E0A06BE6]`** (confidence 6) · Peak Level: `96.4%`
  * *(Different masterings or digital releases may have small time offsets relative to the `--preset stella` timestamps.)*

**Linux / macOS (bash):**
```bash
# Default: 3-seed W-NETR-inspired Cross-Bridge ensemble
python morse_sep.py "/path/to/01 breath of stella.flac" \
  --weights weights/wnetr_s42.pt weights/wnetr_s1024.pt weights/wnetr_s2026.pt \
  --preset stella --out stella_out_wnetr_ens3

# Optional baseline: 3-seed unbridged Parallel Dual U-Net ensemble
python morse_sep.py "/path/to/01 breath of stella.flac" \
  --weights weights/parallel_s42.pt weights/parallel_s1024.pt weights/parallel_s2026.pt \
  --preset stella --out stella_out_parallel_ens3
```

**Windows (PowerShell):**
```powershell
python morse_sep.py "C:\path\to\01 breath of stella.flac" `
  --weights weights\wnetr_s42.pt weights\wnetr_s1024.pt weights\wnetr_s2026.pt `
  --preset stella --out stella_out_wnetr_ens3
```

* **Outputs per segment** (`A`, `B`, `C`, all 8 kHz band-limited):
  * `seg*_morse_extracted_raw_f32_8k.wav` — Raw physical-scale separated stereo Morse (IEEE float32, unscaled).
  * `seg*_morse_extracted_8k.wav` — Playable separated stereo Morse scaled by `0.9 / orig_peak` (exact factor logged in `seg*_meta.json`).
  * `seg*_morse_R_normalized_8k.wav` — Playable normalized mono R-channel Morse (`0.85 / max(|R|)`) for ear verification.
  * `seg*_accompaniment_residual_8k.wav` — Original 8 kHz minus separated Morse, scaled by `0.9 / orig_peak`.
  * `seg*_prob_5ms.npy`, `seg*_cells.csv`, `seg*_meta.json`, and `summary.json` (full provenance, unknown-code raw dot/dash patterns, and L1/L2/L3 raw texts).
* **Reference outputs (`wnetr_ens3`, `--decoder dp`, `bias=-0.5`)**:
  * Seg A: L1 `EVEN IF HUMANITY DIES OUT?` | L2 `EVEN IF HUMANITY DIES OUT,` | L3 `EVEN IF HUMANITY DIES OUT,`
  * Seg B: L1 `IND WILL CARRY ON THEIR LOVE AND CREATE THE FUTUREAK` (CUDA `bfloat16`) / `IND WILL CAHRY ON THEIR LOVE AND CREATE THE FUTUREAK` (CPU `float32`; 1-char borderline difference at cell 108 due to ~0.008 float32 vs bf16 probability delta) | L2 `IND WIR D CAHRY ON THEIR LOVE AND CREATE THE FUTURE.` | L3 `[IND] WILL CARRY ON THEIR LOVE AND CREATE THE FUTURE.`
  * Seg C: L1 `HE MACUINES THEY LEFT BEH` | L2 `IHE MACHINES THEY LEFT BEH` | L3 `THE MACHINES THEY LEFT [BEH]`
  * Stitched L3 (`C + 4 assumed blank cells + B`, requires CMUdict): `THE MACHINES THEY LEFT BEHIND WILL CARRY ON THEIR LOVE AND CREATE THE FUTURE.`
  * If CMUdict is not installed, Level 1 and Level 2 run normally and Level 3 prints an explicit `[SKIPPED]` notice. Pass `--cmudict path/to/cmudict-1.1.3-py3-none-any.whl` (or `cmudict.dict`) to load from a local file.

### 2. Run Executable Regression Tests

```bash
# Public synthetic fixture only (no copyrighted audio required)
python tests/test_release.py --device cpu

# Full regression including your own copy of 01 breath of stella.flac
python tests/test_release.py --stella-audio "/path/to/01 breath of stella.flac" --device cuda
```

### 3. General Stereo Audio (Custom Song / Carrier Hz)

```bash
python morse_sep.py "/path/to/any_stereo_track.flac" \
  --weights weights/wnetr_s42.pt weights/wnetr_s1024.pt weights/wnetr_s2026.pt \
  --start 10.0 --end 30.0 --hz 1000.0 --out custom_out
```

* Add `--swap-lr` if the Morse signal is louder on the **Left** channel.
* Add `--device cpu` to run without a GPU, or pass a single weight (`--weights weights/wnetr_s42.pt`) for 3× faster inference.
* Add `--decoder simple` to compare the legacy binary threshold segmenter against the default semi-Markov soft-duration DP (`--decoder dp`).

### 4. Traditional DSP Baseline

Requires `ffmpeg` on `PATH` and `matplotlib` (in `requirements.txt`). Set `STELLA` to your FLAC path; optionally set `CMUDICT_PATH` (or `pip install cmudict==1.1.3`) for word ranking (otherwise `lexicon.py` prints a notice and skips word ranking):

```bash
export STELLA="/path/to/01 breath of stella.flac"   # PowerShell: $env:STELLA = "..."
cd dsp
python scan.py
python verify.py
```

### 5. From-Scratch Training, Public Evaluation & Fine-Tuning (Bring Your Own Music Library)

This pipeline supports reproducing the same training methodology on any stereo music library; exact quantitative scores depend on the user's background music library and corpus.

```bash
cd train
# 1. Index your stereo music library (--exclude matches relative paths inside the music folder)
python build_index.py "/path/to/your_music_dir" --out index.json --exclude "stella|ksla-0194"

# 2. (Optional) Mine hard pure-music negatives from split=0
python mine_hard_neg.py --index index.json --weights ../weights/wnetr_s42.pt --out hard_neg.jsonl

# 3. Train 3 seeds sharing ONE fixed dataset (--data-seed fixed, --seed varies)
python synth_and_train.py --index index.json --data-dir data_bb --out-dir runs/wnetr_s42 \
  --arch wnetr --corpus "/path/to/local_txt_dir" --hard-neg hard_neg.jsonl \
  --n-train 25000 --n-val 1500 --n-test 1500 --data-seed 51000000 --seed 42 --epochs 22 --batch 32

# 4. Evaluate on your held-out test split (known/offset-demodulated Hz)
python ../eval_public.py --weights runs/wnetr_s42/best.pt --data-dir data_bb --split test

# 5. Warm-start fine-tuning on a new domain (freeze encoder optional)
python synth_and_train.py --index index.json --data-dir data_new --out-dir runs/ft_s42 \
  --init-weights ../weights/wnetr_s42.pt --freeze-encoder --lr 2e-4 --epochs 8 \
  --hz-range 700 1300 --dot-range 0.030 0.080

# 6. Exact checkpoint resume from local last.pt (must match original dataset args & total --epochs)
python synth_and_train.py --index index.json --data-dir data_bb --out-dir runs/wnetr_s42 \
  --arch wnetr --corpus "/path/to/local_txt_dir" --hard-neg hard_neg.jsonl \
  --n-train 25000 --n-val 1500 --n-test 1500 --data-seed 51000000 --seed 42 \
  --resume runs/wnetr_s42/last.pt --epochs 22 --batch 32

# 7. Continued / extended training with a fresh cosine LR schedule (from best.pt)
python synth_and_train.py --index index.json --data-dir data_bb --out-dir runs/wnetr_s42_ext \
  --arch wnetr --corpus "/path/to/local_txt_dir" --hard-neg hard_neg.jsonl \
  --n-train 25000 --n-val 1500 --n-test 1500 --data-seed 51000000 --seed 42 \
  --init-weights runs/wnetr_s42/best.pt --lr 3e-4 --epochs 6 --batch 32
```

## Reproducibility Scope

| Reproducibility Target | Status |
| :--- | :--- |
| Reproduce final *breath of stella* decoding with released weights & your own FLAC | **Complete** (L1/L2/L3 outputs + `tests/test_release.py`) |
| Reproduce traditional DSP baseline with your own FLAC | **Complete** (`dsp/scan.py`, `dsp/verify.py`) |
| Train, evaluate, and fine-tune on your own stereo music library | **Complete pipeline provided** (quantitative scores depend on your library/corpus) |
| Exactly reproduce historical private-library benchmark numbers in `TECHNICAL.md` | **Bounded** by private music library & internal Stage 3 blind Hz estimator |

## Prior Community Work & Tagline Distinction

* **カデミ (`@Cadimina_`, 2022-10-02)**: Early Japanese community post archived on [BLANK COIN (*終のステラ* impressions p.9)](https://blankcoin.com/?p=10144&page=9) transcribed the OP outro Morse as `THEMACHINES` (`- .... . -- .- -.-. .... .. -. . ...`), matching the first 11 letters of our Segment C (`216.876 s+`).
* **京美同 event note (2023-01-27)**: Mentioned the outro Morse code in [kuvnlovers.hatenablog.com](https://kuvnlovers.hatenablog.com/entry/2023/01/27/192542) without a full transcription.
* **Official/promotional English tagline vs. recorded Morse**: Promotional materials (and e.g. Bilibili `BV1sN411U79g`) use *"Even if humanity dies, the machines we have created will inherit our love and create the future."* Acoustic cell-length and letter measurements on the OST recording show distinct wording (`DIES OUT` vs `DIES`, `THEY` vs `WE`, `CARRY ON THEIR` vs `INHERIT OUR`). No complete public 3-segment dot-dash decoding or official staff confirmation was found in public search results (unindexed social media replies may still exist).

## Release Integrity & Digital Signatures (CAdES-B-LT)

Both the weights manifest ([`weights/SHA256SUMS.txt`](weights/SHA256SUMS.txt)) and the full release manifest ([`RELEASE_SHA256SUMS.txt`](RELEASE_SHA256SUMS.txt)) are signed with detached **CAdES-B-LT** signatures (`.p7s` + `.sig.json`) using `RaruseReiji`'s personal `code-signer` PKI identity with RFC 3161 trusted timestamps.

* **Public PKI & Root CA**: [`https://rarusereiji.org/pki/`](https://rarusereiji.org/pki/) (Root CA SHA-256: `5E:4F:16:C2:7C:3A:25:BF:5F:79:8A:CB:87:BB:35:6D:79:2A:F1:1D:20:98:2E:13:8F:00:2C:2E:F1:46:86:17`)
* **Verifier & instructions**: [`https://blog.rarusereiji.org/article/8`](https://blog.rarusereiji.org/article/8)
* **Independent OpenSSL + SHA-256 check** (after downloading `root-ca.pem` and confirming its SHA-256 fingerprint):
  ```bash
  openssl cms -verify -binary -inform DER -in RELEASE_SHA256SUMS.txt.p7s -content RELEASE_SHA256SUMS.txt -CAfile root-ca.pem -purpose any -out /dev/null
  sha256sum -c RELEASE_SHA256SUMS.txt
  ```

## License & Third-Party Notices

* **Own code, model weights, figures, and documentation**: `Copyright (c) 2026 RaruseReiji`, licensed under **MIT + NO CLAUDE License (`MITNC-1.0`, SPDX: `LicenseRef-MITNC-1.0`)**, full text in [`LICENSE`](LICENSE) (upstream source: `the-shop/mitnc` commit `5230ebdd3ca877695d18482a0c079fd1074df595`). Note that `MITNC-1.0` is a source-available license, not OSI-approved MIT.
* **Third-party libraries**: PyTorch, NumPy, SciPy, soundfile, pandas, Matplotlib, Numba, and FFmpeg remain under their respective licenses.
* **CMUdict (`cmudict-1.1.3`)**: Optional external pronunciation dictionary, not bundled; install separately under its BSD-2-Clause license.
* **Audio recordings**: No copyrighted music tracks or audio clips are included in this package; users must supply their own legally obtained audio.
