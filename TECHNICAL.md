# Stella Morse 2.0 technical report

[中文](TECHNICAL_zh.md) · [Phase 1 (v1.0.1) Spec](TECHNICAL_v1.md) · [Per-trial edit counts](paired_counts.csv) · [Recompute results](recheck_counts.py)

The clearest improvement over v1.0.1 is on weak keyed signals with odd harmonics. On matched development mixtures at the nominal carrier, character error rate (CER) fell from **29.32% to 12.60%**. On pure sine signals, it went from **29.32% to 30.14%**. We therefore report the waveform and the carrier offset alongside each result.

Only the synthetic mixtures have known transcripts. For *breath of stella*, we separate measured key activity, decoder output, and the proposed reading.

## 1. Reproduce the conditional decode

Use your own stereo 44.1 kHz copy of the first track of KSLA-0194, with the original leading silence intact. Run the following Python from the repository root after installing the dependencies. Each segment includes roughly half a second of real lead-in. We supply segment boundaries, carrier and dot length. The latter comes from a fit to interior pulses outside the disputed regions. The CLI estimates grid phase from transitions.

```python
from pathlib import Path
import subprocess, sys

audio = Path("01 breath of stella.flac")
weights = [f"weights/v2_wideband_s{s}.pt" for s in (42, 1024, 2026)]
for name, start, end, fc, ms in [
    ("A", 22.266, 35.500, 1000, 47.083267),
    ("B", 136.837, 161.740, 1000, 47.065257),
    ("C", 216.376, 227.500, 1056, 46.203480),
]:
    subprocess.run([
        sys.executable, "morse_sep_v2.py", "--input", str(audio),
        "--weights", *weights, "--start", str(start), "--end", str(end),
        "--fc", str(fc), "--unit-ms", str(ms), "--out-json", name + ".json"
    ], check=True)
```

The CPU and CUDA runs tested here agreed on the following strings. Different source offsets or numerical environments may change marginal decisions.

**Variable-duration decoding** (`l1_blind_dp`). This search uses the supplied dot length.

```text
A  VEN IF HUMANITY DIES OUT?
B  IND WILL CARRY ON THEIR LOVE AND CREATE TIEE FUTUA EAK
C  HE MACHINES THEY LEFT BEH
```

**Free-boundary grid decoding** (`flex_grid_dp`). This search allows blank prefixes and suffixes and assumes four cells between letters and eight between words. It uses a Morse alphabet without an English dictionary.

```text
A  VEN IF HUMANITY DIES OUT,
B  IND WILL CARRY ON THEIR LOVE AND CREATE TI E FUTURE.
C  HE MACHINES THEY LEFT BEH
```

The question mark in A marks an unrecognized pattern, `--..-.`. A literal question mark would be `..--..`. The detailed decoder retains the distinction, while the CLI text field loses it.

### Proposed reading

> EVEN IF HUMANITY DIES OUT, THE MACHINES THEY LEFT BEHIND WILL CARRY ON THEIR LOVE AND CREATE THE FUTURE.

This candidate predates the present experiments. It uses the order A → C → B, joins BEH and IND across separate parts of the song, restores initial letters and punctuation, and reads the final TI E as THE. The recording does not contain a continuous gap between BEH and IND. Earlier exploratory work used the proposed letters to identify regions for further study. An earlier scan without the segment hints found A and missed B and C.

## 2. What changed in the recording?

### 2.1 One cell in CARRY

The first R in CARRY spans B105–111, indexed from zero. In binary key states, R is `1011101` and H is `1010101`. Only B108 differs.

![First R in CARRY. Blue dotted line, v1.0.1. Orange dashed line, 8F with high frequencies off. Green solid line, 8F with high frequencies on.](assets/post101_carry.png)

All three paths used 135.00–161.74 s, a 1000 Hz carrier, three seeds, and each version's own overlap processing. Using an origin of 137.337 s and 21.25 cells/s, the center of B108 falls at 142.4429 s. The mean key scores over the central 60% of that cell were **0.434 for v1.0.1, 0.607 for 8F with the high band disabled, and 0.912 for 8F with it enabled**. All three variable-duration decodes contained CARRY. Switching the high band on and off at fixed 8F weights isolates the contribution of that input. A version-to-version comparison also changes training and architecture. Scores are not calibrated letter probabilities.

A separate classical measurement on the original difference channel used a 1001 Hz reference. At B108 the 17th and 19th harmonics exceeded adjacent sidebands by 22.0 and 25.1 dB. At B38 the corresponding values were 30.5 and 31.7 dB. These measurements and the model outputs share one recording.

### 2.2 Disputed cells

The eight readings below are correlated sensitivity checks from archived inference traces. They combine 8E and 8F, two real lead-ins (0.5 and 2.5 s) and two clocks (6R and the later local fit). A hit requires the mean key score around the center of a cell to reach 0.5. This differs from the common-crop experiment above and the CLI's automatic phase estimate.

|Location|Hits|Interpretation|
|---|---:|---|
|A0, initial E|0/8|Earlier low-band measurements support it. Recovery depends on carrier and lead-in.|
|A231–233|8, 0, 0|The last dash appears truncated, also in the shorter game version.|
|B0, B2, IND|8/8 each|The first dot is more fragile, with a minimum of 0.563. Vocal removal may suppress it.|
|B38, WILL|8/8|Minimum 0.939. High-band score above all 180 interior reference blanks.|
|B108, CARRY|8/8|Minimum 0.850. Also above all 180 blanks. A separate +2.5 Hz test still produced CAHRY.|
|B256, LOVE|8/8|Minimum 0.995. Strong model agreement, weaker spectral support.|
|B371, B373, final THE|0, 8|Little support for the first dot. The second is frequency-sensitive.|
|B451, period|0/8|Earlier low-band amplitude exceeded by only 2 of 27 nearby reference blanks. Missed here.|
|C0–2, initial T|0/8 each|Only 0, 0 and 4 of 128 reference blanks reached the measured low-band amplitudes. The models disagree with the acoustic evidence.|

Reference blanks came from the existing candidate. The local fit excluded disputed spans, using robust regression on residual pulse centroids and holding out every fourth interior pulse. Median absolute errors on held-out pulses changed from 6.49 to 7.19 ms for A, 7.24 to 5.73 ms for B, and 7.82 to 5.03 ms for C. Only B38 and B108 jointly met the stability, upper-five-percent physical rank and paired injection criteria of this local check.

### 2.3 Counterfactual checks

**Removing one dot.** In Phase 6A the legacy model saw 300 pairs over 100 background groups. It read IND in 224/300 complete examples and 8/300 after removal of the second dot of I, a paired difference of 72.0 pp [67.0, 77.0]. This tests sensitivity to the second dot. The initial dot needs its own acoustic check.

**Same-track injections.** P1 used 16 eight-second windows outside the target regions in four musical blocks. Local placement used level, stereo correlation, sidebands and percussion. Our criterion required at least 7/8 positive readings, at least one physical measure in the top 5% relative to reference blanks, at least 13/16 hits with at most one false fill on paired injections, and at least 6/8 hits with at most one false fill on the nearest subset. At reference amplitude, 8F classified all 288 positive and 288 negative cells correctly, suggesting an easy condition. With a quarter-amplitude sine and altered stereo ratio, each initial B dot was recovered in only 6/16 cases, while B256 was falsely filled in 4/16. These trials share backgrounds.

**Source separation and editions.** BS-RoFormer vocal removal raised measured amplitude at B108 by about 24%, but routed some of the initial B signal to the vocal stem. The aligned QQ Music version and CD gave identical text. The game edit omits B. We treat these sources as correlated.

### 2.4 The final THE

This is the article in B, `AND CREATE THE FUTURE`. Both L1 runs and L2 in the [W-NETR baseline](tests/expected_stella.json) read THE. The 8F grid decoder gives TI E.

Removing dots three and four of H leaves I and extends the four-cell letter gap to an eight-cell word gap. E stays in place. The disputed centers are at 02:34.819 and 02:34.913. The [cell export example](REPRODUCE.md) gives 8F key scores near 0.039 and 0.580 with 1000 Hz and a half-second lead-in.

THE and TI E occupy equal lengths on this grid. Only B371 and B373 differ. Their scores ranged from 0.037 to 0.039 and 0.580 to 0.864. Independent cell scoring favored `01`, whereas THE requires `11` and TI E requires `00`. Moving the carrier to the local estimate of 999.375 Hz lowered the second score to about 0.40.

A matched comparison using the legacy parameters (1000.53 Hz, 21.25 cells/s, cell-center sampling) puts both model generations and the classical template side by side:

![Four dots of H: matched comparison of v1.0.1, 8F, 8F without HF, and classical DSP](assets/post101_the.png)

|Method|Dot 1|Dot 2|Dot 3 (B371, 02:34.819)|Dot 4 (B373, 02:34.913)|
|---|---:|---:|---:|---:|
|v1.0.1 (cell center)|1.000|0.999|0.335|0.670|
|8F (cell center)|1.000|0.997|0.048|0.550|
|8F without HF (cell center)|1.000|0.998|0.040|0.334|
|Classical template contribution|+0.581|+0.394|−0.324|+0.620|

The legacy fixed-grid decoder accumulates `score − 0.5` per keyed cell, so THE beats TI E only when the two disputed scores sum above 1. The v1.0.1 sum was **1.0047**, winning by a margin of just **+0.0047**; switching from single-frame center sampling to the central 60% cell mean drops the same v1.0.1 trace to 0.9512 and flips it to TI E. In variable-duration decoding, splicing only v1.0.1's frame scores across those two cells into 8F likewise changes 8F's output from TIEE back to THE. The classical template favored THE because Dot 4 (+0.620) outweighed Dot 3 (−0.324), with neither cell triggering the high-band bonus. All three methods show weak support for B371.

We added an extra dot at B371 in two crops with eight phases each. A weak-odd signal at half the interior amplitude reference was detected in 16/16 trials. A sine at quarter amplitude was detected in 0/16. Both waveform and amplitude changed. These probes show sensitivity to an added dot. They leave masking, cancellation and a missing original dot open. We label THE a contextual restoration.

## 3. Matched six-system comparison

We reran six frozen systems on the same S_accept development set. Each of 20 background groups contributed two eight-second windows. The same random two-word string was mixed with weak odd harmonics, strong odd harmonics, a pure sine and a low-pass condition. The carriers were 1000.5 or 1056.4 Hz, the dot length was 47.059 ms, and gaps were 3/7 cells. Fundamental-band SNR was −7 dB in the right channel. The second pass raises the demodulator frequency by 2.5 Hz for every input branch. The audio is identical across offsets.

All systems used the same variable-duration decoder, known dot length and no lexicon. CUDA inference used batches of 32. Inputs matched each model's frontend. 8F used the corrected cached features. 8C used one seed, the others three. 8B applied the mean of three high-frequency residual corrections to the 7BC ensemble. Every 8E and 8F trial transcript matched the previous paired archive. Training budgets differed.

CER divides total Levenshtein edits by total reference characters, including spaces. Each harmonic condition contributes 365 characters for 730 combined. Sine contributes another 365. We resampled whole background groups to preserve pairing.

![Edit counts at nominal carrier and +2.5 Hz. All rows use the same 730 reference characters.](assets/post101_models.png)

|System|Harmonic, 0 Hz|Harmonic, +2.5 Hz|Sine, 0 Hz|Harmonic difference vs v1 at 0 Hz, pp [95% interval]|
|---|---:|---:|---:|---:|
|v1.0.1 W-NETR|214 / 29.32%|213 / 29.18%|29.32%|Reference|
|7BC, synthesis and edge supervision|194 / 26.58%|226 / 30.96%|26.58%|−2.74 [−5.99, +0.27]|
|8B, high-band residual|107 / 14.66%|140 / 19.18%|26.30%|−14.66 [−23.04, −7.64]|
|8C, joint model from scratch|84 / 11.51%|89 / 12.19%|27.67%|−17.81 [−27.27, −9.43]|
|8E, broader training distribution|82 / 11.23%|102 / 13.97%|27.67%|−18.08 [−28.03, −9.40]|
|**8F, packaged weights**|**92 / 12.60%**|**93 / 12.74%**|30.14%|−16.71 [−26.50, −8.20]|

Run `python recheck_counts.py` to recompute these numbers and low-pass results from anonymized counts. Paired percentile bootstrap uses 10,000 draws and seed 88132. The script reproduces aggregate statistics. Recreating all predictions requires the original backgrounds and research checkpoints. S_accept was used in engineering acceptance. Intervals describe variation across these backgrounds, excluding uncertainty from model selection.

### 3.1 What 8F traded off

8E scored better at nominal frequency. Across ±2.5 and ±5 Hz, combined harmonic CER went from 17.98% to 16.88%, a change of −1.10 pp [−2.87, +0.54]. On 320 seconds of unmodified music, nominal-frequency alarms rose from three to four. We count every event above 0.5 for at least 35 ms, merging events within 500 ms.

A separate 360-trial stress test crossed 700/1000/1350 Hz, 35/47.059/68 ms, two waveforms and 20 backgrounds. Known-duration CER changed from 37.76% to 35.32%, difference −2.44 pp [−5.28, +0.23]. The exploratory 35 ms subgroup improved by 5.56 pp, while 68 ms regressed by 0.72 pp. No multiplicity correction was applied.

The historical T pool comprised 38 groups including three MP3 groups. Repeated evaluations informed expansion decisions. The often-quoted 9.50% for 8E belongs to that historical task. There is no fresh external blind test here. Static offsets also differ from time-varying drift. A supplementary within-window sweep yielded 66 versus 71 edits out of 365 characters for 8E and 8F.

## 4. Architecture and training record

![WNetWidebandV2 architecture](arch_diagrams/arch_4_v2_wideband_wnetr.svg)

- **Baseband.** Each eight-second stereo window is resampled to 8 kHz and demodulated to 1,000 complex samples/s. Real and imaginary channels for stereo and residual form a [6,8000] input. Two U-Nets operate on a mid/side/residual transform with widths 32, 64, 96, 128 and 192. Four bridges use multiplicative modulation and concatenated gated linear units. The two raw estimates share the mixture consistency correction equally.
- **Harmonics.** At 44.1 kHz, nine odd orders from 3 to 19 each have five features per frame, covering difference-channel line excess, stereo amplitude ratio, three-frame coherence, bandwidth validity and transient activity. Shared convolutions and masked attention produce a 48-channel sequence. Fusion occurs in the Morse decoder and the joint key/edge trunk. Valid bandwidth alone does not establish a keyed harmonic.
- **Timing.** Frame i is centered at the nearest sample to (i+0.5) × 220.5. A 20 ms Hann window feeds a 4096-point transform. The old integer hop led by about 63 ms at the end of B. Correcting the phase advance with physical frequency and actual sample times moved the coherence of a stable 19 kHz tone from 0.539 to approximately 1. Inputs below 22050 Hz disable the high branch. Other non-native inputs are resampled for it.
- **Outputs.** Each seed has 6,280,059 parameters. The model predicts a four-channel complex baseband target plus 1,600 key and edge logits. The CLI averages seed logits and blends overlapping windows with a two-second hop before the sigmoid. It returns two text fields. Full-rate separated audio is not exported.
- **Data.** The three seeds shared 20,000 eight-second mixes from 1,459 training tracks, excluding the target and its album. Random and confusable characters, 620–1450 Hz, 25–100 ms and −12 to +18 dB were sampled with extra density near the target regime. Roughly 18% had no injection. Training included multiple waveforms, drift, pulse phase resets and musical interference. About 25% used zero demodulation offset, the rest a per-example uniform offset in ±6 Hz shared by both branches. Whole-band dropout was 45%, with additional 20% per-order dropout.
- **Optimization.** AdamW, batch 32, 28 epochs, two warmup epochs, peak learning rate 0.0015 and cosine decay to 0.00003. Loss combined waveform L1 (0.4), multi-resolution STFT magnitude L1 (0.15), key BCE (1) and edge BCE (0.15). S_dev selection used mean harmonic CER plus 0.7 times mean sine CER across 0 and +2.5 Hz, 0.2 times the worst H-to-R false-fill rate and 0.004 times the nominal negative event count. Seeds 42, 1024 and 2026 selected epochs 26, 24 and 26. Seed 42 passed an S_accept gate before the other runs.

## 5. Decoder and classical controls

The grid decoder estimates phase using squared key-score differences and the supplied dot length. It searches A–Z, comma and period by adding clipped log odds for keyed cells. The CLI resamples the low band before cropping, aligns the last window to 5 ms and averages ±0.3 cell around each center. Use `--grid-origin` for a supplied origin and `--cells-csv` for per-cell scores.

P2 used 16 same-track backgrounds with four random word pairs each. Over 576 reference characters per level, variable-duration versus grid decoding yielded 16 versus 7 errors at −9 dB, and 3 versus 1 at −3 dB. The grid has prior knowledge of 4/8 spacing. Forcing A232/233 or B451 off still yielded a comma or period. Legal-code constraints can restore missing elements.

The classical experiment combined the legacy 6 kHz detector with five short windows per cell at full sample rate. At least three harmonics had to exceed their sidebands by 8 dB. Rolling support by about 37% of the sequence served as a timing control. With a shared adaptive scale, baseline / synchronous / shifted edits were 324 / 288 / 327 at −9 dB and 133 / 95 / 164 at −3 dB out of 576. Sine edit totals were unchanged at nominal gain, though the gate can activate. This test supplied the start and total cell count in addition to frequency and timing.

## 6. Reproduction scope

Use the example above for the conditional decode and add `--zero-hf` for a fixed-weight ablation. Use `tests/test_release_v2.py` for basic frontend and model checks, `morse_sep.py` for legacy inference, and `dsp/verify.py` with ffmpeg for legacy DSP. See [the reproduction guide](REPRODUCE.md) for `train/train_v2.py` (index, training, full or partial transfer, resume, offsets, wide tests and high-band ablation) and `dsp/dsp44_fusion.py --benchmark` (per-cell evidence, trial edits and shifted controls).
