# 8F · Reproduction / 复现

Run from the repository root with Python 3.11. Supply your own music. Use a new output directory per experiment. 训练与评估默认优先使用 CUDA，可加 `--device cpu`。

## 1. Checks / 自检

```sh
python -m pip install -r requirements.txt
python tests/test_release.py --device cpu
python tests/test_release_v2.py
python tests/test_pipeline.py cpu
python recheck_counts.py
```

The smoke test uses temporary stereo noise. 统计复算读取匿名逐句计数，自检无需曲库。

## 2. Original track / 原曲

See [English](TECHNICAL.md) or [中文](TECHNICAL_zh.md) §1 for all three segments. 下面给出 B 段的逐格复核，保留 CD 版片头静音。第零格起点为绝对秒数。省略 `--grid-origin` 则自动估相。

```sh
python morse_sep_v2.py --input "01 breath of stella.flac" --weights weights/v2_wideband_s42.pt weights/v2_wideband_s1024.pt weights/v2_wideband_s2026.pt --start 136.837 --end 161.740 --fc 1000 --unit-ms 47.065257 --grid-origin 137.334497499 --cells-csv B.csv --out-json B.json
python tests/test_release.py --stella-audio "01 breath of stella.flac" --device cpu
```

Use stereo input, 620–1450 Hz, 25–100 ms per dot. `--swap-lr` swaps channels. B.csv 的 371 和 373 为 H 的后两点，分数表示键控强度。

## 3. Train / 训练与微调

Use one directory per album, lossless stereo ≥44.1 kHz and ≥16 s per track. Keep related recordings together and exclude the target. 验证和评估各抽 20 个目录，其余训练。最少 41 个目录，小试可用 3 个目录加 `--groups 1`。索引含本地路径，请私存。

```sh
python train/train_v2.py index --music-root "my_music" --groups 20 --index runs/tracks.csv
```
```sh
python train/train_v2.py train --index runs/tracks.csv --out runs/full --seeds 42 1024 2026 --samples 20000 --epochs 28 --batch 32 --workers 4
python train/train_v2.py train --index runs/tracks.csv --out runs/adapt --init weights/v2_wideband_s42.pt --seeds 42 --epochs 8 --samples 2000 --batch 8 --lr 0.00015
```

The first training run starts from scratch. The second adapts seed 42. Add `--heads-only` to train just the key/edge trunk and heads. Use your own 8F checkpoint with `--init`. For ensemble transfer adapt each seed separately.

两万条固定样本占约 6.14 GB 内存，三种子共用。可调低 `--samples`、`--workers` 和 `--batch`。原命令追加 `--resume` 从最近验证轮继续。按报告第 4 节的验证分数选取 v2_wideband_s*.pt。公开脚本直接训练所列种子。更换曲库后，权重及指标会随之改变。

## 4. Evaluate / 评估

```sh
python train/train_v2.py eval --index runs/tracks.csv --out runs/reference --weights weights/v2_wideband_s42.pt weights/v2_wideband_s1024.pt weights/v2_wideband_s2026.pt
python train/train_v2.py eval --index runs/tracks.csv --out runs/trained --weights runs/full/v2_wideband_s42.pt runs/full/v2_wideband_s1024.pt runs/full/v2_wideband_s2026.pt --offsets 0 2.5
```

Compare on the same index. Substitute a single adapted weight for single-seed comparisons. Use `--zero-hf` for ablation or `--split wide --offsets 0` for the 360-trial stress test. 默认每档包含 160 条随机文本、80 条 R/H、40 条 IND/END 和 40 个无注入窗。metrics.json 为汇总，trials_*.csv 为逐条结果。cer_weak_harm 合并强弱奇次，误报按事件计数。

## 5. Classical fusion / 传统 DSP

Install ffmpeg on PATH. Use the full 44.1 kHz stereo CD track.

```sh
python dsp/dsp44_fusion.py --input "01 breath of stella.flac" --out runs/dsp --benchmark
python tests/check_dsp44.py runs/dsp
```

Omit `--benchmark` to skip injections. For another signal replace it with `--grid START RATE HZ PAN AMP CELLS` (seconds, cells/s, carrier, left leakage, amplitude, cell count).

dsp_ost.csv 和 dsp_cells.csv 给出整段解码与逐格证据。dsp_trials.csv 和 dsp_neg.csv 记录注入与背景。low、full、shift 依次为基线、同步和错位对照，默认取低频幅度第 75 百分位作标尺。fixed_ 为固定幅度，hf2 为双倍加分。逐句 *_ed 求和后与报告第 5 节比较。
