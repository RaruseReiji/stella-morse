# Stella Morse — 1 kHz 复基带跨分支双 U-Net 摩尔斯电码分离与解码工具包

> **语言 / Language**: [English](README.md) | 中文文档  
> **许可协议**：[`MITNC-1.0`（`LicenseRef-MITNC-1.0`）](LICENSE) — 源码可用自定义协议（类 MIT 条款但排除 Anthropic, PBC；非 OSI 认证的普通 MIT）。详见[许可协议与第三方声明](#许可协议与第三方声明)。

本项目提供独立、可复现的立体声音乐内嵌窄带摩尔斯电码（CW）分离与解码工具包，可同时输出**原始物理量纲 float32 / 可试听归一化纯电码与残余伴奏 WAV** 以及 **5 ms 软键控概率曲线**，并内置与内部实验完全一致的三级解码器（L1 半马尔可夫软时长 DP、L2 固定时钟无词典 DP、可选 L3 CMUdict 词典格搜索）。

![受 W-NETR 启发的跨分支双 U-Net + BiGRU 架构图](architecture.svg)

## 发布包目录说明

* `morse_sep.py` — 独立推理与分离 CLI（支持 CUDA 自动 BF16 回退与 CPU、默认 `weights_only=True` 安全载入、单权重或多种子集成）。
* `morse_decode.py` — 独立摩尔斯码表与多级解码器：L1 半马尔可夫软时长 DP（`--decoder dp`，默认，与内部 `stage3/soft.py` 逐项一致）、L1 简单阈值切段对照（`--decoder simple`）、L2 固定时钟无词典 DP，以及可选 L3 CMUdict 单段与 `C + 4 格假设空白 + B` 拼接词典格搜索。
* `eval_public.py` — 公开独立的定量评估器（已知/带偏解调载频），计算无词典 CER、一对一短点漏检、断划率、纯音乐静音帧误亮率（%）、每窗事件数、右侧复基带 SI-SDR 及与内部一致的综合选模分。
* `weights/` — 默认 3 种子 **受 W-NETR 启发的跨分支双 U-Net + BiGRU（代码名 `wnetr`，每模型 7.27M 参数）** 权重文件（`wnetr_s42.pt`、`wnetr_s1024.pt`、`wnetr_s2026.pt`）+ 可选无桥对照 **`ParallelDualUNet`（代码名 `parallel`，每模型 7.23M 参数）** 权重文件（`parallel_s42.pt`、`parallel_s1024.pt`、`parallel_s2026.pt`）与 `SHA256SUMS.txt`。
* `dsp/` — 原始传统数字信号处理基线脚本（`scan.py`、`verify.py`、`analysis.py`、`dp.py`、`lexicon.py`、`base.py`、`codebook.py`）。
* `train/` — 完整可复现的从零合成、训练、困难负例挖掘、迁移微调（`--init-weights`、`--freeze-encoder`）与精确断点续训（`--resume last.pt`）管线（`build_index.py`、`synth_and_train.py`、`mine_hard_neg.py`）。
* `tests/` — 可执行回归测试（`test_release.py`、`expected_stella.json`），内置无版权依赖的公开合成夹具及可选原曲复核。
* [`TECHNICAL_zh.md`](TECHNICAL_zh.md) / [`TECHNICAL.md`](TECHNICAL.md) — 完整技术规范（复基带前端、架构细节、**从分离音频到文本及 L1/L2/L3 解码层级详解**、配对回归基准、泛化边界与微调/单声道适配说明）。
* `assets/` — 可公开的诊断与分离对比图（`timing.png`、`phase0_contested_spots.png`、`contested_spots_sep.png`）。
* `LICENSE` — `MITNC-1.0` 官方完整协议原文。

## 环境安装

```bash
pip install -r requirements.txt
# 可选：启用 Level 3 英语词典格搜索（及 dsp/lexicon.py 词排名）
pip install cmudict==1.1.3
```

## 快速上手（推理与复现）

### 1. 复现《breath of stella》三段电码（默认 3 种子 `wnetr` 集成或无桥 `parallel` 对照）

请自行提供合法获取的 **Key Sounds Label — 《星之终途》（《終のステラ》）Original Soundtrack（编号 `KSLA-0194`）** 第一轨立体声无损音频（`01 breath of stella`，44.1 kHz / 16-bit 立体声）：

* **官方 CD / EAC 原盘校验标识**（30 轨官方 Audio CD，经 AccurateRip v2 校验）：
  * Track 1 TOC：起始 `0:00.00`，时长 **`3:55.35`**（扇区 `0–17659`）
  * EAC 复制 CRC：**`9545D3A8`** · AccurateRip v2 ID：**`[E0A06BE6]`**（置信度 6）· 峰值电平：`96.4%`
  * *（注：不同母带或数字发行版相对 `--preset stella` 时间戳可能存在微小偏移。）*

**Linux / macOS（bash）：**
```bash
# 默认：3 种子受 W-NETR 启发的跨分支双 U-Net 集成
python morse_sep.py "/path/to/01 breath of stella.flac" \
  --weights weights/wnetr_s42.pt weights/wnetr_s1024.pt weights/wnetr_s2026.pt \
  --preset stella --out stella_out_wnetr_ens3

# 可选对照：3 种子无桥并行双 U-Net 集成
python morse_sep.py "/path/to/01 breath of stella.flac" \
  --weights weights/parallel_s42.pt weights/parallel_s1024.pt weights/parallel_s2026.pt \
  --preset stella --out stella_out_parallel_ens3
```

**Windows（PowerShell）：**
```powershell
python morse_sep.py "C:\path\to\01 breath of stella.flac" `
  --weights weights\wnetr_s42.pt weights\wnetr_s1024.pt weights\wnetr_s2026.pt `
  --preset stella --out stella_out_wnetr_ens3
```

* **每段输出文件**（`A`、`B`、`C`，均为 8 kHz 带限音频）：
  * `seg*_morse_extracted_raw_f32_8k.wav` — 原始物理量纲分离立体声纯电码（IEEE float32，未做峰值缩放）。
  * `seg*_morse_extracted_8k.wav` — 按 `0.9 / orig_peak` 缩放的可试听立体声纯电码（实际缩放系数记于 `seg*_meta.json`）。
  * `seg*_morse_R_normalized_8k.wav` — 按 `0.85 / max(|R|)` 归一化的右声道单声道纯电码，便于人耳核听。
  * `seg*_accompaniment_residual_8k.wav` — 原始 8 kHz 音频减去分离电码，按 `0.9 / orig_peak` 缩放的可试听残余伴奏。
  * `seg*_prob_5ms.npy`、`seg*_cells.csv`、`seg*_meta.json` 与 `summary.json`（完整溯源信息、未知点划原始码与 L1/L2/L3 原始文本）。
* **实测参考输出（`wnetr_ens3`，`--decoder dp`，`bias=-0.5`）**：
  * A 段：L1 `EVEN IF HUMANITY DIES OUT?` | L2 `EVEN IF HUMANITY DIES OUT,` | L3 `EVEN IF HUMANITY DIES OUT,`
  * B 段：L1 `IND WILL CARRY ON THEIR LOVE AND CREATE THE FUTUREAK`（CUDA `bfloat16`）/ `IND WILL CAHRY ON THEIR LOVE AND CREATE THE FUTUREAK`（CPU `float32`，因跨设备约 0.008 概率差异在边界第 108 格差 1 字母，原样保留不后处理） | L2 `IND WIR D CAHRY ON THEIR LOVE AND CREATE THE FUTURE.` | L3 `[IND] WILL CARRY ON THEIR LOVE AND CREATE THE FUTURE.`
  * C 段：L1 `HE MACUINES THEY LEFT BEH` | L2 `IHE MACHINES THEY LEFT BEH` | L3 `THE MACHINES THEY LEFT [BEH]`
  * L3 跨段拼接（`C + 4 格假设空白 + B`，需 CMUdict）：`THE MACHINES THEY LEFT BEHIND WILL CARRY ON THEIR LOVE AND CREATE THE FUTURE.`
  * 缺少 CMUdict 时，Level 1 与 Level 2 正常运行，Level 3 明确打印跳过提示；也可通过 `--cmudict path/to/cmudict-1.1.3-py3-none-any.whl`（或 `cmudict.dict`）指定本地词典。

### 2. 运行可执行回归测试

```bash
# 仅跑公开合成夹具（无需任何受版权保护的音频）
python tests/test_release.py --device cpu

# 完整回归（含自备 01 breath of stella.flac 真实推理比对）
python tests/test_release.py --stella-audio "/path/to/01 breath of stella.flac" --device cuda
```

### 3. 泛化推理：任意立体声音乐 / 任意载波频率

```bash
python morse_sep.py "/path/to/any_stereo_track.flac" \
  --weights weights/wnetr_s42.pt weights/wnetr_s1024.pt weights/wnetr_s2026.pt \
  --start 10.0 --end 30.0 --hz 1000.0 --out custom_out
```

* 目标电码位于**左声道**时加 `--swap-lr`；无 GPU 时加 `--device cpu`；仅传 1 份权重可提速 3 倍。
* 加 `--decoder simple` 可显式对照旧版二值阈值切段器与默认软时长 DP（`--decoder dp`）。

### 4. 运行传统数字信号处理基线

需要 `PATH` 中有 `ffmpeg` 并安装 `matplotlib`（见 `requirements.txt`）。通过环境变量 `STELLA` 指定 FLAC 路径；可选设置 `CMUDICT_PATH`（或安装 `cmudict==1.1.3`）以启用词排名（缺失时 `lexicon.py` 会明确提示跳过）：

```bash
export STELLA="/path/to/01 breath of stella.flac"   # PowerShell: $env:STELLA = "..."
cd dsp
python scan.py
python verify.py
```

### 5. 自有曲库从零训练、公开评估与迁移微调

本管线支持用读者自有立体声曲库按相同方法从零训练或微调；最终定量表现取决于用户曲库与语料分布。

```bash
cd train
# 1. 为自有立体声曲库建索引（--exclude 仅匹配曲库目录内的相对路径）
python build_index.py "/path/to/your_music_dir" --out index.json --exclude "stella|ksla-0194"

# 2. （可选）从 split=0 挖掘困难纯音乐负例
python mine_hard_neg.py --index index.json --weights ../weights/wnetr_s42.pt --out hard_neg.jsonl

# 3. 固定数据种子 --data-seed，换 3 个模型种子 --seed 训练集成
python synth_and_train.py --index index.json --data-dir data_bb --out-dir runs/wnetr_s42 \
  --arch wnetr --corpus "/path/to/local_txt_dir" --hard-neg hard_neg.jsonl \
  --n-train 25000 --n-val 1500 --n-test 1500 --data-seed 51000000 --seed 42 --epochs 22 --batch 32

# 4. 在独立 test 分区上做公开定量评估（已知/带偏解调载频）
python ../eval_public.py --weights runs/wnetr_s42/best.pt --data-dir data_bb --split test

# 5. 预训练权重热启动微调（可选冻结编码器 + 自定义域参数）
python synth_and_train.py --index index.json --data-dir data_new --out-dir runs/ft_s42 \
  --init-weights ../weights/wnetr_s42.pt --freeze-encoder --lr 2e-4 --epochs 8 \
  --hz-range 700 1300 --dot-range 0.030 0.080

# 6. 从本地 last.pt 精确断点续训（保持与首次训练完全一致的数据参数与总轮数 --epochs）
python synth_and_train.py --index index.json --data-dir data_bb --out-dir runs/wnetr_s42 \
  --arch wnetr --corpus "/path/to/local_txt_dir" --hard-neg hard_neg.jsonl \
  --n-train 25000 --n-val 1500 --n-test 1500 --data-seed 51000000 --seed 42 \
  --resume runs/wnetr_s42/last.pt --epochs 22 --batch 32

# 7. 追加训练：从已有权重出发，显式指定新的学习率与余弦退火轮数继续优化
python synth_and_train.py --index index.json --data-dir data_bb --out-dir runs/wnetr_s42_ext \
  --arch wnetr --corpus "/path/to/local_txt_dir" --hard-neg hard_neg.jsonl \
  --n-train 25000 --n-val 1500 --n-test 1500 --data-seed 51000000 --seed 42 \
  --init-weights runs/wnetr_s42/best.pt --lr 3e-4 --epochs 6 --batch 32
```

## 复现边界

| 复现目标 | 当前实现程度 |
| :--- | :--- |
| 使用公开权重和自备原曲复现最终解码 | **完整**（L1/L2/L3 输出与 `tests/test_release.py` 回归测试） |
| 使用自备原曲复现传统声学分析基线 | **完整**（`dsp/scan.py`、`dsp/verify.py`） |
| 使用自有曲库训练、评估与迁移微调 | **已提供完整管线**（定量结果随用户曲库与语料分布而异） |
| 精确复现技术报告中的历史私人曲库测试集数值 | **受限于**私人曲库无法公开及内部 Stage 3 盲估频模型 |

## 社区先期破译记录与宣传文案区分

* **カデミ（`@Cadimina_`，2022 年 10 月 2 日）**：收录于 [BLANK COIN《終のステラ》感想汇编第 9 页](https://blankcoin.com/?p=10144&page=9)的早期日文社区记录，将 OP 尾奏电码破译为 `THEMACHINES`（`- .... . -- .- -.-. .... .. -. . ...`），与本工作 C 段 `216.876 s` 起的前 11 个字母完全一致。
* **京美同活动笔记（2023 年 1 月 27 日）**：在 [kuvnlovers.hatenablog.com](https://kuvnlovers.hatenablog.com/entry/2023/01/27/192542) 中提及片尾存在摩尔斯电码，未附完整破译。
* **官方宣传英文文案与录音电码的区别**：作品宣传物料（及如 B 站自制谱面视频 `BV1sN411U79g` 简介）常使用 *"Even if humanity dies, the machines we have created will inherit our love and create the future."*；而本曲 OST 录音的逐格时长与字母测量指向不同措辞（`DIES OUT` vs `DIES`、`THEY` vs `WE`、`CARRY ON THEIR` vs `INHERIT OUR`）。公开检索中暂未发现覆盖三段（A/B/C）的完整点划破译记录或官方确认（搜索引擎未收录的社交媒体回复不排除另有记录）。

## 发布完整性与个人数字签名（CAdES-B-LT）

本仓库的权重校验清单（[`weights/SHA256SUMS.txt`](weights/SHA256SUMS.txt)）与全仓校验清单（[`RELEASE_SHA256SUMS.txt`](RELEASE_SHA256SUMS.txt)）均使用 `RaruseReiji` 个人 PKI 的 `code-signer` 身份进行 **CAdES-B-LT** 外签（`.p7s` + `.sig.json`，内嵌 RFC 3161 可信时间戳与 CRL 材料）。

* **公开 PKI 与根证书**：[`https://rarusereiji.org/pki/`](https://rarusereiji.org/pki/)（Root CA SHA-256 指纹：`5E:4F:16:C2:7C:3A:25:BF:5F:79:8A:CB:87:BB:35:6D:79:2A:F1:1D:20:98:2E:13:8F:00:2C:2E:F1:46:86:17`）
* **单文件验证器与验签说明**：[`https://blog.rarusereiji.org/article/8`](https://blog.rarusereiji.org/article/8)
* **使用 OpenSSL + SHA-256 独立验证**（下载 `root-ca.pem` 并独立核对 SHA-256 指纹后执行）：
  ```bash
  openssl cms -verify -binary -inform DER -in RELEASE_SHA256SUMS.txt.p7s -content RELEASE_SHA256SUMS.txt -CAfile root-ca.pem -purpose any -out /dev/null
  sha256sum -c RELEASE_SHA256SUMS.txt
  ```

## 许可协议与第三方声明

* **自有代码、模型权重、插图与文档**：`Copyright (c) 2026 RaruseReiji`，采用 **MIT + NO CLAUDE 协议（`MITNC-1.0`，SPDX：`LicenseRef-MITNC-1.0`）**，完整条文见 [`LICENSE`](LICENSE)（取自上游 `the-shop/mitnc` 提交 `5230ebdd3ca877695d18482a0c079fd1074df595`）。`MITNC-1.0` 属于源码可用自定义协议，非 OSI 认证的普通 MIT。
* **第三方依赖**：PyTorch、NumPy、SciPy、soundfile、pandas、Matplotlib、Numba、FFmpeg 等均归属各自原协议。
* **CMUdict（`cmudict-1.1.3`）**：可选外部发音词典，未随包分发，用户按其 BSD-2-Clause 协议另行获取。
* **音频素材**：本发布包不包含任何受版权保护的音乐文件或试听片段，用户须自行提供合法音源。
