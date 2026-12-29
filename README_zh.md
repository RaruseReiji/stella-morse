# Stella Morse — 立体声音乐内嵌摩尔斯电码分离与全频带多谐波解码工具包（v2.0 + v1.0.1）

> **语言 / Language**: [English](README.md) | 中文文档  
> **技术报告**：[第二阶段（v2.0 全频带与声学复核报告）](TECHNICAL_zh.md) · [第一阶段（v1.0.1 复基带基础技术规范）](TECHNICAL_v1_zh.md) · [v2.0 训练与复现指南](REPRODUCE.md)  
> **完整博客全文**：[GitHub 图文阅读版（`blog/README.md`）](blog/README.md) · [博客原文](https://blog.rarusereiji.org/article/10) · [CAdES-B-LT 签署原档（`blog/BLOG_RELEASE.md`）](blog/BLOG_RELEASE.md)  
> **许可协议**：[`MITNC-1.1`（`LicenseRef-MITNC-1.1`）](LICENSE) — MIT + No Capture 源码可用自定义协议（非 OSI 认证的普通 MIT）。详见[许可协议与第三方声明](#许可协议与第三方声明)。

本项目提供独立、可复现的立体声音乐内嵌摩尔斯电码（CW）分离与解码工具包。本仓库**完整共存保留了两个阶段的研究成果与技术规范**：

1. **第一阶段（`v1.0.1` 基础核心 — 1 kHz 复基带跨分支双 U-Net `W-NETR`，每种子 `7.27M` 参数）**：在 1 kHz 复基带上联合分离背景伴奏与电码信号，支持导出**原始物理量纲 float32 / 可试听归一化纯电码与残余伴奏 WAV** 以及 **5 ms 软键控概率曲线**，内置三级解码器（L1 半马尔可夫软时长 DP、L2 固定时钟无词典 DP、可选 L3 CMUdict 词典格）。
2. **第二阶段（`v2.0` 全频带升级 — `8F` 多谐波 `WNetWidebandV2`，每种子 `6.28M` 参数 + 44.1 kHz 传统声学融合）**：将分析频带扩展至原生 **44.1 kHz**，通过 Concat-GLU 跨分支桥与精确校时/校相的高频分支融合 3–19 次奇次谐波，在同题开发集的**弱信号有谐波组（强、弱奇次谐波合并：弱奇 `17.26%` / 强奇 `7.95%`）**上将无词典字符错误率由 **29.32% 降至 12.60%**（纯正弦对照为 `29.32% → 30.14%`），并配套无词典 4/8 自由网格解码器与零训练 44.1 kHz 传统声学融合管线。

![WNetWidebandV2 全频带多谐波架构图（v2.0）](arch_diagrams/arch_4_v2_wideband_wnetr.svg)

<details>
<summary>展开查看第一阶段（v1.0.1）1 kHz 复基带跨分支双 U-Net（W-NETR）架构图</summary>

![受 W-NETR 启发的跨分支双 U-Net + BiGRU 架构图（v1.0.1）](architecture.svg)

</details>

## 《breath of stella》复核结论摘要

按 `A → C → B` 重排并将 C 段末 `BEH` 与 B 段首 `IND` 跨段拼合为 `BEHIND` 的最合理综合复原：

> **EVEN IF HUMANITY DIES OUT,**  
> **THE MACHINES THEY LEFT BEHIND WILL CARRY ON THEIR LOVE AND CREATE THE FUTURE.**

**不使用任何英文词典**的条件解码参考输出（给定片段起止、载频与点长）：

* **`v2.0`（`8F` 全频带 3 种子集成，自由首尾 4/8 网格解码）**：
  * A 段：`VEN IF HUMANITY DIES OUT,`
  * B 段：`IND WILL CARRY ON THEIR LOVE AND CREATE TI E FUTURE.` *（关于末尾 `THE` vs `TI E` 的逐格拆解详见 [`TECHNICAL_zh.md` §2.4](TECHNICAL_zh.md)）*
  * C 段：`HE MACHINES THEY LEFT BEH`
* **`v1.0.1`（`wnetr_ens3` 复基带 3 种子集成，`--preset stella --decoder dp`）**：
  * A 段：L1 `EVEN IF HUMANITY DIES OUT?` | L2 `EVEN IF HUMANITY DIES OUT,` | L3 `EVEN IF HUMANITY DIES OUT,`
  * B 段：L1 `IND WILL CARRY ON THEIR LOVE AND CREATE THE FUTUREAK`（CUDA `bf16`）/ `...CAHRY...`（CPU `fp32`）| L2 `IND WIR D CAHRY ON THEIR LOVE AND CREATE THE FUTURE.`
  * C 段：L1 `HE MACUINES THEY LEFT BEH` | L2 `IHE MACHINES THEY LEFT BEH`

![《breath of stella》A / B / C 三段原音频、v1.0.1 与 v2.0 (8F) 分离电码时频图及 5 ms 按键概率对比](assets/stella_abc_sep_compare_light.png)

## 发布包目录说明

* **v2.0 全频带推理与复核**：
  * `morse_sep_v2.py` — 独立 `v2.0` 全频带多谐波推理 CLI（`WNetWidebandV2`，精确 220.5 样点校时前端，支持 `--zero-hf` 固定权重消融、`--grid-origin`、`--cells-csv`，输出自由时长与自由网格两种无词典解码）。
  * `morse_synth44.py` — 44.1 kHz 多谐波立体声电码合成器。
  * `dsp/dsp44_fusion.py` 与 `dsp/windows.csv` — 零训练参数 44.1 kHz 奇次谐波传统融合及错位时序对照基准。
  * `paired_counts.csv` 与 `recheck_counts.py` — 匿名逐样本编辑计数与 6 代模型配对 Bootstrap 复算脚本。
* **v1.0.1 复基带分离与解码（完整保留）**：
  * `morse_sep.py` — 独立 1 kHz 复基带分离与可试听 WAV 导出 CLI（`--preset stella`、CUDA/CPU、`weights_only=True`）。
  * `morse_decode.py` — 统一摩尔斯码表与 L1/L2/L3 多级解码器。
  * `eval_public.py` — `v1.0.1` 复基带公开定量评估器。
  * `dsp/` — 原始传统数字信号处理基线脚本（`scan.py`、`verify.py`、`analysis.py`、`dp.py`、`lexicon.py`、`base.py`、`codebook.py`）。
* **模型权重（`weights/`）**：
  * `v2_wideband_s{42,1024,2026}.pt` — 3 种子 `v2.0`（`8F`）全频带权重（每模型 `6.28M` 参数）。
  * `wnetr_s{42,1024,2026}.pt` — 3 种子 `v1.0.1`（`wnetr`）复基带权重（每模型 `7.27M` 参数）。
  * `SHA256SUMS.txt` — 权重校验清单。*（无桥对照权重 `parallel_s*.pt` 永久归档于 [`v1.0.1` Release](https://github.com/RaruseReiji/stella-morse/releases/tag/v1.0.1)。）*
* **训练与复现管线（`train/` 与 `REPRODUCE.md`）**：
  * `train/train_v2.py` — 完整 `v2.0` 专辑分组索引、从零训练、断点续训、迁移微调（`--init`、`--heads-only`）与留出评测管线。
  * `train/{build_index.py,mine_hard_neg.py,synth_and_train.py}` — 完整 `v1.0.1` 复基带训练与困难负例挖掘管线。
* **测试与双阶段文档**：
  * `tests/` — `test_release_v2.py`、`test_release.py`、`test_pipeline.py`、`check_dsp44.py`、`expected_stella.json`。
  * [`TECHNICAL_zh.md`](TECHNICAL_zh.md) / [`TECHNICAL.md`](TECHNICAL.md) — 第二阶段（`v2.0`）全频带升级、高频物理取证、`THE`/`TI E` 拆解与 6 代对照报告。
  * [`TECHNICAL_v1_zh.md`](TECHNICAL_v1_zh.md) / [`TECHNICAL_v1.md`](TECHNICAL_v1.md) — 第一阶段（`v1.0.1`）完整技术规范（复基带前端、W-NETR 架构、L1/L2/L3 解码详解与 344 首回归基准）。
  * [`REPRODUCE.md`](REPRODUCE.md) — `v2.0` 训练、微调、评估与传统融合复现命令清单。
  * [`blog/`](blog/README.md) — 完整中文博客图文阅读版（[`blog/README.md`](blog/README.md)）及未修改原字节的 CAdES-B-LT 电子签名归档（[`BLOG_RELEASE.md`](blog/BLOG_RELEASE.md) + `.p7s` / `.sig.json`）。
  * `arch_diagrams/`、`architecture.svg`、`assets/` — 两阶段完整架构图与定量图表。

## 环境安装

```bash
pip install -r requirements.txt
# 可选：启用 Level 3 英语词典格搜索（及 dsp/lexicon.py 词排名）
pip install cmudict==1.1.3
```

## 快速上手

### 1. 运行自动化自检（无需受版权保护的音频）

```bash
python tests/test_release_v2.py
python tests/test_release.py --device cpu
python tests/test_pipeline.py cpu
python recheck_counts.py
```

### 2. 复现《breath of stella》三段电码（请自备合法音源）

请自行提供 44.1 kHz / 16-bit 立体声无损 **Key Sounds Label — 《星之终途》（《終のステラ》）Original Soundtrack（编号 `KSLA-0194`）** 第一轨（`01 breath of stella`，保留 CD 版原始片头静音）：

* **官方 CD / EAC 原盘校验标识**（30 轨官方 Audio CD，经 AccurateRip v2 校验）：
  * Track 1 TOC：起始 `0:00.00`，时长 **`3:55.35`**（扇区 `0–17659`）
  * EAC 复制 CRC：**`9545D3A8`** · AccurateRip v2 ID：**`[E0A06BE6]`**（置信度 6）· 峰值电平：`96.4%`

**A. 使用 `v2.0` 全频带多谐波集成（`morse_sep_v2.py`）：**

```bash
# 示例：复核 B 段（追加 --zero-hf 可做固定权重高频消融）
python morse_sep_v2.py \
  --input "/path/to/01 breath of stella.flac" \
  --weights weights/v2_wideband_s42.pt weights/v2_wideband_s1024.pt weights/v2_wideband_s2026.pt \
  --start 136.837 --end 161.740 --fc 1000 --unit-ms 47.065257 --out-json segB_v2.json
```

*（A/B/C 三段完整批量运行脚本与逐格 CSV 导出见 [`TECHNICAL_zh.md` §1](TECHNICAL_zh.md)。）*

**B. 使用 `v1.0.1` 复基带分离并导出可试听纯电码 WAV（`morse_sep.py`）：**

```bash
python morse_sep.py "/path/to/01 breath of stella.flac" \
  --weights weights/wnetr_s42.pt weights/wnetr_s1024.pt weights/wnetr_s2026.pt \
  --preset stella --out stella_out_wnetr_ens3
```

*（导出分离纯电码 WAV、残余伴奏 WAV、`prob_5ms.npy` 及 L1/L2/L3 原始文本。目标电码偏左声道时加 `--swap-lr`，无 GPU 时加 `--device cpu`。）*

### 3. 运行传统数字信号处理基线（`dsp/`）

需在 `PATH` 中安装 `ffmpeg`：

```bash
# 第一阶段：6 kHz 全曲盲扫 + 复数自适应抵消 + MVDR 匹配滤波
export STELLA="/path/to/01 breath of stella.flac"   # PowerShell: $env:STELLA = "..."
(cd dsp && python scan.py && python verify.py)

# 第二阶段：44.1 kHz 奇次谐波传统融合 + 错位对照基准
python dsp/dsp44_fusion.py --input "/path/to/01 breath of stella.flac" --out runs/dsp --benchmark
```

### 4. 自有曲库训练、微调与评估

* **`v2.0` 全频带（`train/train_v2.py`）**：专辑分组索引、从零训练、断点续训（`--resume`）、迁移微调（`--init`、`--heads-only`）与频偏/宽域评测命令详见 [`REPRODUCE.md`](REPRODUCE.md)。
* **`v1.0.1` 复基带（`train/synth_and_train.py`）**：完整保留第一阶段合成、困难负例挖掘（`mine_hard_neg.py`）与公开评估（`eval_public.py`），详见 [`TECHNICAL_v1_zh.md`](TECHNICAL_v1_zh.md)。

## 复现边界

| 复现目标 | 当前实现程度 |
| :--- | :--- |
| 使用公开权重与自备原曲复现 `v2.0`（`8F`）与 `v1.0.1`（`wnetr`）条件解码 | **完整**（`morse_sep_v2.py`、`morse_sep.py`、`tests/test_release.py`） |
| 无需私人音频重算 6 代模型配对 CER 与 Bootstrap 置信区间 | **完整**（运行 `python recheck_counts.py` 读取 `paired_counts.csv`） |
| 使用自备原曲复现传统 6 kHz DSP 与 44.1 kHz 谐波融合 | **完整**（`dsp/scan.py`、`dsp/verify.py`、`dsp/dsp44_fusion.py`） |
| 使用自有立体声无损曲库从零训练、微调与评估 | **已提供完整管线**（`train/train_v2.py` 与 `train/synth_and_train.py`） |
| 精确复现技术报告中的历史私人曲库测试集数值 | **受限于**私人曲库无法公开分发 |

## 社区先期破译记录与宣传文案区分

* **カデミ（`@Cadimina_`，2022 年 10 月 2 日）**：收录于 [BLANK COIN《終のステラ》感想汇编第 9 页](https://blankcoin.com/?p=10144&page=9)的早期日文社区记录，将 OP 尾奏电码破译为 `THEMACHINES`（`- .... . -- .- -.-. .... .. -. . ...`），与 C 段 `216.876 s` 起的前 11 个字母完全一致。
* **京美同活动笔记（2023 年 1 月 27 日）**：在 [kuvnlovers.hatenablog.com](https://kuvnlovers.hatenablog.com/entry/2023/01/27/192542) 中提及片尾存在摩尔斯电码，未附完整破译。
* **官方宣传英文文案与录音电码的区别**：作品宣传物料（及如 B 站 `BV1sN411U79g` 简介）常使用 *"Even if humanity dies, the machines we have created will inherit our love and create the future."*；而本曲 OST 录音的逐格测量指向不同措辞（`DIES OUT` vs `DIES`、`THEY` vs `WE`、`CARRY ON THEIR` vs `INHERIT OUR`）。

## 发布完整性与个人数字签名（CAdES-B-LT）

本仓库的权重校验清单（[`weights/SHA256SUMS.txt`](weights/SHA256SUMS.txt)）与全仓校验清单（[`RELEASE_SHA256SUMS.txt`](RELEASE_SHA256SUMS.txt)）均使用 `RaruseReiji` 个人 PKI 的 `code-signer` 身份进行 **CAdES-B-LT** 外签（`.p7s` + `.sig.json`，内嵌 RFC 3161 可信时间戳与 CRL 材料）。

* **公开 PKI 与根证书**：[`https://rarusereiji.org/pki/`](https://rarusereiji.org/pki/)（Root CA SHA-256 指纹：`5E:4F:16:C2:7C:3A:25:BF:5F:79:8A:CB:87:BB:35:6D:79:2A:F1:1D:20:98:2E:13:8F:00:2C:2E:F1:46:86:17`）
* **单文件验证器与验签说明**：[`https://blog.rarusereiji.org/article/8`](https://blog.rarusereiji.org/article/8)
* **使用 OpenSSL + SHA-256 独立验证**（下载 `root-ca.pem` 并核对 SHA-256 指纹后执行）：
  ```bash
  openssl cms -verify -binary -inform DER -in RELEASE_SHA256SUMS.txt.p7s -content RELEASE_SHA256SUMS.txt -CAfile root-ca.pem -purpose any -out /dev/null
  sha256sum -c RELEASE_SHA256SUMS.txt
  ```

## 许可协议与第三方声明

* **自有代码、模型权重、插图与文档（`v2.0+`）**：`Copyright (c) 2026 RaruseReiji`，采用 **MIT + No Capture 协议（`MITNC-1.1`，SPDX：`LicenseRef-MITNC-1.1`）**，完整条文见 [`LICENSE`](LICENSE)（源码可用自定义协议，非 OSI 认证的普通 MIT；历史归档版本 [`v1.0.1`](https://github.com/RaruseReiji/stella-morse/releases/tag/v1.0.1) 仍适用 `MITNC-1.0`）。
* **第三方依赖**：PyTorch、NumPy、SciPy、soundfile、pandas、Matplotlib、Numba、FFmpeg 等均归属各自原协议。
* **CMUdict（`cmudict-1.1.3`）**：可选外部发音词典，未随包分发，用户按其 BSD-2-Clause 协议另行获取。
* **音频素材**：本发布包不包含任何受版权保护的音乐文件或试听片段，用户须自行提供合法音源。
