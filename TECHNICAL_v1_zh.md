# 技术规范：1 kHz 复基带跨分支双 U-Net + BiGRU 摩尔斯电码分离模型

> **语言 / Language**: [English](TECHNICAL_v1.md) · [v2.0 全频带复核报告](TECHNICAL_zh.md) | 中文技术规范  
> **代码与权重仓库**：[`https://github.com/RaruseReiji/stella-morse`](https://github.com/RaruseReiji/stella-morse)

## 一、选定窄带 1 kHz 复基带前端

1. 将立体声音频重采样至 $f_s = 8000\text{ Hz}$（每 8 秒滑窗尺寸为 `[2, 64000]`）。
2. 左右声道乘以**同一本振** $\exp(-j 2\pi f_c t)$ 做共相位零频解调，经 **193 抽头（192 阶）线性相位 Kaiser FIR 低通滤波器**（$\beta=6.0$，截止频率 $120\text{ Hz}$），乘以增益 $2.0$ 并做 $8\times$ 抽取，得到 **1 kHz 复基带**（`[2, 8000]`，时间分辨率 1 ms）。
   * 实测带内线性叠加误差：$\max|\mathcal{D}(b+s) - (\mathcal{D}(b)+\mathcal{D}(s))| = 8.43\times 10^{-8}$。
   * 实测**选定窄带近似往返重建**误差（$\mathcal{D}\to\mathcal{U}$）：$\text{NRMSE} = 3.82\times 10^{-5}$。（*注：8 kHz 重采样、120 Hz 低通与抽取会丢弃带外频率，故仅在选定 ±120 Hz 窄带内近似往返重建，并非全频无损可逆。*）
3. 使用左右声道共享的单个标量 RMS 归一化窗口（保留声像比例），构造共模 $M=(R+L)/2$、差模 $D=(R-L)/2$ 及 501 ms 滑窗自适应复数立体声残差 $z = R - \alpha (L - 0.2 R)$，按实/虚部堆叠为 **`[B, 6, 8000]`**（`md_res`）。

## 二、受 W-NETR 启发的跨分支双 U-Net + BiGRU 架构（代码名 `wnetr`，7.27M 参数）

架构灵感源自母胎心电分离论文 **One-Dimensional W-NETR**（[PubMed 37043321](https://pubmed.ncbi.nlm.nih.gov/37043321/)）与 **混合一致性投影（Mixture Consistency Projection）**（[arXiv:1811.08521](https://arxiv.org/abs/1811.08521)）。与原论文采用 Transformer 编码器不同，本实现在 16 ms 瓶颈层采用空洞卷积 + 双层双向 GRU（代码中保留 `wnetr` 作为兼容代号）：

* **左支 `U_bg`（带内伴奏估计，~3.6M）与右支 `U_morse`（电码目标估计，~3.6M）**：两条 4 级 1D 残差 U-Net（`1ms → 2ms → 4ms → 8ms → 16ms`，通道数 `32 / 64 / 112 / 160 / 208`，GroupNorm + SiLU + 核长 5）。每支 16 ms 瓶颈层（500 步 = 8 秒）含 4 层空洞残差卷积（`dilation = 1, 2, 4, 8`）与 2 层双向 GRU（隐藏维 `104×2`）。
* **四级逐尺度跨分支 `tanh` 特征调制桥（+44k 参数）**：在 4 个解码尺度 $k \in \{3, 2, 1, 0\}$（`8ms, 4ms, 2ms, 1ms`）上，将 `U_bg` 解码特征 $db_k$ 经 `GroupNorm → Conv1×1 → tanh` 投影后从 `U_morse` 跳连 $m_k$ 中减去：
  $$m_k^{\text{mod}} = m_k - \tanh\big(\text{Conv}_{1\times 1}(\text{GN}(db_k))\big)$$
  因 `tanh` 具备正负号，其本质是有界带符号的跨尺度特征调制。
* **混合一致性投影**：$\Delta = X_{LR} - (\hat{T}_{\text{raw}} + \hat{B}_{\text{raw}})$，$\hat{T} = \hat{T}_{\text{raw}} + 0.5\Delta$，$\hat{B} = \hat{B}_{\text{raw}} + 0.5\Delta$，在带内强制满足 $\hat{T} + \hat{B} = X_{LR}$。
* **共享表示提示**：`KeyingHead` 同时接收 `U_morse` 解码特征 `dm0`、$\hat{T}$ 与 $|\hat{T}_{L,R}|$，因此**分离音频与解码文本是同一网络的相关输出**，适合互相复核，但不能计作两份统计独立的证据。

## 三、从分离音频到文本：完整输出链路与三级解码（Level 1 / 2 / 3）详解

### 3.1 直接物理输出（8 kHz 带限音频）
推理时（`morse_sep.py`），以 8 秒窗、2 秒步长加 Hann 窗重叠相加（尾窗对齐 5 ms 边界）融合整段并对 3 种子取平均，乘回原始 RMS 后 $8\times$ 插值并乘回载波 $\text{Re}(\cdot \times \exp(+j 2\pi f_c t))$，输出：
* `*_morse_extracted_raw_f32_8k.wav`：原始物理量纲分离立体声纯电码（IEEE float32，未做峰值归一化）；
* `*_morse_extracted_8k.wav`：按 `0.9 / orig_peak` 缩放的可试听立体声纯电码（实际缩放系数记于 `*_meta.json`）；
* `*_morse_R_normalized_8k.wav`：按 `0.85 / max(|R|)` 归一化的右声道单声道纯电码；
* `*_accompaniment_residual_8k.wav`：原始 8 kHz 音频减去分离电码，按 `0.9 / orig_peak` 缩放。

### 3.2 按键概率头（`KeyingHead`）
`KeyingHead` 将 `[dm0, T_hat, |T_hat_L|, |T_hat_R|]` 做 $5\times$ 平均池化至 **200 Hz（5 ms）**，输出连续按键概率 `prob_5ms` 与单点时长估计 `unit_s`。（*用户也可直接将导出的纯电码 WAV 交由第三方 CW 软件解码。*）

### 3.3 不同解码层级（Level 1 / Level 2 / Level 3）分别在干什么？

| 层级 | 名称 | 输入信息 | 外部先验 | 工作方式 | 说明与局限 |
|---|---|---|---|---|---|
| **Level 1（`dp`，默认）** | **自由时长软 DP**（`morse_decode.py:decode_soft_dp`） | `prob_5ms`、模型估计 `unit_s`、`bias=-0.5` | 仅已知片段区间与载频（**无固定时钟、无词典**） | 在 5 ms 对数几率上运行半马尔可夫维特比 DP，比较 3/7 与 4/8 两套间隔（与内部 `stage3/soft.py` 完全一致）；另记录所有 `?` 对应的原始点划以区分未知码与合法问号 `..--..`。 | 允许点划与停顿时长有弹性；弱段受切窗与载频扰动影响较大。（*另保留 `--decoder simple` 简单阈值切段器作显式对照。*） |
| **Level 2** | **固定时钟无词典 DP**（`decode_fixed_clock_dp`） | `prob_5ms` + 参考 `(start_s, rate_hz, n_cells)` | **均匀时钟格**（**无词典**） | 在每个固定格中心采样概率，用动态规划在合法摩尔斯字符与 4/8 格停顿下求最优序列。 | 消除时长累积漂移，仍不查词典；但每格压缩为单个中心值，若窄低谷恰落在格心仍会拆字（如 `WILL → WIL D`）。 |
| **Level 3** | **可选 CMUdict 词典格**（`decode_lexicon_lattice`） | 逐格概率 + 外部 `cmudict` | **英语词典**（及可选 `C + 4 格假设空白 + B` 拼接） | 复现 `stage4a/words4.py` 词级格搜索，单段允许首尾残词（`fragments=True`），拼接段要求完整词（`fragments=False`）。 | 仅用于语言学交叉校验；缺少 CMUdict 时明确跳过，不影响 L1/L2。 |

## 四、训练与选模口径

* **内部训练集（`train25k`）**：25,000 训练窗（1,459 首曲目，按专辑/MD5/频谱指纹隔离，排除目标曲与 KSLA-0194）+ 1,500 分轨验证窗（189 首），含 20% 纯音乐负例（混入 414 段 `split=0` 困难背景）、约 58% 文章抽词 + 随机/易混串，跨集合完整文本零交集（注：短词子串如 `BEHIND` 出现 32 次、`WILL` 出现 43 次属语料自然分布）。
* **抽样范围**：载频 620–1450 Hz（50% 在 920–1120 Hz）、点长 25–100 ms（50% 在 38–58 ms）、±8 Hz 漂移、相位重置/连续 50/50、±6 Hz 盲解调频偏、0–0.45 左侧泄漏、回声、干扰、SNR −12..+18 dB。（*此为训练抽样设置，不承诺参数边界内每个角落都达到相同精度。*）
* **统一选模分**：`sel_score = all_cer + 0.3 * weak_cer + 0.2 * weak_dot_miss_1to1 + 5.0 * neg_sil_fp_pct`（各项均为百分数值，越低越好；末项为纯音乐窗静音帧误亮百分数，**不是**每窗事件数）。
* **公开训练对齐**：`train/synth_and_train.py` 已补齐 `--corpus` 抽词、跨集合排重、`--hard-neg`、数据种子与模型种子分离、统一选模分、`--init-weights` / `--freeze-encoder` 微调以及 `--resume last.pt` 精确恢复。

## 五、核验后的基准对照（直接追溯自 `best.pt` 与配对 v2 重测）

### 5.1 内部冻结 `stage3/val`（3,000 窗，Stage 3 自动载频）与分轨验证集（1,500 窗，已知/带偏载频）

| 模型 | 参数量 | 最佳/总轮 | `stage3/val` 全正例 CER | 弱组 CER | 弱组断划 | 清晰组 CER | 纯音乐事件数/窗 | 纯音乐帧误亮 % | 分轨验证右声道复基带 SI-SDR (净增) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4B 基线 | 472k | — | 20.15% | 57.58% | — | 0.69% | 0.681 | — | — |
| `SingleUNet` (`lr`, small) | 1.58M | 22/24 | 18.30% | 53.46% | — | 0.60% | 0.779 | 0.57% | +8.47 dB (+15.77) |
| `SingleUNet` (`md`, small) | 1.58M | 22/24 | 17.96% | 53.35% | — | 0.44% | 0.705 | 0.50% | +8.54 dB (+15.85) |
| `SingleUNet` (`md_res`, small) | 1.58M | 20/24 | 17.60% | 53.65% | — | 0.44% | 0.707 | 0.48% | +8.36 dB (+15.66) |
| `SingleUNet` (`md_res`, large) | 7.06M | 18/18 | 16.26% | 50.16% | — | 0.34% | 1.225 | 0.90% | +9.79 dB (+17.10) |
| `CascadedDualUNet` (large) | 7.23M | 18/18 | 15.99% | 49.82% | — | 0.18% | 0.884 | 0.64% | +9.62 dB (+16.93) |
| `ParallelDualUNet` `s42` | 7.23M | 18/18 | 14.95% | 47.50% | 7.04% | 0.16% | 0.636 | 0.44% | +10.39 dB (+17.69) |
| `ParallelDualUNet` `s1024` | 7.23M | 22/22 | 14.22% | 46.35% | 6.28% | 0.10% | 0.741 | 0.55% | +10.62 dB (+17.92) |
| `ParallelDualUNet` `s2026` | 7.23M | 22/22 | 14.41% | 46.23% | 6.35% | 0.15% | 0.723 | 0.51% | +10.26 dB (+17.57) |
| `ParallelDualUNet` 3 种子集成 | 3×7.23M | — | **13.50%** | **44.16%** | 5.82% | 0.11% | 0.409 | — | +11.03 dB (+18.34) |
| `WNetCrossBridge` `s42` | 7.27M | 22/22 | 14.25% | 45.87% | 5.72% | 0.17% | 0.799 | 0.64% | +10.53 dB (+17.83) |
| `WNetCrossBridge` `s1024` | 7.27M | **20/22** | 14.50% | 46.29% | 6.16% | 0.15% | 0.463 | 0.33% | +10.48 dB (+17.79) |
| `WNetCrossBridge` `s2026` | 7.27M | 22/22 | 14.52% | 46.44% | 5.74% | 0.16% | 0.553 | 0.42% | +10.61 dB (+17.91) |
| **`WNetCrossBridge` 3 种子集成（默认）** | **3×7.27M** | — | 13.60% | 44.32% | **4.84%** | **0.08%** | **0.344** | **0.27%** | **+11.36 dB (+18.66)** |

*分轨验证集非拟合右声道复数 SNR：`11.89 dB`（`parallel_ens3`）→ `12.24 dB`（`wnetr_ens3`）；300 条纯音乐负例归一化残余功率：`−46.52 dB` → `−46.75 dB`。*

### 5.2 训练外 344 首曲库回归集（配对 v2 同配方回放，3,000 正例，Stage 3 单路自动载频）

全部 3,000 条正例按 4B 原 `stage3/synth.render` 逐条重建（完整保留声道交换、增益、643 条额外干扰、回声与 int16 链路）并在同一混音上重新运行 Stage 3 单路估频（无门控、无时钟、无词典）：

| 模型与 L1 解码器 | 全正例 CER (3,000) | 弱组 CER (474) | 中组 CER (1,556) | 清晰组 CER (970) | 弱组断划率 |
|---|---:|---:|---:|---:|---:|
| 4B 历史原配方（无门控 `rawB`） | 23.28% | 66.00% | 24.21% | 0.95% | — |
| `parallel_ens3`（L1 软 DP） | 15.89% | 52.57% | **14.50%** | **0.24%** | 5.86% |
| **`wnetr_ens3`（L1 软 DP，默认）** | **15.86%** | **52.13%** | 14.57% | 0.25% | **4.97%** |
| `parallel_ens3`（`--decoder simple`） | 16.84% | 54.25% | 15.79% | 0.27% | — |
| `wnetr_ens3`（`--decoder simple`） | 17.22% | 55.01% | 16.24% | 0.34% | — |

* **按曲目配对 Bootstrap（5,000 次，`wnetr_ens3` 减 `parallel_ens3`）**：总 CER 差 `−0.032 pp`（95% 区间 `[−0.287, +0.223]`，总体近似持平）；弱组 CER 差 `−0.447 pp`（95% 区间 `[−1.539, +0.625]`）；**弱组断划率差 `−0.891 pp`（95% 区间 `[−1.457, −0.326]`）**。
* **自然音乐诊断**：1,500 窗简单随机抽样（3.33 小时，覆盖 327 首，与历史 50 个困难误报窗重叠 3 窗）上，`wnetr_ens3` 平均帧误亮 `0.576%`，简单未合并活动门限（≥0.3s 且 ≥2 字）下 `13.80 窗/小时`（与 4B 合并后的 `1.39 段/小时` 口径不同，不可直接混比）。全库扫描需另配标定后的存在性门控。
* **载频来源说明**：上表采用内部 Stage 3 单路自动估频；公开 `eval_public.py` 不依赖旧版 Stage 3 权重，在已知/带偏解调载频（`f_demod = f ± 6 Hz`）下做独立评估。

## 六、泛化边界、微调迁移与单声道/居中电码说明

* **开箱即用条件**：偏侧立体声音乐内的窄带电码（右声道主导、左泄漏 `0–0.45`，或加 `--swap-lr` 适配左主导），载频落在 620–1450 Hz 训练抽样区间（920–1120 Hz 密度最高，可容忍 ±5 Hz 载频误差）、点长 25–100 ms（38–58 ms 密度最高）、带内 SNR −12..+18 dB。
* **后训练 / 微调（待验证实验起点）**：使用 `--init-weights weights/wnetr_s42.pt` 热启动（可选 `--freeze-encoder`），按目标域配置 `--hz-range / --dot-range / --leak-range / --snr-range`，以较小学习率（如 `1e-4 ~ 3e-4`）在自有验证集上调优。若迁移至非摩尔斯 OOK / 信标 / 无线电 CW，复基带分离前端可作实验起点，但码表、间隔比、点长头与词典须按目标协议同步更换。
* **单声道（Mono）或居中电码（`L = R`）**：**当前发布的 `md_res` 权重不适用**（`L = R` 时 $D \equiv 0, z \approx 0$）。本仓库不含单声道预训练权重；适配单声道须同步将输入改为 2 通道 `[Re(X), Im(X)]`、波形输出头与混合一致性投影改为 2 通道、`KeyingHead` 改为单声道幅度（或在 6 通道合成中加入 30–50% `leak = 1.0` 立体声丢弃增强），相关变体目前为未实测的实验方向。

## 七、参考音源校验标识与社区先期工作

* **官方 CD / EAC 校验标识**：Key Sounds Label — 《星之终途》（《終のステラ》）Original Soundtrack（`KSLA-0194`，30 轨官方 Audio CD），Track 1（`01 breath of stella`，44.1 kHz / 16-bit 立体声）：TOC 起始 `0:00.00`、时长 `3:55.35`（扇区 `0–17659`）、EAC 复制 CRC `9545D3A8`、AccurateRip v2 `[E0A06BE6]`（置信度 6）、峰值电平 `96.4%`。
* **社区先期破译记录**：
  * カデミ（`@Cadimina_`，2022 年 10 月 2 日），收录于 [BLANK COIN 第 9 页](https://blankcoin.com/?p=10144&page=9)，将 OP 尾奏前 11 个字母破译为 `THEMACHINES`（与本工作 C 段 `216.876 s` 起吻合）。
  * 京美同（[kuvnlovers.hatenablog.com，2023 年 1 月 27 日](https://kuvnlovers.hatenablog.com/entry/2023/01/27/192542)）提及片尾电码，未附完整破译。
  * 与官方宣传英文文案（*"Even if humanity dies, the machines we have created will inherit our love and create the future."*，亦见于 B 站 `BV1sN411U79g` 简介）存在措辞差异：OST 录音逐格测量证实为 `DIES OUT`（非 `DIES`）、`THEY`（非 `WE`）与 `CARRY ON THEIR`（非 `INHERIT OUR`）。

## 八、参考文献

1. **One-Dimensional W-NETR for Non-Invasive Single Channel Fetal ECG Extraction** — [PubMed 37043321](https://pubmed.ncbi.nlm.nih.gov/37043321/)
2. **Differentiable Consistency Constraints for Improved Deep Speech Enhancement (Mixture Consistency)** — Wisdom et al., [arXiv:1811.08521](https://arxiv.org/abs/1811.08521)
3. **DCCRN: Deep Complex Convolution Recurrent Network** — Hu et al., [arXiv:2008.00264](https://arxiv.org/abs/2008.00264)
4. **Hybrid Transformers for Music Source Separation (HT Demucs)** — Rouard et al., [arXiv:2211.08553](https://arxiv.org/abs/2211.08553)
5. **Dual-Domain Cascaded U-Net** — [arXiv:1911.01458](https://arxiv.org/abs/1911.01458)
