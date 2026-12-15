# 论文方法逐项迁移对照表 (`PAPER_MIGRATION.md`)

本文档将四篇参考论文的核心公式、算法与工程实现进行逐项映射，并严格区分**论文原文/官方实现**与**项目自主选择或差异**。

---

## 1. GROW (`arXiv:2608.03215`, 官方代码 `yanghaha0908/GROW@1527cdf`)

| 论文要素 | 论文公式 / 官方源码 | 本项目实现位置 | 与论文/官方源码的一致性与差异说明 |
|---|---|---|---|
| 组内优势归一化 | $\hat{A}_{i,k} = \frac{r_{i,k} - \mu_k}{\sigma_k + 10^{-8}}$ (`dit_ar_orw.py:242-248`, `torch.std` 样本标准差 `unbiased=True`) | `sft/rl/advantages.py::grpo_normalize`, `compute_group_advantages(std_mode="grow_official")` | **逐位一致**。旧项目 `pstdev + floor` 另设独立模式 `std_mode="legacy_floor"`，不混充官方实现。 |
| 多奖励独立归一化融合 | 各奖励独立组内 z-score 后加权相加 (`dit_ar_orw.py:310-330`) | `sft/rl/advantages.py::compute_group_advantages` | **完全一致**。新增 CER 全零检测 (`cer_all_zero`, `content_has_signal`) 与零方差整组跳过。 |
| 生成语音重编码 | 算法 1 将 prompt 与生成音频拼接后单次 VAE 编码，按 `ceil(L_prompt / hop)` 掩掉 prompt 帧 (`dit_ar_orw.py:351-405`) | `sft/rl/replay.py::build_replay_rows(replay_mode="waveform_reencode")` | **完整保留**。同时保留轻量 `latent_replay` 作为独立可切换对照路线，通过消融比较，不宣称数学等价。 |
| 有符号优势加权 FM + 参考速度锚点 | $L = \text{mean}_{\text{valid}}(A_i E_{it} + \beta D_{it})$, $E_{it}=\frac{1}{d}\|v_{it}-y_{it}\|_2^2$, $D_{it}=\frac{1}{d}\|v_{it}-v^{\text{ref}}_{it}\|_2^2$ (`dit_ar_orw.py:428-438`) | `sft/rl/losses/grow.py::compute_grow_loss(reduction="frame_mean")` | **数值与梯度逐位一致** (`tests/test_grow.py` 验证)。另提供 `reduction="utterance_mean"` 防止长句按帧数隐式加权。 |
| 底座模型与奖励模型 | DiTAR + BigVGAN-VAE + Paraformer/Whisper + WavLM | Ming 0.5B (`DenseSFT` + AudioVAE + DiT) + SenseVoiceSmall INT8 + ERes2Net-base | 按任务书要求替换 DiTAR 为官方 Ming 0.5B，使用服务器本地中文 ASR 与声纹模型。 |

---

## 2. LoCA (`arXiv:2610.28035`, 无已核实公开训练源码 -> `REIMPLEMENTED`)

| 论文要素 | 论文公式 / 附录约定 | 本项目实现位置 | 一致性与差异说明 |
|---|---|---|---|
| 帧级标签定义 | $q_{it} \in \{-1, 0, 1\}$（未知 / 错漏 / 未标记），$M_{it} = \mathbb{1}[q_{it} \ge 0]$ (§3.2) | `sft/rl/local_alignment.py::align_errors_to_frames` | **严格按附录 B 实现**。 |
| 时间区间到潜变量帧映射 | 持续时间 $D$、有效帧 $L$：$[\lfloor sL/D \rfloor, \lceil eL/D \rceil)$ 裁剪至 $[0, L]$；漏字优先相邻间隙，否则 80ms 边界窗；最后可信时间戳之后为 $-1$；确认异常静音留 0.3s 宽限且仅标记完全落入区间内的帧并覆写 ASR 标签 (Appendix B) | `sft/rl/local_alignment.py::project_span_to_frames`, `deletion_boundary_span`, `align_errors_to_frames` | **严格一致**。ASR 后端为本地 SenseVoiceSmall CTC 强制对齐（论文使用 Qwen3-ASR + forced aligner）；禁止均分时间伪造对齐。 |
| 同音替换中和 | 等长替换块若具备可靠且完全一致的非空音素序列则置为 $-1$，不清除重叠插删与异常静音 | `sft/rl/local_alignment.py::align_errors_to_frames` (`reference_phonemes`, `hypothesis_phonemes`) | 接口已实现并通过单元测试 (`tests/test_loca.py`)；由于当前共享环境缺少 `pypinyin` 等 G2P 依赖，在线训练中默认不传入音素序列（即不假装完成同音中和）。 |
| 可用性感知零均值局部信用 | $\bar{q}_i = \frac{\sum_t M_{it} q_{it}}{\max(1, \sum_t M_{it})}$, $\delta_{it} = \alpha M_{it}(q_{it} - \bar{q}_i)$, $a_{it} = A_i + \delta_{it}$ (Eq. 5, 默认 $\alpha=0.2$) | `sft/rl/local_credit.py::compute_local_advantages` | **与论文 Figure 1 算例及 Eq. 5/9 完全一致** (`tests/test_loca.py` 验证)。 |
| 双侧回归阈值 | $b^+_{it} = \min(m_+, \rho E^{\text{ref}}_{it})$, $\ell_{it} = E^{\text{ref}}_{it} - b^+_{it}$, $u_{it} = E^{\text{ref}}_{it} + m_-$ (Eq. 6, 默认 $m_+=m_-=0.1, \rho=0.5$) | `sft/rl/losses/loca.py::compute_loca_loss` | **严格一致**。$E^{\text{ref}}_{it}$ 每次按共享噪声与时间从冻结参考前向计算并 detach。 |
| 阈值化目标与四组合消融 | $L = \frac{1}{N}\sum([a_{it}]_+[E_{it}-\ell_{it}]_+ + [-a_{it}]_+[u_{it}-E_{it}]_+ + \beta D_{it})$ (Eq. 7, $\beta=0.025$) | `sft/rl/losses/loca.py::compute_loca_loss(use_local_credit, use_thresholds)` | 四象限与边界梯度停止测试通过；支持 GROW / +Local / +Thresholds / Full LoCA 四组合独立切换。 |

---

## 3. DiffusionNFT (`arXiv:2509.16117`, 官方代码 `NVlabs/DiffusionNFT@cbb14f8`)

| 论文要素 | 论文公式 / 官方源码 (`train_nft_sd3.py`) | 本项目实现位置 | 一致性与差异说明 |
|---|---|---|---|
| 时间与速度方向转换 | SD3: $x_t=(1-t_{\text{SD}})x_0 + t_{\text{SD}}\epsilon$, $v_{\text{SD}}=\epsilon-x_0$, $\hat{x}_0 = x_t - t_{\text{SD}} v_{\text{SD}}$ | `sft/rl/losses/diffusion_nft.py::reconstruct_clean_ming`: Ming $x_t=(1-t_M)\epsilon + t_M x_1$, $v_M=x_1-\epsilon$, 代入 $t_{\text{SD}}=1-t_M, v_{\text{SD}}=-v_M \Rightarrow \hat{x}_1 = x_t + (1-t_M)v_M$ | **数学严格等价**，`tests/test_diffusion_nft.py` 实测损失与梯度与 NVIDIA SD3 原版公式逐位一致 (`atol=1e-6`)。 |
| 优势裁剪与奖励映射 | `adv_clip = clamp(A, -c, c)`, $r = \text{clamp}(\frac{\text{adv\_clip}}{2c} + 0.5, 0, 1)$ (L910-929) | `sft/rl/losses/diffusion_nft.py::compute_diffusion_nft_loss` | **完全一致**，保留全部 `adv_mode` (`all`/`positive_only`/`negative_only`/`one_only`/`binary`)。 |
| 隐式正/负速度场与自适应加权 | $v_+ = \beta_{\text{nft}} v + (1-\beta_{\text{nft}}) v_{\text{old}}$, $v_- = (1+\beta_{\text{nft}}) v_{\text{old}} - \beta_{\text{nft}} v$; 按每条语音有效区域 `float64` 平均绝对误差（下限 `1e-5`）作 detach 分母，乘 $c/\beta_{\text{nft}}$ 并独立叠加 $\beta_{\text{kl}}\|v - v_{\text{ref}}\|^2$ (L934-970) | `sft/rl/losses/diffusion_nft.py::compute_diffusion_nft_loss` | **完全一致**，将图像张量空间归约适配为变长声学帧 `valid_mask` 归约；严格区分 `nft_beta` 与 `kl_beta`。 |
| 策略管理与 Old Policy 刷新 | `old` 负责采样，`current` 求导，`reference` 固定；迭代后按 `return_decay(step, decay_type)` 滑动更新 `old` (L169-190, L1034-1040)；评估用 `EMAModuleWrapper` 独立维护 | `sft/rl/policy.py::return_decay`, `PolicyManager.sync_old_policy`; `sft/rl/ema.py` | **参考模型安全修正**：因 `A_best.pt` 含 SFT 权重，先合并 `A_best.pt` 再克隆冻结 `reference`，杜绝 `disable_adapter()` 误回退至 Base Ming；且兼容全部 6 种可训练范围。 |

---

## 4. JoyAI-Voice 2.0 (`arXiv:2610.08834` §3.2, 无公开 RL 源码 -> `REIMPLEMENTED` + `PROJECT_SPECIFIC`)

| 论文要素 | 论文披露内容 (§3.2 Eq. 3-4) | 本项目实现位置 | 明确标注的项目自主设计 |
|---|---|---|---|
| CFG 生成与全条件分支训练 | Rollout 使用 CFG 引导采样 $\pi^{\text{CFG}}_{\text{roll}}$，训练仅优化全条件分支（文本+说话人嵌入）(Eq. 3) | `sft/rl/rollout.py` (`cfg=2.0`) + `sft/rl/policy.py` (`network.eval()`, `speaker_dropout=0.0`) | 与论文一致。不改造 Ming 主干为语义-声学双表征架构（按任务书 §8.1 要求）。 |
| 全局批次标准差归一化 | 各奖励独立减去组内均值，除以当前整个 batch 的全局标准差 (§3.2 Eq. 4) | `sft/rl/advantages.py::compute_group_advantages(std_mode="joyai_global_batch")` + `prompts_per_step >= 2` | **项目选择**：采用总体标准差 (`unbiased=False`) 加 `1e-8`，中文采用 CER 替代英文 WER。 |
| 动态奖励权重 | 前几百步内容:音色 `5:1`，后期反转为 `1:5` (§3.2) | `sft/rl/reward_scheduler.py::RewardScheduler(mode="joyai_paper")` | **项目选择（论文未披露）**：具体切换步数 `joyai_switch_step`（Pilot 中设 6，正式训练可配 200）及是否归一化使权重和为 1 (`joyai_normalize=True`)。 |
| HSK 三阶段课程 | 非论文内容 | `sft/rl/reward_scheduler.py::RewardScheduler(mode="hsk_curriculum")` | **明确标为 `PROJECT_SPECIFIC`**：阶段 1（内容/数字）-> 阶段 2（音色/自然度）-> 阶段 3（语速/停连/考试专项）。 |

