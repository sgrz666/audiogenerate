# 项目状态与验收清单一览 (`STATUS.md`)

- **更新时间**: 2026-12-15
- **独立工作区**: `/data/shangguanrz/projectsss/speakgenerate/ming-rl-20261214-01/work` (分支 `feature/ming-official-sft-rl`)
- **测试 GPU**: `NVIDIA RTX 6000D` (`CUDA_VISIBLE_DEVICES=2`, 确认空闲后使用)
- **环境**: Python `3.12.14`, PyTorch `2.8.0+cu128`, Transformers `4.46.3`, PEFT `0.20.0`, Sherpa-ONNX `2.0.1`, ONNXRuntime-GPU `1.26.0`, Pytest `9.1.1`

---

## 1. 12 类强制测试验收总表 (`01-requirements.md` §11)

| # | 强制测试项 | 状态 | 实测证据 / 位置 |
|---|---|---|---|
| 1 | 官方 SFT 回归测试 | **已实现并验证** | GPU 2 复跑 `$JOB/runs/recheck.G5fIiXGs` 与 `$JOB/runs/regression/train.jsonl` 逐位一致 (`diff` 0 字节)；`check_handoff.py` 通过 |
| 2 | FM Loss 与官方实现一致性测试 | **已实现并验证** | `tests/test_flow.py` 通过 (`mean`/`sum_and_count`/`details`/共享 `noise,time`/掩码/可微性) |
| 3 | Group Advantage 正负方向与零方差测试 | **已实现并验证** | `tests/test_grow.py`（与 `upstream/GROW` 数值梯度逐位一致、正负方向、零方差跳过、CER 全零检测、非有限值拒绝、JoyAI 全局 batch std） |
| 4 | LoCA 局部优势均值守恒测试 | **已实现并验证** | `tests/test_loca.py`（完整复算论文 Figure 1 与 Eq. 5/9 零均值守恒） |
| 5 | LoCA 未知区域与 Padding Mask 测试 | **已实现并验证** | `tests/test_loca.py`（未知 `-1` 增量为 0、padding 屏蔽、尾段未知、80ms 漏字窗、同音中和、0.3s 宽限异常静音覆写） |
| 6 | 双侧阈值梯度测试 | **已实现并验证** | `tests/test_loca.py`（四象限与精确边界 `E==l, E==u` 停止回归梯度，且 `β·D_ref` 锚点梯度保持有效） |
| 7 | DiffusionNFT 公式和梯度方向测试 | **已实现并验证** | `tests/test_diffusion_nft.py`（Ming 时间方向转换 `x1 = x_t + (1-t_M)v_M` 与 NVIDIA SD3 损失和梯度逐位一致、`return_decay`、EMA、StatTracker） |
| 8 | LoRA 注入及实际梯度传播测试 | **已实现并验证** | GPU 实测 `dit_lora` (`524,288`)、`ar_lora` (`1,081,344`)、`ar_dit_lora` (`1,605,632`)、`dit_full`、`full`，AR/DiT 各自梯度范数与参数差均非零 |
| 9 | 冻结模型无梯度测试 | **已实现并验证** | 全部 GPU 运行均通过 `PolicyManager.verify_invariants()`（`reference_unchanged=True, frozen_unchanged=True, reference_no_grad=True`, `step0_ref_diff=0.0`） |
| 10 | Checkpoint 保存与断点恢复测试 | **已实现并验证** | `ar_dit_lora` step 1->2 续训与不中断运行 `max_abs_diff < 1e-5`；`DiffusionNFT` step 4->5 完整恢复 `old_state` + `ema_state` + `reference_digest`；`sft.export` 合并导出并通过原生 `MingTTS` 推理 |
| 11 | Rollout 更新后的策略版本一致性测试 | **已实现并验证** | 每次更新递增 `policy_version`（NFT 同步递增 `old_policy_version`），每步 `train.jsonl` 记录 `rollout_version` / `policy_version` / `old_policy_version` |
| 12 | 真实 GPU 端到端训练测试 | **已实现并验证** | 已完成 6 模式验证、历史 4×4 复现、E0–E7 全矩阵及 4 组组件消融（共 19 次真实 GPU 运行，`comparison_e0_e7.json`） |

---

## 2. 模块状态明细

### 已实现并验证
- `fm/CFM.py`：官方 CFM 扩展 `reduction="details"` 与共享 `(noise, time)`。
- `sft/model.py`：公共 `DenseSFT.forward_acoustic_conditions` 与 `forward(..., replay=True)`。
- `sft/train.py`、`sft/checkpoint.py`、`sft/export.py`：官方统一入口支持 `training_mode: sft | rl`、完整 RL 断点续训、合并 `A_best.pt` + AR/DiT LoRA 导出。
- `sft/rl/policy.py`：`apply_sft_checkpoint`（437 键 100% 校验）、6 模式动态注入、冻结 post-SFT `reference` 与 NFT `old_network`（共享 AudioVAE）、GPU 高速参数指纹与不变量校验、`return_decay`。
- `sft/rl/rollout.py` & `sft/rl/replay.py`：Ming 原生 ODE rollout、`PromptCache`、滑动 history 克隆、`latent_replay` 与 GROW 算法 1 单次编码 `waveform_reencode`、一致性与 step-0 等价性校验。
- `sft/rl/advantages.py` & `sft/rl/losses/{grow,loca,diffusion_nft}.py`：GROW、LoCA、DiffusionNFT 完整实现与全量单测+GPU 实测。
- `sft/rl/local_alignment.py` & `sft/rl/local_credit.py`：LoCA 附录 B 时间->帧->Patch 映射与 Eq. 5 零均值局部优势。
- `sft/rl/ema.py` & `sft/rl/stat_tracking.py`：NVIDIA 官方评估 EMA 与每 prompt 统计跟踪器。
- `sft/rl/reward_scheduler.py`：`static`、`joyai_paper` (5:1→1:5)、`hsk_curriculum` (三阶段)。
- `sft/rl/rewards.py`：SenseVoiceSmall INT8 CTC 强制对齐、ERes2Net 训练音色、独立 CAM++ 评测音色、SileroVAD v5.1.2、语速 (整体/有效 CPM)、停顿测量、数字准确率、Distill-MOS。
- `sft/rl/prepare_hsk_splits.py` & `sft/rl/eval_compare.py`：试卷级零泄漏划分与 12 组配对 Bootstrap 95% 置信区间评测。
- 全部 7 份要求文档：`OFFICIAL_SFT_AUDIT.md`, `ARCHITECTURE.md`, `SOURCE_MIGRATION.md`, `PAPER_MIGRATION.md`, `REWARD_DESIGN.md`, `TRAINING_GUIDE.md`, `EXPERIMENTS.md`, `STATUS.md`。

### 已实现但尚未在多卡 DDP 上验证
- **多卡 DDP RL 训练**：当前单卡 GPU 2 已完整验证；官方 SFT 保留原有 DDP 路径未破坏，但 RL `trainer.py` 当前固定单卡执行，多卡 DDP 全局分母与各 rank 同步待后续有连续多张空闲卡时补充验证。

### 部分迁移 / 未启用（如实披露）
- **多音字与音素发音奖励 (`phoneme` / `polyphone`)**：当前共享 Python 环境缺少 `pypinyin` 与经核实的中文声学音素强制对齐器。按任务约束（禁止凭 ASR 汉字计多音字正确），已输出 `polyphone_missing_rate = 1.0` 并在配置校验层显式禁用 `reward.phoneme > 0`；LoCA 局部对齐中的 `reference_phonemes`/`hypothesis_phonemes` 同音中和逻辑已实现并通过单元测试，在线训练待接入可靠 G2P 后开启。
- **500–1000 条正式大规模训练**：Pilot 实测显示 `A_best.pt` 已有极低 CER（`0.68%`），组内 CER 方差稀疏；已按规范记录阻塞与难例挖掘建议，未盲目消耗大算力。
- **人工盲听相关性验证**：已保留全部配对试听音频于 `$JOB/runs/rl/*/eval_after/`，待人工听评后做 Spearman/Kendall 一致性分析。

---

## 3. 与原论文的差异摘要
- **GROW**: 底座替换为官方 Ming 0.5B；ASR/声纹使用本地 SenseVoiceSmall INT8 + ERes2Net；同时保留官方 `waveform_reencode` + `frame_mean` 与轻量 `latent_replay` + `utterance_mean` 供消融。
- **LoCA**: 无已核实公开训练源码，严格按论文 Eq. 5–7 与附录 B 重新实现；ASR 对齐使用本地 SenseVoiceSmall CTC（替代论文 Qwen3-ASR + forced aligner）。
- **DiffusionNFT**: 推导并验证 Ming 前向流时间方向转换 $\hat{x}_1 = x_t + (1-t_M)v_M$；参考模型采用合并 `A_best.pt` 后的独立冻结副本（共享 AudioVAE），杜绝 `disable_adapter()` 误回退至 Base Ming。
- **JoyAI-Voice 2.0**: 未改动 Ming 主干为语义-声学双表征；`joyai_paper` 严格按论文 `5:1→1:5` 与全局 batch 标准差实现，具体切换步数、权重归一化与中文 CER 均明确标注为项目选择；`hsk_curriculum` 三阶段明确标注为 `PROJECT_SPECIFIC`。

