# 源码迁移清单 (`SOURCE_MIGRATION.md`)

## 1. 上游仓库与固定版本

| 上游仓库 | Commit SHA / 校验 | 许可证 | 使用方式与合规说明 |
|---|---|---|---|
| `inclusionAI/Ming-3.0-tts` | `c88c023ea6ccc08fd1e7a1d289cb6246c21deff1` | MIT | 官方底座，保留 `LICENSE` 与 `LEGAL.md` |
| `yanghaha0908/GROW` | `1527cdf0c1856b3edcd8bb8a36de82602ca4fd55` | MIT | 迁移优势归一化、多奖励融合与加权 FM+锚点损失，保留署名与 `licenses/GROW` |
| `NVlabs/DiffusionNFT` | `cbb14f84b8312b620390dfcbe2fab69c1383b104` | Apache-2.0 | 迁移 `return_decay`、NFT 正/负隐式速度损失、`EMAModuleWrapper`、`PerPromptStatTracker`，保留版权、许可证与 `licenses/DiffusionNFT` 及改动说明 |
| `sgrz666/audio-gen` | `8cf3ae58f06b32785ff3ac8028dc8b278991d08b` | 内部项目（未见 LICENSE） | 复用 Mandarin 音频重采样、CER 归一化、历史 4x4 设定与 CAM++ 独立复测逻辑 |
| 服务器现有 `exam_rl/` | `data.py` `4eca3be9...`, `reward.py` `e625607b...`, `policy.py` `498fbb3c...`, `compare.py` `51498001...` | 项目内部 | 复用无泄漏数据校验、SenseVoiceSmall CTC 强制对齐、SileroVAD、停顿测量与配对校验逻辑；**未**使用旧 `objectives.py` 替代论文公式 |

> 注：LoCA (`arXiv:2610.28035`) 与 JoyAI-Voice 2.0 (`arXiv:2610.08834`) 未发现已核实的官方完整 RL 训练源码，相关算法严格按论文公式与附录实现并明确标为 `REIMPLEMENTED` 或 `PROJECT_SPECIFIC`。

---

## 2. 函数级源码迁移映射表

| 目标文件 | 目标函数 / 类 | 上游仓库 | 源文件 | 原始函数 / 行号 | 分类 | 修改内容 | 验证状态 |
|---|---|---|---|---|---|---|---|
| `fm/CFM.py` | `CFM.forward` | `Ming-3.0-tts` | `fm/CFM.py` | `CFM.forward` | `ADAPTED` | 新增可选 `noise`/`time` 与 `reduction="details"` 返回逐帧误差及中间量；保留 `mean`/`sum_and_count` 逐位一致 | `tests/test_flow.py` + SFT 回归通过 |
| `sft/model.py` | `DenseSFT.forward_acoustic_conditions`, `forward` | `Ming-3.0-tts` | `sft/model.py` | `DenseSFT.forward` | `ADAPTED` | 拆出公共声学条件前向，支持 `_latent`/`_prompt_latent`/`_speaker` 与 `replay=True` | SFT 逐位回归通过 + GPU rollout 一致性通过 |
| `sft/train.py` | `read_config`, `main` | `Ming-3.0-tts` | `sft/train.py` | `read_config`, `main` | `ADAPTED` | `training_mode=sft` 零变更；新增 `training_mode=rl` 严格校验与分发 | `tests/test_rl_config.py` + SFT 回归通过 |
| `sft/checkpoint.py` | `save_checkpoint`, `restore_parameters` | `Ming-3.0-tts` | `sft/checkpoint.py` | 同名函数 | `ADAPTED` | 增加可选 `extra` (`rl_state`) 及 `keep_last_checkpoints=0` 禁用自动清理 | GPU 断点续训一致通过 (`ar_dit_lora` + `DiffusionNFT`) |
| `sft/export.py` | `export_network`, `main` | `Ming-3.0-tts` | `sft/export.py` | 同名函数 | `ADAPTED` | 支持导出前先合并 `init_adapter_path`，并同时合并 AR 与 DiT LoRA | GPU 合并导出与原生 `MingTTS` 推理通过 |
| `sft/rl/advantages.py` | `grpo_normalize` | `GROW` | `src/DiTAR/model/ditar/dit_ar_orw.py` | `_grpo_normalize` (L242-248) | `REUSED` | 保持样本标准差 (`unbiased=True`) + `1e-8`，增加非有限值检查 | `tests/test_grow.py` 数值与梯度一致 |
| `sft/rl/advantages.py` | `compute_group_advantages` | `GROW` / `audio-gen` / JoyAI 论文 | `dit_ar_orw.py` (L306-348), `train.py` (`group_weights`) | 同左 | `ADAPTED` | 保留官方 `grpo`/`exp`/`exp_softmax` 与独立归一化；新增 `legacy_floor` 与 `joyai_global_batch` 开关及 CER 全零检测 | `tests/test_grow.py` 通过 |
| `sft/rl/losses/grow.py` | `compute_grow_loss` | `GROW` | `src/DiTAR/model/ditar/dit_ar_orw.py` | `_compute_orw_loss` (L428-442) | `ADAPTED` | 替换 DiTAR 张量布局为 Ming 打包 patch 布局；保留官方 `frame_mean` 并新增 `utterance_mean` 归约 | `tests/test_grow.py` 与上游逐位一致 |
| `sft/rl/policy.py` | `return_decay` | `DiffusionNFT` | `scripts/train_nft_sd3.py` | `return_decay` (L169-190) | `REUSED` | 原样迁移 `decay_type` 0/1/2 衰减曲线 | `tests/test_diffusion_nft.py` 通过 |
| `sft/rl/policy.py` | `apply_sft_checkpoint` | 服务器 `ming_segment.py` | `scripts/app/ming_segment.py` | `apply_adapter` (L31-48) | `ADAPTED` | 合并 AR LoRA 并复制全部声学头，增加 100% 键覆盖率与形状校验 | GPU 实测 `A_best.pt` 437 键完整加载 |
| `sft/rl/policy.py` | `configure_policy`, `PolicyManager` | `Ming-3.0-tts` | `sft/model.py::configure_training` | 同左 | `PROJECT_SPECIFIC` | 动态搜集 DiT attention Linear；管理 6 模式、冻结 post-SFT `reference` 与 NFT `old` 策略（共享 AudioVAE） | GPU 全 6 模式梯度、参数差与不变量验证通过 |
| `sft/rl/rollout.py` | `PromptCache`, `rollout_utterance` | `Ming-3.0-tts` / `exam_rl` | `ming_tts.py`, `modeling_bailingmm.py`, `exam_rl/policy.py` | `prepare_prompt`, `sample`, `rollout` | `ADAPTED` | 复用官方前补零对齐与原生 `sample`/`decode`；hook `flowloss.sample` 克隆滑动 `history` 与 `condition` | GPU 真实 rollout 验证通过 |
| `sft/rl/replay.py` | `build_replay_rows`, `replay_forward_models`, `verify_rollout_replay_consistency` | `GROW` / `Ming-3.0-tts` | `dit_ar_orw.py` (L350-389), `sft/model.py` | `forward` | `ADAPTED` | 实现 `latent_replay` 与 GROW 算法 1 单次编码 `waveform_reencode`，共享 `(noise, time)` | GPU 一致性 & Step-0 等价验证通过 |
| `sft/rl/losses/diffusion_nft.py` | `reconstruct_clean_ming`, `compute_diffusion_nft_loss` | `DiffusionNFT` | `scripts/train_nft_sd3.py` | L909-978 | `ADAPTED` | 推导并实现 Ming 时间方向转换 `x1 = x_t + (1-t_M)*v_M`、变长有效帧掩码、独立 `nft_beta`/`kl_beta` | `tests/test_diffusion_nft.py` 与 SD3 逐位一致 |
| `sft/rl/ema.py` | `EMAModuleWrapper` | `DiffusionNFT` | `flow_grpo/ema.py` | `EMAModuleWrapper` | `REUSED` | 直接迁移评估用 EMA 封装，补充 `state_dict`/`load_state_dict` 断点字段 | `tests/test_diffusion_nft.py` 通过 |
| `sft/rl/stat_tracking.py` | `PerPromptStatTracker` | `DiffusionNFT` | `flow_grpo/stat_tracking.py` | `PerPromptStatTracker` | `REUSED` | 直接迁移每 prompt 奖励统计跟踪器 | `tests/test_diffusion_nft.py` 通过 |
| `sft/rl/local_alignment.py` | `align_errors_to_frames`, `deletion_boundary_span`, `project_span_to_frames` | LoCA 论文 + `exam_rl/reward.py` | 2610.28035 §3.2 & App. B; `exam_rl/reward.py` | `build_patch_credit`, `_neighbor_span` | `REIMPLEMENTED` | 严格按附录 B 实现 `[floor(sL/D), ceil(eL/D))`、80ms 漏字窗、尾段未知、同音中和与 0.3s 宽限异常静音覆写 | `tests/test_loca.py` 通过 |
| `sft/rl/local_credit.py` | `compute_local_advantages` | LoCA 论文 | 2610.28035 §3.2 Eq. 5 & App. B.1 | Eq. (5) | `REIMPLEMENTED` | 仅在每句有效已知帧中心化，保证 `sum(delta)=0` 且未知/padding 增量为 0 | `tests/test_loca.py` (含 Figure 1 复算) 通过 |
| `sft/rl/losses/loca.py` | `compute_loca_loss` | LoCA 论文 + `GROW` | 2610.28035 §3.3 Eq. 6-7 | Eq. (6)-(7) | `REIMPLEMENTED` | 实现双侧阈值 `l_it`/`u_it` 与 ReLU 梯度截断，支持局部信用与阈值四组合开关 | `tests/test_loca.py` 四象限+边界测试通过 |
| `sft/rl/reward_scheduler.py` | `RewardScheduler` | JoyAI 论文 | 2610.08834 §3.2 Eq. 4 | §3.2 | `REIMPLEMENTED` / `PROJECT_SPECIFIC` | 复现 `5:1 -> 1:5` 比例切换（切换步数与归一化标为项目选择）；新增 3 阶段 `hsk_curriculum` | `tests/test_reward_scheduler.py` 通过 |
| `sft/rl/rewards.py` | `SenseVoiceCTC`, `SileroVAD`, `SpeakerVerifier`, `RewardScorer` | `audio-gen` + `exam_rl/reward.py` | `rewards.py`, `exam_rl/reward.py` | `_SenseVoice`, `_SileroVAD`, `pause_measurements`, `mono_16k` | `ADAPTED` | 训练音色严格用 `eres2net_base.onnx`，`campplus.onnx` 仅作独立评测；增加数字准确度与多音字缺失率透明上报 | GPU 真实评分测试通过 |
| `sft/rl/prepare_hsk_splits.py` | `main`, `split_overlap` | `exam_rl/data.py` | `exam_rl/data.py` | `select_unique`, `split_overlap`, `hard_cases` | `ADAPTED` | 构建试卷级零泄漏训练/验证/困难测试集并输出 `split_audit.json` | 已运行并通过零泄漏断言 |
| `sft/rl/trainer.py` | `validate_rl_config`, `evaluate_policy`, `run_rl_training` | `Ming-3.0-tts` | `sft/train.py` | `main` | `PROJECT_SPECIFIC` | 统一 GROW/LoCA/NFT 在线训练循环、配对评测、不变量检查与完整断点续训 | GPU 19 次端到端训练、E0-E7 与 4 项消融全部通过 |

