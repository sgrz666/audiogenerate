# Ming 官方 SFT + RL 统一架构设计文档 (`ARCHITECTURE.md`)

## 1. 总体架构

本改造直接内嵌于官方 `Ming-3.0-tts` (`sft/` 与 `fm/`)，保留 AudioVAE、AR Transformer (`Qwen2` dense)、`Aggregator` (`linear_proj_audio`)、Flow Matching `DiT`、`CFM`、Tokenizer 与 `prompt_contract`，通过 `training_mode: rl` 切换到在线强化学习闭环。

```mermaid
flowchart TD
    CFG["Unified YAML Config<br/>(sft/train.py::read_config)"] --> MODE{"training_mode"}
    MODE -->|sft| SFT["Official DenseSFT Loop<br/>(Unchanged, Bit-Identical)"]
    MODE -->|rl| RL["Unified RL Trainer<br/>(sft/rl/trainer.py)"]

    RL --> PM["PolicyManager (sft/rl/policy.py)<br/>1. Merge SFT init (A_best.pt)<br/>2. Freeze reference (shared AudioVAE)<br/>3. Inject RL scope (6 modes)<br/>4. Optional frozen old policy (NFT)"]
    PM --> ROLL["Native Ming Online Rollout<br/>(sft/rl/rollout.py)<br/>PromptCache + network.sample + audio.decode"]
    ROLL --> REW["Pluggable CPU RewardScorer<br/>(sft/rl/rewards.py)<br/>SenseVoice CTC + ERes2Net + SileroVAD + DistillMOS"]
    REW --> SCHED["RewardScheduler<br/>(static / joyai_paper / hsk_curriculum)"]
    SCHED --> ADV["Group Advantages<br/>(sft/rl/advantages.py)<br/>grow_official / legacy_floor / joyai_global_batch"]
    ADV --> REPLAY["Differentiable Replay<br/>(sft/rl/replay.py)<br/>latent_replay OR waveform_reencode<br/>Shared (noise, time) -> DenseSFT(replay=True)"]
    REPLAY --> OBJ{"rl_algorithm"}
    OBJ -->|grow| GROW["compute_grow_loss<br/>(sft/rl/losses/grow.py)"]
    OBJ -->|loca| LOCA["align_errors_to_frames -> compute_local_advantages<br/>-> compute_loca_loss (sft/rl/losses/loca.py)"]
    OBJ -->|diffusion_nft| NFT["compute_diffusion_nft_loss<br/>(sft/rl/losses/diffusion_nft.py)<br/>+ sync_old_policy(return_decay)"]
    GROW --> OPT["AdamW + LambdaLR + Invariant Check<br/>+ sft/checkpoint.py + sft/export.py"]
    LOCA --> OPT
    NFT --> OPT
```

## 2. 策略隔离与参考模型正确性

- **先合并 SFT，再切分参考策略**：若直接对基座加 LoRA 后使用 `disable_adapter()` 作为参考策略，会错误退回未适配的 Base Ming 而非 SFT 后的 `A_best`。本实现先通过 `apply_sft_checkpoint` 将 `A_best.pt` 的 96 层 AR LoRA 合并到基础权重并加载全部 4 个声学头（437 张量 100% 校验），随后再 `clone_frozen_network` 冻结 `reference_network`（共享冻结的 `network.audio` AudioVAE 节省显存）。
- **步骤 0 数值等价性**：每次训练在第一步前向后自动验证同输入、同噪声、同时间下 `max|v_cur - v_ref| < 1e-4`（实测 `0.000e+00`）。
- **每步不变量校验**：每次梯度更新后执行 `PolicyManager.verify_invariants()`，校验 `reference_network` SHA-256 哈希零变化、冻结参数哈希零变化、`reference` 全参数 `requires_grad=False` 且 `grad is None`。
- **关闭训练随机丢弃**：RL 回放期间 `network.eval()` 且 `DenseSFT(..., speaker_dropout=0.0)`，确保 DiT `CondEmbedder` 不触发随机 CFG dropout，同时完整保留 PyTorch autograd 梯度图。

## 3. 双回放路线与共享噪声时间

| 路线 | 机制 | 共享不变量 |
|---|---|---|
| `latent_replay` | 直接使用 rollout 生成的 `gen_latent: [L, 64]` 与 `PromptCache` 缓存的 `prompt_latent`、`speaker` | 零重复 VAE 编码；`current`、`reference`、`old` 共享同一批 `rows`、同一组 `(noise, time)` |
| `waveform_reencode` | 按 GROW 算法 1 将前对齐的 `aligned_prompt_waveform` 与生成音频 `gen_wav` 拼接，**仅调用一次** `audio.encode_latent`，在 `L_p = T_p / 3528` 处切分得 `_prompt_latent` 与 `_latent` | 仅编码一次后三模型共享，杜绝三次随机 VAE 后验采样 |

## 4. 目录结构 (`work/ming/`)

```text
ming/
├── fm/CFM.py                        # 官方修改：新增 reduction="details" 与共享 noise/time
├── sft/
│   ├── train.py                     # 官方扩展：保持 SFT 零改动，分发 training_mode=rl
│   ├── model.py                     # 官方扩展：公共 forward_acoustic_conditions 与 replay=True
│   ├── checkpoint.py                # 官方扩展：保存/恢复 rl_state (old_state, ema, versions)
│   ├── export.py                    # 官方扩展：先应用 init_adapter_path，再合并 AR+DiT LoRA
│   └── rl/
│       ├── policy.py                # SFT 合并、6 模式注入、PolicyManager、return_decay
│       ├── rollout.py               # Ming 原生 ODE 采样、PromptCache、历史与条件捕获
│       ├── replay.py                # latent_replay / waveform_reencode 与一致性检验
│       ├── advantages.py            # GROW _grpo_normalize / legacy_floor / JoyAI global batch std
│       ├── rewards.py               # SenseVoiceSmall CTC + ERes2Net + SileroVAD + DistillMOS + CAM++
│       ├── reward_scheduler.py      # static / joyai_paper / hsk_curriculum
│       ├── local_alignment.py       # LoCA Appendix B 时间->帧->Patch 映射
│       ├── local_credit.py          # LoCA Eq. 5 可用性感知零均值局部优势
│       ├── ema.py                   # NVIDIA EMAModuleWrapper
│       ├── stat_tracking.py         # NVIDIA PerPromptStatTracker
│       ├── prepare_hsk_splits.py    # 试卷级无泄漏 HSK 数据划分与审计
│       ├── trainer.py               # 统一在线 RL 训练与配对评测闭环
│       └── losses/
│           ├── grow.py              # GROW _compute_orw_loss (frame_mean / utterance_mean)
│           ├── loca.py              # LoCA Eq. 5-7 (支持局部信用与双侧阈值独立开关)
│           └── diffusion_nft.py     # NVIDIA DiffusionNFT (Ming 时间方向转换)
├── configs/rl/                      # 各模式、算法与消融独立 YAML 配置
└── tests/                           # 单元测试 (CFM, GROW, LoCA, DiffusionNFT, Scheduler, Config)
```

