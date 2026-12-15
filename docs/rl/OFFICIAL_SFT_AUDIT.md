# Ming 3.0 TTS 0.5B 官方 SFT 源码审计报告 (`OFFICIAL_SFT_AUDIT.md`)

- **上游基座仓库**: `inclusionAI/Ming-3.0-tts`
- **固定 Commit SHA**: `c88c023ea6ccc08fd1e7a1d289cb6246c21deff1` (MIT)
- **工作区路径**: `$JOB/work/ming` (分支 `feature/ming-official-sft-rl`)
- **模型权重**: `Ming-3.0-tts-0.5b/model.safetensors` (`SHA256: 45c4d78d8ad6b1d942e3da86ba035fece02de569f7b2ca7e9d121dfaf18d674c`)
- **SFT 初始适配器 (`A_best.pt`)**: `SHA256: 9be91bfd14278372dfd78457c0d13a96f096fd1bd17cbbdc06bf0f1cf1012a4b` (437 个张量，206,114,370 参数：`model` AR LoRA `1,081,344` + `linear_proj_audio` `101,740,416` + `flowloss` `103,117,888` + `stop_head` `1,794` + `spk_head` `172,928`)

---

## 1. 官方 SFT 完整调用链与张量形状

| 阶段 | 文件与函数 | 关键实现与实测张量形状 (`Ming-3.0-tts-0.5b`) |
|---|---|---|
| 1. 入口与配置 | `sft/train.py::main()`, `read_config()` | YAML 严格白名单校验；保留 `training_mode=sft` 原始行为，新增 `training_mode=rl` 分发至 `sft.rl.trainer.run_rl_training`。 |
| 2. 数据与批规划 | `sft/data.py::TTSDataset`, `batch_plan()`, `identity_collate()` | 加载 JSONL，使用 `sf.read` 读第一声道并重采样到 `44100 Hz`；动态按 `max_tokens_per_batch` 分桶；计算确定性 `dataset.fingerprint`。 |
| 3. 文本与前缀构造 | `sft/data.py::prefix_for()` -> `prompt_contract.build_input_ids()` | 构造 `<im_start>system...<im_start>user...speaker_1:<vision_start><vision_pad><vision_end> Text input: <prompt_text><text><im_end><im_start>assistant<audio><audioPatch>*N_ref`。 |
| 4. AudioVAE 编解码 | `sft/model.py::DenseSFT.encode()` -> `network.audio.encode_latent()` | `sample_rate=44100`, `enc_kwargs.hop_size=882`, `audio.patch_size=4` -> 每帧 `3528` 采样点 (`80 ms`, `12.5 Hz`), `latent_dim=64`。AudioVAE 保持冻结 (`BF16`, `eval()`)；输出 `[L, 64]`。 |
| 5. 说话人条件 | `sft/model.py::DenseSFT.speaker()` -> `SpkembExtractor(campplus.onnx)` | 重采样到 `16 kHz` 提取 `[192]` 向量，经 `network.spk_head` 投影到 `896` 维注入 `speaker_slots[0]`。SFT 训练默认 `speaker_dropout=0.5`；RL 回放强制 `speaker_dropout=0.0` 并共享缓存 `_speaker`。 |
| 6. Patch 与 History 构造 | `sft/model.py::DenseSFT.forward_acoustic_conditions()` | `Ming-0.5B` 配置 `patch_size=1`, `history_patch_size=1`。目标 `[N, P, 64]` (`N = sum_i ceil(L_i/P)`)；参考与目标经 `linear_proj_audio` (`Aggregator`) 投影为 `[N, 896]` 写入对应 `<audioPatch>` 槽位；历史 `history` 由 `reference[-H:]`（左侧补零）拼接 `target[:-P]` 后 `unfold` 得到 `[N, H, 64]`；有效帧掩码 `valid_mask` 为 `[N, P]` bool。 |
| 7. AR Teacher-Forcing | `sft/model.py::DenseSFT.forward_acoustic_conditions()` -> `llm.model(...)` | 直接调用 `llm.model(inputs_embeds=..., attention_mask=..., position_ids=..., use_cache=False)` 跳过大词表 `lm_head` logits；按 `hidden[i, start-1:start-1+n]` 切片拼接得 `cond` 形状 `[N, 1, 896]`。 |
| 8. Flow Matching DiT | `fm/CFM.py::CFM.forward()` -> `fm/dit.py::DiT.forward()` | Ming 前向流定义：`x_t = (1-t)*x0 + t*x1`, `target_velocity = x1 - x0`, `t ~ U(0,1)`。DiT 深度 `8`、隐藏维度 `1024`、`16` 头；将 `[t+c, x_history, x_now]` 沿序列维拼接过 8 层 `DiTBlock` 和 `FinalLayer`，截取末 `patch_size` 帧作为速度预测 `pred: [N, P, 64]`。`CondEmbedder` 在 `self.training=True` 时以 `0.1` 概率置零条件（CFG dropout）；RL 模式下 `network.eval()` 关闭该随机置零且保留梯度。 |
| 9. Stop Prediction Loss | `sft/model.py::DenseSFT.forward()`, `sft/losses.py::stop_statistics()` | 取 `hidden[i, start-1:start+n]` 经 `stop_head` 预测停止位，忽略末端前 3 个位置 (`n-3:n` 设 `-100`)，正负类分别均值再 `(pos+neg)/2 * 0.01` 加到 `flow_loss`。RL 模式下默认不叠加 `stop_loss`。 |
| 10. 优化、精度与检查点 | `sft/train.py`, `sft/checkpoint.py`, `sft/export.py` | BF16 `autocast` + FP32 主权重 + `AdamW` + Cosine `LambdaLR` + `clip_grad_norm_`；检查点仅保存 `requires_grad` 张量及优化器/调度器/RNG/数据指纹；`export.py` 支持合并 AR 与 DiT LoRA 并导出原生推理目录。 |

---

## 2. 官方 SFT 回归验证基准（真实 RTX 6000D）

在独立空闲卡 `NVIDIA RTX 6000D` (`CUDA_VISIBLE_DEVICES=2`, 88.66/89.17 GB 空闲) 复跑 `regression.yaml`（2 条 HSK 录音、`mode=lora`、`train_heads=[]`、`seed=42`、`lr=1e-5`、1 步 AdamW）：

- **日志目录**: `$JOB/runs/recheck.G5fIiXGs`
- **结果对比**: `diff -u "$JOB/runs/regression/train.jsonl" "$JOB/runs/recheck.G5fIiXGs/run/train.jsonl"` **0 字节差异**
- **逐位一致指标**:
  - `trainable_parameters`: `1,081,344`
  - `loss`: `0.5306702852249146`
  - `flow_loss`: `0.5219640135765076`
  - `stop_loss`: `0.8706282377243042`
  - `gradient_norm`: `0.14308446645736694`
- **CFM 数值单元测试**: `tests/test_flow.py` 通过（验证 `mean`、`sum_and_count`、`details`、共享 `noise/time`、掩码与可微性）。

---

## 3. 旧 `rl-ming` 实现 vs 官方 SFT 改造对比

| 模块 | 旧 `experiments/rl-ming/` | 本次官方 SFT 改造 (`work/ming/sft/`) |
|---|---|---|
| 训练入口 | 独立 `train.py` 脚本 | 统一官方 `python -m sft.train --config <yaml>` (`training_mode: sft \| rl`) |
| 可训练参数范围 | 仅 `head_only` (DiT `final_layer.linear`, `65,600` 参数)；DiT 特征在 `no_grad` 下提取，无法更新 DiT 内部或 AR | 完整 6 种模式：`head_only`, `dit_lora`, `ar_lora`, `ar_dit_lora`, `dit_full`, `full`；通过官方 `DenseSFT.forward_acoustic_conditions` 完整端到端可微反传 |
| 声学前向与回放 | 仅 `latent_replay`（分离条件缓存） | 双路线并存：`latent_replay` 与 GROW 算法 1 `waveform_reencode`（单次 VAE 编码后在 current/ref/old 间共享） |
| 损失归约 | 仅按句均值 + 自定义 `pstdev` 下限 | 同时支持 GROW 官方 `frame_mean` + 样本标准差、项目 `utterance_mean` + `legacy_floor`、JoyAI `joyai_global_batch` |
| 优化算法 | 仅简化版 GROW | GROW（官方源码迁移）、LoCA（逐帧信用+双侧阈值+四组合消融）、NVIDIA DiffusionNFT（时间方向转换+old EMA） |
| 检查点与导出 | 自定义 `head` 字典 | 复用官方 `sft/checkpoint.py`（支持完整断点恢复）与 `sft/export.py`（自动先合并 `A_best.pt`，再恢复并合并 AR+DiT LoRA 导出原生模型） |

