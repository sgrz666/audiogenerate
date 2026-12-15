# 真实 GPU 实验、消融与配对评测报告 (`EXPERIMENTS.md`)

> 所有结果均来自独立工作区 `$JOB` 在空闲 `NVIDIA RTX 6000D` (`CUDA_VISIBLE_DEVICES=2`, PyTorch `2.8.0+cu128`, Python `3.12.14`) 上的真实运行日志、检查点与配对音频。未验证项与统计不确定性均如实披露，不做跨规模外推。

---

## 1. 固定输入哈希与无泄漏试卷划分

- **0.5B 基座权重**: `$BASE/model.safetensors` (`SHA256: 45c4d78d8ad6b1d942e3da86ba035fece02de569f7b2ca7e9d121dfaf18d674c`)
- **SFT 初始适配器 (`A_best.pt`)**: `$ADAPTER` (`SHA256: 9be91bfd14278372dfd78457c0d13a96f096fd1bd17cbbdc06bf0f1cf1012a4b`, 437 张量 / 206,114,370 参数，来自原版 SFT step 480)
- **固定角色 A 参考音频**: `$DATA/audio/HSK4-1_Q01_U03.wav` (`SHA256: 2ba234c212822ace5447dea81e3e53bc54041349d0d9a3667b863447aa5fb0a3`)
- **数据集清单与零泄漏审计**: `$JOB/datasets/hsk_a/split_audit.json`
  - `pilot_train.jsonl`: 36 条（来自 11 套训练集试卷 `HSK4-2`..`HSK6-outline`）
  - `pilot_eval.jsonl`: 14 条（8 条留出验证集试卷 `HSK3-5, HSK4-3, HSK5-outline, HSK6-5` + 6 条独立人工编写角色 A 困难句 `hard_cases.json`）
  - **跨集重叠校验**: `pilot_train` 与 `pilot_val` / `pilot_hard` / `test_pool` 之间的 `exam_key`、`question_key`、`normalized_text`、`original_sha256` 及 `bigram Jaccard >= 0.85` 交集**全部为 0**。

---

## 2. 第一阶段：官方 SFT 回归、6 种参数范围、续训与导出实测

### 2.1 官方 SFT 逐位回归
- 命令：`python -u -m sft.train --config $JOB/runs/recheck.G5fIiXGs/config.yaml`
- 结果：`diff -u "$JOB/runs/regression/train.jsonl" "$JOB/runs/recheck.G5fIiXGs/run/train.jsonl"` **0 字节差异** (`loss=0.5306702852249146`, `flow_loss=0.5219640135765076`, `stop_loss=0.8706282377243042`, `grad_norm=0.14308446645736694`, `trainable=1,081,344`)。

### 2.2 全 6 种 RL 可训练范围真实 GPU 梯度与不变量实测

| 运行名 | 模式 | 可训练参数量 | 真实更新步 | 末步各模块梯度范数 (`ar / dit / head / other_head`) | 参数改变量 L2 (`ar / dit / head / other_head`) | Step-0 `max\|v-v_ref\|` | 冻结层/参考不变 | 峰值显存 | 日志路径 |
|---|---|---|---|---|---|---|---|---|---|
| `smoke_grow_head_only` | `head_only` | `65,600` | 2/2 | `0 / 0 / 0.0930 / 0` | `0 / 0 / 0.00328 / 0` | `0.0` | PASS | `8.825 GB` | `$JOB/runs/rl/logs/smoke_grow_head_only.log` |
| `legacy_head_only_4x4` | `head_only` | `65,600` | 4/4 | `0 / 0 / 0.0704 / 0` | `0 / 0 / 0.00441 / 0` | `0.0` | PASS | `8.825 GB` | `$JOB/runs/rl/logs/legacy_head_only_4x4.log` |
| `verify_dit_lora` | `dit_lora` | `524,288` | 2/2 | `0 / 0.0137 / 0 / 0` | `0 / 0.00619 / 0 / 0` | `0.0` | PASS | `8.834 GB` | `$JOB/runs/rl/logs/verify_dit_lora.log` |
| `verify_ar_lora` | `ar_lora` | `1,081,344` | 2/2 | `0.0057 / 0 / 0 / 0` | `0.00782 / 0 / 0 / 0` | `0.0` | PASS | `9.678 GB` | `$JOB/runs/rl/logs/verify_ar_lora.log` |
| `verify_ar_dit_lora` | `ar_dit_lora` | `1,605,632` | 2/2 | **`0.0150 / 0.0140`** `/ 0 / 0` | **`0.00751 / 0.00620`** `/ 0 / 0` | `0.0` | PASS | `9.776 GB` | `$JOB/runs/rl/logs/verify_ar_dit_lora.log` |
| `verify_dit_full` | `dit_full` | `103,117,888` | 2/2 | `0 / 0.1710 / 0.1547 / 0` | `0 / 0.11942 / 0.00304 / 0` | `0.0` | PASS | `10.074 GB` | `$JOB/runs/rl/logs/verify_dit_full.log` |
| `verify_full` | `full` | `699,065,794` | 2/2 | `0.0566 / 0.0500 / 0.0475 / 0.0268` | `0.23807 / 0.12678 / 0.00325 / 0.10684` | `0.0` | PASS | `19.369 GB` | `$JOB/runs/rl/logs/verify_full.log` |

- **历史 `head_only` 4×4 复现 (`legacy_head_only_4x4`)**: 4 组×4 候选全部 CER=0（`content_has_signal=false`，准确复现历史结论：仅音色相似度产生组内区分度）；3 条留出×2 种子配对评测中，独立 `CAM++` 余弦相似度从 `0.8079` 提升至 `0.8098` (`+0.00197`, `$JOB/runs/rl/legacy_head_only_4x4/campplus_verification.json`)。
- **`full` 模式无损失路径头显式披露**: `policy_summary.json` 明确列出 `unused_heads_under_flow_rl = ["stop_head.weight", "stop_head.bias"]`（以及未经过 `lm_head`），不将 `requires_grad` 数量混同为有效更新。
- **Rollout 与 `DenseSFT` 回放对齐实测**: `history_max_abs = 0.0`, `first_patch_max_abs = 0.0`, `last_patch_max_abs = 0.0`, `cond_rel_rms = 0.0119`（BF16 KV-cache 与全序列 SDPA 数值差异范围内）。
- **断点续训一致性验证**:
  - `ar_dit_lora`（step 1 断点续训至 step 2 vs 不中断 2 步）：通过 `max_abs_diff < 1e-5` 断言，`policy_version` 均精确等于 `2`。
  - `DiffusionNFT` (`verify_nft_resumed` 从 `e4_diffusion_nft` step 4 续训至 step 5)：完整恢复 `trainable`、`old_state`、`ema_state`、`optimizer`、`scheduler`、`rng_states` 并校验 `reference_digest`，产出的 step 5 检查点 `policy_version=5, old_policy_version=5`。
- **合并导出与原生推理验证**: `sft.export` 合并 `A_best.pt` + `verify_ar_dit_lora` step 2 权重导出至 `$JOB/runs/rl/exported_ar_dit_lora`，经官方 `MingTTS.synthesize` 成功合成 2.72s 正常音频 (`native_infer_check.wav`)。

---

## 3. 第二阶段：E0–E7 主实验矩阵与组件消融（统一 `dit_lora`, `pilot_eval` 14 条配对评测）

所有 RL 组（E2–E7 与 4 组消融）共享完全相同的 SFT 初始化 (`A_best.pt`)、`dit_lora` (`r=8, alpha=16, 524,288` 参数)、学习率 `1e-5`、评测集 (`pilot_eval.jsonl`, 14 条，共 296 字符，含 4 条数字句) 与固定随机种子 `71`。E2–E6 均使用等预算 `32` 条在线训练 rollout（E7 为 3 阶段 × 3 步 = 36 条；4 组消融各 4 步 = 16 条）。

> 指标分母与缺失披露：`CER` 分母 = `296` 字符；`Number Acc` 分母 = `4` 条含数字句；`Polyphone` 因缺少经核实的中文上下文 G2P 与声学音素验证器，**缺失率 = `100%`（未启用）**；`ERes2Net` 为训练用音色器，`CAM++` 为独立未参与训练的复测音色器（注：Ming 原生条件提取器另使用基座目录 `campplus.onnx`）。

| 实验组 | 配置说明 | Micro CER ↓ | ERes2Net SIM ↑ | 独立 CAM++ SIM ↑ | 语速 (整体/有效 CPM) | 停顿分 ↑ | Distill-MOS ↑ | 数字准确率 (n=4) | Stop / Severe | 均值 RTF | 峰值显存 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `E0_base` | Base Ming 0.5B（无训练） | `0.0101` | `0.8215` | `0.8278` | `186.5 / 195.3` | `0.9697` | `4.051` | `1.00` | `1.00 / 0.00` | `0.84` | — |
| `E1_sft_A_best` | 官方 SFT (`A_best.pt` 合并) | `0.0068` | `0.8193` | `0.8323` | `195.7 / 211.0` | `0.9203` | `4.583` | `1.00` | `1.00 / 0.00` | `0.85` | — |
| `E2_grow` | GROW (`frame_mean`, `latent_replay`, 8步×G=4) | `0.0068` | **`0.8275`** | `0.8367` | `194.6 / 210.8` | `0.9240` | **`4.597`** | `1.00` | `1.00 / 0.00` | `1.24` | `8.835 GB` |
| `E3_grow_loca` | GROW + 完整 LoCA (`α=0.2, m±=0.1, ρ=0.5`, 8步×G=4) | `0.0068` | `0.8217` | `0.8332` | `195.0 / 210.3` | **`0.9460`** | `4.581` | `1.00` | `1.00 / 0.00` | `1.25` | `8.835 GB` |
| `E4_diffusion_nft` | NVIDIA DiffusionNFT (`β_nft=0.5, β_kl=1e-3, decay_type=1`, 8步×G=4) | `0.0068` | `0.8235` | `0.8346` | `194.5 / 211.0` | `0.9020` | `4.573` | `1.00` | `1.00 / 0.00` | `1.56` | `11.638 GB` |
| `E5_nft_joyai` | DiffusionNFT + JoyAI (`5:1→1:5`, `joyai_global_batch`, 8步×2×G=2) | `0.0068` | `0.8222` | `0.8311` | `193.1 / 210.6` | `0.8985` | `4.593` | `1.00` | `1.00 / 0.00` | `1.38` | `11.638 GB` |
| `E6_loca_joyai` | LoCA + JoyAI (`5:1→1:5`, `joyai_global_batch`, 8步×2×G=2) | `0.0068` | `0.8233` | `0.8336` | `195.8 / 211.3` | `0.9431` | `4.593` | `1.00` | `1.00 / 0.00` | `1.38` | `8.835 GB` |
| `E7_hsk_curriculum` | LoCA + HSK 三阶段课程 (`3/3/3` 步×G=4, 含语速/停顿/MOS/数字) | `0.0068` | `0.8196` | `0.8315` | `194.9 / 211.5` | `0.8916` | `4.586` | `1.00` | `1.00 / 0.00` | `1.24` | `8.835 GB` |
| `Abl_waveform_reencode` | GROW + `waveform_reencode`（算法 1 拼接单次编码，4步×G=4） | `0.0101` | `0.8210` | `0.8324` | `195.7 / 211.2` | `0.9387` | `4.581` | `1.00` | `1.00 / 0.00` | `1.24` | `8.835 GB` |
| `Abl_utterance_mean` | GROW + `utterance_mean`（按句等权归约，4步×G=4） | `0.0068` | `0.8223` | **`0.8381`** | `194.3 / 211.1` | `0.8811` | `4.594` | `1.00` | `1.00 / 0.00` | `1.24` | `8.835 GB` |
| `Abl_loca_credit_only` | GROW + 仅 LoCA 局部信用（关闭阈值，4步×G=4） | `0.0068` | `0.8236` | `0.8368` | `193.6 / 210.4` | `0.9191` | `4.596` | `1.00` | `1.00 / 0.00` | `1.24` | `8.835 GB` |
| `Abl_loca_thresh_only` | GROW + 仅 LoCA 双侧阈值（关闭局部信用，4步×G=4） | `0.0068` | `0.8233` | `0.8360` | `195.0 / 211.9` | `0.9123` | `4.582` | `1.00` | `1.00 / 0.00` | `1.26` | `8.835 GB` |

### 3.1 配对 95% Bootstrap 置信区间（相对 `E1_sft_A_best`, 1500 次按句簇抽样，`comparison_e0_e7.json`）

| 对比 | `delta_micro_cer` 95% CI | `delta_eres2net_sim` 95% CI | `delta_campplus_sim` 95% CI | `delta_severe_rate` 95% CI |
|---|---|---|---|---|
| `E1_vs_E0` | `[-0.01172, 0.00000]` | `[-0.01229, +0.00668]` | `[-0.00855, +0.01748]` | `[0.0, 0.0]` |
| `E2_grow` vs `E1` | `[0.0, 0.0]` | **`[+0.00037, +0.01596]`** | `[-0.00373, +0.01208]` | `[0.0, 0.0]` |
| `E3_grow_loca` vs `E1` | `[0.0, 0.0]` | `[-0.00464, +0.01027]` | `[-0.00674, +0.00776]` | `[0.0, 0.0]` |
| `E4_diffusion_nft` vs `E1` | `[0.0, 0.0]` | `[-0.00068, +0.00979]` | `[-0.00674, +0.01087]` | `[0.0, 0.0]` |
| `E5_nft_joyai` vs `E1` | `[0.0, 0.0]` | `[-0.00318, +0.00960]` | `[-0.00873, +0.00638]` | `[0.0, 0.0]` |
| `E6_loca_joyai` vs `E1` | `[0.0, 0.0]` | `[-0.00274, +0.01135]` | `[-0.00596, +0.00786]` | `[0.0, 0.0]` |
| `E7_hsk_curriculum` vs `E1` | `[0.0, 0.0]` | `[-0.00733, +0.00780]` | `[-0.00932, +0.00746]` | `[0.0, 0.0]` |
| `Abl_waveform_reencode` vs `E1` | `[0.0, +0.01053]` | `[-0.00524, +0.00901]` | `[-0.00961, +0.00869]` | `[0.0, 0.0]` |
| `Abl_utterance_mean` vs `E1` | `[0.0, 0.0]` | `[-0.00275, +0.00907]` | `[-0.00148, +0.01330]` | `[0.0, 0.0]` |
| `Abl_loca_credit_only` vs `E1` | `[0.0, 0.0]` | `[-0.00311, +0.01371]` | `[-0.00373, +0.01333]` | `[0.0, 0.0]` |
| `Abl_loca_thresh_only` vs `E1` | `[0.0, 0.0]` | `[-0.00267, +0.01082]` | `[-0.00499, +0.01103]` | `[0.0, 0.0]` |

---

## 4. 关键实验发现与大规模训练前决策建议

1. **算法闭环与显存/耗时特性**：
   - `GROW` / `LoCA` (`dit_lora`) 峰值显存仅 `8.835 GB`，单步更新 `0.50–2.52s`，主要耗时在线采样（`71–95s/步`，4 条长 HSK5–6 语音）；`DiffusionNFT` 因常驻 `old_network` 峰值显存 `11.638 GB`，`return_decay(decay_type=1)` 正常按 `0.0 -> 0.001 -> 0.002...` 滑动更新。
2. **回放路线消融 (`waveform_reencode` vs `latent_replay`)**：
   - 两条路线实测结果确实不同（`waveform_reencode` 在 4 步下出现 1 字额外替换使 `CER=0.0101`，但停顿分升至 `0.9387`；`latent_replay` 保持 `CER=0.0068` 且 `ERes2Net` 与 `CAM++` 更高），验证了任务书“不得默认两者数学等价”的要求。
3. **关于 CER 稀疏性与是否直接启动 500–1000 条正式训练的诚实结论**：
   - 在本轮 Pilot 中，`E1 (A_best.pt)` 的基础中文识别率已经极高（`pilot_eval` 仅 2/296 错字，`CER=0.68%`），导致 `pilot_train` 中绝大多数步的组内 CER 方差为 0（`content_has_signal` 为 `0/8` 或 `1/8`），本轮 RL 更新主要受音色相似度与（在 E7 中）语速/停顿/MOS 驱动。
   - **暂不建议直接盲目启动 500–1000 条大训练**：建议在下一阶段先（a）用 `A_best.pt` 对全量语料及多音字/绕口令/复杂数字文本做离线难例挖掘，筛选真正具有组内 CER 区分度的样本池；（b）在共享环境补齐经核实的中文上下文 G2P 与声学音素强制对齐器以启用多音字奖励；（c）结合人工盲听评分验证奖励相关性后再扩大到 500–1000 条、G=4–8 正式训练。
4. **磁盘与产物路径**：
   - 所有训练日志：`$JOB/runs/rl/logs/*.log`
   - 所有检查点、配对音频、逐句指标与总对比：`$JOB/runs/rl/<exp_name>/{train.jsonl,report.json,eval_after/,checkpoints/}` 与 `$JOB/runs/rl/comparison_e0_e7.json`
   - 合并导出原生模型与试听音频：`$JOB/runs/rl/exported_ar_dit_lora/`

