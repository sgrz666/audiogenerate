# V2 严格消融实验矩阵与难例挖掘方案（`ABLATION.md`）

## 1. 严格控制变量前提

`ming/configs/rl_v2/` 下全部 V1–V8 及局部单维 / Leave-One-Out 消融配置已通过 `tests/test_v2_configs.py` 自动断言等预算一致性：

- **相同初始化**：`Ming-3.0-tts-0.5b` + 官方 SFT `A_best.pt`
- **相同可训练范围**（主矩阵）：`dit_lora`（`rank=8`, `alpha=16`）；AR+DiT LoRA 另设独立对照 `v6_ar_dit_lora.yaml`，不同时变动多个因素
- **相同 Rollout 预算**：`group_size=4`, `flow_steps=10`, `cfg=2.0`, `sigma=0.25`, `latent_replay`, `FP32 Loss`, Reference Policy 固定
- **相同训练文本顺序、相同步数、相同随机种子与评测集**

---

## 2. 主实验矩阵（V0–V8）

| 实验编号 | 配置文件 (`ming/configs/rl_v2/`) | 算法 / 信用分配 | 全局奖励与标准化 | 内容约束 / 调度 |
| :---: | :--- | :--- | :--- | :--- |
| **V0** | `eval_compare.py --suite v2 --run-baselines` | SFT `A_best` 基线 | — | 非劣效内容基准 |
| **V1** | `v1_grow_cer70_sim30.yaml` | 原始 GROW (`sentence`) | CER 70% + SIM 30% (`grow_official`) | 关闭 / `static` |
| **V2** | `v2_grow_quality_first.yaml` | GROW (`sentence`) | Quality First (`robust_quality`) | 关闭 / `quality_first` |
| **V3** | `v3_content_loca_quality_first.yaml` | 原始内容 LoCA (`local`) | Quality First (`robust_quality`) | 关闭 / `quality_first` |
| **V4** | `v4_multireward_loca_credit_only.yaml` | Multi-Reward LoCA（仅局部修正） | Quality First (`robust_quality`) | 关闭 / `quality_first` |
| **V5** | `v5_multireward_loca_thresh_only.yaml` | Multi-Reward LoCA（仅双侧阈值） | Quality First (`robust_quality`) | 关闭 / `quality_first` |
| **V6** | `v6_multireward_loca_full.yaml` | 完整 Multi-Reward LoCA | Quality First (`robust_quality`) | 关闭 / `quality_first` |
| **V7** | `v7_multireward_loca_content_guard.yaml` | 完整 Multi-Reward LoCA | Quality First (`robust_quality`) | **开启 ContentGuard** |
| **V8** | `v8_multireward_loca_reliability_dynamic.yaml` | 完整 Multi-Reward LoCA | Quality First (`robust_quality`) | ContentGuard + **`reliability_dynamic` + `reliability_adaptive`** |

---

## 3. 局部维度单维消融、Leave-One-Out 与扩展对照

- **单维度局部信用消融（基于 V7）**：
  - `ablation_local_only_speaker.yaml`
  - `ablation_local_only_pause.yaml`
  - `ablation_local_only_naturalness.yaml`
  - `ablation_local_only_speaking_rate.yaml`
- **Leave-One-Out 消融（基于 V7）**：
  - `ablation_loo_no_speaker.yaml`
  - `ablation_loo_no_pause.yaml`
  - `ablation_loo_no_naturalness.yaml`
  - `ablation_loo_no_speaking_rate.yaml`
- **局部独立更新消融（Section 5.3）**：`ablation_local_only_update.yaml`（开启 `loca.allow_local_only_update: true`）
- **可训练范围递进对照（Section 8）**：`v6_ar_dit_lora.yaml`（在 V6 验证 `dit_lora` 后单变量切换为 `ar_dit_lora`）
- **梯度归因调试配置（Section 6）**：`debug_gradient_attribution.yaml`

---

## 4. 阶段五：质量难例数据挖掘方案（`sft/rl/mine_hard_samples.py`）

- 严格限定在**训练集**内采样，通过 `verify_no_eval_leakage()` 对独立验证/测试集做 ID 与归一化文本双重防泄漏校验。
- 以当前 `A_best` 多种子采样构建 5 类困难样本池（`content_error`、`speaker_unstable`、`pause_unreasonable`、`low_naturalness`、`speaking_rate_deviation`）并保留 `normal_anchor` 正常样本（默认 `normal_ratio=0.25`）。
- 完整保存原始文本、参考音频、多条真实生成语音、全局奖励、局部错误事件、组内方差与置信度；严禁篡改候选语音冒充策略生成结果。
