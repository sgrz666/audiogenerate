# 训练、续训、导出与评测操作手册 (`TRAINING_GUIDE.md`)

## 1. 环境初始化与空闲卡检查

每次在新终端中先执行：

```bash
cd /data/shangguanrz/projectsss/speakgenerate/ming-rl-20261214-01
source handoff/env.sh
```

检查空闲 GPU 与磁盘空间（严禁抢占他人正在使用的 GPU）：

```bash
fuser -v /dev/nvidia[0-9]* 2>&1 || true
df -h "$JOB"
"$PY" -c 'import torch as t; print([(i,t.cuda.get_device_name(i),tuple(round(x/1e9,2) for x in t.cuda.mem_get_info(i))) for i in range(t.cuda.device_count())])'
export CUDA_VISIBLE_DEVICES=<confirmed_idle_gpu_id>
```

---

## 2. 自动化单元测试（CPU）

```bash
"$PY" -m pytest -v tests/
```

覆盖 6 个测试文件（23 项测试）：
- `tests/test_flow.py`: 官方 CFM `mean`/`sum_and_count`/`details` 与共享噪声时间
- `tests/test_grow.py`: GROW 官方 `_grpo_normalize` 与 `_compute_orw_loss` 数值与梯度逐位一致性、正负优势方向、padding 屏蔽、`frame_mean` vs `utterance_mean`、零方差与 CER 全零检测、JoyAI 全局批次标准差
- `tests/test_loca.py`: LoCA Figure 1 复算、零均值守恒、未知与 padding 掩码、双侧阈值四象限与边界停止、四组合消融等价性、错/漏/插/尾段未知/同音中和/0.3s 异常静音对齐
- `tests/test_diffusion_nft.py`: Ming 时间方向转换、NVIDIA SD3 损失与梯度逐位一致性、梯度方向与 padding 屏蔽、`return_decay`、`EMAModuleWrapper`、`PerPromptStatTracker`
- `tests/test_reward_scheduler.py`: `static`、`joyai_paper` (5:1 -> 1:5)、`hsk_curriculum` 三阶段
- `tests/test_rl_config.py`: 官方 SFT 白名单向后兼容、未知 RL 算法与未证实 `phoneme` 权重拒绝

---

## 3. 官方 SFT 回归验证

```bash
D=$(mktemp -d "$JOB/runs/recheck.XXXXXXXX")
sed -e "s|^output_dir:.*|output_dir: $D/run|" -e "s|^train_data:.*|train_data: $JOB/smoke.jsonl|" "$JOB/regression.yaml" > "$D/config.yaml"
"$PY" -u -m sft.train --config "$D/config.yaml" 2>&1 | tee "$D/train.log"
diff -u "$JOB/runs/regression/train.jsonl" "$D/run/train.jsonl"
```

---

## 4. 生成无泄漏 HSK 试卷级数据集

```bash
"$PY" -m sft.rl.prepare_hsk_splits --output-dir "$JOB/datasets/hsk_a"
```

输出 `split_audit.json`，强校验 train/val/hard/test 之间 `exam_key`、`question_key`、`normalized_text`、`original_sha256` 与 `bigram Jaccard >= 0.85` 交集全为 0。

---

## 5. 统一 RL 训练入口

所有算法与可训练范围共用官方 `sft.train` 入口：

```bash
# GROW (head_only 历史 4x4 复现)
"$PY" -u -m sft.train --config configs/rl/legacy_head_only_4x4.yaml

# GROW (DiT LoRA)
"$PY" -u -m sft.train --config configs/rl/e2_grow.yaml

# GROW + LoCA (局部信用 + 双侧阈值)
"$PY" -u -m sft.train --config configs/rl/e3_grow_loca.yaml

# NVIDIA DiffusionNFT (Ming 时间方向 + Old Policy EMA)
"$PY" -u -m sft.train --config configs/rl/e4_diffusion_nft.yaml

# DiffusionNFT + JoyAI 动态奖励 (5:1 -> 1:5, 全局 batch std)
"$PY" -u -m sft.train --config configs/rl/e5_nft_joyai_dynamic.yaml

# LoCA + JoyAI 动态奖励
"$PY" -u -m sft.train --config configs/rl/e6_loca_joyai_dynamic.yaml

# HSK 三阶段专项课程
"$PY" -u -m sft.train --config configs/rl/e7_hsk_curriculum.yaml
```

---

## 6. 断点续训 (`--resume`)

RL 检查点原子保存至 `<output_dir>/checkpoints/step_XXXXXXXX.pt`（`latest.txt` 指针），包含：`trainable`、`optimizer`、`scheduler`、`config`、`progress`、`rng_states`、`dataset_fingerprint` 以及 `rl_state` (`policy_version`, `old_policy_version`, `reference_digest`, `old_state`, `ema_state`)。

续训命令：

```bash
"$PY" -u -m sft.train --config configs/rl/e4_diffusion_nft.yaml --resume latest
```

续训时自动先重载 `init_adapter_path` (`A_best.pt`) 并核验 `reference_digest`、`config`、`dataset_fingerprint` 完全一致，随后恢复当前策略、old 策略、EMA、优化器、调度器与 RNG 状态。

---

## 7. 合并导出与原生推理 (`sft.export`)

```bash
"$PY" -u -m sft.export \
  --checkpoint "$JOB/runs/rl/e3_grow_loca/checkpoints/step_00000012.pt" \
  --output "$JOB/runs/rl/exported_e3_grow_loca"
```

`sft.export` 会依次：
1. 加载基础 Ming 0.5B；
2. 若配置包含 `init_adapter_path`，先完整合并 SFT 适配器 (`A_best.pt`)；
3. 注入 RL 训练结构并恢复 `trainable` 权重；
4. 调用 `merge_and_unload()` 同时合并 AR LoRA 与 DiT LoRA；
5. 保存为原生 `MingTTS` 可直接加载推理的目录，并写入 `sft_provenance.json`。

---

## 8. E0–E7 配对评测与统计汇总

```bash
"$PY" -u -m sft.rl.eval_compare \
  --runs-root "$JOB/runs/rl" \
  --eval-data "$JOB/datasets/hsk_a/pilot_eval.jsonl" \
  --seeds 71
```

