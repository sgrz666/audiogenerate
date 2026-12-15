# V2 架构验证结果与实验执行手册（`EXPERIMENTS.md`）

## 1. 本轮范围说明

按指令 **`/goal 只去做架构修改`**，本轮完成全部 V2 代码架构重构、模块封装、配置矩阵、难例挖掘/评测/可视化工具链、文档与自动化验证测试；**未启动长时正式 GPU 多随机种子训练及 200+ 样本大规模评测**（同时记录当前服务器主机 NVML 驱动版本不匹配：`Failed to initialize NVML: Driver/library version mismatch (580.196)`，建议在重启驱动或确认空闲卡后再执行正式训练）。

---

## 2. 已完成的架构、单元测试与真实语音集成验证

全部测试在服务器 `$JOB/work/ming` 使用 `CUDA_VISIBLE_DEVICES="" $PY -m pytest -q tests/` 实测通过：**`45 passed in 11.29s`**（0 failures）：

| 测试套件 | 验证核心内容 | 实测结果 |
| :--- | :--- | :---: |
| V1 既有 6 套测试（23 项） | `test_flow.py`、`test_grow.py`、`test_loca.py`、`test_diffusion_nft.py`、`test_reward_scheduler.py`、`test_rl_config.py`（SFT 与 V1 零回归） | **23 passed** |
| `test_global_rewards_v2.py` | 音色校准、5 维停连、独立声学缺陷检测（含汉语四声安全）、HSK 语速带、ContentGuard 有界惩罚与阈值校准、`robust_quality` 有效掩码标准化与零方差归零、`quality_first`/`reliability_dynamic` 调度 | **7 passed** |
| `test_local_rewards_v2.py` | `LocalRewardResult` 契约与 patch 打包、5 维局部提取器（含缺失停顿不伪造 latent、语速排除错字/重复、音色短句 unknown、自然度严禁广播 Distill-MOS、`NullPhonemeVerifier` 显式禁用多音字）与批量聚合 | **7 passed** |
| `test_multireward_loca.py` | 多维零均值守恒、整句均值守恒、unknown/padding 严格为 0、裁剪后零均值投影守恒、`CER=0` 非零局部信用、`local-only` 更新、双侧阈值可微性、阶段4 六模式梯度归因（逐帧 `dL/dv_pred` 与参数梯度差异）、阶段5 防泄漏挖掘与 `visualize_v2` 绘图 | **5 passed** |
| `test_v2_configs.py` | 全部 17 份 V1 YAML + 全部 19 份 V2 YAML 合法性、V1–V8 等预算严格对齐、非法配置拒绝 | **3 passed** |

### 真实语音端到端 CPU 集成快检（真实 SenseVoice + SileroVAD + ERes2Net + Distill-MOS + 5 维局部引擎）

在 `E1_sft_A_best` 两条 `CER = 0.0` 的真实 HSK 合成语音上实测 V2 全局奖励 + 5 维 `MultiLocalRewardEngine` + `Multi-Reward LoCA`（设 $A_i = 0$）：

| 样本 ID | 时长 | CER | ERes2Net | Prosody | MOS 代理 | `CER=0` 局部有效信号 | `delta_abs_mean` | 均值守恒误差 | 覆盖率 (`content / speaker / pause / nat / rate`) | 非零修正比例 (`content / speaker / pause / nat / rate`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | :---: |
| `hard-date-05` | 9.52s | 0.0 | 0.8149 | 1.0000 | 4.684 | `True` | `0.00314` | `3.27e-9` | `0.454 / 0.924 / 0.513 / 0.924 / 0.504` | `0.000 / 0.924 / 0.513 / 0.000 / 0.000` |
| `hard-phone-04` | 9.04s | 0.0 | 0.8499 | 0.8779 | 4.652 | `True` | `0.00306` | `2.13e-9` | `0.469 / 0.903 / 0.522 / 0.903 / 0.699` | `0.000 / 0.903 / 0.522 / 0.000 / 0.000` |

> 可见在 `CER = 0.0` 且无人工伪造声学缺陷的真实语音上：`content` 与 `naturalness` 保持 `0.0` 修正（绝不强行造假），而 `speaker` 与 `pause` 提供了真实、可靠的非零局部信用（覆盖率 `51%–92%`），且整句均值守恒误差 `< 4e-9`。

---

## 3. 后续真实 GPU 试验与正式扩训命令（开箱即用）

### 3.1 阶段4 真实 GPU 梯度归因验证（2 步快检）
```bash
source /data/shangguanrz/projectsss/speakgenerate/ming-rl-20261214-01/handoff/env.sh
cd "$JOB/work/ming"
CUDA_VISIBLE_DEVICES=<IDLE_GPU> $PY -m sft.train --config configs/rl_v2/debug_gradient_attribution.yaml
$PY -m sft.rl.visualize_v2 \
  --train-jsonl "$JOB/runs/rl_v2/debug_gradient_attribution/train.jsonl" \
  --trace-json "$JOB/runs/rl_v2/debug_gradient_attribution/local_traces/step0001.json" \
  --grad-attr-json "$JOB/runs/rl_v2/debug_gradient_attribution/grad_attr_step0001.json" \
  --output-dir "$JOB/runs/rl_v2/debug_gradient_attribution/figures"
```

### 3.2 阶段5 训练集质量难例挖掘（严禁混入独立评测集）
```bash
CUDA_VISIBLE_DEVICES=<IDLE_GPU> $PY -m sft.rl.mine_hard_samples \
  --train-data "$JOB/datasets/hsk_a/train.jsonl" \
  --heldout-eval "$JOB/datasets/hsk_a/pilot_eval.jsonl" "$JOB/datasets/hsk_a/eval_200.jsonl" \
  --output-dir "$JOB/datasets/hsk_a/mined_v2" \
  --seeds 11 23 37 53 --normal-ratio 0.25 --use-mos
```

### 3.3 阶段7 严格等预算 V0–V8 与单维 / LOO 消融及配对 Bootstrap 评测
```bash
# 1. 运行 V0 基线与 V1..V8
CUDA_VISIBLE_DEVICES=<IDLE_GPU> $PY -m sft.rl.eval_compare \
  --runs-root "$JOB/runs/rl_v2" --eval-data "<EVAL_200_JSONL>" \
  --suite v2 --seeds 71 101 131 --run-baselines --use-mos

for cfg in v1_grow_cer70_sim30 v2_grow_quality_first v3_content_loca_quality_first \
           v4_multireward_loca_credit_only v5_multireward_loca_thresh_only \
           v6_multireward_loca_full v7_multireward_loca_content_guard \
           v8_multireward_loca_reliability_dynamic; do
  CUDA_VISIBLE_DEVICES=<IDLE_GPU> $PY -m sft.train --config "configs/rl_v2/${cfg}.yaml"
done

# 2. 汇总配对 Cluster Bootstrap 95% CI 与 SFT 内容非劣效检验
$PY -m sft.rl.eval_compare \
  --runs-root "$JOB/runs/rl_v2" --eval-data "<EVAL_200_JSONL>" \
  --suite v2 --seeds 71 101 131
```

> **评测严谨性要求**：正式效果结论必须基于 `>= 200` 条独立评测集（覆盖不同 HSK 等级、角色、句长与难度）、多训练随机种子、配对 Cluster Bootstrap 与人工盲听评测；不得使用 14 条 pilot 结果宣称正式训练有效。
