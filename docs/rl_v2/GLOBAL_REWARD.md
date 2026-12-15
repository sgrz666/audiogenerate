# V2 质量优先全局奖励与标准化设计（`GLOBAL_REWARD.md`）

## 1. 改造动机

V1 主实验表明：`A_best.pt` 的 SFT 基线在 `pilot_eval` 上已达到 `CER = 0.68%`，导致 49 个主实验 RL 步中仅 2 步具有内容奖励区分度。V2 将全局奖励从“内容主导（CER 70% + SIM 30%）”重构为**质量优先多奖励 + 独立内容正确性约束**。

初始实验配置（**非最终最优权重，仅作为 V2–V8 对照基准**）：

```yaml
reward_profile: quality_first
reward:
  cer: 0.05
  speaker: 0.35
  prosody: 0.25
  naturalness: 0.20
  speaking_rate: 0.15
  phoneme: 0.0
  number: 0.0
```

---

## 2. 五大全局质量维度与校准机制（`sft/rl/rewards.py`）

1. **音色奖励 (`speaker`, `0.35`)**
   - 复用 `ERes2Net-base` 计算整句余弦相似度，并在 `calibrate_speaker_similarity()` 中针对极短有效发声（`< 0.35s` 标记 `speaker_valid=False`，`< 0.80s` 温和收缩）与低电平参考音频（`ref_rms_db < -38 dB`）进行可靠性校准。
   - **独立复测与耦合披露**：`CAM++` 严格不参与任何训练奖励，仅用于独立评测；并在每次评测摘要中明确披露 Ming-3.0-TTS 原生基座内部条件编码器使用 `campplus.onnx` 的潜在耦合风险。

2. **停连与韵律奖励 (`prosody`, `0.25`)**
   - 复用 `SileroVAD v5.1.2` + `SenseVoiceSmall INT8` CTC 时间戳 + 标点/考题停顿规则，拆分为 5 项独立子指标：
     - `expected_pause_hit_rate`（应停顿处是否产生停顿）
     - `pause_duration_score`（停顿时长是否落入目标区间 `[min_s, max_s]`）
     - `unexpected_silence_score`（不应停顿处是否出现异常静音）
     - `boundary_truncation_score`（句首/句尾缺字、首尾过长静音、起止硬截断检测）
     - `exam_norm_score`（对话轮次 `dialogue_turn` 与考试题型 `question_prompt` / `section_break` 停连规范）
   - 无法可靠对齐时设置 `prosody_valid=False`，绝不静默伪造 0 分。

3. **自然度奖励 (`naturalness`, `0.20`)**
   - 全局复用 `Distill-MOS`（**显式标记 `mos_is_machine_proxy=True`，严禁当作人工主观 MOS**）。
   - 新增独立声学缺陷检测器 `detect_acoustic_defects()`，检测 6 类声学问题：削波/爆音（`clipping`）、语音段内突兀音量断裂（`volume_jump`）、异常重复（`repetition`）、非预期静音（`unexpected_silence`）、**声调与重音感知的极端 F0 突变**（`pitch_glitch`，显式排除汉语四声自然 4–9 半音起伏与八度跟踪跳变，仅捕获 `>13` 半音非生理断裂）、异常音节拖长（`syllable_elongation`，放宽句末自然拉长容差）。
   - 全局 `naturalness_v2 = 0.75 * norm(Distill-MOS) + 0.25 * defect_free_score`。

4. **语速奖励 (`speaking_rate`, `0.15`)**
   - 保留 `overall_cpm` 与 `active_cpm` 双统计，新增按 HSK 等级（`hsk1`–`hsk6`）及题型（`dialogue` / `monologue` / `listening_question`）配置的目标语速区间 `HSK_TARGET_CPM_PROFILES`，并支持按人工录音统计覆盖。
   - 优先基于可靠匹配字符（`aligned_cpm`）计算有效语速与多音节局部语速稳定性，同时惩罚连续过快（`rush_window_count`）与异常拉长（`elongation_window_count`），避免漏字或重复刷分。

5. **内容正确性约束 (`ContentGuard`)**
   - 独立检测 6 类内容缺陷：`severe_cer`、连续漏字 `omission`、重复生成 `repetition`、首尾缺字 `boundary_missing`、数字错误 `number_error`、未正常结束 `abnormal_stop`。
   - **保留负样本**：绝不删除错误候选，避免丢失 RL 负向对比信号。
   - **标准化外有界惩罚**：`content_guard_penalty ∈ [-max_total_penalty, 0]` 在常规奖励标准化**之后**叠加，且对严重内容错误样本施加优势上限 `severe_advantage_cap=0.0`，防止严重错读仅靠高音色或高 MOS 获得正优势。
   - 提供 `calibrate_content_guard_thresholds()` 从真实候选分布校准阈值，避免主观拍脑袋。

---

## 3. Robust Quality 标准化与动态调度（`advantages.py` / `reward_scheduler.py`）

- 保留 V1 `grow_official`、`legacy_floor`、`joyai_global_batch` 作为基线对照。
- 新增 `std_mode: robust_quality`：
  - 每个奖励维度独立标准化，并拥有独立的校准标准差下限 `std_floors`（配套 `calibrate_std_floors()`）。
  - 支持每个奖励维度的 `valid_masks`：缺失或不可靠条目不进入均值/方差计算，直接赋予 `0.0` 标准化贡献，绝不将缺失值强行置零参与均值拉低。
  - 零方差奖励严格输出 `0.0` 优势；可选 `adv_clip_max` 裁剪异常优势。
  - 完整记录 `nominal_weights`、`actual_weights`、`per_reward_raw`、`per_reward_norm`、`per_reward_std`、`per_reward_valid_ratio`、`per_reward_adv_contribution`。
- 明确分离 `weight_mode: fixed`（V2–V7 默认）与 `weight_mode: reliability_adaptive` + `reward_scheduler: reliability_dynamic`（V8 独立消融臂），不默认假设动态重分配一定更优。
