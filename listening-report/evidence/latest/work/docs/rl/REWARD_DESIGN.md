# 汉语听力考试专项奖励设计说明 (`REWARD_DESIGN.md`)

## 1. 奖励模型资产与独立评测隔离

| 维度 | 训练用模型/方法 | 独立复测/隔离说明 | 服务器路径 |
|---|---|---|---|
| 内容 (CER & 编辑对齐) | `SenseVoiceSmall INT8` (`sherpa-onnx` ONNX + `kaldi_native_fbank` CTC 强制对齐) | 输出完整 S/D/I 编辑路径、逐字时间戳与置信度 | `$ROOT/model/evaluation-model/CER/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/` |
| 音色相似度 (SIM) | **`eres2net_base.onnx`** (`sherpa_onnx.SpeakerEmbeddingExtractor`) | **`campplus.onnx` 严格仅用于训练前后独立配对复测**，不参与训练奖励。披露：Ming 基座目录 `campplus.onnx` 被官方原生推理用于提取条件向量，已作为潜在耦合因素记录。 | 训练: `$ROOT/model/evaluation-model/音色评测模型/eres2net_base.onnx`<br/>复测: `$ROOT/model/evaluation-model/音色评测模型/campplus.onnx` |
| 语音活动与停顿 (VAD) | `Silero VAD v5.1.2` ONNX + 波形能量交集 (50ms 窗 / 20ms 步长) | 同时计算句内停顿误差、异常静音 (≥1.5s 内部 / ≥1.2s 尾部，各留 0.3s 宽限) | `$ROOT/experiments/rl-ming/exam_models/silero_vad_v5.1.2.onnx` |
| 语音自然度 (MOS) | `Distill-MOS` (`ConvTransformerSQAModel`, CPU) | 按需懒加载 (`use_mos: true`)，映射 `clip((mos-1)/4, 0, 1)` | `$ROOT/experiments/rl-ming/exam_models/python/distillmos` |
| 多音字 / 音素准确度 | **未启用（显式报告缺失率 1.0）** | 当前共享环境未安装 `pypinyin` 及经核实的中文声学音素强制对齐器；严禁仅凭 ASR 汉字判别多音字发音正确，配置校验层拒绝 `reward.phoneme > 0`。 | N/A（待接入上下文 G2P + 声学音素验证后开启） |

---

## 2. 各维度计算定义 (`sft/rl/rewards.py`)

1. **内容准确度 (`cer_reward`)**:
   - 文本归一化：`NFKC` + 小写 + 仅保留字母数字汉字。
   - $\text{CER} = (S + D + I) / N_{\text{ref}}$，`cer_reward = max(0.0, 1.0 - CER)`。
   - 诊断标志：`high_cer` (>0.50)、`omission` (连续删除 ≥2 字)、`truncated_head` / `truncated_tail` (首尾连续删除 ≥2 字)、`repetition` (≥2 字片段重复插入或 3 连卡顿)、`generation_cap` (达到最大步数未正常 stop)。
   - **CER 全零守卫**：当同一组所有候选 `CER == 0` 时，显式记录 `cer_all_zero=True, content_has_signal=False`，绝不将零方差内容奖励伪装为有效内容优化信号。
2. **数字与关键实体 (`number_accuracy` / `number_reward`)**:
   - 正则提取参考文本中的阿拉伯数字及中文数词片段 (`0-9`, `零一二两三四五六七八九十百千万亿点`)，检查在转写中的精确命中率；无数字样本 `number_accuracy=None`（统计时单独报告分母 `number_cases`）。
3. **语速 (`speaking_rate`, `overall_cpm`, `active_cpm`)**:
   - 分别统计包含句内停顿的整体语速 `overall_cpm = 60 * len(hyp) / speech_span_s` 与去除停顿后的有效发声语速 `active_cpm = 60 * len(hyp) / active_speech_s`。
   - 依据 HSK 等级/人工标注设定 `target_cpm`（默认 HSK 1–2: 205 CPM，HSK 3–4: 225 CPM，HSK 5–6: 245 CPM；困难测试集使用人工标注值）。
   - 奖励：$R_{\text{speed}} = \exp\big(-\frac{1}{2}(\frac{|\ln(\text{CPM}/\text{CPM}^*)|}{0.25})^2\big)$，过快或过慢均平滑衰减。
4. **停连与韵律 (`prosody` / `pause`)**:
   - 仅在两侧字符均具有高置信度 CTC 时间戳（`confidence >= 0.35`）时，测量标点或人工标注边界处的 VAD 停顿时长 $d$ 与目标窗口 $[d_{\min}, d_{\max}]$ 的偏差：$\exp(-\max(d_{\min}-d, d-d_{\max}, 0)/0.15)$，并乘以非预期超长停顿（>0.24s）衰减项 $\exp(-\text{excess}/0.4)$。
5. **动态调度 (`sft/rl/reward_scheduler.py`)**:
   - `static`: 固定权重（如 GROW / LoCA / NFT 默认 `cer: 0.7, speaker: 0.3`）。
   - `joyai_paper`: 前期 `cer:speaker = 5:1`，超过 `joyai_switch_step` 切换为 `1:5`（配合 `std_mode: joyai_global_batch` 与 `prompts_per_step >= 2`）。
   - `hsk_curriculum` (`PROJECT_SPECIFIC`): 阶段 1 内容/数字主导 -> 阶段 2 音色/自然度主导 -> 阶段 3 全维度考试语音专项微调。

