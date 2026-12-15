# Ming 0.5B · 稀疏事件信用与普通话发音控制

**本轮建议保留组相对中心化版作为默认对照。** 独立事件分支修复了单事件梯度抵消，在本次停顿样本中减少了一部分正常位置退化，但未提高停顿修复率，留出集机器自然度下降。MPA 已进入 SFT、推理、在线生成和可微回放，尚无稳定的指定读音遵循证据。发音模型只做离线试验，未启用正式发音奖励。全部训练使用 sg 物理 GPU 0，独立工作区 v4，未更换 AudioVAE、AR 或 DiT。

## 1. 实际训练与结论

先复核了 [V3 GPU 0 的完整 A0–A3 结果](evidence/v3_gpu0.json)。A0 评测现有 SFT，A1–A3 各完成 16 步。A3 的训练重生成有 8/9 个停顿缺陷评分提高、0/4 个内容缺陷评分提高。“评分提高”与“恢复正常”分开统计。

V4 从同一 A_best.pt 出发，三组各更新 16 步，每步一个提示、4 条候选。种子 42，原生 ODE 10 步，温度 0，按同一顺序使用训练清单前 16 题。留出 10 题 × 2 个固定种子，20 条合成音频共 412 个参考字符。每组均有独立输出、真实音频、训练日志与检查点。对照结果来自 [三组配对审计](evidence/comparison_full.json)。

|GPU 0 实验|更新范围|SenseVoice CER|ERes2Net|CAM++|停连代理|语速代理|Distill-MOS|
|---|---|---:|---:|---:|---:|---:|---:|
|local_off，保留双侧阈值|DiT LoRA|0|0.8185|0.8200|0.9774|0.9659|4.5502|
|sparse_off，五维中心化|DiT LoRA|0|0.8163|0.8252|0.9802|0.9641|4.5622|
|sparse_on，内容与停顿走事件分支|DiT LoRA|0|0.8191|0.8234|0.9638|0.9673|4.5365|

- 所有留出音频均正常停止。sparse_on 相对 sparse_off 的机器自然度差约 −0.0257，按题聚类 bootstrap 95% 区间 [−0.04086, −0.00935]。其他主要质量指标区间含零。单轮、小样本和代理评分不足以推断人的偏好。
- 每 4 步对训练候选按同种子重生成一次。sparse_off 和 sparse_on 的停顿修复分别为 7/9 与 7/10，原正常停顿的退化为 6/579 与 2/578。内容修复分别为 0/4 与 1/5。修复指从缺陷变为正常，退化反之；缺测不进入分母。两条轨迹的初始缺陷集合不同，这些比率不是同一批错误的因果对照。
- [独立 Paraformer 复测](evidence/independent.json) 的留出 CER 分别为 3/412 和 2/412。训练配对中，稀疏组修复 1 个原有 ASR 错误位置，同时新增 4 个错误位置，中心化组无原有或新增错误。局部 CAM++ 窗口平均变化分别为 +0.01111 和 +0.00109。CAM++ 不参与奖励，但基座也使用同类条件编码器。没有独立的人工停顿修复结论。
- 三组正式配置均启用 Content Guard。两组多奖励训练中没有自然触发，不能据此证明它改变了这些实验。另做 [日期错配负对照](evidence/guard.log)，固定 4 条真实生成音频、替换目标月份，4 次均检测到数字错误并封顶至 0。为测试高分覆盖风险，竞争声纹分为人为设定。数字依据顺序和次数比对，尚不能覆盖所有数字读法或同义转写。

## 2. 稀疏分支

sft/rl/losses/events.py 在训练前按维度路由。音色、自然度、语速继续沿用 V3 的加权中心化，内容、停顿和可选的发音使用同一提示同一语言位置的候选间标准化值。缺陷类位置要求组内至少有一个可信缺陷；显式发音目标只要求有可区分的竞争分数。未知、无方差、缺少同位置对照的项不产生事件更新。每个事件的系数为 z × 置信度 × 维度权重，不再句内中心化。

以 E 表示帧误差，Eref 表示冻结参考误差，正阈值为 Eref−min(m+,ρEref)，负阈值为 Eref+m−。正系数拟合至下界，负系数排斥至上界。事件区域内先按有效帧平均，再按事件平均。总目标为原 LoCA 加 0.2 倍事件损失，冻结速度场约束只计一次。严重错误限制句子与局部正向拟合。保留 V3 的零方差跳过逻辑，并允许仅靠局部信号更新。未设 profile 的旧配置保持原行为。

- sparse_on 共得到 180 个候选事件项，14/16 步事件梯度非零，其中 176 个停顿项、4 个内容项。这里的事件数包含同一位置的正确和错误候选。
- [“明天再来”单目标离线检查](evidence/event_probe.json) 使用两条同文字同指定读音的真实回放，选取有竞争差异的样本。原中心化修正为零，独立事件对速度预测的梯度范数为 0.03298，区域外为零，MPA 输出层梯度范数 0.54081。没有执行优化器更新。该值验证梯度方向，不证明发音正确。
- [“他在银行工作”单个多音字复核](evidence/polyphone_probe.json) 将“行”反事实指定为 xing2，两条真实语音均更支持 hang2，但相对分数不同。中心化修正范数 0，事件梯度范数 0.03653，区域外为 0，输出投影梯度范数 0.11951。这里只隔离验证梯度传播，未套用正式内容约束，也未执行优化器更新。正式训练的严重错误正向封顶可以防止把相对较好的错音直接当成正例。
- 训练后补充了事件归因、显式发音均为正分但仍有相对差异时的路由、普通样本与重点样本混合、校准缺失拦截及变调接口。它们另有自动化测试，未据此重写历史指标。

## 3. 轻量 MPA 和离线发音评测

原词表、Token ID 和音频 patch 位置保持不变。用目标文本独立编码的 offsets 定位字符；一个 Token 内的多个汉字各用槽位编码，经非线性变换后聚合。歧义、字数不符或碎片 Token 报错并标明位置。声母 64、韵母 128、声调 32，残差瓶颈 128，输出投影初始为零，门控初始为 1。手工控制优先。默认输入为实际表面读音，T5 表示轻声。仅在已分词的控制片段显式启用 lexical_tones 时处理相邻三声、一、不的基础变调，复杂连续变调需提供表面音。

|阶段|样本与训练|验证|
|---|---|---|
|mpa|70 条 HSK 训练录音，g2pW 筛出 309 个单音字弱标签。16 步仅更新 MPA|154,017 参数，AR 梯度为零|
|joint|在 mpa 之上训练，70 条中 14 条无条件，条件 dropout 0.1|16 步 MPA 与 AR LoRA 梯度均非零|
|conflict|从 joint 继续，加入 4 条保留音频读音、改变汉字的受控样本|74 条，16 步。使用声学筛选，仅作探索|
|public_focus|从 mpa 分支起步，31 条 AISHELL-3 训练录音和 7 条无条件 HSK 录音|16 步，已对齐的公开拼音标注区域 FM 权重 2，其余为 1，保留 Stop Loss|
|controlled|从 joint 开始，真实 HSK 两条，G=2|两次真实 RL 更新同时改变 MPA、AR 与 DiT，未使用发音奖励|

权重核验见 [weight_audit.json](evidence/weight_audit.json)。关闭 MPA 的 SFT 与原始基准 192 个训练张量完全一致。关闭或零初始化时同种子原生生成波形、latent 一致。受控 RL 的初始参考速度差为零，参考保持冻结，重载 264 个训练张量逐个相等。已用公开推理入口重载 joint 导出，MPA 权重逐项相等；不同拼音能使波形变化。

**实际控制效果**　[联合训练](evidence/joint_probes/paired.json)、[冲突增强](evidence/conflict_probes/paired.json)、[公开录音重点训练](evidence/public_probes/paired.json) 各以 7 句、2 种子、关闭条件及两种指定读音生成 42 条，共 126 条。三组的声学代理判定均为 14/28 次匹配，0/14 对能随条件切换，非目标字符 ASR 编辑数增加均为 0。纯声调对照每组为 6/12 次匹配。字符级 ASR 不足以证明非目标读音未退化。冲突增强与公开标注阶段的起点、数据和累计步数不同，不作直接架构优劣结论。

[HanziFlow 离线评测](evidence/aishell.json) 使用声韵调三头竞争 CTC。32 条公开测试录音中 31 条能可靠定位，26 条匹配候选，覆盖内准确率 83.87%。仅声调不同的候选为 7/11。测试与训练的 64 条录音说话人不重叠。公开录音不是 HSK 人工校准数据，HSK 的 [103 条代理预测](evidence/tone_predictions.jsonl) 也没有真实标签。默认关闭发音 RL，不把模型输出回填成审核标签。保留独立人工门槛和 PolyBench 测试隔离。未进行大规模训练、词典注意力、P5/P6 或效果达标声明。

## 4. 服务器复核与使用

服务器目录和命令如下。环境的 NVML 版本不匹配会产生警告，GPU 由 UUID 指定。未修改驱动或共享依赖。

```bash
cd /data/shangguanrz/projectsss/speakgenerate/ming-rl-20261214-01
source handoff/env.sh
cd "$JOB/v4/ming"
export PYTHONPATH="$PWD:$ROOT/experiments/rl-ming/exam_models/python"
export CUDA_VISIBLE_DEVICES=GPU-7a259ebd-c810-c803-c31b-1d47b0badd3a
D="$JOB/runs/rl_v4"
"$PY" -m pytest -q tests
cat "$D/comparison_full.json"
```

[自动化测试记录](evidence/acceptance.log) 涵盖原回归、事件阈值、稀疏梯度、BPE、控制优先级、语音配对与校准拦截。每次重跑使用新的 output_dir。下面使用训练完成的导出模型，start/end 为去标点归一化文本的零起始半开区间。控制标签不写入文本字符串。

```python
from ming_tts import MingTTS
import os
tts = MingTTS(os.environ["JOB"] + "/runs/rl_v4/exported", text_normalization=False)
wave = tts.synthesize(task="TTS", language_id="Chinese", text="他在银行工作",
    raw_text=True, pronunciation=[dict(start=3, end=4, text="行", pinyin="hang2", strength=1.)])
```

- 实验目录保存完整日志、rollouts、eval_after、local_traces、checkpoints、exported、listen.html。可直接打开本地 ming/runs/v4_listening/listen-offline.html，内嵌音频，无需连接服务器。
- 首次准备资产时按 [源码迁移清单](SOURCE_MIGRATION_PRON.md) 取固定版本。在 $JOB/assets_v4 放 g2pw 包、G2PWModel、bert/vocab.txt、hanziflow 权重与词表、aishell3 子集。工具 fetch_aishell_subset.py 根据锁定文件校验音频及文本。训练清单来自 V3 既有划分。工具 prepare_mpa.py、aishell_pilot.py、controlled_augmentation.py 在新目录生成单音字、公开标签与增强清单，均拒绝覆盖已有文件。
- 训练入口为 "$PY" -m sft.train --config configs/rl_v4/名称.yaml。按 mpa → joint → conflict 的顺序，public_focus 从 mpa 独立分叉；controlled 加载 joint。sparse_on、sparse_off、local_off 不依赖 MPA，均从原 A_best 开始。恢复使用相同 YAML 和 --resume latest。导出用 "$PY" -m sft.export --checkpoint "$D/joint/checkpoints/step_00000016.pt" --output 新目录。LoRA 可以合并，MPA 必须保留动态前向。
- phoneme_calibrated.yaml 是将来有真实审核标签时的入口。需要受审核训练与留出清单、单独的听评结果和配套 WAV。默认最低覆盖 30 条、两种读音、准确率 90%、覆盖率 80%。这是实验门槛，并非已达到的数字。
