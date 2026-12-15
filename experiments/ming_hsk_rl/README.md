# Ming 0.5B 的 HSK 音色 A 强化学习试验

多维奖励、主干 LoRA 和 E0–E6 对照的入口见 [后续实验说明](STUDY.md)。本文记录最早的声学投影试跑。

本试验从交接项目的 A 音色监督微调权重开始。每次更新前，当前模型针对同一句话、同一段参考录音，用不同噪声生成候选语音。训练只更新 DiT 声学头的最后一层线性投影。基座、原音色适配权重、语言模型、停止预测和 AudioVAE 均用作固定起点。

## 架构和训练方法

Ming 0.5B 使用 Qwen2.5 稠密主干，Tiny 使用 Ling V3 MoE，官方报告后者总参数为 7.9B、激活参数为 1.3B。两者都用上下文逐块预测连续声学潜变量，由流匹配声学头生成下一块，再用 AudioVAE 解码。官方 0.5B 训练入口支持监督全参微调和 LoRA。此次使用 0.5B 是因为项目已经验证该版本的音色适配文件、推理入口及参考音频。[官方架构](https://github.com/inclusionAI/Ming-3.0-tts) · [官方 SFT](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/sft/README.md)

本实现借用了 GROW 在自回归连续语音模型 DiTAR 上验证的在线训练方法。它保存 Ming 采样时的最终声学潜变量、条件和历史，直接使用这些潜变量计算流匹配损失。每条语音的损失按组内优势加权，另加一项约束当前和初始速度场的均方偏差。这里直接复用采样潜变量、缩小可训练范围，并对奖励标准差设下限，属于针对 Ming 的实现选择。[GROW 原论文算法 1](https://arxiv.org/html/2608.03215v1) · [作者训练代码](https://github.com/yanghaha0908/GROW)

另一条路线是 FlowTTS-GRPO。它在随机微分方程轨迹上保存转移概率，在相同采样状态下计算新旧策略的概率比。Ming 0.5B 温度为零时，初始噪声仍带来多样性，后续积分在给定初始噪声与条件时是确定的。把这条推理路径接入轨迹 GRPO，需要另外验证随机转移、噪声尺度与概率计算。[FlowTTS-GRPO](https://arxiv.org/html/2606.23190v1) · [Ming 采样器](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/fm/CFM.py)

## 奖励和验收

- 内容奖励为 `1 − CER`。SenseVoiceSmall INT8 在 CPU 用中文模式回转写。原稿和转写都保留字母、数字和汉字并转小写。CER 使用字符级最小编辑距离，保存替换、删除、插入和参考字符数。
- 音色奖励为 ERes2Net-base 对生成音频和角色参考录音的声纹余弦。两者均重采样到 16 kHz。
- 两项奖励分别在同一题的候选组内减均值并缩放，分别赋权 0.7 和 0.3。CER 和音色通道标准差的下限分别为 0.05 和 0.02。所有候选奖励相同的组跳过更新。
- 默认 4 条训练文本，每题 4 次生成。留出集来自另 3 套试卷，各取一条文本、两个固定种子。更新前后共 12 条留出音频，可按文件名配对试听。汇总 CER 使用总编辑数除以总参考字数。内容和音色的机器分数使用训练阶段同一套评测器，听辨多音字、重音和停连仍需人工。

## 在 sg 上运行

从 `/data/shangguanrz/projectsss/speakgenerate/wyr-sgrz/rl-ming` 运行。下面示例选择物理卡 2，可先用 `nvidia-smi` 查看当前可用卡。

```bash
cd /data/shangguanrz/projectsss/speakgenerate/wyr-sgrz/rl-ming
export CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/../hh2/external/Ming-3.0-tts"
.venv/bin/python -u train.py --output "runs/a-grow-$(date -u +%Y%m%dT%H%M%SZ)"
```

每次运行创建新目录。`config.json` 固定文本编号、输入权重哈希、训练脚本哈希和参数。`utterances.jsonl` 记录每段的文本、种子、转写、CER、SIM 和对应 WAV。`updates.json` 记录组内优势、梯度范数及参数改变量。`initial.pt` 和 `candidate.pt` 保存输出层与优化器状态，需要配套原 A 音色适配文件和 Ming 基座。`report.json` 汇总保存并重载候选检查点之后的留出结果。

## 首轮结果

运行 `a-grow-20261201T162754Z` 完成四次更新，共训练 65,600 个输出层参数。最终参数相对初始值的 L2 距离为 0.005985。16 条训练音频的 CER 全为零，因此四组实际的优势差异均来自音色奖励。3 个留出句子各生成两次，共计 66 个参考字。SenseVoice 的替换字数从 1 变为 0，变化发生在种子 101 的“除了星期四”一句。该样本的基线转写以“如了”开头，候选转写以“除了”开头，发音差异可配对试听。

| 留出指标 | 初始 A 音色 | 更新后 |
|---|---:|---:|
| SenseVoice 字错率 | 1.52% | 0.00% |
| ERes2Net-base 声纹余弦 | 0.78794 | 0.78978 |
| 另用 CAM++ 复测的声纹余弦 | 0.81432 | 0.81304 |

两个声纹模型的变化方向相反，三条留出文本也不足以估计整卷收益。此权重作为实验候选保存。复核命令会检查留出配对、重新汇总 CER 和音色分数、验证权重确实更新，并用 CAM++ 对同一批 WAV 重算余弦。

```bash
.venv/bin/python verify_run.py runs/a-grow-20261201T162754Z
```
