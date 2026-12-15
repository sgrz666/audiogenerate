# Ming 0.5B 听力考试后训练对照

## 训练和评测约定

服务器现用目录是 `/data/shangguanrz/projectsss/speakgenerate/wyr~sgrz/experiments/rl-ming`。首轮声学投影试跑保存在既有 `runs`。本轮训练、评测和源码快照保存在 `studies/exam-v1`，输入和结果都有可复核的校验记录。

| 组别 | 初始权重与处理 |
|---|---|
| E0 | 官方 0.5B 基座 |
| E1 | 已交接的 A/B/C 领域 SFT，各自应用到相应角色 |
| E2 | 从 E0 试读训练文本，每句两个种子。过门槛后保留奖励最高的一段，调用官方 SFT 训练 67 步 |
| E3 | 官方基座 + GROW 风格的在线主干 LoRA |
| E4 | A/B/C 领域 SFT + 同一 GROW 训练 |
| E5 | A/B/C 领域 SFT + LoCA 逐块信用分配与双向回归阈值 |
| E6 | A/B/C 领域 SFT + DiffusionNFT 正负速度分支，采样模型用训练权重的指数滑动平均更新 |

E3–E6 共享 rank 8 的 q/k/v/o LoRA，学习率为 `2e-6`。每句采样 4 次并使用 10 步声学流匹配去噪，4 组梯度累积一次更新。每组计划 250 次更新，冻结基座、声学模块和原 SFT。采样潜变量经相同位置、相同条件和历史回放后，训练梯度通过冻结的 DiT 传回主干 LoRA。LoCA 沿音频时间轴标注已测正确、错误及未测区间。DiffusionNFT 按 Ming 的噪声到语音时间方向实现正负速度分支。原论文使用的模型和数据与本试验不同。[Ming 官方训练](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/sft/README.md) · [GROW](https://arxiv.org/html/2608.03215v1) · [LoCA](https://arxiv.org/html/2610.28035v1) · [DiffusionNFT](https://arxiv.org/html/2509.16117v1) · [社区拒绝采样对照](https://huggingface.co/Lucasgitguy-co/LvW-Ming-TTS-0.5B)

奖励按 40% 内容、20% 音色、20% 语速、15% 停顿、5% 自然度分配。SenseVoiceSmall 提供字符错误和 CTC 对齐，CAM++ 计算与固定参考录音的音色余弦，Silero VAD 与能量检测校核语速、静音和停顿，Distill-MOS 提供自动自然度估计。关键短语遗漏或重复、截断、异常静音以及生成上限单独记录。严重错误的候选在组内低于正常候选。同字异音与发音声调可按困难例的读法提示听辨。 [SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) · [CAM++](https://github.com/modelscope/3D-Speaker) · [Silero VAD v5.1.2](https://github.com/snakers4/silero-vad/tree/v5.1.2) · [Distill-MOS](https://github.com/microsoft/Distill-MOS)

正式输入包括 1,200 条去重训练文本、30 条开发文本、P1 原 180 条和 36 条独立困难文本。P1 保留原顺序和参考音色。20 个 P1 文本编号与历史 SFT 的文本规范化后重合，较保守的 87 条子集还剔除了同题或同音频来源。P1 中的 36 条专项缺少真人录音语速，使用语料分档中位数并保留标记。完整分割证据、来源和 WAV 哈希见 `inputs/data_report.json`。

当前使用 RTX 6000D，在 CUDA 程序内指定 23 GiB 的 PyTorch 内存分配上限。训练和评测回执同时报告峰值张量显存和峰值预留显存。

## 已核验的基线

E0 与 E1 各完成同样的 216 条。36 条独立困难例中，E0 的 CER 为 9.91%，E1 为 1.64%，删除字数分别为 84 和 0。自动标记严重错误的样本分别为 12 条和 6 条。对原 P1，CER 均为 1.01%，平均语速误差从 47.86 增至 54.32 字/分钟。留出结果按同一文本、音色和种子配对。

`baseline_comparison.json` 记录上述汇总、87 条无历史重合的 P1 子集以及配对区间。样例 `hard-end-05` 的两段 WAV 可在 `eval/E0/wav/00203.wav` 和 `eval/E1/wav/00203.wav` 对照，重点听最后一句“请把最后一束向日葵留给刘奶奶”。

`hard_review_baseline.md` 按句索引 36 条困难题的 72 段基线样音。每段并排显示参考读法、ASR 对齐定位时窗、漏读与插入计数、目标语速和异常停顿。读法标注和时窗用于定位录音，发音结论以听辨为准。七组完成后用下面的命令生成同样的全量索引。

## 已核验的拒绝采样 SFT

E2 对 1,050 个训练文本生成 2,100 条样音，留下 723 条。官方 SFT 完成 67 步，候选权重随后用于完整的 216 条评测。相对 E0，原 P1 的 CER 由 1.01% 升到 2.51%，独立困难集由 9.91% 升到 28.51%。困难集删除字数从 84 增至 293，自动标记的严重错误从 12 条增至 28 条。E2 困难例中的 CAM++ 余弦从 0.825 降至 0.757，停顿分从 0.728 降至 0.562。

`sft_comparison.json` 给出 E0–E2 的完整指标及 E2 与 E0 的配对区间。E2 的采样清单、官方 SFT 检查点和逐条评测分别在 `training/E2_collect`、`training/E2` 和 `eval/E2`。

## 查看与复测

本地单元测试覆盖 LoRA 冻结和回放、三类损失及奖励、对齐、语料划分。

```powershell
cd D:/codeplus/audiogenerate/experiments/ming_hsk_rl
python -m pytest -q tests
```

在 `sg` 查看状态、验证输入代码和汇总七组评测。

```bash
cd /data/shangguanrz/projectsss/speakgenerate/wyr~sgrz/experiments/rl-ming
root="$PWD/studies/exam-v1"
tail -n 10 "$root"/job/E*.log
(cd "$root/code" && sha256sum -c "$root/code.sha256")
export EXAM_PYTHON="$PWD/.venv/bin/python" EXAM_GPU_LOCK_DIR="$PWD/studies"
cd "$root/code"
"$EXAM_PYTHON" -m exam_rl.compare "$root" \
  --cases "$root/inputs/eval.jsonl" --clean-p1 "$root/inputs/benchmark_clean.jsonl"
PYTHONPATH="$root/code" "$EXAM_PYTHON" "$root/audit_study.py" "$root"
PYTHONPATH="$root/code:$root" "$EXAM_PYTHON" "$root/hard_review.py" "$root"
```

七组都完成后，`comparison.json` 汇总原 P1、P1 清洁子集和独立困难集的分数、严重错误和按文本配对的区间。`audit.json` 记录核验过的七组退出状态、输入和权重哈希、实际更新步数及样音覆盖。加入 `--inputs-only` 可在训练期间单独核验输入和固定的训练源码。

逐条转写、时长、停顿和 WAV 在 `eval/E*/`，训练步、优化器状态和声学回放核验在 `training/E*/`。若某个训练任务中断，可用同一份源码和输入再次运行 `bash exam_rl/run_arm.sh E4 "$root" "$root/inputs" 2` 从已落盘状态继续，数字 `2` 代表可用物理卡。任务日志记录已完成阶段。

## 用已完成的实验组生成单句

在 `sg` 的 `rl-ming` 目录运行以下命令。选择组别和 A/B/C 音色后，入口会校验模型、权重和参考音频，使用该组的采样配置生成单声道 44.1 kHz WAV。默认设备是 CPU，也可指定空闲 GPU 并传入 `--device cuda:0`。

```bash
cd /data/shangguanrz/projectsss/speakgenerate/wyr~sgrz/experiments/rl-ming
root="$PWD/studies/exam-v1"
PYTHONPATH="$root/code" HF_HUB_OFFLINE=1 .venv/bin/python "$root/synthesize_checkpoint.py" "$root" \
  --arm E2 --role A --seed 17 --text '请听下面的对话。' --output "$PWD/try-e2.wav"
```
