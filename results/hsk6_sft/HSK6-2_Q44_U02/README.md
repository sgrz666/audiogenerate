# HSK6-2 Q44 U02 · 女播音 SFT 与基座对照

[分段对比试听](index.html) · [真人 GT](gt.wav) · [Q37 克隆参考](ref.wav) · [标准 TTS 0.5](cfg0.5.wav) · [标准 TTS 2.0](cfg2.0.wav) · [FREEFORM 0.5](freeform0.5.wav)

| 模式 | 时长（秒） | 字/秒（含停顿） | 与 GT 声纹余弦 | 段尾低频相对值 | 段内低频增幅 | 分段 CER |
|---|---:|---:|---:|---:|---:|---:|
| TTS 0.5 · 基座 | 83.36 | 4.62 | 0.793 | -14.4 dB | 6.7 dB | 0% |
| TTS 0.5 · SFT | 84.90 | 4.53 | 0.796 | -25.1 dB | 0.2 dB | 0% |
| TTS 2.0 · 基座 | 81.14 | 4.74 | 0.792 | 1.9 dB | 10.6 dB | 0% |
| TTS 2.0 · SFT | 80.26 | 4.80 | 0.785 | -23.0 dB | 0.8 dB | 0% |
| FREEFORM 0.5 · 基座 | 81.84 | 4.70 | 0.740 | -13.3 dB | 2.6 dB | 0% |
| FREEFORM 0.5 · SFT | 84.72 | 4.54 | 0.753 | -25.3 dB | -0.2 dB | 0% |

音频采用 44.1 kHz 单声道，保留原始浮点 WAV。试听衍生版统一目标 −21 LUFS，另设峰值上限 0.95。评测使用原始输出。未做变速、降噪、滤波或人工择优。模型生成样本没有额外位深要求。

## 输入与权重

- 复用[上次基线](../../hsk6_baseline/HSK6-2_Q44_U02/README.md)的 385 字输入、同卷独立题组参考与参数。GT 为原始 93.75 秒科普短文，参考取 HSK6-2_Q37_U02 前 6.5 秒。元数据同为 HSK6-2:FEMALE，参考与 GT 声纹余弦 0.881，未人工验证自然人身份。来源为 sg 上 /data/shangguanrz/projectsss/speakgenerate/datasets/data/06_中文听力_六级_真题1-3/data/HSK6-2。
- [原转写](gt_original.txt)由 ASR 生成，标为待核。[修订输入](input.txt)把“脑草苗”改为“脑扫描”，补“研究人员认为”并整理标点。[参考转写](ref.txt)与[指令](instruction.txt)沿用上一轮。
- Ming-3.0-tts-0.5b 原始基座，加载项目女播音 B_best.pt，SHA256 为 d8ae04dc2df63ce889d0a1eac0c4eb30c4802314f1a07ffb006079b868470a96。按包内加载逻辑，在内存合并 96 对 LoRA（r=8，alpha=16），并加载 linear_proj_audio、flowloss、stop_head、spk_head 的 245 个张量。校验全部训练键、形状与有限性。未改磁盘上的基座或权重。差异反映整个 SFT 检查点，不能只归因于 LoRA。训练清单未随权重提供，不能确认目标题是否见过。
- 固定 seed 42、sigma 0.25、temperature 0、中文、原生切分长度 42、HSK 拼接，使用同样的 11 段。TTS 全程用真人参考；FREEFORM 从第二段起使用首段生成结果作参考，组间差异不单由指令决定。

## 评价口径

[汇总与原始转写](metrics.json)采用上一轮 measure.py 的定义。按 11 段提取 ERes2Net 单位向量后取均值，再与 GT 均值计算余弦。CER 为拼合各段 SenseVoice 转写后对修订稿的编辑距离比例。低频指标按 VAD 去段首尾静音后分三等份，Welch 频谱取 0–35 Hz 相对 80–4000 Hz 的能量比。段尾列取末三分之一的跨段中位数，增幅列取每段末减首的中位数。GT 的相应数值为 −20.9 和 +1.5 dB。该频段包含次声，不能由此认定电流音或音色变形已经消失。

[逐段与成品复核](audit.json)另按输出定位点重新识别实际拼接音频，记录每段声纹、CER、时长、语速、停顿、低频、峰值、响度，及成品的异常静音与满幅检查。[早期试跑](trial_audit.json)记录格式澄清前中止的 11 段 PCM16 测试，不计入正式统计。

正式 SFT 评测覆盖 33/33 个原始片段和 3/3 条成品，无失败。每个片段的 CER 均为零，最终 WAV 按定位点重新识别后 CER 也为零。未检出满幅样点，三组成品最长内部静音为 500–600 毫秒。基座和 SFT 各版本请在同一段落轮流播放。主观音质及电流音仍待听评。

## 复现

在 sg 的 /data/shangguanrz/projectsss/speakgenerate/ming-prosody-20261216 下，先选择空闲 GPU。保留正式归档，在新目录运行以下命令。试听页使用同目录的基座试听副本，可以离线打开。

```bash
source prosody_pipeline/sg_env.sh
export S="$ROOT/wyr~sgrz/model/audio-model-after-train/sft/Ming-0.5B-adjusted-by-wyr"
export OUT="$PWD/runs/hsk6_q44"
work=$(mktemp -d runs/q44-sft-repeat.XXXXXX)
cp runs/hsk6_q44_sft_eval/{run.py,measure.py,check.py,audit.py,*.txt,gt.wav,ref.wav} "$work/"
cd "$work"
"$PY" run.py cfg2.0
"$PY" run.py cfg0.5 freeform0.5
"$PY" measure.py
"$PY" audit.py
```

本地可在此目录以 python compare.py 重建试听页，需要保留相邻的基线归档。音频按仓库规则不入 Git。
