# HSK6-2 Q44 U02 · Ming 0.5B 科普短文基线

[打开对照试听](index.html) · [GT 真人原音](gt.wav) · [实际克隆参考](ref.wav) · [输入文本](input.txt) · [原转写](gt_original.txt) · [分段与指标](metrics.json)

| 条件 | 秒 | 含停顿字/秒 | 与 GT 的音色相似度 | 段尾低频相对值 | 段内低频增幅 |
|---|---:|---:|---:|---:|---:|
| [GT](gt.wav) | 93.75 | 4.11 | 1.000 | −20.9 dB | +1.5 dB |
| [标准 TTS · CFG 2.0](cfg2.0.wav) | 81.14 | 4.74 | 0.792 | +1.9 dB | +10.6 dB |
| [标准 TTS · CFG 0.5](cfg0.5.wav) | 83.36 | 4.62 | 0.793 | −14.4 dB | +6.7 dB |
| [FREEFORM · CFG 0.5](freeform0.5.wav) | 81.84 | 4.70 | 0.740 | −13.3 dB | +2.6 dB |

标准 TTS 降低 CFG 后，段尾低频相对值下降约 16.3 dB，音色相似度接近。FREEFORM 的段内增幅更小，但从段首起就比 GT 偏高。三组都快于 GT。低频偏高只是待复听的信号，听感上的电流音、机械感和句尾变形仍待人工确认。第 3 段和第 11 段适合对照。单条样本、单个种子，不能外推到所有题目。

## 数据与选择

服务器数据集根目录为 `/data/shangguanrz/projectsss/speakgenerate/datasets/data/06_中文听力_六级_真题1-3`。元数据来自 `metadata/samples.jsonl`。两条都是 HSK6-2 第三部分、女播音、短文材料，speaker_key 为 HSK6-2:FEMALE，均为自动分配。角色和声纹匹配，未人工确认自然人身份。

- GT 来自 `data/HSK6-2/HSK6-2_Q44_U02.wav`，保留原始文件。只用于确定正文和评测，未作为合成提示。
- 参考来自 `data/HSK6-2/HSK6-2_Q37_U02.wav` 的 0 至 6.500 秒。第一句完整结束，下一句尚未开始。原文件 SHA256 为 80f2b3f685323d3c9e606d36f3f8337aadd2cec69d32468cb1325c1feaa568a8。实际送入的 [参考转写](ref.txt) 与 SenseVoice 对齐，参考和 GT 的 ERes2Net 余弦相似度为 0.881。
- GT 的元数据标为 needs_review。结合分段 ASR 与语境将“脑草苗”改成“脑扫描”，补回“研究人员认为”，重整标点。共 385 个朗读字。GT 的 SenseVoice 转写与输入差一个同音字“描 / 苗”。三组合成音频的分段识别对修订文本 CER 均为 0%，这不能证明每个字的发音、重音和音质正确。未做人工逐字校对。

## 推理与评测

使用 Ming-3.0-tts-0.5b 原始权重、中文、单次传入全文、原生切分和 HSK 拼接，max_length 42，seed 42，sigma 0.25，temperature 0，use_spk_emb 开启。三组均切为相同 11 段。标准 TTS 各段使用同一真人音频和转写。原生 FREEFORM 第一段使用同一真人参考，后续段改用首段生成的音频特征、声纹和文本，故组间差异不能只归因于指令。无外部变速、滤波、候选挑选或重试。试听版只调增益并转为 PCM16，原始输出另存。

[FREEFORM 指令](instruction.txt) 由助手根据正文拟定，未调用 Qwen 或外部 LLM。

> 用标准普通话自然讲解这项研究，像六级听力考试中的女播音员。沿用参考音频的音色和语速，语气客观、平稳。讲实验时轻轻突出两组小老鼠的对比，讲结论时放稳语气。按意群停连，句尾清楚自然。

ERes2Net 以各段归一化向量均值计算整篇余弦相似度。分段检查使用原生解码的 11 个未拼接片段，GT 按对应文本附近静音点分成 11 段。去掉段首尾静音后按时长三等分，Welch 频谱中 0–35 Hz 对 80–4000 Hz 的能量比取 dB。表中段尾列为末三分之一的跨段中位数，增幅列为每段末三分之一减首三分之一后的中位数。低频包含次声，不能直接代表可听噪声。三组完整文件均无满幅削波。

## 复现

在 sg 的 `/data/shangguanrz/projectsss/speakgenerate/ming-prosody-20261216` 下执行。保留原目录，复测使用新目录。先选可用 GPU 并设置 CUDA_VISIBLE_DEVICES。

```bash
source prosody_pipeline/sg_env.sh
work=$(mktemp -d runs/q44-retest.XXXXXX)
cp runs/hsk6_q44/{*.py,*.txt,gt.wav,ref.wav} "$work/"
cd "$work"
"$PY" baseline.py 2.0
"$PY" baseline.py 0.5
"$PY" freeform.py 0.5
"$PY" measure.py
```

原实验归档在 runs/hsk6_q44。每组的 JSON 记录参数和实际切分。positions.json 保存本次输出的试听定位秒数，重新生成后不要套用旧定位点。音频文件按仓库约定保留在本地与 sg，不随 Git 提交。
