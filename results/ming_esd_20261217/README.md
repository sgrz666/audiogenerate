# Ming 0.5B · ESD 情绪标签对照

[打开离线试听页](index.html) · [实际使用的中性参考](reference/ref.wav) · [逐条指标 CSV](metrics.csv) · [完整评测 JSON](metrics.json) · [模型盲听](blind_review_offline.json) · [推理及来源记录](manifest.json)

本轮同一音色直克隆中，Ming 读全了三句台词。加标签后，部分音频的音高起伏、响度和句尾留白有变化。SenseVoice 和 MiniCPM-o 4.5 模型盲听都把 15 条标签版和 3 条无标签版判为中性。本轮标签未实现稳定可辨的情绪切换。

| Ming 条件 | 条数 | SenseVoice 判为中性 | 有效字/秒均值 | 与中性参考的声纹余弦均值 |
|---|---:|---:|---:|---:|
| 无标签 | 3 | 3 | 4.50 | 0.765 |
| 中性 | 3 | 3 | 4.78 | 0.761 |
| 愤怒 | 3 | 3 | 4.91 | 0.724 |
| 高兴 | 3 | 3 | 4.82 | 0.752 |
| 悲伤 | 3 | 3 | 4.43 | 0.762 |
| 惊讶 | 3 | 3 | 4.70 | 0.741 |

- **最值得对照的一句**是「我特别喜欢网球和登山」。这句惊讶版的基频跨度从无标签的 6.7 半音增至 20.5 半音，SenseVoice 仍判为中性。另两句惊讶版的基频跨度为 6.8 和 8.6 半音。 [真人惊讶](0002_000015/surprise/gt.wav) · [有标签](0002_000015/surprise/tagged.wav) · [无标签](0002_000015/untagged.wav)
- **文本与停连**共评测 18/18 条合成，无失败。所有合成 CER 均为 0%，ASR 未报漏读、重复或首尾字符缺失。合成文件长 2.64–3.20 秒，有效语速 4.13–5.17 字/秒。能量检测未见 120 毫秒及以上的句内停顿。标签组的句尾低能量留白为 0.50–0.68 秒，无标签组为 0.22–0.30 秒。
- **音色和信号检查**有标签与无标签的参考余弦均值分别为 0.748 和 0.765，全部合成在 0.688–0.808 之间。真人中性录音与参考为 0.460–0.721，说明本尺度也受文本、表达和录音差异影响。18 条均无满幅样本，响度为 −28.49 至 −23.52 LUFS。逐条保存了低频、工频邻域和高频能量比及 SenseVoice 事件标签。
- **模型盲听**用本地 MiniCPM-o 4.5 随机顺序逐条输入完整音频和台词，隐藏标签、合成条件及来源。34/34 条有可解析结果。对 18 条合成，模型均给出自然或流畅的评价，未报明显可闻缺陷。在 15 条真人录音上，SenseVoice 命中 12 条，对惊讶只命中 1/3 条。MiniCPM-o 命中 8 条，三条愤怒均判为中性，三条惊讶均判为高兴。对愤怒和惊讶仍需结合真人对照试听。

## 样本与试听

选用 ESD 说话人 `0002`。服务器上该说话人的五个情绪目录各有 350 条 WAV。取三句有完整五情绪录音的中文台词。每句三方对照使用同一原文。参考采用同说话人的独立中性录音 `0002_000190`，完整保留 0.000–4.494 秒。参考文本「上海现在是下午四点三十六分。」来自数据集，SenseVoice 转写核对一致。GT 来源、情绪标签、对应台词和完整文件范围逐条保存在清单中。目标转写保留数据集原文，标点与字词无需修订，真人录音只用于对照和评测。说话人一致性依据数据集 ID，未核查录音者的现实身份。

数据集标签中立、生气、快乐、伤心、惊喜分别映射到 Ming 结构化标注中性、愤怒、高兴、悲伤、惊讶。两个实验条件都用同一参考音频、对应转写和 CAMPPlus 向量。无标签采用 `TTS`，有标签采用官方 `EMOTION` 结构化指令。每句的无标签只生成一次，作为该句五种情绪的共同对照。GT 保留原始 16 kHz PCM16，合成保留模型原始 44.1 kHz 浮点 WAV，试听页直接播放归档文件。

## 参数与验证

Ming-3.0-tts-0.5b 原始权重、`MingTTS.synthesize`、中文、seed 42、CFG 2.0、sigma 0.25、temperature 0、max_decode_steps 1000。参考音频潜变量先固定编码一次，生成前重置种子。所有请求都用原文单段直出，关闭文本改写、裁静音和拼接，未增加增益、变速或滤波。核验了 18 次实际解码的正文、参考转写与标签。初次启动在载入推理前找不到旧 CLI 的种子工具，修正后运行，初次启动未产生音频。

定量归档包含 18 条合成、15 条真人目标音频与 1 条参考，34/34 条有完整指标。CER 使用 SenseVoice 转写去标点后的字符级编辑距离。语速由字数除以去掉文件首尾静音的有效跨度计算，保留句内停顿。停顿用 10 毫秒能量窗及 120 毫秒分隔阈值定位。F0 基于 pYIN，跨度为第 10 至第 90 百分位之比换算为半音。音色用 ERes2Net 余弦。匹配同情绪 GT 和中性参考的余弦都在逐条表里，余弦分数受情绪及语音内容影响。频带相对值以 80–4000 Hz 为基准，只用于定位待复听的音质问题。

核对了全部 WAV 的 SHA256，16 条数据集原音与本地数据集字节一致。用 Chromium 离线逐个播放 34 个播放器，验证切换会暂停上一条，以及 375 像素宽时无横向溢出。

本轮只有一个说话人、三句短台词、一个中性参考和一个种子。人工盲听尚未进行，电流音、失真和自然度的最终判断待人工复听。MiniCPM-o 的语音理解在仓库现有 Transformers 4.57.3 环境运行，评测脚本适配了 Whisper 注意力返回值和 Qwen3 解码输入。适配前的失败尝试没有计入听评结果，服务器保留了日志。

## 复现

服务器原实验位于 `/data/shangguanrz/projectsss/speakgenerate/ming-esd-20261217`。在 sg 上用新目录运行以下命令，把 GPU 编号设为当前可用的物理卡。脚本会从原数据复制本次需要的 WAV，保留已有实验。

```bash
root=/data/shangguanrz/projectsss/speakgenerate
export MING_EXPERIMENT_RUNTIME="$root/ming-prosody-20261216"
cd "$MING_EXPERIMENT_RUNTIME"
source prosody_pipeline/sg_env.sh
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
work=$(mktemp -d "$root/.tmp/ming-esd.XXXXXX")
cd "$work"
CUDA_VISIBLE_DEVICES=1 "$PY" "$root/ming-esd-20261217/run.py"
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 "$PY" "$root/ming-esd-20261217/evaluate.py"
PYTHONPATH="$MING_EXPERIMENT_RUNTIME" ROOT="$root" CUDA_VISIBLE_DEVICES=1 \
  "$root/experiments/model-test/envs/qwen3tts/bin/python" \
  "$root/ming-esd-20261217/blind_review.py" --output blind_review_offline.json
```

已有归档可直接打开 `index.html`。若重新构建页面，在归档目录运行 `python listen.py`。
