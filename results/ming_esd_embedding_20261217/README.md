# Ming 0.5B · 仅音色向量的情绪对照

[打开六方试听](index.html) · [同一条平静参考](reference/ref.wav) · [逐条对照 CSV](comparison.csv) · [定量指标](metrics.json) · [模型盲听](blind_review_offline.json) · [实际推理记录](manifest.json)

## 本轮结果

去掉平静声学前缀后，部分情绪的响度和基频起伏变化扩大，仍没有形成稳定可辨的情绪。SenseVoice 和 MiniCPM-o 4.5 盲听都把 30 条新音频判为中性。两组仅向量的参考音色相似度均下降。本轮保留了同一条参考提取的音色向量和原有指令，改变的是声学条件。

| 条件 | 条数 | SenseVoice 非中性目标命中 | 模型盲听非中性目标命中 | 基频跨度中位数（半音） | 与平静参考的声纹余弦均值 | 与同句真人中性版的声纹余弦均值 |
|---|---:|---:|---:|---:|---:|---:|
| 带前缀 · 标签 | 15 | 0/12 | 0/12 | 6.80 | 0.748 | 0.564 |
| 仅向量 · 标签 | 15 | 0/12 | 0/12 | 8.09 | 0.537 | 0.443 |
| 带前缀 · 自然语言 | 15 | 0/12 | 0/12 | 6.62 | 0.761 | 0.571 |
| 仅向量 · 自然语言 | 15 | 0/12 | 0/12 | 7.83 | 0.654 | 0.533 |

- **自然语言愤怒版变响了。** 去掉前缀后，三句分别增加 4.52、4.83、6.17 LU，均值从 −27.39 到 −22.22 LUFS，靠近真人愤怒的 −20.09 LUFS。新版每句均比同条件的中性版响约 6 LU。结构化标签的愤怒版则平均降低 2.89 LU。 [同句真人](0002_000091/angry/gt.wav) · [带前缀自然语言](0002_000091/angry/freeform.wav) · [仅向量自然语言](0002_000091/angry/embedding_freeform.wav)
- **悲伤的停连仍差得较远。** 仅向量标签版与自然语言版平均分别是 4.46 和 4.61 字/秒，真人悲伤为 2.66。六条新增悲伤音频只有一条出现达到阈值的句内停顿，真人悲伤每句有 2–3 处。 [同句真人](0002_000022/sad/gt.wav) · [仅向量标签](0002_000022/sad/embedding_tagged.wav) · [仅向量自然语言](0002_000022/sad/embedding_freeform.wav)
- **惊讶的基频变化不均匀。** 「如果有我能帮忙的请告诉我」的自然语言版基频跨度由 7.2 增至 22.7 半音，不过其中第 10 百分位落在追踪下限 65 Hz，且仅向量的同句中性标签版也出现类似大跨度。用中位数比较各组的跨度，避免由单个极值带动结论。 [惊讶真人](0002_000091/surprise/gt.wav) · [带前缀自然语言](0002_000091/surprise/freeform.wav) · [仅向量自然语言](0002_000091/surprise/embedding_freeform.wav)
- 定量评测覆盖 **79/79 条**，包含 63 条合成、15 条真人原音和 1 条参考。新增 30/30 条合成 CER 为 **0%**，未见字符级漏读、重复或首尾缺字。30 条均无满幅样本，文件长 2.72–3.68 秒。频带和静音指标逐条留档。
- 模型盲听覆盖 **79/79 条**，对 30 条新音频均未报告明显可闻缺陷。15 条真人上 SenseVoice 判对 12 条，MiniCPM-o 判对 8 条。MiniCPM-o 仍把三条真人愤怒判为中性，把三条真人惊讶判为高兴。自动听评对这些情绪的区分需要参考真人原音。

## 条件

沿用说话人 `0002` 的三句中文台词和中性参考 `0002_000190`。参考为数据集的完整 0.000–4.494 秒单声道 16 kHz 录音。原文和参考转写都保留在归档中。用同一版 CAMPPlus 从这条录音提取一次 192 维音色向量并在内存复用。30 个新增请求只通过 `spk_emb_path` 使用该向量。逐次核验了解码器的向量一致性，并检查 `prompt_text` 和 `prompt_latent` 均为空。

每种情绪各做三个 `EMOTION` 标签请求和三个 `FREEFORM` 自然语言请求，合计 30 条新音频。自然语言与标签逐条沿用之前的实际指令。权重、推理代码、正文、语言设置、seed 42、CFG 2.0、sigma 0.25、temperature 0、max_decode_steps 1000 与前次一致。每条生成前重置种子，单段原文直出，无裁静音、拼接或额外后处理。早先带声学前缀的标签、自然语言与无标签组按 SHA256 从原归档复制，真人原音也保持字节一致。播放时保留原有采样率、位深和响度。

每页按台词和目标情绪展示六种音频。先听真人和无标签，再分别比较标签、自然语言的带前缀及仅向量版。展开「沿用的自然语言指令」可看到实际使用的文字。无标签音频为此前每句唯一的版本，五种情绪共用。

## 评测口径

用同一套 SenseVoice、ERes2Net、pYIN、时长、能量静音和响度测量做逐条四组配对比较。CER 为去标点后的字符编辑率。潜在漏读、重复、首尾截断记录在编辑明细里。能量 VAD 的句内停顿阈值是 120 毫秒。基频跨度为 pYIN 有声帧第 10 到第 90 百分位的跨度。余弦衡量声纹向量的接近程度，受情绪、文本和音质变化影响。功率频带与满幅样本用于异常音排查，电流音、失真和自然度须结合听评。

MiniCPM-o 4.5 在服务器本地盲听，随机打乱所有音频，逐条提供完整音频和台词，隐藏来源、目标标签及实验条件。用真人情绪原音给判别器做同批对照。非中性命中率以每个条件的 12 条非中性目标计算，包含高兴、悲伤、愤怒、惊讶；中性另报。

验证了 49 条沿用音频与上一轮 SHA256 一致，30 条新请求逐次满足仅音色向量条件且与各自的配对指令一致，79 条音频都有定量指标与盲听记录。Chromium 离线播放了全部 91 个控件，其中同句无标签音频在五个情绪行复用。还检查了播放器切换、指令展开和三种宽度下的排版。

## 复现

服务器产出位于 `/home/shangguanrz/ming-esd-embedding-20261217`。新增音频写在账号私有目录，参考和各轮音频均未对外发布。可在相同服务器用以下命令运行，GPU 编号按当时空闲情况调整。

```bash
root=/data/shangguanrz/projectsss/speakgenerate
base_run="$root/ming-esd-20261217"
prior=/home/shangguanrz/ming-esd-freeform-20261217
package=/home/shangguanrz/ming-esd-embedding-20261217
export MING_EXPERIMENT_RUNTIME="$root/ming-prosody-20261216"
cd "$MING_EXPERIMENT_RUNTIME"
source prosody_pipeline/sg_env.sh
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
work=$(mktemp -d /home/shangguanrz/ming-esd-embedding-retest.XXXXXX)
cd "$work"
CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$prior:$base_run:$PYTHONPATH" \
  "$PY" "$package/run_embedding.py" "$prior"
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 "$PY" "$base_run/evaluate.py"
PYTHONPATH="$MING_EXPERIMENT_RUNTIME" ROOT="$root" CUDA_VISIBLE_DEVICES=1 \
  "$root/experiments/model-test/envs/qwen3tts/bin/python" \
  "$base_run/blind_review.py" --output blind_review_offline.json
python3 "$package/listen.py"
```

本轮只有一个说话人、三句台词、一个参考、一个种子。声学前缀指参考潜变量及配套转写，两者在新组一同关闭。跨音色表现和人工盲听仍待验证。
