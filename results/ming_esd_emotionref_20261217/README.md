# Ming 0.5B · 对应情绪参考直克隆

[打开五方对照试听](index.html) · [五条参考与推理清单](manifest.json) · [逐条评测 CSV](comparison.csv) · [定量结果](metrics.json) · [模型盲听](blind_review_offline.json)

## 本轮结果

更换为同一个人的对应情绪录音后，两种指令的输出都出现可辨的情绪变化。两组以前的平静参考版各有 12 条非中性目标，SenseVoice 都未命中。使用对应情绪参考后，标签版命中 **8/12**，自然语言版命中 **7/12**。优势主要来自愤怒、悲伤和部分高兴。惊讶版的音高和整体响度改变明显，识别仍容易落到愤怒或高兴。

| 目标 | 平静参考 · 标签 | 对应情绪参考 · 标签 | 平静参考 · 自然语言 | 对应情绪参考 · 自然语言 |
|---|---:|---:|---:|---:|
| 愤怒 | 0/3 | 3/3 | 0/3 | 3/3 |
| 高兴 | 0/3 | 2/3 | 0/3 | 1/3 |
| 悲伤 | 0/3 | 3/3 | 0/3 | 3/3 |
| 惊讶 | 0/3 | 0/3 | 0/3 | 0/3 |
| 中性 | 3/3 | 3/3 | 3/3 | 3/3 |

上表为 SenseVoice。真人原音的非中性目标命中为 9/12，含中性为 12/15。惊讶参考本身在 SenseVoice 中为未判定。六条新中性音频与前一次使用相同参考、参数和指令的输出逐个 PCM 样本相等。

- **MiniCPM-o 盲听**在对应情绪参考的两组各命中 **5/12** 个非中性目标，其中高兴均 3/3、悲伤均 2/3。平静参考两组各为 0/12，真人为 5/12。盲听未确认新组的愤怒，三条真人愤怒同样被判成中性。新组的六条惊讶均被盲听为高兴，惊讶参考也被盲听为高兴。
- **悲伤**在标签版和自然语言版都更接近预期。标签版有效语速由 4.43 降到 **3.67 字/秒**，自然语言版由 4.57 降到 **4.09**。真人平均为 **2.66**，且每句仍有更多明显停顿。 [悲伤参考](reference/sad.wav) · [同句真人](0002_000022/sad/gt.wav) · [平静参考标签版](0002_000022/sad/tagged.wav) · [悲伤参考标签版](0002_000022/sad/emotionref_tagged.wav)
- **愤怒和高兴**有上扬或响度变化。愤怒标签版平均比平静参考标签版增加 2.47 LU。高兴标签版的三条基频中位数均值从 196 Hz 升至 309 Hz，真人高兴约 342 Hz。高兴样本仍有一部分被判为愤怒。
- **声纹相似度随比较对象变化。** 标签和自然语言的实际参考余弦均值分别为 0.669、0.676，平静参考组分别为 0.748、0.761。固定比较同句同目标情绪真人时，标签组由 0.348 增至 0.528，自然语言组由 0.322 增至 0.528。情绪改变会影响 ERes2Net 声纹，不能将这些变化等同于说话人身份变化。
- 定量评测和模型盲听均覆盖 **80/80 条**，包括 60 条合成、15 条目标真人原音及 5 条实际参考。新增 **30/30 条** CER 为 0%，未见字符级漏读、相邻重复、首尾缺字或满幅样本。时长为 **2.40–3.76 秒**，静音、削波和频谱线索均有逐条记录，模型盲听未报告明显可闻缺陷。

## 五条克隆参考

ESD 说话人 `0002` 恰好用五种情绪录过上一轮平静参考的同一句「上海现在是下午四点三十六分。」。本轮采用这五条完整录音。三条待合成台词与五条参考的文本均不同，且逐条核验了参考与全部 15 条目标原音的 ID 和 SHA256 不重合。每种情绪的参考由三句台词的标签版和自然语言版共用。

| 合成目标 | ESD 标注 | 参考录音及源内范围 | SenseVoice 情绪初筛 |
|---|---|---|---|
| 中性 | 中立 | [0002_000190](reference/ref.wav) · 0–4.494 秒 | 中性 |
| 愤怒 | 生气 | [0002_000540](reference/angry.wav) · 0–4.834 秒 | 愤怒 |
| 高兴 | 快乐 | [0002_000890](reference/happy.wav) · 0–3.708 秒 | 高兴 |
| 悲伤 | 伤心 | [0002_001240](reference/sad.wav) · 0–5.693 秒 | 悲伤 |
| 惊讶 | 惊喜 | [0002_001590](reference/surprise.wav) · 0–3.834 秒 | 未判定 |

参考均为数据集原始 16 kHz PCM16 单声道 WAV，SenseVoice 转写与数据集文本一致。惊讶参考采用数据集的惊喜标注，自动情绪初筛为未判定，试听时请结合实际录音。参考音频、起止时间、来源、原转写和 SHA256 逐条写入清单。三句目标原音原样保存，仅用于对照与评测。

## 合成与比较

对应情绪参考和此前平静参考都通过同一套直克隆入口传入整段音频、对应转写、音频潜变量和 CAMPPlus 向量。新的两个条件各生成 15 条。逐条沿用原标签及自然语言指令、中文语言提示、正文和原始权重。seed 42、CFG 2.0、sigma 0.25、temperature 0、max_decode_steps 1000。每条参考按相同种子固定编码，生成前再次重置种子。正文为单段原文直出，关闭文本改写、静音裁切和拼接，输出原始 44.1 kHz FLOAT WAV。

每行同时提供真人原音、标签的平静及对应情绪参考版、自然语言的平静及对应情绪参考版。15 条真人、30 条旧平静参考合成及 1 条平静参考按 SHA256 从前次归档复制。本轮切换参考 WAV 时，音频潜变量和从该 WAV 提取的音色向量都会改变，因此这里只比较完整克隆参考的作用。此前仅向量的结果保留在独立报告中。

## 评测

沿用原来的 SenseVoice 中文 ASR、ERes2Net 声纹余弦、能量 VAD、pYIN、LUFS 及频带统计。逐条记录 CER、字符级漏读、重复和边缘缺字候选、有效语速、时长、停顿、静音、削波与噪声线索。音色余弦同时与本条实际参考、固定平静参考和同台词各情绪真人作比较。表达差异会影响参考相似度，组间比较时请看固定平静参考或固定真人对照。

本地 MiniCPM-o 4.5 以随机顺序读入全段音频及应读台词，隐藏来源、参考条件和目标情绪。情绪命中率分别列出四类非中性目标，真人录音同批校准。试听页保留原音响度，切换播放会暂停前一条。电流音与自然度结合模型听评记录，正式人工盲听仍待做。

验证了 46 条沿用音频字节一致、5 条参考与数据集原 WAV 一致、30 条新请求的实际音频条件及指令与清单相符。页面的 80 个 WAV 均在 Chromium 中离线播放，还检查了参考跳转、展开指令、切换暂停与三种窗口宽度。

## 复现

服务器归档在 `/home/shangguanrz/ming-esd-emotionref-20261217`。从 sg 上的原模型和数据位置读取，在新目录生成音频。按当前显存选择可用 GPU。

```bash
root=/data/shangguanrz/projectsss/speakgenerate
base_run="$root/ming-esd-20261217"
prior=/home/shangguanrz/ming-esd-freeform-20261217
package=/home/shangguanrz/ming-esd-emotionref-20261217
export MING_EXPERIMENT_RUNTIME="$root/ming-prosody-20261216"
cd "$MING_EXPERIMENT_RUNTIME"
source prosody_pipeline/sg_env.sh
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
work=$(mktemp -d /home/shangguanrz/ming-esd-emotionref-retest.XXXXXX)
cd "$work"
CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$prior:$base_run:$PYTHONPATH" \
  "$PY" "$package/run_emotionref.py" "$prior"
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$base_run:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 \
  "$PY" "$package/evaluate_refs.py"
CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$base_run:$MING_EXPERIMENT_RUNTIME" \
  "$root/experiments/model-test/envs/qwen3tts/bin/python" "$package/blind_refs.py"
python3 "$package/listen.py"
```

本轮只有一个说话人、三句目标、每类一条参考及一个种子。尚未验证同一情绪在不同参考录音、音色和台词上的稳定性，也未单独测量在已有对应情绪参考时，文字指令额外带来的影响。
