# HSK6-2 Q44 U02 · IndexTTS 2.5 原速克隆

[同文分段试听](index.html) · [真人 GT](gt.wav) · [实际参考](ref.wav) · [IndexTTS 原音](index.wav) · [统一响度试听](index_listen.wav) · [逐段评测](evaluation.json)

| 版本 | 时长 | 字/秒（含停顿） | GT 声纹余弦 | 段内低频增幅中位数 | 合成 CER |
|---|---:|---:|---:|---:|---:|
| 真人 GT | 93.75 s | 4.11 | 1.000 | +1.5 dB | — |
| IndexTTS 2.5 | 78.17 s | 4.93 | 0.863 | +0.9 dB | 0.26% |
| Ming 0.5B TTS · CFG 0.5 | 83.36 s | 4.62 | 0.793 | +6.7 dB | 0% |
| Ming 女声 B SFT · CFG 0.5 | 84.90 s | 4.53 | 0.796 | +0.2 dB | 0% |

这条样本上 IndexTTS 与真人的声纹相似度最高，和克隆参考的余弦为 0.924。整体比真人快约 19.9%。字速包含停顿，不能直接当作发音速度。四个原生片段与成品均已评测，原生段识别拼接和成品分 11 段复核都只有“新的脑细胞”识别成“心的脑细胞”一处同音字替换，未发现漏读、重复或截断。0.26% 是识别字错率，不能据此认定读错。

原音响度 −17.15 LUFS，15 个采样点绝对值达到 32767/32768，最长连续 2 点，集中在约 1.05、55.10、70.87、74.41 秒。第 8、10、11 个试听位置可复核后半篇。能量 VAD 检出的最长内部停顿 430 ms。未见各原生段都出现强烈低频增长，四段分别为 +1.2、+0.7、+0.9、−3.9 dB。低频含次声，不能替代人耳判断电流音、失真及自然度。未做人工听评。

## 选样与方法

复用[基座](../../hsk6_baseline/HSK6-2_Q44_U02/README.md)与[SFT](../../hsk6_sft/HSK6-2_Q44_U02/README.md)的独立参考及全文。来自 sg 上 /data/shangguanrz/projectsss/speakgenerate/datasets/data/06_中文听力_六级_真题1-3/data/HSK6-2。GT 为 HSK6-2_Q44_U02.wav；参考为 HSK6-2_Q37_U02.wav 的 0–6.5 秒，均为第三部分科普短文、女播音，元数据 HSK6-2:FEMALE，声纹余弦 0.881。未人工核定身份。[原稿](gt_original.txt)经分段 ASR 和语境修订“脑扫描”、补“研究人员认为”及标点为[输入正文](input.txt)。只向模型传参考音频与正文，未传 GT；[参考转写](ref.txt)仅供核对。

IndexTTS-2.5 使用仓库版本 d9e41aac89fd00b3d71497fddb287b7f24613712、BF16、种子 42、中文、duration_factor 1.0、每段上限 120 tokens、段间补 200 ms。全文一次提交，默认情感参考与音色参考相同，未使用 QwenEmotion。输出 22050 Hz 单声道 PCM16，无变速或降噪。[推理记录](index.json)列出原生 4 段。试听副本只调整增益至 −21 LUFS。

用 fa-zh 在原生段定位文字，并在附近静音处对齐到 Ming 的 11 个文本范围，不重新合成。评价时上采样到 44100 Hz 复用旧评测函数，声纹和 ASR 内部用 16 kHz。按 11 个范围计算 ERes2Net 归一化声纹均值与 GT 的余弦。低频为去除段首尾静音后，末三分之一与首三分之一的 0–35 Hz 相对 80–4000 Hz 能量变化，按 11 段取中位数。Ming 表内为此前未拼接片段值，IndexTTS 为成品对齐窗口，边界与采样率差异影响比较。高于 11.025 kHz 的原始信息不存在，不比较高频带。仅一次试验。

## 在 sg 复现

从 /data/shangguanrz/projectsss/speakgenerate/ming-prosody-20261216 启动，先设置空闲 GPU 的 CUDA_VISIBLE_DEVICES。使用独立目录以免覆盖原实验。

```bash
source prosody_pipeline/sg_env.sh
export MT="$ROOT/experiments/model-test" NEW="$PWD/runs/hsk6_q44_sft_eval" OUT="$PWD/runs/hsk6_q44"
export IR="$MT/repos/index-tts"
export IX=$(mktemp -d "$PWD/runs/q44-index.XXXXXX")
cp runs/hsk6_q44_index/{gt.wav,ref.wav,*.txt,*.py} "$IX/"
(cd "$IR" && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$IR" "$MT/envs/indextts/bin/python" "$IX/synth_index.py")
(cd "$IX" && "$PY" score_index.py)
```

本地在本目录运行 python compare.py 可使用相邻的两份 Ming 归档重建试听页。音频在本地和 sg 保留，不随 Git 提交。
