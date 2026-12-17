# IndexTTS 2.5 同组语速迁移 · HSK6-2 第 44 题

[分段试听](index.html) · [GT](gt.wav) · [克隆参考](ref.wav) · [输入文本](input.txt) · [参考统计](rates.json) · [指标汇总](summary.json)

**推荐先听 [1.09 加独立停顿](pause/index_listen.wav) 和 [直接 1.22](group/index_listen.wav)。** 前者保留接近同组的发音速度，后者只传一个参数。所有试听副本目标 −21 LUFS。以下链接为原音。

| 版本 | 时长 s | 含停顿字/s | 有效字/s | 内部停顿 s | 对 GT 整体语速偏差 | GT 余弦 | 成品 CER | 段内低频增幅 dB | 满幅点 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 真人 | 93.75 | 4.11 | 5.19 | 19.07 | — | 1 | — | +1.5 | — |
| [默认 1.00](index.wav) | 78.17 | 4.93 | 5.34 | 5.95 | +19.94% | 0.863 | 0.26% | +0.94 | 15 |
| [有效语速 1.09](active/index.wav) | 85.16 | 4.52 | 4.98 | 7.81 | +10.10% | 0.862 | 0% | +1.04 | 16 |
| [短参考 1.14](short/index.wav) | 89.03 | 4.32 | 4.73 | 7.62 | +5.30% | 0.849 | 0% | +2.74 | 29 |
| [同题材 1.18](science/index.wav) | 92.14 | 4.18 | 4.58 | 7.96 | +1.75% | 0.843 | 0% | +2.04 | 46 |
| [同组整体 1.22](group/index.wav) | 95.24 | 4.04 | 4.44 | 8.42 | −1.57% | 0.840 | 0% | +0.77 | 25 |
| [1.09 加停顿](pause/index.wav) | 94.55 | 4.07 | 4.99 | 17.24 | −0.85% | 0.864 | 0% | +0.40 | 16 |

## 取样与参数

沿用[上一轮默认组](../../indextts25/HSK6-2_Q44_U02/README.md)，源数据在 sg 的 /data/shangguanrz/projectsss/speakgenerate/datasets/data/06_中文听力_六级_真题1-3。目标 HSK6-2_Q44_U02 仅用于正文核对和事后评测，不参与组均速或停顿预算。克隆用 HSK6-2_Q37_U02 的 0–6.5 秒，女播音科普短文，匹配元数据 HSK6-2:FEMALE，声纹与 GT 余弦 0.881，未人工核实身份。[原转写](gt_original.txt)经 ASR 及语境复核“脑扫描”、补“研究人员认为”并重整标点。[参考转写](ref.txt)只用于计数及核查。

同卷、同等级、同一说话人标识、同部分同角色、首次播放、自动分配、30 秒以上且独立于目标题的材料共两篇。第 31 题 U03 为 239 字、61.67 秒，第 37 题 U02 为 231 字、55.20 秒。用总字数除以总时长，得到 4.021 字/秒。按 10 ms 能量帧排除首尾静音与至少 120 ms 的内部停顿，得到有效发音 95.76 秒、4.908 字/秒。参考字数来自未逐字人工校对的元数据。

以默认生成的速度除以参考速度，四舍五入到两位。IndexTTS 原生 duration_factor 缩放声学目标帧数，数值越大通常越慢。实际映射非严格线性。整篇比例为 4.9254 / 4.0215 ≈ 1.22，有效比例为 5.3368 / 4.9081 ≈ 1.09。额外对照使用 6.5 秒短参考和第 37 题整篇。全部使用种子 42、ZH、BF16、每段 120 tokens、段间 200 ms，同一次全文接口，四段正文一致，无外部变速。源码版本、GPU 和各段长度见各目录 index.json。

停顿版从 1.09 成品派生。同组每字非发音秒数乘 385 得到 17.29 秒预算，扣掉已有非发音时间后补入 9.40 秒。在对齐到标点的现有静音和段间共 28 处增加静音，句号与逗号权重 1.3 比 1，段内切口用 5 ms 淡入淡出。没有复制 GT 停顿。原始组与派生组均保留。

## 验证边界

每档 evaluation.json 含四段、11 个同文评测窗口、成品复核及 SHA256，timing.json 记录能量检测结果。四个参数组和一个派生组共 20 段、5 条成品，全部评测。ASR 采用 SenseVoice，四段直接识别时 1.09 出现“新/心”，1.18 与停顿版出现“周/轴”，均为同音替换。成品按 11 窗口对齐后无字差。检测到少量满幅采样点。ERes2Net 以 11 段单位向量均值计算与 GT 余弦。低频为去边缘静音后 0–35 Hz 相对 80–4000 Hz 的能量比，窗口末三分之一减首三分之一后取中位数。不能凭该值认定无电流音。停顿自然度、发音和失真待复听。本结果只有一题、一个种子和两篇同组参考，跨题需重新估算。

## 复现

在 sg 的 /data/shangguanrz/projectsss/speakgenerate/ming-prosody-20261216 运行，先选空闲 GPU。复测使用新目录。播放器可在本地使用相邻基线归档运行 compare.py 重建。

```bash
source prosody_pipeline/sg_env.sh
export H="$ROOT/datasets/data/06_中文听力_六级_真题1-3"
export NEW="$PWD/runs/hsk6_q44_sft_eval" OUT="$PWD/runs/hsk6_q44" IX="$PWD/runs/hsk6_q44_index"
export MT="$ROOT/experiments/model-test"
export IR="$MT/repos/index-tts"
export DR=$(mktemp -d "$PWD/runs/transfer.XXXXXX")
cp runs/hsk6_q44_rate/{*.py,*.txt,ref.wav,gt.wav} "$DR/"
cd "$DR"
"$PY" rate_transfer.py "$H" "$IX" > rates.json
(cd "$IR" && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$IR" "$MT/envs/indextts/bin/python" "$DR/run_rates.py" active group)
(cd "$IR" && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$IR" "$MT/envs/indextts/bin/python" "$DR/run_rates.py" short science)
"$PY" pause_variant.py
"$PY" score_batch.py active short science group pause
```
