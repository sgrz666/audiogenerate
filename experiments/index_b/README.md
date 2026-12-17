# IndexTTS 2.5 女声 B 适配实验

试验入口位于 sg 的 /data/shangguanrz/projectsss/speakgenerate/index-b-20261216。原始基座未被改写。模型、音频和训练清单仅在授权环境使用。训练使用已有 IndexTTS Python，评测复用 Ming 实验中的 ERes2Net、SenseVoice、VAD 和指标实现。速度为含停顿字数/秒。

## 源码

- 官方 index-tts 提交 d9e41aac89fd00b3d71497fddb287b7f24613712，权重 IndexTTS-2.5。社区参考 [SrQingChen/IndexTTS-2.5-Pro](https://github.com/SrQingChen/IndexTTS-2.5-Pro/tree/6f1c2fb3184d4befe14fcd7b99540d8ec34670df)。
- prepare_source.py 从固定提交提取特征和监督前向，移除 WebUI 初始化，适配官方 CFM 的五参数接口，保留原许可证、NOTICE 和修改标识。下载的上游 checkout 位于本机 upstream/index-b-pro。vendor 目录可以再生，不进 Git。其他文件提供自定义适配层、训练与评测流程。
- GPT 只为 24 层注意力的 c_attn、c_proj 挂载 LoRA，用带结束符和语言嵌入的语义码交叉熵。CFM 为实际配置的 13 层 DiT 注意力挂载 wqkv、wo，在目标区域上监督流匹配。二者独立训练。both 是推理时同时开启两个适配器，不是端到端联合训练。
- rank 8，alpha 16，学习率分别 5e-5 与 2e-5，AdamW，梯度累计 3，裁剪 1，3 轮，seed 42。按各等级验证损失宏平均选择检查点。固定验证噪声，关闭 CFM 条件丢弃。采用本机定义的参数名与张量，不能当作 PEFT 通用目录直接加载。
- 基座、编码器、解码器与语言表保持冻结。attach 原位包裹投影层，load 从对应通道 best.pt 读取参数。关闭 enabled 会旁路适配分支。索引文件和可训练参数数目可以在 result.json 查看。

## 复现训练

为保护既有结果，在新的空目录放入本目录脚本与 vendor，确认 sg 数据路径和空闲 GPU 后执行。以下为顺序运行版本。原实验在 1、2 卡上分通道运行，一级样本不足，试点从首批 260 条开始。四级试听参考在试点训练后、推理前改为同卷对话，并从扩大训练排除。

```bash
# 本机在仓库根目录取固定版本
git clone --filter=blob:none --no-checkout https://github.com/SrQingChen/IndexTTS-2.5-Pro.git upstream/index-b-pro
cd experiments/index_b
python prepare_source.py ../../upstream/index-b-pro
# sg 在已复制脚本、vendor 的新实验目录执行
source env.sh
"$PY" -u select_data.py
index_python extract.py 887
"$PY" split.py pilot
index_python train.py pilot gpt
index_python train.py pilot cfm
"$PY" split.py full 887
"$PY" group_data.py
index_python listen.py pilot gpt cfm
"$PY" score.py pilot 16
# 核查 pilot 指标及梯度/回载后再运行
for mode in full upper; do
  for k in gpt cfm; do index_python train.py "$mode" "$k"; done
  index_python listen.py "$mode" gpt cfm
done
"$PY" score.py full 20
"$PY" score.py upper 15
"$PY" report.py "$JOB"
```

env.sh 指向 sg 既有实验路径。NEW 为已有评测工具目录，OUT 为第 44 题归档。需要机器已有数据和依赖。不要用优化模式 python -O 禁用一致性断言。不要把音频、权重和数据清单提交到公开仓库。

## 数据与评测

select_data.py 使用女播音、第一次播放、2–24 秒、2–6.8 字/秒、无待审标记的自动转写，排除 HSK6-2 整卷及 HSK5-3 第 13 题。以 B 锚点 HSK5-3_Q13_U02 的 ERes2Net 余弦 ≥0.65、ASR CER ≤8%、自动分配为筛选条件，再去重、按题组隔离验证与测试。阈值是实验设置，不是自然人身份认证。测试目标与参考均来自同级同卷独立题目，同一角色。各卷样本未逐条人工复听。

训练清单在各组的 data.json。full/upper 的提示与目标同级、同角色，尽量同卷。验证集各轮相同，按级配对，少数不同题型，仅用于选择检查点。两组使用相同轮数，训练步数、样本量并不相同，无法单独归因于分级策略。一级不作独立效果结论。

每组 listen/样本ID 保存 GT、实际参考、输入、参数及成品；长文另存原生片段。每题 metrics.json 记录音量、满幅点、停顿、语速、字差、声纹和低频变化。低频增幅为去首尾静音后末三分之一与首三分之一的 0–35 Hz 相对 80–4000 Hz 能量差。长文按四个原生段分别计算，再取中位数，声纹采用各段归一化向量的均值。长文 GT 取原 11 个对齐范围的向量均值。切分方式和上轮的 11 窗口评测不同，跨轮比较请用本轮重新跑的基座。GT 和参考音频未作音色替换，听评副本统一目标 −21 LUFS 并限制峰值。主观音质与音色仍需盲评。
