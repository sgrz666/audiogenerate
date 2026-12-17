# IndexTTS 2.5 女声 B 微调调研

2026-12-16。只读检查公开源码与 sg 上的模型、样本和推理接口。社区训练代码尚未安装或运行。以下为技术选型，未产生新的权重或合成音频。

## 上游与版本

sg 的 index-tts HEAD 与本次查询的 [官方 main](https://github.com/index-tts/index-tts/tree/d9e41aac89fd00b3d71497fddb287b7f24613712) 相同。检查 [官方发布记录](https://github.com/index-tts/index-tts/releases)、main 文件树和 [LoRA 讨论 #760](https://github.com/index-tts/index-tts/issues/760)，未发现官方发布的 2.5 目标说话人 SFT、LoRA 训练入口。仓库内 MaskGCT 的 codec 训练器不能当作 IndexTTS 主模型的微调脚本。Issue 中推荐的 GUI 是社区项目。

SFT 描述用配对数据监督训练的方式，LoRA 描述限制可训练参数的方式。两者可以同时用。GPT 全量 SFT 也不等于整条 TTS 链路端到端全量训练。

## 可复查的实现

| 项目与检查版本 | 代码证据 | 对 B 的适用性 |
|---|---|---|
| [SrQingChen / IndexTTS-2.5-Pro](https://github.com/SrQingChen/IndexTTS-2.5-Pro/tree/6f1c2fb3184d4befe14fcd7b99540d8ec34670df) | [中文特征](https://github.com/SrQingChen/IndexTTS-2.5-Pro/blob/6f1c2fb3184d4befe14fcd7b99540d8ec34670df/webui_app/training/features.py#L140-L174)、[GPT](https://github.com/SrQingChen/IndexTTS-2.5-Pro/blob/6f1c2fb3184d4befe14fcd7b99540d8ec34670df/webui_app/training/gpt_lora.py)、[CFM](https://github.com/SrQingChen/IndexTTS-2.5-Pro/blob/6f1c2fb3184d4befe14fcd7b99540d8ec34670df/webui_app/training/cfm_lora.py)、[合并](https://github.com/SrQingChen/IndexTTS-2.5-Pro/blob/6f1c2fb3184d4befe14fcd7b99540d8ec34670df/webui_app/training/merge.py) | 首选代码参考。能分开试 GPT 和声学模块。与 WebUI 耦合，需隔离验证。[公开 CFM 报告](https://github.com/SrQingChen/IndexTTS-2.5-Pro/blob/6f1c2fb3184d4befe14fcd7b99540d8ec34670df/docs/verification/cfm_report.md)只涉及极小样本，不能推断 B 的效果。 |
| [Mixomo / IndexTTS-2.5-Easy-GUI](https://github.com/Mixomo/IndexTTS-2.5-Easy-GUI/tree/7cd880c082be9402ed90c56da14429d29bb1dc57) | [训练器](https://github.com/Mixomo/IndexTTS-2.5-Easy-GUI/blob/7cd880c082be9402ed90c56da14429d29bb1dc57/indextts_training/trainer.py#L576-L615) | 实验性 GPT PEFT，冻结声学链路。可作为 GPT 单模块对照，先核对语言前端及训练条件。 |
| [oberkayb / index-tts-2.5-ft](https://github.com/oberkayb/index-tts-2.5-ft/tree/abdcbda0f6624d87134da8d1f4d482edac4a2fb9) | [训练参数](https://github.com/oberkayb/index-tts-2.5-ft/blob/abdcbda0f6624d87134da8d1f4d482edac4a2fb9/scripts/train.py#L91)、[实际解冻范围](https://github.com/oberkayb/index-tts-2.5-ft/blob/abdcbda0f6624d87134da8d1f4d482edac4a2fb9/itts25ft/modeling.py#L424-L452) | GPT 支持 lora、partial、full；主要用于语言适配，默认涉及语言向量。中文单人实验应保留既有中文行，避免照搬土耳其语配置。 |
| [hxyinan / index-tts25-lora-finetune](https://github.com/hxyinan/index-tts25-lora-finetune/tree/82cfafb6b50d929923f5436b8d3374405cfca38c) | [训练数据编码](https://github.com/hxyinan/index-tts25-lora-finetune/blob/82cfafb6b50d929923f5436b8d3374405cfca38c/train_v25.py#L79-L110) | 目标声线 GPT LoRA。依赖 bpe.model 和旧 TextTokenizer；sg 实际目录没有该文件。应先对齐 [2.5 官方编码](https://github.com/index-tts/index-tts/blob/d9e41aac89fd00b3d71497fddb287b7f24613712/indextts/infer_v2_5.py#L698-L723) 及 [语言嵌入](https://github.com/index-tts/index-tts/blob/d9e41aac89fd00b3d71497fddb287b7f24613712/indextts/gpt/model_v2.py#L676-L682)。 |

## B 的数据边界

Ming 包的 app/ming_segment.py 定义 B 为 HSK5-3_Q13_U02。它只作为音色身份核对锚点。六级测试继续用 HSK6-2_Q37_U02 开头 6.5 秒作克隆参考，HSK6-2_Q44_U02 作 GT。两道题整组、重录、重复文本及相邻重叠切片从训练中排除。不能将 Ming 的 B_best.pt 加载到 IndexTTS。

用现有 ERes2Net 对锚点整段和第 37 题参考分别提向量。GT 使用与前次相同的 11 个时间区间，先将整篇重采样到 16 kHz，对各段声纹归一化后求均值，再算余弦。

| 锚点 | 对 Q37 参考 | 对 Q44 GT |
|---|---:|---:|
| A | 0.110 | 0.132 |
| B | 0.738 | 0.718 |
| C | 0.353 | 0.466 |

Q37 与 Q44 为 0.881。锚点 B 在三者中最接近，不能据此证明跨卷是同一人。sg 两个六级包的初步元数据统计为 77 条、约 33.6 分钟，仅筛女播音、自动分配、首次播放并排除两个样本 ID，未做题组去重、声纹复核、转写校正或授权核查，不能当作 B 的可训练时长。

## 建议实验

1. 在独立环境固定社区提交和原始权重。只使用已获授权的数据，按卷或题组划分训练、验证、留出测试。先按 B 锚点核实说话人，再用不同录音做同说话人提示和目标。验证文本 token、中文语言 ID、CAMPPlus、语义码和推理侧一致。
2. 同一批文本和随机种子对比原版、仅 GPT LoRA、仅 S2Mel/CFM LoRA；两者分别有效再测联合。冻结其余模块，先做单步梯度、少样本过拟合、权重保存与回载、关闭适配器恢复基座的检查。暂不引入 DPO、强化学习和声码器微调。
3. 使用现有 IndexTTS 推理入口。第一轮 duration_factor 固定 1.0，另做等语速、等响度匿名配对听评。分别评“像不像 B”和“像不像本卷 GT”，另评咬字、停连、气声、句尾金属感和自然度。每条音频按根目录 AGENTS.md 评测归档。若自动声纹改善但盲听退步，不据此采用新权重。
