# 发音与稀疏事件迁移清单

本轮首版使用独立输入残差。轻量适配、汉字音素混合训练和冲突增强分别参考 UtterTune、CosyVoice 3、BreezyVoice。MPA、稀疏回归及相应实验由本项目设计。参考仓库位于本地 upstream/pronunciation。来源未见独立许可证的部分只作研究，没有复制其实现或再发布语料。

## 版本与用途

|仓库|固定版本|许可文件或状态|实际用途|
|---|---|---|---|
|[UtterTune](https://github.com/shuheikatoinfo/UtterTune)|281493ff547e1327c7af470929812d7ff3058482|MIT|scripts/cv2/train.py 的 LoraConfig、embedding 梯度保护和 configs/train/jsutjvs.yaml。Ming 不扩词表，原始 embedding 冻结|
|[CosyVoice](https://github.com/QwenAudio/CosyVoice)|06becc8476ae40d1cb9afe8143e7311e650a301c|Apache-2.0|cosyvoice/tokenizer/tokenizer.py 的 CosyVoice3Tokenizer。改为分解声韵调，不照搬 Token 或分类目标|
|[BreezyVoice](https://github.com/mtkresearch/BreezyVoice)|d592c9d3e8927a0f53f68616387060dcd32a05ea|Apache-2.0|single_inference.py 的 get_bopomofo_rare 和 text_normalize_new。结构化注音与混合输入，不用注音符号格式|
|[Dict-TTS](https://github.com/Zain-Jiang/Dict-TTS)|6d74d5859f2e73bc962b800cc40815870e751ef8|根目录未见 LICENSE|modules/dict_tts/layers/dict_encoder.py 的 S2PAAttention 等，仅研究|
|[g2pL](https://github.com/whzikaros/g2pL)|2d8b8ce8a28e4b204811558ab66a056159540abd|Apache-2.0|g2pL/model.py 和 preprocess/lexicon_tree.py 的 BertLayer、WCBertModel、enumerateMatch。第二阶段候选，未接入|
|[g2pW](https://github.com/GitYCC/g2pW)|b9328ce8129c4717a70f16a2688542a0197541dd|Apache-2.0，LICENCE|直接调用 g2pw/api.py 的 G2PWConverter，使用离线 ONNX 和本地 BERT 词表|
|[G2PA](https://github.com/iooops/G2PA)|c118f2677eccae690912867836db0784a0fc4fb5|根目录未见 LICENSE|hubert_extractor.py、resnet_trainer.py 的声学分类思路。原始标签移除声调，未复制或用它作声调打分|
|[PolyBench](https://github.com/Chunhui-Lu/PolyBench)|90110d9a0c2f7a8a90bdd0c8d881218de10342be|根目录未见 LICENSE|Dataset 仅为独立测试资源，本轮不进入训练或校准|
|[g2pM](https://github.com/kakaobrain/g2pM)|170526efad0a3ef9b55a9ad4579f73218f9be06c|Apache-2.0|g2pM/g2pM.py 轻量文本备选，未用作声学证据|
|[FlexAligner](https://github.com/USTCPhonetics/FlexAligner)|33499ae73c394847fe0d509db198b984041bfe26|MIT|src/flexaligner 对齐备选，本轮沿用 SenseVoice CTC|

## 函数对照

下表 V3 均指 sgrz666/audiogenerate 的 4647e8eb307e60a8bcda4ae0a8cc79147767fda7，服务器源为 3374071df7a678b4fcd6843b23f294b1d2ec816f，既有项目未见根 LICENSE，沿用项目授权。Ming 原始代码 inclusionAI/Ming-3.0-tts c88c023ea6ccc08fd1e7a1d289cb6246c21deff1，MIT。其余名称对应上表确切版本及许可。路径相对 ming。

|分类|目标文件与函数|来源文件与函数|修改与验证|
|---|---|---|---|
|NOVEL|pronunciation_adapter.py 的 split_syllable、align_controls、PronunciationAdapter、attach、inject|UtterTune、CosyVoice、BreezyVoice 上述函数仅作思路参考|独立声韵调与槽内位置编码，零输出、单位门控、手工覆盖优先。梯度、BPE、BF16 导出和同句对照已测|
|ADAPTED|prompt_contract.build_input_ids、sft/data.prefix_for、modeling_bailingmm.prepare_input_embed/sample/generate、ming_tts.synthesize|Ming 对应同名函数|额外返回目标区间，原三元组不变。原生推理关闭及零初始化完全一致|
|ADAPTED|sft/model.configure_training、DenseSFT.forward_acoustic_conditions、sft/train.main|Ming 同名函数及 V3 公共前向|添加 mpa 模式、联合 LoRA、真实梯度日志。原版回归和 GPU 更新已测|
|ADAPTED|sft/rl/rollout.rollout_utterance、replay.build_replay_rows、policy.apply_sft_checkpoint、PolicyManager|V3 同名函数|保存条件，复制参考前装载 MPA，梯度和冻结检查通过|
|REUSED|sft/export.export_network、sft/checkpoint.restore_parameters|V3 同名函数|沿用 LoRA 合并和训练状态恢复，动态 MPA 从 config.json 恢复。导出权重一致，264 张量恢复|
|NOVEL|sft/rl/losses/events.split_credit、event_loss|V3 group_credit.compare_units、losses/loca.compute_loca_loss 的阈值约定|保留带符号组差，逐事件归约。单目标和边界梯度通过|
|ADAPTED|sft/rl/trainer.run_rl_training、gradient_attribution.run_gradient_attribution、group_credit.paired_improvement|V3 同名函数|事件更新、局部开关、归因、缺陷状态迁移和重生成统计。真实 GPU 对照及单元测试|
|ADAPTED|sft/rl/rewards.evaluate_content_guard、apply_critical_guard|V3 evaluate_content_guard|强化数字和已校准读音约束。真实音频日期错配验证，发音约束仅单测|
|REUSED|tools/prepare_mpa.build|g2pW g2pw/api.py 的 G2PWConverter|不改外部包，70 条训练录音，309 个弱标签|
|NOVEL|tools/controlled_augmentation.augment|BreezyVoice 发音增强思路|4 条训练音频冲突对照，未改原始语料|
|REIMPLEMENTED|sft/rl/tone_ctc.ToneCTC.evidence、predict|[HanziFlow V2.1](https://huggingface.co/thin-nwe-soe/hanziflow-v2-1-multihead-wav2vec2/tree/93c4b3f185f67b2f82135b34ca0397ddf8254de1) 的 modeling_hanziflow_v2.py、v2_1_target_schema.json。模型卡 Apache-2.0|在本地 Transformers 重建标准编码器并严格加载 safetensors，分别累加三个 CTC 头对竞争序列的对数支持度。103 条离线预测，不作人工标签|
|ADAPTED|sft/rl/pronunciation.verified_backend、attach_focus、focused_flow|V3 同名函数|保留人工门槛；公开标注仅允许固定训练清单中的音频和目标。额外允许普通样本保持权重 1|
|NOVEL|tools/fetch_aishell_subset、aishell_pilot|[AISHELL-3](https://huggingface.co/datasets/AISHELL/AISHELL-3/tree/f20d5db4a31fe779ef07bb1af4ea92da5c786622) train/content.txt、test/content.txt，数据卡 Apache-2.0|北京希尔贝壳 AISHELL-3 公开录音，文件 SHA256 逐条核验。训练、测试说话人分离。下载清单不含音频|
|NOVEL|tools/listen_mpa、tools/check_event_gradient、verify_mpa、compare_pronunciation、audit_v4、independent_v4、check_guard、check_export_mpa、verify_v4_weights|V3 既有 CTC 对齐、LoCA、CAM++、评测配对与 checkpoint 接口|复现脚本和结果见 README。HanziFlow 分数只作离线诊断，未参与 RL 更新|

补充映射：sft/rl/local_rewards/aggregator.py 的 extract_batch 适配无连续奖励的纯发音网格，sft/rl/gradient_attribution.py 的 run_gradient_attribution 新增事件梯度和 MPA 分量，均为 ADAPTED，源自上述 V3 的同名函数并已单测。pronunciation_adapter.surface_sequence 为 NOVEL，只处理用户选择的词内基础变调。tools/listen_mpa.page 为 NOVEL，离线生成 126 条音频听评页面。

## 资产完整性

- HanziFlow safetensors SHA256 为 889281f1c22101fd93c1362e1788e7fca22c6d13e1067b5b0250b9962fb4c10d。保留模型卡和基础编码器来源，不在本项目中重新分发权重。
- g2pW 仓库配置指向 [G2PWModel-v2-onnx.zip](https://huggingface.co/YC-Chen/g2pW/resolve/main/G2PWModel-v2-onnx.zip)，压缩包 SHA256 为 699f3c1fd7fb0e2c2d49ed2486826fd5bff233fee7759350a91c3b49aedc4ed2。包内 version 标为 v3.0。采用 [bert-base-chinese 词表](https://huggingface.co/google-bert/bert-base-chinese/blob/main/vocab.txt)。
