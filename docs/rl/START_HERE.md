# Ming 0.5B 汉语听力考试 RL 交接任务

## 直接发给接手 Agent 的指令

> 请登录 sg，先读 /data/shangguanrz/projectsss/speakgenerate/ming-rl-20261214-01/START_HERE.md，再读同目录下 handoff/briefs 两份原始需求。进入 work 仓库，执行本文第一组复核命令。以当前已验证的官方 SFT 改造为起点，实际实现、测试并提交代码。先交付 GROW 的真实在线更新和可复现证据，随后按验收顺序推进 LoCA、NFT、动态奖励、HSK 和消融。不要止于设计文档。你负责所有阶段的集成、实验和最终报告。只在新工作区写入，保留历史权重、录音、数据、代码和结果。仅用确认空闲的 GPU。记录每次命令、SHA、环境、指标、失败与差异。无法验证的结论明确标为待验证。不要推送远端或向外部服务发送数据。

两份任务书是完整验收依据。第二份细化源码迁移要求。本文提供起点、分工、关键实现风险和检查方法。只有本文明确列入“已验证”的工作有本轮实测依据。

## 1. 五分钟内复核起点

在 sg 的 Bash 中执行。下列命令不启动新训练。

```bash
cd /data/shangguanrz/projectsss/speakgenerate/ming-rl-20261214-01
source handoff/env.sh
pwd
git status --short --branch
git log -3 --oneline
cat "$JOB"/handoff/briefs/*.md
"$PY" "$JOB/work/docs/rl/check_handoff.py"
"$PY" -m pytest -q tests/test_flow.py
diff -u "$JOB/runs/original/train.jsonl" "$JOB/runs/regression/train.jsonl"
test -s "$BASE/model.safetensors" && test -s "$ADAPTER"
ls "$DATA"/{manifest.jsonl,audio/HSK4-1_Q01_U03.wav}
```

- JOB 是本次独立根目录。根目录中的 sft、fm 和 base.tar 是首次测试现场，保留原样。**后续开发只改 $JOB/work/ming**，文档放 $JOB/work/docs/rl。env.sh 自动 cd 到 work/ming 并设置 PYTHONPATH。每个新终端先 source。
- work 是独立 Git 仓库，分支 feature/ming-official-sft-rl，初始提交 3bfef87。它是 Windows 项目 a5acd19 的源码快照，两边不共享 Git 祖先。结束时在 work 下用 git format-patch 生成从交接提交之后的增量，回到 Windows 同名分支用 git am 应用。仅提交任务相关文件，排除权重、数据、音频、虚拟环境和缓存。
- $JOB/work/upstream 是固定版本参考源码，已解包，按任务需要选取目录，不含完整 Git 历史。四篇 PDF 与可检索文本在 $JOB/handoff。Windows 完整浅克隆在 D:\codeplus\audiogenerate\upstream。先读正文、公式、算法与附录，文本抽取可能破坏上下标，以 PDF 为准。
- $ROOT 指向现有项目 wyr~sgrz，包含波浪号。旧 README 中的 wyr-sgrz/rl-ming 路径已失效。旧项目和共享环境只读。不要直接运行会写旧 runs 的脚本。不要直接 pip install 所有上游依赖。
- 用户允许把本次源码和配置放在此独立目录，用空闲 GPU 训练并取回日志、音频和检查点。不得覆盖旧实验、删除文件、修改驱动、终止他人进程或对外发布。新输出使用独立路径，官方 checkpoint 会按 keep_last_checkpoints 清理旧步，按预期保存次数设足够大，或显式关闭自动清理。

### 已验证

真实 GPU 为 NVIDIA RTX 6000D。两条 HSK 训练录音，官方 AR LoRA、train_heads=[]、seed=42、一步 AdamW，学习率 1e-5。原版和公共前向重构后的日志相同，loss 0.5306702852249146，flow_loss 0.5219640135765076，stop_loss 0.8706282377243042，梯度范数 0.14308446645736694。1,081,344 个参数，192 个张量逐位相等，LoRA B 非零。原始日志在 $JOB/{original,regression}.log，配置为同名 yaml，数据为 smoke.jsonl，两组检查点在 $JOB/runs/{original,regression}/checkpoints/step_00000001.pt。check_handoff.py 只读取本次生成的可信检查点。

CFM 对照测试已经在本地和 sg 通过，检查两种原始 reduction、可控 noise/time、掩码与可微性。该小测试只验证公式接口。两次 GPU 运行属于 SFT 回归，均未加载 A_best 做 RL。没有本轮 RL 质量结论。

### 已写入但待验证

- fm/CFM.py 新增 reduction="details" 和共享噪声时间。sft/model.py 拆出 DenseSFT.forward_acoustic_conditions，允许 _latent、_prompt_latent、_speaker，forward(rows, replay=True, noise=..., time=...) 返回预测和长度等。SFT 默认分支已回归。RL 两种输入仍需真实 rollout 联调。
- sft/rl/policy.py 提供六种参数范围，DiT 动态搜集 named_modules 中 attention Linear。sft/export.py 增加 DiT 合并。尚无各范围实际训练、导出和恢复证明。sft/rl/rewards.py 是旧代码原样副本，默认路径与 sg 不符。
- sft/train.py 尚未接通 RL，read_config 会拒绝新字段。先实现入口和验证，当前不要尝试用虚构的 RL YAML 启动。没有新 GROW、LoCA、NFT 训练记录。历史结果不能代替当前复现。

## 2. 环境和数据定位

已验证运行环境为 Python 3.12 系列、torch 2.8.0+cu128、torchaudio 2.8.0、transformers 4.46.3、peft 0.20.0、accelerate 1.3.0、diffusers 0.33.0、x-transformers 2.9.2、sherpa_onnx 2.0.1、onnxruntime-gpu 1.26.0、numpy 2.5.5、scipy 1.18.1、soundfile 0.14.0、PyYAML 6.0.4、pytest 9.1.1。Ming 官方要求 torch 2.6.0、peft 0.13.2 等，核对 requirements-sft.txt 和 requirements.txt。现有环境能过上述回归，无需覆盖安装。缺 flash-attn 时官方走 SDPA。

本次 nvidia-smi 报 NVML 库 580.196 与内核 580.178.04 不匹配，PyTorch CUDA 可用。每次启动重新检查调度和实际占用，不能沿用旧卡号。显存剩余不等于空闲。优先使用服务器调度分配或管理员确认的空闲卡。无法确认时只推进 CPU、数据审计和测试，不抢占。避免在多进程任务中让所有 rank 使用同一设备。

```bash
nvidia-smi || true
fuser -v /dev/nvidia[0-9]* || true
df -h "$JOB"
"$PY" -c 'import torch as t; print(t.__version__, t.cuda.is_available()); print([(i,t.cuda.get_device_name(i),t.cuda.mem_get_info(i)) for i in range(t.cuda.device_count())])'
```

复跑官方改造版 SFT 时，先设置 CUDA_VISIBLE_DEVICES 为已确认的空闲物理卡，使用新目录。不要重跑 prepare_smoke.py 去覆盖已有文件。

```bash
: "${CUDA_VISIBLE_DEVICES:?先分配空闲 GPU}"
D=$(mktemp -d "$JOB/runs/recheck.XXXXXXXX")
sed -e "s|^output_dir:.*|output_dir: $D/run|" -e "s|^train_data:.*|train_data: $JOB/smoke.jsonl|" "$JOB/regression.yaml" > "$D/config.yaml"
set -o pipefail
"$PY" -u -m sft.train --config "$D/config.yaml" 2>&1 | tee "$D/train.log"
diff -u "$JOB/runs/regression/train.jsonl" "$D/run/train.jsonl"
```

|资源|位置和注意事项|
|---|---|
|0.5B 基座|$BASE/model.safetensors。历史配置记录 SHA256 45c4d78d8ad6b1d942e3da86ba035fece02de569f7b2ca7e9d121dfaf18d674c，正式训练前重新计算|
|A 音色 SFT|$ADAPTER，实测 SHA256 9be91bfd14278372dfd78457c0d13a96f096fd1bd17cbbdc06bf0f1cf1012a4b。含 AR LoRA 和声学头，不能只加载 LoRA|
|训练清单|$DATA/manifest.jsonl。audio 字段残留旧机器绝对路径，按 $DATA/audio/样本ID.wav 解析并校验，禁止改源清单|
|参考|HSK4-1_Q01_U03.wav，核对 $ROOT/scripts/app/ming_segment.py 的 REFERENCES 和实际文本|
|ASR|$ROOT/model/evaluation-model/CER/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/{model.int8.onnx,tokens.txt}。另有 paraformer-zh 和 whisper-large-v3 目录，加载与准确性待测|
|声纹|$ROOT/model/evaluation-model/音色评测模型/eres2net_base.onnx 训练，campplus.onnx 独立复测。基座目录 campplus.onnx 另用于条件，披露其潜在重合|
|VAD|$ROOT/experiments/rl-ming/exam_models/silero_vad_v5.1.2.onnx|
|历史记录|$ROOT/experiments/rl-ming/runs/a-grow-20261201T162754Z 和 a-grow-base-20261202T031512Z。第一轮 16 条训练样本 CER 全零，只说明音色产生区分度|

## 3. 分工和合并顺序

单 Agent 按 A→B→C→D 顺序推进。多人时 A 先定数据接口，B 和 C 可先写纯函数测试，D 可先审计数据。只有 A 修改共同训练入口，只有 D 调度 GPU 实验，避免同时占卡。所有人保留其他人的改动。每项交付包含提交号、变更文件、可重跑命令、日志位置和未验证事项。

|负责人|唯一负责的文件或目录|首个可验收产物|
|---|---|---|
|A 集成和策略|sft/train.py、model.py、checkpoint.py、export.py、rl/policy.py、rollout.py、replay.py、trainer.py|同一文本同一策略两种子，真实 WAV、stop、latent 和可微回放，冻结参考一致|
|B 优化目标|rl/advantages.py、losses/、reward_scheduler.py 及对应测试|与 GROW 作者代码数值和梯度对拍，之后补齐 LoCA 与 NFT|
|C 奖励与对齐|rl/rewards.py、local_alignment.py、local_credit.py、数据检查与对应测试|真实错漏重复样例的 edit path、时间、frame/patch 映射及 unknown 掩码|
|D 验收|configs/、启动和评测脚本、tests 下集成测试、docs/rl、独立 runs|复核 SFT，再按顺序验收每种更新范围和算法，保留配对音频|

### A. 首个里程碑只打通 GROW

1. 审计官方 sft/train.py 的 read_config→load_network→configure_training→DenseSFT→TTSDataset.batch_plan→DataLoader(identity_collate)→BF16 autocast→backward→clip→AdamW→LambdaLR→save_checkpoint。原版每个批次更新一次，没有通用梯度累积参数。保留 SFT 默认行为，RL 键单独校验，未知算法直接报错。先跑单卡，再测 DDP 的全局分母、分组边界、跳过同步和各 rank RNG。
2. 先在 0.5B 加载 A_best。参考 scripts/app/ming_segment.py 的 apply_adapter 或按官方 adapter 配置恢复后 merge_and_unload，核对全部键、缩放、声学头。保存初始参数哈希，再创建冻结 reference 和可训练 current。验证零更新前同输入同噪声同时间两者预测一致。关闭随机 speaker/CFG dropout，保留梯度。disable_adapter 不得回退到未适配基座。
3. 复用 ming_tts.MingTTS.prepare_prompt、synthesize 或底层 network.sample 和 audio.decode。上游构造器没有旧代码中的 prompt_seed 参数。原生前补零对齐参考音频，VAE 后验有随机性，必须共享已采样的 prompt latent 和 speaker。保证推理使用当轮真正的网络。旧 ming_policy.py 的 capture_patch 必须 clone 滑动 history。FlowLoss.sample 默认 10 步，temperature=0、cfg=2.0、sigma=0.25，保留噪声抽取顺序。保存每组版本、seed、文本、参考、音频、condition、history、target、stop、有效帧、失败原因。达到上限不能算正常终止。
4. 两条回放路线都要保留。waveform_reencode 按 GROW 算法 1 拼接对齐后的 prompt 和 continuation，一次 VAE 编码，再分出 prompt/target，确认边界、补齐和 mask。Ming 默认分别 encode 两段，与拼接编码有差异，若保留需独立命名。latent_replay 使用生成 latent。只编码一次，给 current/ref/old 共享同一份目标。不能三次随机编码。
5. 将生成行构造成 _id、text、language、prompt_text、speaker_condition、_speaker、_prompt_latent、_reference_steps、_latent、_steps。检查实际 shape，去掉批维后 latent 为 [L,64]，speaker 为 [192]。按 P=network.patch_size、H=history_patch_size、N=各句 ceil(L/P) 之和，目标 [N,P,64]，历史 [N,H,64]，有效掩码 [N,P]，AR 条件 [N,1,896]，time [N]。前缀由 sft.data.prefix_for 构造。hidden 从 start-1 开始取 n 个位置。保留 counts 分句。SFT stop 监督忽略末端前 3 个位置，正负分别平均后乘 0.01 加入 SFT。RL 默认不额外添加 stop 目标。
6. 用 DenseSFT(rows,replay=True) 重算条件。共享 noise/time，再分别执行冻结模型前向。用真实样例比较生成与重放的前缀、condition、history、首末 patch。检查 BF16 误差、位置偏移、末尾 mask 和生成预算。每次更新记录 AR、DiT、head 各自梯度范数及实际参数差，断言冻结层不变。LoRA 初始化 B=0 时第一步 A 梯度可能为零，检查模块整体及后续步骤。
7. 按 head_only 65,600→dit_lora→ar_dit_lora 顺序验收，同时覆盖 ar_lora、dit_full、full。full 明确列出没有损失路径的头，不能把 requires_grad 数量当作有效更新。验证保存、恢复、合并导出和原生推理。恢复需重载原 SFT 初始化及 reference，校验 rollout 版本、old、优化器、scheduler、RNG、数据指纹、步数与不中断运行一致。

### B. 迁移清单和公式验收

所有路径从 $JOB/work/upstream 开始。每个重要函数写入 SOURCE_MIGRATION.md，列出目标文件、函数、上游 SHA、原函数、改动、REUSED/ADAPTED/REIMPLEMENTED/PROJECT_SPECIFIC、证据。

|来源|版本|阅读与迁移范围|
|---|---|---|
|inclusionAI/Ming-3.0-tts|c88c023ea6ccc08fd1e7a1d289cb6246c21deff1，MIT|sft/、fm/、modeling_bailingmm.py、ming_tts.py、prompt_contract.py，保留 LICENSE 与 LEGAL.md|
|yanghaha0908/GROW|1527cdf0c1856b3edcd8bb8a36de82602ca4fd55，MIT|src/DiTAR/model/ditar/dit_ar_orw.py 的 _grpo_normalize、forward、_reward_sim、_reward_wer、_compute_orw_loss。保留署名|
|NVlabs/DiffusionNFT|cbb14f84b8312b620390dfcbe2fab69c1383b104，Apache-2.0|scripts/train_nft_sd3.py 的 return_decay、858–978、1035 附近，flow_grpo/stat_tracking.py、ema.py、config/nft.py。保留版权、许可证和改动说明|
|sgrz666/audio-gen|8cf3ae58f06b32785ff3ac8028dc8b278991d08b，根目录未见 LICENSE|experiments/rl-ming 四个脚本和 runs，按项目内部使用，勿假定可对外再发布|

- GROW 2608.03215 算法 1。先复现每奖励组内样本标准差加 1e-8，再加权有符号优势。旧版 pstdev 和 0.05/0.02 下限另设配置。非有限值拒绝，CER 全零标无信号，全部无信号跳过且不改变策略。逐帧 E=mean_D((pred-target)^2)，Dref=mean_D((pred-ref)^2)，目标为有效帧上 A×E+β×Dref。frame_mean 按有效帧整体归约，utterance_mean 先分句平均。做长短句、非零 padding、正负优势和冻结梯度测试。
- LoCA 2610.28035 式 5–7、附录 A/B。q 取 1、0、−1。仅在每句有效已知帧中心化，a=A+αM(q−均值)。正阈值 l=Eref−min(m+,ρEref)，负阈值 u=Eref+m−。损失为 relu(a)relu(E−l)+relu(−a)relu(u−E)+βDref。Eref 来自同输入冻结速度场，每次按当前共享噪声和时间计算并 detach。论文 α=.2、m+=m−=.1、ρ=.5、β=.025。用 relu 在等号处停止回归梯度，验证四个区间和边界，约束项仍有梯度。分别开关局部修正和阈值。
- DiffusionNFT 2509.16117 算法 1 与 NVIDIA 实现。令 t_SD=1−t_M、v_SD=−v_M。重建 x̂=x_t+(1−t_M)v。old 负责采样，current 求导，reference 固定。v±=old±β(current−old)，r=.5+.5 clip(A/c,−1,1)。每条语音每个分支仅在有效区域计算重建 MSE 除以 detach 的平均绝对误差，下限 1e-5。按 c/β 加权两分支，再独立加参考速度 MSE 系数。勿把两个 β 混用。按 return_decay 在完整 rollout 迭代后刷新 old，记录 decay_type、步数、实际 decay，区别评估用 EMA。独立测试方向转换、两分支梯度、old 更新和断点恢复。
- JoyAI 2610.08834 §3.2 式 3–4。CFG 生成 latent，全条件分支训练。各奖励减组均值，除以当前整个 batch 标准差。内容与音色前期 5:1，后期 1:5，只披露前几百步。切换步数、比例归一化、中文 CER 替代 WER 和标准差约定写为项目选择。用至少两组不同方差样例验全局分母。支持 static、joyai_paper 和 hsk_curriculum。后者三阶段是自主设计。分别记录原始分、标准化分、实际权重和融合优势。
- 未核实 LoCA、JoyAI 完整官方 RL 训练代码。若发现新仓库，先核实作者、许可证和训练入口。不能把项目代码写成作者源码。

### C. 利用服务器已有代码，避免重复造轮子

优先检查 $ROOT/experiments/rl-ming/exam_rl。此目录有公开快照之外的实现，先记 sha256sum，保留原文件。可移植 data.py 的 history_overlap、select_unique、split_overlap、hard_cases，reward.py 的 minimum_edits、ctc_align、_SenseVoice.transcribe、_SileroVAD、pause_measurements、build_patch_credit，policy.py 的 rollout、replay_condition_error，compare.py 的配对区间计算。逐个核对实际签名。旧 objectives.py 使用 patch 归约、额外 severe 门控及不同 NFT 分母，不能直接充当论文复现。

按 LoCA 附录 B 在生成时长 D、有效帧 L 上用 [floor(sL/D),ceil(eL/D))，裁剪后再转 patch。保存编辑序列、时间、置信度、帧和 patch。漏字优先相邻间隙，无间隙用 80ms 边界窗，首尾截断。最后可信时间外、无可靠对齐、近静音或截断处未知。等长同音替换须经可靠音素确认才能中和。独立能量确认的异常静音留 0.3s 宽限，只标完全落在区间内的帧。禁止均分时间伪造对齐。

HSK 优先内容与音色，逐步接数字/关键实体、整体和有效发声语速、停连、重复、首尾、自然度。多音字用上下文 G2P、人工标准读音和声学证据验证，单凭 ASR 汉字不得计发音正确。缺模型或人工标签时输出缺失率，禁用未证实奖励。先与人工听评分做一致性分析，CAM++ 仅作复测。

### D. 验收和实验

1. 先复用历史 TRAIN_IDS 前两条、固定 A 参考、G=2 做真实 smoke。保留 before/after 同文本同种子 WAV、训练 WAV、奖励、梯度、参数差、版本、耗时、显存、检查点和重载结果。若都无差异，换困难文本并记录原组跳过原因，不准人工注入优势。再按旧 4×4、三条留出各两个种子复现 head_only。
2. 每种算法使用独立 YAML 和统一入口。E0 Base、E1 官方 SFT、E2 GROW、E3 GROW+LoCA、E4 NFT、E5 NFT+动态奖励、E6 LoCA+动态奖励、E7 HSK。E2–E7 使用相同 SFT 初始化、数据、采样预算和评测种子。另跑回放两路线、两种归约、局部与阈值四组合。记录本次 E1 和历史 A_best 的关系，避免混淆。
3. Pilot 32–100 条 G=4。试卷级划分，跨集合排同题、近重复、同音频与历史泄漏。检查异常停止率、有效奖励比例、人工相关性和独立指标后决定是否开展 500–1000 条 G=4–8。若磁盘不足或奖励未验证，报告具体阻塞，不动旧产物。
4. 按两份任务书逐条核对 12 类测试，输出 CER、PER、多音字、数字、声纹、语速、停顿、自然度、RTF、峰值显存、生成和更新耗时。报告指标分母、失败数、配对样本数、缺失和不确定性。只有一次 smoke 不能推断质量改善。
5. 每阶段更新 docs/rl/STATUS.md，列出已验证、已实现未验证、部分迁移、未实现、论文差异、具体问题。交付 OFFICIAL_SFT_AUDIT、ARCHITECTURE、SOURCE_MIGRATION、PAPER_MIGRATION、REWARD_DESIGN、TRAINING_GUIDE、EXPERIMENTS、Git 记录、日志、检查点、试听和复跑命令。不要将未运行的命令当成通过记录。

## 4. 第一次回报模板

- 本次基于哪个提交，改动哪些文件，迁自哪个原函数。
- 实际运行的命令、GPU 和环境，输入哈希及试卷划分。
- 生成了几组，几个正常 stop，多少组有内容区分度，真实更新几步。
- AR/DiT/head 各自参数量、梯度范数、参数变化，冻结参考是否变化。
- 日志、训练音频、配对音频、检查点、恢复验证的绝对路径。
- 哪些未验证，下一项具体测试是什么。
