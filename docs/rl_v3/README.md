# 汉语听力考试语音合成 · 组相对多奖励 LoCA

**结论**　同一语言位置的比较已经接入 Ming 0.5B 真实训练，时序监督可以更新 AR、DiT、停止头和两个辅助头。目前没有足够证据表明它稳定改善听感或时长。建议保留 V2 和仅 DiT 两个对照，暂不把联合时序监督设为默认。未通过人工校准的模型不会产生发音奖励。

## 在 sg 复核

```bash
cd /data/shangguanrz/projectsss/speakgenerate/ming-rl-20261214-01
source handoff/env.sh
cd "$JOB/v3/ming"
export PYTHONPATH="$PWD:$ROOT/experiments/rl-ming/exam_models/python"
CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q tests
CUDA_VISIBLE_DEVICES="" "$PY" tools/compare_group_smoke.py "$JOB/runs/rl_v3"
```

服务器 V2 分支 8ef85fa 在 work 保留，V3 在独立的 v3 仓库。两端分支均为 feature/group-relative-loca-v3，Windows 项目导入了服务器源码增量，两端提交号不同。复用原本的环境和权重，未向 GitHub 推送。当前目录中的 calibration、历史实验和权重不入 Git。

**复跑**　smoke_dit、smoke_joint、smoke_cpu 分别对应下表三组。已存在的目录不再写入。命令在新输出目录运行时，先确认资源可用。CUDA 不可用时用下列 CPU 命令。默认 GPU 配置只在确认空闲卡后使用。

```bash
D=$(mktemp -d "$JOB/runs/rl_v3/repeat.XXXXXXXX")
for mode in dit joint cpu; do
  sed "s|^output_dir:.*|output_dir: $D/$mode|" "configs/rl_v3/smoke_$mode.yaml" > "$D/$mode.yaml"
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 "$PY" -u -m sft.train --config "$D/$mode.yaml" || break
done
```

## 实测与决策

使用 sg 的 CPU、PyTorch 2.8、Ming 0.5B、A_best.pt、两条真实 HSK 训练题、每题两条候选、10 步原生流采样、temperature=0、固定种子 1042/1043、2042/2043。每步对同一文本、提示音频和种子重新生成。三组首步两条音频的采样率和解码样本哈希分别完全相同。浮点 WAV 的 PEAK 时间戳可能不同，保留各文件原始哈希。只做训练样本的配对诊断，无独立验证集结论。三张 GPU 均有计算任务，未抢占。运行时间受并发影响，不能据此比较性能。

|更新范围|可训练参数|两步激活率|两步符号翻转率|第二步局部语速均分变化|第二步局部声纹均分变化|
|---|---:|---|---|---:|---:|
|DiT LoRA|524,288|76.12% / 65.79%|0 / 0|+0.03548|−0.03131|
|AR + DiT LoRA|1,605,632|76.12% / 66.23%|0 / 0|+0.00071|+0.00684|
|AR + DiT + 时序|1,609,220|76.12% / 66.23%|0 / 24.68%|−0.07190|+0.00350|

- 共 6 次真实更新，6 个可重载的检查点，12 对 WAV。全部正常停止，训练 CER 均为 0。每步参考与冻结参数校验通过。最大逐句优势均值误差约 2.98e-8。
- 时序组第二步速度场梯度差均值约 1.78e-5，语速下降对应的是**代理评分降低**，不能据此判断说话变慢。该组两次更新都未检测出可靠的初始缺陷，缺陷梯度占比为 null。仅 DiT 第二步检出 11 个缺陷帧，贡献约 19.66% 的梯度范数，一个局部语速缺陷改善。极小样本不能证明优劣。两条文本不构成停顿控制或读音能力验收。
- 时序组 AR、DiT、duration、boundary、stop 参数变化 L2 分别约 0.008536、0.006930、0.000447、0.000425、0.000521。两个不同样本上时长预测绝对误差分别是 9.40 和 5.03 patch，不能解释成同一题误差下降。辅助头仅在训练时使用。
- 证据见 [三组检查与诊断](evidence/v3-audit-pcm.json) 和 [测试输出](evidence/v3-tests-final.log)。[最初探索日志](evidence/train.jsonl) 和 [探索摘要](evidence/report.json) 来自 smoke_cpu_02，使用原始 CTC 峰宽和未归一化的时长头。该轮发现峰宽误差和梯度占比过高，独立保留，未计入上表。
- 真实产物在 $JOB/runs/rl_v3/smoke_{dit,joint,temporal}，含 train.jsonl、local_traces、rollouts、checkpoints、report.json。最终审计同时读取真实 checkpoint 和 WAV。三组训练后又补充了可选重复计分过滤、训练阶段衔接、对齐输入日志及校准检查。未对这些后续可选改动声称端到端训练通过。

## 方法和检查口径

1. sft/rl/group_credit.py 以组内文本与参考、奖励维度、归一化目标起止下标为比较键。字符通过编辑路径映射到实际 CTC 时间，停顿比较 after_char，短语接受人工 phrases 半开区间。缺失短语标注时使用连续四字组作为近似，非自动语义分词。声纹取 V2 的 2.4 秒滑动窗，语速使用多音节窗口，自然度仅用局部声学事件，整句 MOS 不广播。跳过无法可靠定位的删除、插入、低置信度或截断位置。未标点处只依据观测到的异常空隙判断。没有声学证据时不把文本本身当作声音。
2. 同一组每个位置至少两个有效候选。B=(q−位置均值)/max(总体标准差,维度下限)。时间依每条候选独立映射到有效帧，重叠区按置信度加权。复用 V2 每句、每维加权中心化与 LoCA 双侧阈值。只有一个有效单元且其优势为常数时修正为零，保留全局项。没有为翻转率调符号。未开启 group_relative 时走原逻辑。
3. 激活率与严格正负翻转率均以有效生成帧为分母。用同一次可微预测重新计算关闭局部修正的 LoCA，对两次损失分别求关于预测速度的梯度，再按帧计算差向量的 L2 范数。缺陷占比用缺陷区域帧梯度范数之和除以全体有效帧之和，包含参考约束。错字、异常边界、负发音差以及连续质量低于 0.5 的短语作为候选缺陷，阈值为实验设定。重生成只比相同种子、维度及文本位置的原分差，单列缺失和初始缺陷，改善须超过 1e-6。
4. rate_centers 以相邻峰中心间距估计语速，避免把窄的 CTC 发射峰当成完整音节。exclusive_defects 将重复、异常静音、拖长分别交给内容、停顿和速度通道，保留原事件供审计。显式去重不能消除 MOS 等不同模型之间的统计相关性。训练和对照均使用相同选项。局部修正逐句零均值，不能等同于全局梯度完全正交。
5. sft/rl/temporal.py 使用训练集真实录音单独做可微 teacher forcing。前缀最后一个状态预测 log(patch 数)，Smooth L1 监督；能量区间端点提供声学边界弱标签，BCE 监督；复用官方正样本和最难负样本的停止损失。总损失为 LoCA + 0.05 时长 + 0.02 边界 + 0.01 停止。能量边界不能代替人工音素边界。通过 LayerNorm 和 log 时长先验 4 缓解辅助梯度过强。导出移除辅助头，保留已训练停止头。新配置真实 GPU、完整导出再推理、正式多种子效果待验证。

## 发音数据和校准

- [G2PA 官方仓库](https://github.com/iooops/G2PA/tree/c118f2677eccae690912867836db0784a0fc4fb5) 的训练流程依赖 MFA、HuBERT 和分类器。核对 resnet_trainer.py 可见拼音类别不直接保留声调。此次实现为竞争 CTC 路线，没有声称已加载 G2PA 或 IPA ASR。没有给 Ming 附加括号拼音。未取得可靠的带声调声学权重和人工标签前，发音奖励默认关闭。
- [PolyBench 数据](https://github.com/Chunhui-Lu/PolyBench/tree/90110d9a0c2f7a8a90bdd0c8d881218de10342be) 仅供评测。Windows 在 ming 下执行 python -m sft.rl.reading_data --polybench ../upstream/PolyBench/Dataset --output ../upstream/new-eval.jsonl。已解析 Main 6016、DictWords 2137、ALLinONE 494 行，保留同字多次出现的位置和原拼音。未将基准文本作为 RL 训练集。自建 configs/rl_v3/hsk_polyphone_candidates.jsonl 包含八类候选及 16 个位置，读音建议尚待人工复核。
- sg 的 $JOB/v3-review-bounded/review.html 包含 103 个去重的历史 HSK 合成片段及上下文。目标片段边沿最多扩展 120 ms，不跨相邻峰中心间隙的中点。听评人选择实际读音或无法判断，导出 reviewed.jsonl，放在对应片段旁。不要用候选顺序、标准读音或汉字 ASR 代填。该样本只涉及四条历史题，不能替代跨说话人校准。用于核验的 4 条题均从本轮评测清单排除。
- 默认协议为可信本地 TorchScript 声学 CTC 模型 calibration/ctc.pt，输入 [1,N] 单声道 16 kHz float32，输出 [1,T,V] 原始 logits。calibration/vocab.json 按带声调音节映射正整数，blank=0。目标与竞争序列都在同一片段上计 log P，取目标减最强对手；平局、无法对齐、词表缺项、无有效路径均未知。正式使用前按实际模型调整接口并重测。calibration/reviewed.jsonl 的 clip 相对标签文件，复制对应 WAV 或把 YAML 中 labels 改为听评目录绝对路径。默认至少 30 个覆盖片段、两种读音、准确率 90%、覆盖率 80%，为项目初始阈值，需扩大人工集再定。校准文本与训练、评测重复时拒绝运行。
- 当前 sg 的 calibration/train.jsonl 和 eval.jsonl 分别是 36 和 10 条保留题。生成工具为 tools/prepare_v3.py --data "$JOB/datasets/hsk_a" --pending "$JOB/v3-review-bounded/pending.jsonl" --output 新目录。当前同一 A 音色清单只供普通实验。发音实验须另建经复核的划分，配置所有对照使用同一份新清单。每条提供 split、sense、template、speaker、exam_key、text、prompt_wav、prompt_text。跨组禁止重复词义、模板、说话人、试卷或归一化文本。readings 每个项目提供 start、end、text、target、alternatives、reviewed。仅在审核后设 reviewed=true，音节间以空格分隔。完整发音集合可测时才纳入全局比较，局部单独按位置判断。
- 发音 SFT 使用官方 JSONL 及额外 sft_focus.jsonl。按 id 关联 split=train、reviewer、text、sha256、spans，每个区间给出 start_s、end_s、target 和人工实际读音 actual。仅在哈希和正确读音匹配时加权真实录音局部 FM，归约使用权重总和。未增加推理时拼音控制接口。

## 实验入口

从上述目录执行 "$PY" -m sft.train --config configs/rl_v3/文件名.yaml。A0 仅评测，A1 Quality-First GROW，A2 句内多奖励 LoCA，A3 组相对 LoCA，A4 加全局发音，A5 加局部发音，A6 再从发音 SFT 适配器初始化。a3_ar_dit、a3_temporal 用于分离联合训练和时序监督。A1–A6 各 16 步、每步一组四候选，seed=42。控制实验 A1–A3 使用 DiT LoRA。A4–A6 需补齐上面的人工标签、声学模型与划分，缺少时程序停止。正式 A0–A6 尚未跑完。

独立三阶段路线依次使用 pron_sft.yaml、stage2_grow.yaml、stage3_group.yaml。在 A_best 上叠加发音 SFT，再用质量 GROW 更新，最后以合并后的策略作为组相对 LoCA 的初始冻结参考。阶段 2 和 3 的设置有意区别于从共同初始点出发的消融。完整三阶段仍待经校准数据验证。

## 长句对照与复核

服务器 18a9765 增加了跨候选插入/重复边界及漏字定位。可靠删除优先用前后锚点之间的间隙，首尾按 LoCA 的 80 毫秒边界启发式降权，内部缺少任一锚点则未知。插入串按目标文本边界合并，未重复的候选只在相邻匹配可靠时提供对照。后续版本另保留更新前出现过的边界，以便全组重复消失后仍能做配对。已启动的 CPU 对照使用 18a9765，若某插入在整组重生成后消失，该版本的局部统计可能计入缺失。此差异不改变训练梯度。

以下为当前 CPU 对照的复核命令。A0 仅按种子 71 和 101 对 10 条留出题评测。A1–A3 固定选清单前 16 条训练题，每题 4 个候选，包含 60 字长句，A3 每 4 次更新额外重生成。评估按句子聚类重采样，缺失或重复的评测配对、不同输入或训练预算均拒绝比较。所有报告写完后才能得到对照结果。正式发音实验仍依赖独立人工校准。

```bash
D="$JOB/runs/rl_v3/cpu-pilot"
"$PY" tools/pilot_progress.py "$D" a0_sft=272605 a1_quality_grow=275235 a2_multireward=275237 a3_group=275239
CUDA_VISIBLE_DEVICES="" "$PY" -m sft.rl.eval_v3 --root "$D" --eval-data calibration/eval.jsonl
```

工具根据 /proc 的 PID、工作目录、训练入口和配置共同判定是否存活。最后观测到的 patch 是进度信息，不代表成功更新。扩展后的测试记录见 [65 项结果](evidence/v3-suite-extended.log)。
