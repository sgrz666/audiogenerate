# Ming-Prosody

中文听力考试单人合成，使用仓库内 Ming-3.0-tts-0.5B 原始权重。只改推理流程。默认离线，角色只影响语气。运行结果需要结合报告和人工听评使用。

## 在 sg 上运行

从项目根目录执行。服务器上的独立目录为 `/data/shangguanrz/projectsss/speakgenerate/ming-prosody-20261216`。先确认 GPU 空闲，再设置可见设备。该机 NVML 曾报告驱动版本不匹配，可结合设备占用和 PyTorch 的显存查询核实。

```bash
ssh sg
cd /data/shangguanrz/projectsss/speakgenerate/ming-prosody-20261216
source prosody_pipeline/sg_env.sh
# 仅在已确认 2 号卡可用时使用此示例
export CUDA_VISIBLE_DEVICES=2
"$PY" -m prosody_pipeline.cli synthesize \
  --reference refs/NARRATOR_HSK4-2_Q44_U01.wav \
  --text-file prosody_pipeline/examples/exam.txt \
  --plan prosody_pipeline/examples/exam.json --output runs/my-exam
```

输入是单说话人 WAV、UTF-8 全文、离线分段 JSON。示例展示失落、转折和欣喜。原文中的换行、标点、空格也需要保留。该命令将说话人配置缓存在 `profiles/<音频SHA256>/`。

也可以先单独提取与规划，然后复用音色。以下命令使用本地规则，适合作为中性对照。

```bash
"$PY" -m prosody_pipeline.cli analyze --reference refs/NARRATOR_HSK4-2_Q44_U01.wav --output profiles/NARRATOR
"$PY" -m prosody_pipeline.cli plan --mode rules --text-file prosody_pipeline/evaluation/reading.txt --output runs/rules.json
"$PY" -m prosody_pipeline.cli synthesize --profile profiles/NARRATOR --text-file prosody_pipeline/evaluation/reading.txt --plan runs/rules.json --output runs/rules-demo
```

- 所有命令可用 `--config` 覆盖默认 YAML 中的部分设置。缓存键覆盖参考音频、分析模型文件元数据、配置和人工转写。使用可信的本地权重及本流程生成的音色文件。
- Paraformer 转写与 SenseVoice 复核差异超过 20% 时，先检查参考录音，再通过 `analyze --transcript` 提供核准的参考文本。对齐缺失和有效语音不足仍会失败。
- 默认 `--mode json` 接受数组、单个对象或含 segments 的对象。校验原文逐段覆盖、重音词、速度和强度。日期及百分比用 cn2an 展开。复杂数字、英文和多音字请在合成前检查规范化读法。
- 只有指定 `--mode llm` 并通过 `--confirm-service` 确认完整的 `LLM_BASE_URL` 才向其 chat/completions 端点发送目标正文。需要 `LLM_MODEL`、`LLM_API_KEY`。远程服务要求 HTTPS，禁用重定向。LLM 不接收参考语音、参考转写或向量。未经授权不要发送试题。模型日志可能含正文，请妥善保管。
- 修改输入或参数后另选输出目录。原命令重跑会校验已选 WAV 的 SHA256，跳过有效片段。中断发生在一段内部时该段重新开始。

## 输出与质量判定

先读 `run_manifest.json` 的 status 和 audio。ok 表示通过自动检查，warning 表示有待查指标，review 表示需要复核内容或异常静音，failed 表示无有效候选等错误。内容风险仅输出 review.wav，避免将其当作正式试题。相邻同音字的 ASR 替换也可能触发复核。人工确认重音、情绪与真实读音后再使用。

- `plan.json` 保留原文区间和规范化文本。`rate_budget.json` 按字数除以相对速度分配发音时长，总时长等于总字数除以参考语速。
- `segments_raw/` 保存每次原始合成。`segments_corrected/` 保存选中音频与逐次诊断。Ming 只收到 FREEFORM 自然语言指令、规范化文本和固定的 192 维 CAM++ 向量。
- 使用 fa-zh 时间戳与 10 毫秒能量帧，扣除至少 120 毫秒的静音。有效速度偏差不超过 3% 时保留，3% 到 10% 使用 FFmpeg Rubber Band 分发音区间校正，短于 350 毫秒的区间保持原样。更大偏差改指令并重试，最多两次。偏差超限仍会如实报告。
- `metrics.json` 和 `quality_report.md` 汇总分段加权 CER、ERes2Net 余弦相似度、有效语速和段间停顿。F0 为自相关估计，能量和时长仅用于辅助判断重音。响度目标为整篇 −20 LUFS，峰值上限 0.97。段末静音独立于语速预算。

## 依赖与复测

sg 已配置独立的 deps 目录，复用现有 Python 环境，不改原有训练环境。另建环境时使用 Python 3.11 或 3.12，安装 `prosody_pipeline/requirements.txt` 并准备启用 rubberband 的 FFmpeg。GPU 版本应与硬件匹配，sg 实测使用 PyTorch 2.8.0+cu128，与仓库基础依赖的固定版本有差异。模型仅从以下本地目录加载。

| 环境变量 | 内容 |
|---|---|
| BASE | Ming 原始目录，含 model.safetensors、分词器、campplus.onnx |
| EVAL | CER/paraformer-zh、CER/sherpa* 下的 SenseVoice int8 模型和词表、音色评测模型/eres2net_base.onnx |
| FA_ZH | iic/speech_timestamp_prediction-v1-16k-offline 的本地目录 |
| PYTHONPATH | 项目根目录、ming 以及额外依赖目录 |

```bash
"$PY" -m pytest -q prosody_pipeline/tests ming/tests/test_segmented_synthesis.py
"$PY" -m prosody_pipeline.evaluation.run_pilot --config prosody_pipeline/configs/default.yaml
"$PY" -m prosody_pipeline.evaluation.check_boundaries
"$PY" -m prosody_pipeline.evaluation.long
```

试验使用仓库中的 refs 和 12 条固定提示，两个种子，三种音色。A 完整克隆，B 独立向量与中性指令，C 增加韵律指令，D 使用 C 的输出执行闭环。句内停顿只在检测到对应静音时替换。重新统计时用 60 毫秒的检测门槛，未检出计零。运行目录为 runs/pilot，重复实验请使用独立工作目录以避免复用已有样本。

打开 `runs/pilot/blind/index.html` 可逐对试听并导出 JSON。答案单独保存在 blind_key.json。alignment/review.csv 供人工标记 30 个起止边界，results.json 给出与已知拼接点的自动比较。长文测试复用同一故事的三个前缀，各自归一化，三个长度并非独立语料。真实结果见仓库 results/ming_prosody_phase1 下的报告。
