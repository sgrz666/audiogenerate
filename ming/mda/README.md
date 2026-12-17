# Ming Duration Adapter · HSK1 首轮

这是一套可选实验模块。关闭 MDA 时原版推理不传 durations_ms。保留 Ming 词表和主干权重。方法参考 [CtrlSpeech](https://github.com/zszheng147/CtrlSpeech/tree/b2ec05230f2dca2b66f2de97e2f1b47cc2e48596) 的 10 ms 时长编号、条件相加、条件丢弃和重定时思路。中文分字、停顿处理、位置融合及生成流程为本项目实现。没有移植英文音素、基频、响度或 DiTAR 解码器。

## 使用已训练权重

在 ming 加入 PYTHONPATH 的环境中运行。示例只注入参考声纹。ref.wav 应是已获授权、同角色的独立参考。每个字给一个毫秒数，标点不占槽。保持 raw_text，输入不要有首尾空白。输出仍由 Ming 自行决定停止时间，目标时长没有硬保证。

```python
from ming_tts import MingTTS
from mda.adapter import MDA
from safetensors.torch import load_file
import soundfile as sf

tts = MingTTS("base", text_normalization=False)
tts.model.mda = MDA(group="B1").to(tts.device).eval()
tts.model.mda.load_state_dict(load_file("B1.safetensors"))
y = tts.synthesize(task="TTS", text="小狗在睡觉。", raw_text=True,
    prompt_wav_path="ref.wav", use_spk_emb=True, durations_ms=[450,200,350,350,420],
    trim_silence=False, pause_mode="none", max_decode_steps=180)
sf.write("example.wav", y.float().cpu().numpy().flatten(), tts.sample_rate, subtype="FLOAT")
```

## 复现实验

使用独立空目录，避免 render.py 跳过同名文件。以下为服务器 sg 的本次环境。在新工作目录运行，使用已授权的本地数据。运行前检查 GPU 空闲情况。模型和数据留在授权环境，C 及其输出仅作非商业研究。原运行目录为 ~/mda1217。训练与推理脚本使用当前目录下的 base 和 ctrl_nc.safetensors。需新下载时单独运行 fetch.py，仅取 [CtrlSpeech control-600m](https://huggingface.co/zhisheng01/CtrlSpeech) 的时长张量，作者见模型卡，许可 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。C 的时长表冻结，新增融合与投影层已训练。

```bash
set -eu
run=$HOME/mda1217
export ROOT=/data/shangguanrz/projectsss/speakgenerate
export RT=$ROOT/experiments/ming-prosody-20261216
export FA_ZH=$RT/fa-zh
export PY=$ROOT/experiments/model-test/envs/qwen3tts/bin/python
export LD_LIBRARY_PATH=/tmp/nvml178/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export COMMON="$run/ming:$RT:$RT/deps:$ROOT/experiments/model-test/envs/voxcpm/lib/python3.12/site-packages"
ln -s "$run/base" base
ln -s "$run/ctrl_nc.safetensors" ctrl_nc.safetensors
PYTHONPATH="$COMMON" "$PY" "$run/ming/mda/analyze.py" prepare
export PYTHONPATH="$run/fast:$COMMON"
"$PY" "$run/ming/mda/render.py" A
PYTHONPATH="$COMMON" "$PY" "$run/ming/mda/evaluate.py"
"$PY" "$run/ming/mda/train.py" | tee train.log
for arm in B1 B2 C; do
  "$PY" "$run/ming/mda/render.py" "$arm"
done
PYTHONPATH="$COMMON" "$PY" "$run/ming/mda/evaluate.py"
"$PY" "$run/ming/mda/report.py"
```

原机内核驱动 580.178.04，使用已有匹配库，此设置仅适用于该机当前驱动。Ming-3.0-tts-0.5b 的 model.safetensors 和 config.json 取自 inclusionAI 在 ModelScope 的官方基座。分词器与 CAM++ 复用项目归档，校验见 runtime.sha256。主权重 SHA-256 为 45c4d78d8ad6b1d942e3da86ba035fece02de569f7b2ca7e9d121dfaf18d674c。Python 3.12.14、PyTorch/torchaudio 2.8.0 cu128、Transformers 4.46.3、x-transformers 2.9.2、diffusers 0.33.0、accelerate 1.12.0、FunASR 1.4.24，RTX 6000D，SDPA，未要求跨环境逐位一致。

训练采用 DenseSFT 的 flow loss 加 0.01 倍 stop loss，冻结主干及声学头。随机种子 1217，验证噪声种子 123，AdamW 学习率 0.0003，梯度裁剪 1，batch 6，每组 120 步。每批有 10% 概率去掉第一条时长条件。训练声纹从本条训练录音提取，测试仅用独立参考。时长表 192×1024，按 10 ms 最近取整，非零编号 1–191。LayerNorm 去除数值尺度差异，1024→128 投影后与字位置向量相乘，再经 GELU 和零初始化输出层投影到 896 维。同 token 各字求和后除以字数平方根。训练和推理仅对目标文本位置注入。

本地测试命令为 `$env:PYTHONPATH="$PWD/ming"; python -m pytest -q ming/tests/test_mda.py ming/tests/test_segmented_synthesis.py`。在本地结果目录运行 `python ../../ming/mda/report.py` 可从已保存的指标重建试听页和 CSV。
