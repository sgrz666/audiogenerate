# V2 多维局部奖励引擎设计（`LOCAL_REWARD.md`）

## 1. 统一接口与时间对齐底线（`sft/rl/local_rewards/base.py`）

所有局部奖励模块均输出统一数据结构 `LocalRewardResult`：

```python
@dataclass
class LocalRewardResult:
    dimension: str
    quality: torch.Tensor      # [T] 或 [N_patches, P], float32 in [0, 1], 无效区为 0
    valid_mask: torch.Tensor   # [T] 或 [N_patches, P], bool
    confidence: torch.Tensor   # [T] 或 [N_patches, P], float32 in [0, 1], 无效区为 0
    events: list[LocalEvent]   # 真实时间与 latent 帧起止区间、严重度、置信度
    diagnostics: dict[str, Any]
```

**强制不变量**：
1. 所有时间戳必须映射到 Ming AudioVAE 的真实生成 latent 帧网格（`valid_frames = L`, `~80ms/frame`），打包为 `[N_patches, patch_size]` 时尾部 padding 帧的 `valid_mask=False, confidence=0.0`。
2. **严禁伪造对齐**：禁止按总时长均匀切分文本或随机赋予局部质量；无法可靠测量的区域必须显式标记 `valid_mask=False`（unknown）。

---

## 2. 五大局部奖励提取器（按开发优先级）

| 优先级 | 模块文件 | 输入信号 | 定位目标与未知区域规则 |
| :---: | :--- | :--- | :--- |
| **1** | `pause.py` (`PauseLocalRewardExtractor`) | 标点/考题目标 + CTC 时间戳 + Silero VAD 静音间隔 | 定位 `pause_too_long`（实际静音帧）、`pause_too_short`、`unexpected_pause`（实际异常静音帧）、`missing_pause`（**定位预期边界及相邻真实声学帧，绝不凭空构造不存在的 latent**）、`good_pause`（合理停顿及邻域高分）与首尾异常截断。 |
| **2** | `speaking_rate.py` (`SpeakingRateLocalRewardExtractor`) | 高置信度匹配字符的连续片段 + HSK 目标语速带 | 使用多音节/词组滑动窗口（默认 4 字、步长 2、最小 3 字）而非噪声极大的单字语速；**显式排除漏字、插入、替换、重复与低置信度区域**（交由 `content` 模块处理）；使用平滑三角窗重叠融合至 latent 帧。 |
| **3** | `speaker.py` (`SpeakerLocalRewardExtractor`) | 16kHz 波形 + 参考音频 + `ERes2Net-base` + VAD 语音区 | 2.0–3.0s 滑动窗口（默认 `window_s=2.4`, `hop_s=0.5`），强制窗口内有效发声时长 `>= min_active_s (1.2s)`；短句、纯静音与低有效发声窗口一律标记 `unknown`，避免将粗粒度窗分冒充单音素级音色证据；提供 `measure_window_stability()` 校准窗长。 |
| **4** | `naturalness.py` (`NaturalnessLocalRewardExtractor`) | 独立声学异常检测结果（`detect_acoustic_defects`）+ 语音活动区 | **严禁广播整句 Distill-MOS**（诊断字段强制记录 `uses_broadcast_mos=False`）；仅将可精确定位的 `clipping`、`unexpected_silence`、`repetition`、`volume_jump`、`syllable_elongation`、`pitch_glitch` 映射到真实帧，并在有效语音区给出清洁基线对比。 |
| **基线升级** | `content.py` (`ContentLocalRewardExtractor`) | 复用 `local_alignment.py` + 温度校准 CTC 后验置信度 | 保留字符编辑路径、错字/漏字 80ms 边界/插入/首尾缺字/异常静音定位；以连续校准 CTC 置信度替代二值 0/1；定义 `MandarinG2PBackend` 与 `AcousticPhonemeVerifier` 抽象接口，当前环境无可靠音素验证模型时使用 `NullPhonemeVerifier` 显式禁用多音字奖励。 |

---

## 3. 批处理聚合器（`sft/rl/local_rewards/aggregator.py`）

`MultiLocalRewardEngine` 复用训练器中已加载的 `ERes2Net-base` 实例（零额外模型显存开销），按配置的启用维度批量抽取并打包为 `MultiLocalRewardBundle`，输出每个维度的覆盖率、平均置信度与事件统计，直接对接 Multi-Reward LoCA 与可视化热图生成。
