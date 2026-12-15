# Ming 多奖励强化学习 V2 架构设计（`ARCHITECTURE.md`）

## 1. 源码基线与服务器 / GitHub 差异核对

在创建 V2 独立开发分支 `feature/ming-multireward-loca-v2` 前，已对服务器工作树与 GitHub 仓库进行逐文件 SHA-256 核对：

| 来源 | 位置 / 分支 / 提交 | `ming/sft/rl` 与 `configs/rl` 状态 |
| :--- | :--- | :--- |
| **服务器完整实现（权威基线）** | `/data/shangguanrz/projectsss/speakgenerate/ming-rl-20261214-01/work` (`feature/ming-official-sft-rl` @ `131f37c`) | 完整 V1 官方 SFT+RL 框架（45 个核心文件：17 个 RL 模块、17 份 YAML 配置、6 套单元测试、8 份 V1 文档） |
| **GitHub 仓库（未完全同步）** | `https://github.com/sgrz666/audiogenerate` (`main` @ `8612583`，紧接 `f74227c`) | 仅含早期 `sft/rl/policy.py`、`sft/rl/rewards.py` 与 `tests/test_flow.py`（缺失 38 个服务器文件，6 个文件落后于服务器） |

> **开发基线决策**：严格从服务器 `feature/ming-official-sft-rl` (`131f37c`) 切出新分支 `feature/ming-multireward-loca-v2`，完整保留 V1 的官方 SFT、GROW、原始 LoCA、DiffusionNFT、JoyAI、HSK Curriculum、全部 17 份 V1 配置（`configs/rl/`）、E0–E7 实验结果及检查点（`$JOB/runs/rl/`）。

---

## 2. V2 整体架构与模块分布

所有 V1/V2 训练统一复用官方入口 `python -m sft.train --config <yaml>`，不另起简化训练框架：

```text
ming/
├── sft/
│   ├── train.py                  # 统一入口（training_mode: sft | rl），保持 SFT 100% 回归兼容
│   ├── model.py / checkpoint.py / export.py
│   └── rl/
│       ├── rewards.py            # [V1+V2] 质量优先全局奖励、声学缺陷检测、HSK 语速带、ContentGuard
│       ├── advantages.py         # [V1+V2] grow_official / joyai_global_batch / robust_quality (valid_mask + std_floor + guard cap)
│       ├── reward_scheduler.py   # [V1+V2] static / quality_first / joyai_paper / hsk_curriculum / reliability_dynamic
│       ├── local_alignment.py    # [V1 复用] LoCA Appendix B 字符编辑与 CTC 帧对齐
│       ├── local_rewards/        # [V2 新增] 模块化 5 维局部奖励引擎（统一 LocalRewardResult 接口）
│       │   ├── base.py           # LocalEvent, LocalRewardResult, AudioVAE 帧投影与重叠融合
│       │   ├── content.py        # 复用 local_alignment + 校准 CTC 置信度 + G2P/音素验证抽象接口
│       │   ├── pause.py          # [优先1] 停顿过长/过短/缺失(真实相邻帧)/异常停顿/良好停顿/首尾截断
│       │   ├── speaking_rate.py  # [优先2] 多音节可靠对齐窗口语速（排除漏字/重复/错字区域）
│       │   ├── speaker.py        # [优先3] ERes2Net 2.0-3.0s 滑动窗口 + 有效发声门槛 + 重叠融合
│       │   ├── naturalness.py    # [优先4] 局部声学异常定位（严禁整句 Distill-MOS 广播）
│       │   └── aggregator.py     # MultiLocalRewardEngine：统一打包至 Ming (N_patches, P) 网格
│       ├── local_credit.py       # [V1+V2] 原始 LoCA Eq.5 + Multi-Reward LoCA 置信度加权零均值局部信用
│       ├── losses/loca.py        # [V1+V2] 逐帧误差 + 多奖励局部优势 + LoCA Eq.6-7 双侧阈值 + 参考锚点
│       ├── gradient_attribution.py # [V2 新增] 阶段4 6 模式同噪声同时间梯度归因调试器
│       ├── mine_hard_samples.py  # [V2 新增] 阶段5 训练集无泄漏 5 类质量难例 + 正常锚点挖掘
│       ├── visualize_v2.py       # [V2 新增] 全局曲线、局部奖励热图、逐帧 Advantage 热图、梯度归因热图
│       ├── eval_compare.py       # [V1+V2] E0-E7 与 V0-V8 配对 Cluster Bootstrap + SFT 非劣效检验
│       └── trainer.py            # [V1+V2] 统一在线训练循环（含 local-only update 与梯度归因钩子）
├── configs/
│   ├── rl/                       # [V1 完整保留] 17 份 E2-E7、验证及 V1 消融配置
│   └── rl_v2/                    # [V2 新增] 19 份 V1-V8、单维消融、LOO 消融、AR+DiT 与梯度归因配置
└── tests/                        # 完整单元测试（V1 23 项 + V2 新增全覆盖测试）
```

---

## 3. 四类来源清晰区分（Provenance Matrix）

| 类别 | 包含模块与具体内容 |
| :--- | :--- |
| **1. 原论文复现** | GROW (`yanghaha0908/GROW@1527cdf`) 的 `_grpo_normalize` 与 `_compute_orw_loss`；LoCA (`arXiv:2610.28035`) 的 Appendix B 帧映射、Eq.5 可用性感知零均值局部信用与 Eq.6–7 双侧回归阈值及梯度停止；NVIDIA DiffusionNFT (`NVlabs/DiffusionNFT@cbb14f8`) 双向流匹配目标与 `return_decay`；JoyAI-Voice 2.0 (`arXiv:2610.08834` §3.2) 的 `5:1 → 1:5` 与全局 batch std 归一化。 |
| **2. 官方源码复用** | Ming-3.0-TTS-0.5B 官方 `sft/model.py` (`DenseSFT`)、`sft/train.py`、`sft/checkpoint.py`、`sft/export.py`、原生 ODE `network.sample` 与 AudioVAE 编解码（44.1kHz, 80ms/frame）；服务器现有 `SenseVoiceSmall INT8` CTC、`SileroVAD v5.1.2`、`ERes2Net-base`、`CAM++`、`Distill-MOS` 与 `exam_rl/compare.py` 配对 Bootstrap 框架。 |
| **3. 项目工程改造** | Ming AudioVAE `latent_replay` / `waveform_reencode` 双路径与 `step0` 零误差校验；6 种参数范围（含 DiT/AR LoRA）与 GPU 快速不变量指纹校验；`quality_first` 奖励配置、音色长度/参考音频校准、5 维停连与 HSK 语速带、独立声学缺陷检测、`ContentGuard` 有界独立惩罚、`robust_quality` 有效掩码标准化、训练集无泄漏难例挖掘与可视化工具。 |
| **4. 本文提出的 Multi-Reward LoCA 扩展** | 模块化 5 维局部奖励引擎（`sft/rl/local_rewards/`）与统一 `LocalRewardResult` 接口；置信度加权多维零均值局部信用分配 $\delta_{k,i,t} = \alpha_k M_{k,i,t} c_{k,i,t}(q_{k,i,t} - \bar{q}_{k,i})$ 及裁剪后零均值投影守恒；将多奖励逐帧优势无缝接入 LoCA 双侧阈值；`CER=0` / 全局同分时的可配置 `local-only update`；同噪声同时间 6 模式逐帧 `dL/dv_pred` 与参数梯度归因验证框架。 |
