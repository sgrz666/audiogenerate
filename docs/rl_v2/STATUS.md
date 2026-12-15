# Ming 多奖励 RL V2 进度与验收状态（`STATUS.md`）

- **开发分支**：`feature/ming-multireward-loca-v2`（切自服务器 `feature/ming-official-sft-rl` @ `131f37c`）
- **本轮执行范围**：`/goal 只去做架构修改`（完整实现并验证 V2 架构代码、配置矩阵、工具链、单元测试与文档；未执行长时正式多随机种子训练与 200 条大规模评测）
- **V1 历史遗产保留**：`feature/ming-official-sft-rl`、`ming/configs/rl/`（17 份）、`docs/rl/`（8 份）及 `$JOB/runs/rl/` 下全部 E0–E7 检查点与日志 100% 保留未改动。

---

## 阶段完成清单（架构修改范围）

| 阶段 | 内容 | 状态 | 关键产出路径 |
| :---: | :--- | :---: | :--- |
| **0** | 核对服务器与 GitHub (`8612583`/`f74227c`) 源码差异并创建 V2 分支 | ✅ 完成 | `docs/rl_v2/ARCHITECTURE.md` |
| **1** | 全局质量优先奖励重构、ContentGuard、`robust_quality` 标准化与动态调度 | ✅ 完成 | `sft/rl/rewards.py`, `advantages.py`, `reward_scheduler.py` |
| **2** | 模块化 5 维局部奖励引擎（`base` / `content` / `pause` / `speaking_rate` / `speaker` / `naturalness` / `aggregator`） | ✅ 完成 | `sft/rl/local_rewards/` |
| **3** | Multi-Reward LoCA 零均值局部信用、裁剪投影守恒、双侧阈值集成与 `allow_local_only_update` | ✅ 完成 | `sft/rl/local_credit.py`, `losses/loca.py`, `trainer.py` |
| **4** | 6 模式同噪声同时间逐帧 & 参数梯度归因调试器 | ✅ 完成 | `sft/rl/gradient_attribution.py`, `configs/rl_v2/debug_gradient_attribution.yaml` |
| **5** | 训练集无泄漏 5 类质量难例 + 正常锚点挖掘流水线 | ✅ 完成 | `sft/rl/mine_hard_samples.py` |
| **6-7** | 19 份等预算 V1–V8 / 单维 / LOO / AR+DiT YAML 配置、V2 配对评测器与热图可视化 | ✅ 完成 | `configs/rl_v2/*.yaml`, `eval_compare.py`, `visualize_v2.py` |
| **8** | 全套 V1+V2 单元测试与配置校验、`docs/rl_v2/` 8 份文档、Git 提交与增量补丁 | ✅ 完成 | `tests/test_*_v2.py`, `tests/test_multireward_loca.py`, `docs/rl_v2/*.md` |
| **后续** | 真实 GPU 2 步梯度归因实测、难例挖掘执行、V0–V8 多随机种子正式训练与 >=200 条人工盲听评测 | ⏳ 待执行（本轮仅限架构修改） | 见 `docs/rl_v2/EXPERIMENTS.md` 命令清单 |

---

## 已知边界与诚实披露

1. **多音字/音素验证**：当前环境无已验证上下文 G2P 与声学音素验证器，已提供 `MandarinG2PBackend` / `AcousticPhonemeVerifier` 抽象接口与 `NullPhonemeVerifier`，配置校验器仍严格拒绝 `reward.phoneme > 0`，绝不仅凭 ASR 转写文字评判多音字。
2. **Distill-MOS 定位**：严格限定为全局机器预测自然度代理指标（`mos_is_machine_proxy=True`），严禁广播至帧级或当作真实人工 MOS。
3. **CAM++ 耦合声明**：`CAM++` 严格不参与训练奖励，仅用于独立复测，并在汇总结果中明确披露 Ming 原生基座内部条件声纹编码器使用 `campplus.onnx`。
4. **共享参数梯度声明**：局部信用分配聚焦逐帧 $\partial\mathcal{L}/\partial v_{\text{pred}}$，但共享 DiT/AR 参数更新作用于全局权重。
5. **主机 NVML 状态**：当前服务器 `nvidia-smi` 报 `Driver/library version mismatch (580.196)`，正式 GPU 训练前需确认驱动与空闲卡状态。
