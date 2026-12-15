# Multi-Reward LoCA 算法与守恒性质（`MULTIREWARD_LOCA.md`）

## 1. 数学定义（`sft/rl/local_credit.py`）

保留原论文 LoCA (`arXiv:2610.28035` Eq. 5, `credit_assignment: local`) 作为 V3 对照基线；新增 `credit_assignment: multireward_loca`。

对单条生成语音 $i$、有效帧掩码 $v_{i,t} \in \{0, 1\}$、以及每个启用的局部奖励维度 $k \in \{\text{content}, \text{speaker}, \text{pause}, \text{naturalness}, \text{speaking\_rate}\}$：

1. **有效置信权重**：
   $$w_{k,i,t} = v_{i,t} \cdot M_{k,i,t} \cdot c_{k,i,t}$$
   其中 $M_{k,i,t} \in \{0,1\}$ 为维度 $k$ 的有效掩码，$c_{k,i,t} \in [0, 1]$ 为校准置信度。
2. **有效区域置信度加权均值**：
   $$\bar{q}_{k,i} = \frac{\sum_t w_{k,i,t}\, q_{k,i,t}}{\sum_t w_{k,i,t}} \quad (\text{若 } \sum_t w_{k,i,t} = 0\text{，则 } \delta_{k,i,t} \equiv 0)$$
3. **单维度局部信用修正**：
   $$\delta_{k,i,t} = \alpha_k \, w_{k,i,t} \, (q_{k,i,t} - \bar{q}_{k,i})$$
4. **多维融合逐帧优势**：
   $$a_{i,t} = \begin{cases} A_i + \sum_k \lambda_k \, \delta_{k,i,t}, & v_{i,t} = 1 \\ 0, & v_{i,t} = 0 \end{cases}$$

初始实验局部修正强度（`local_credit`）：
`content: 0.20`、`speaker: 0.10`、`pause: 0.20`、`naturalness: 0.10`、`speaking_rate: 0.15`（均为初始起点，需通过真实梯度归因与消融评测校准）。

---

## 2. 严格守恒与不变量证明

1. **未知与 Padding 零修正**：当 $v_{i,t}=0$（padding）或 $M_{k,i,t}=0$ 或 $c_{k,i,t}=0$（unknown）时，$w_{k,i,t}=0 \implies \delta_{k,i,t}=0$；padding 帧 $a_{i,t}=0$。
2. **单维零均值守恒**：
   $$\sum_t \delta_{k,i,t} = \alpha_k \left(\sum_t w_{k,i,t} q_{k,i,t} - \bar{q}_{k,i} \sum_t w_{k,i,t}\right) = 0$$
3. **整句平均优势守恒**：
   $$\frac{1}{|V_i|} \sum_{t \in V_i} a_{i,t} = A_i + \frac{1}{|V_i|} \sum_k \lambda_k \sum_{t \in V_i} \delta_{k,i,t} = A_i$$
4. **裁剪后的守恒保证**：若配置 `loca.delta_clip`，通过 `_clip_zero_mean_masked()` 在有效掩码子空间上执行交替投影，重新保证裁剪后依然满足 $\sum_t \delta_{k,i,t} = 0$ 且未知/padding 帧严格为 0。
5. **自然零差异**：若维度 $k$ 在有效区内质量无差异（如 `CER=0` 时的 `content`），则 $\delta_{k,i,t} \equiv 0$，绝不强行制造虚假非零修正。

---

## 3. 与 LoCA 双侧阈值集成（`sft/rl/losses/loca.py`）

完整保留原论文 LoCA Eq. (6)–(7) 双侧回归阈值与 Reference Velocity Anchor：

$$l_{i,t} = E^{\text{ref}}_{i,t} - \min(m^+, \rho E^{\text{ref}}_{i,t}), \qquad u_{i,t} = E^{\text{ref}}_{i,t} + m^-$$
$$\mathcal{L}^{\text{RL}}_{i,t} = [a_{i,t}]_+ [E_{i,t} - l_{i,t}]_+ + [-a_{i,t}]_+ [u_{i,t} - E_{i,t}]_+$$

- 逐帧误差 $E_{i,t}$、多奖励逐帧优势 $a_{i,t}$、双侧阈值与有效掩码全部先进入逐帧可微损失，**严禁在逐帧损失计算前对声学序列做 mean reduction**。
- 独立开关 `use_local_credit` 与 `use_thresholds` 直接支撑 V4（仅局部修正）、V5（仅双侧阈值）和 V6（完整 Multi-Reward LoCA）严格对照。

---

## 4. 局部独立学习信号（`allow_local_only_update`）

- 当 `CER=0` 且组内全局质量得分完全相同时，若某个局部区域存在可靠的音色漂移、异常停顿或语速偏差，开启 `loca.allow_local_only_update: true` 可令训练器以 $A_i = 0, a_{i,t} = \sum_k \lambda_k \delta_{k,i,t}$ 执行更新（日志标记 `update_trigger: "local_only"`）。
- 该机制明确标注为**项目扩展**，默认关闭（仅在 `ablation_local_only_update.yaml` 中作为独立消融验证）；仅当全局与局部均无可靠信号时才跳过更新（`skip_reason: "zero_global_and_local_signal"`）。
