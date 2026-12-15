# 阶段四：逐帧与参数梯度归因验证设计（`GRADIENT_ATTRIBUTION.md`）

## 1. 设计目标

仅凭日志中 `delta_abs_mean > 0` 不足以证明局部信用分配真正影响了反向传播。`sft/rl/gradient_attribution.py` 提供可控的 **Gradient Attribution Debug Mode**（也可通过 `configs/rl_v2/debug_gradient_attribution.yaml` 在训练循环中触发）。

---

## 2. 六模式同变量受控对比协议

在**完全相同的 Rollout、完全相同的模型参数、完全相同的流匹配随机噪声 `noise` 与时间步 `time`** 下，不修改模型权重，依次执行 6 组独立前向 + 反向传播并对比：

1. `no_local_credit`（关闭全部局部信用，作为基线）
2. `full_multireward_loca`（开启全部启用维度）
3. `speaker_only`（仅开启局部音色信用）
4. `pause_only`（仅开启局部停连信用）
5. `naturalness_only`（仅开启局部自然度信用）
6. `speaking_rate_only`（仅开启局部语速信用）

---

## 3. 记录与输出指标

对每个模式与 `no_local_credit` 基线计算并保存至 `grad_attr_stepXXXX.json`：

- **逐帧速度场梯度差异**：$\|\partial \mathcal{L}_{\text{mode}}/\partial v_{\text{pred}, t} - \partial \mathcal{L}_{\text{base}}/\partial v_{\text{pred}, t}\|_2$ 的均值与最大值。
- **局部缺陷区域对齐度**：
  - `dL_dv_diff_on_nonzero_delta_frames`（局部缺陷/非零修正帧上的平均速度梯度变化）
  - `dL_dv_diff_on_zero_delta_frames`（无修正/未知帧上的平均速度梯度变化）
  - `delta_vs_dL_dv_corr`（$|\delta_{i,t}|$ 与逐帧梯度偏移的 Pearson 相关系数）
- **局部 Loss 贡献**：非零修正区与零修正区的逐帧 RL Loss 均值。
- **可训练参数梯度变化**：总梯度 L2 差异 `param_grad_diff_l2`、相对变化 `param_grad_rel_diff`、与基线梯度余弦相似度 `param_grad_cosine_vs_base`，以及按模块拆分的 `component_grad_diff`（`dit` / `ar` / `head` / `other`）。
- **热图渲染**：`save_frame_maps: true` 时保留逐帧映射，可直接由 `python -m sft.rl.visualize_v2 --grad-attr-json <path> --output-dir <dir>` 绘制梯度归因热图。

---

## 4. 关键科学声明（Shared-Parameter Caveat）

每次归因报告均在 `shared_parameter_caveat` 字段中明确声明：

> 虽然局部信用分配在反向传播中将 $\partial \mathcal{L}/\partial v_{\text{pred}}$ 的梯度变化精确聚焦于定位到的缺陷与对比声学帧上，但 DiT / AR 网络权重由整句所有声学帧共享，因此最终的 $\Delta\theta$ 参数更新会影响共享权重，**不能宣称单步参数更新仅改变指定声学帧而不影响其他帧**。
