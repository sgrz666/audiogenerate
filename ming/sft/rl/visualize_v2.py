"""Visualization suite for Ming Multi-Reward RL V2.

Generates publication-ready PNG figures from real training/debug artifacts:
1. Global reward curves (`train.jsonl`)
2. Multi-dimensional local reward heatmaps (`local_traces/stepXXXX.json`)
3. Frame-level Advantage & per-dimension Delta heatmaps (`local_traces/stepXXXX.json`)
4. Stage-4 Gradient Attribution heatmaps (`grad_attr_stepXXXX.json`: `||dL/dv_pred||` shift vs delta)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def plot_global_reward_curves(train_jsonl: Path, output_png: Path) -> Path:
    """Plot step-by-step global quality metrics and loss/advantage signals from `train.jsonl`."""
    rows = _read_jsonl(train_jsonl)
    if not rows:
        raise ValueError(f"Empty train.jsonl: {train_jsonl}")
    steps = [int(r["step"]) for r in rows]
    metrics = [
        ("mean_sim", "ERes2Net Speaker Sim"),
        ("mean_prosody", "Prosody / Pause"),
        ("mean_naturalness", "Naturalness"),
        ("mean_speaking_rate", "Speaking Rate"),
        ("mean_cer", "CER (lower is better)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    axes = axes.ravel()
    for idx, (key, title) in enumerate(metrics):
        vals = [float(r.get(key, 0.0)) for r in rows]
        axes[idx].plot(steps, vals, marker="o", linewidth=1.8, markersize=3.5)
        axes[idx].set_title(title)
        axes[idx].set_xlabel("Step")
        axes[idx].grid(True, alpha=0.3)

    # Panel 6: delta_abs_mean & grad_total
    d_abs = [float((r.get("loss") or {}).get("delta_abs_mean", 0.0)) for r in rows]
    g_tot = [float((r.get("grad_norms") or {}).get("total", 0.0)) for r in rows]
    ax = axes[5]
    ax.plot(steps, d_abs, marker="s", label="delta_abs_mean")
    ax2 = ax.twinx()
    ax2.plot(steps, g_tot, marker="^", color="tab:orange", label="grad_norm")
    ax.set_title("Local Credit |delta| & Grad Norm")
    ax.set_xlabel("Step")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=150)
    plt.close(fig)
    return output_png


def plot_local_reward_and_advantage_heatmaps(
    trace_json: Path,
    output_dir: Path,
    *,
    utterance_idx: int = 0,
) -> tuple[Path, Path]:
    """Render (1) multi-dim local reward quality heatmap and (2) frame-level advantage heatmap."""
    data = json.loads(trace_json.read_text(encoding="utf-8"))
    counts = [int(c) for c in data["counts"]]
    start = sum(counts[:utterance_idx])
    end = start + counts[utterance_idx]

    dims = list(data["per_dim_quality"].keys())
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Local quality heatmap (masked unknown as NaN -> neutral gray)
    q_rows = []
    for d in dims:
        q = np.asarray(data["per_dim_quality"][d][start:end], dtype=np.float32).reshape(-1)
        m = np.asarray(data["per_dim_valid"][d][start:end], dtype=bool).reshape(-1)
        q_rows.append(np.where(m, q, np.nan))
    q_mat = np.stack(q_rows, axis=0)

    cmap_q = plt.cm.viridis.copy()
    cmap_q.set_bad(color="#d9d9d9")
    fig, ax = plt.subplots(figsize=(12, 3.6))
    im = ax.imshow(q_mat, aspect="auto", interpolation="nearest", vmin=0.0, vmax=1.0, cmap=cmap_q)
    ax.set_yticks(range(len(dims)))
    ax.set_yticklabels(dims)
    ax.set_xlabel("AudioVAE Latent Frame (~80ms / frame)")
    ax.set_title(f"Multi-Dimensional Local Reward Quality (step {data['step']}, utt {utterance_idx}; gray=unknown)")
    fig.colorbar(im, ax=ax, label="Local Quality [0, 1]")
    fig.tight_layout()
    local_png = output_dir / f"local_reward_heatmap_step{data['step']:04d}_u{utterance_idx}.png"
    fig.savefig(local_png, dpi=150)
    plt.close(fig)

    # 2. Frame-level Advantage & per-dim Delta heatmap
    adv_labels = ["a_frame (total)", "total_delta"] + [f"delta:{d}" for d in dims]
    adv_rows = [
        np.asarray(data["a_frame"][start:end], dtype=np.float32).reshape(-1),
        np.asarray(data["total_delta"][start:end], dtype=np.float32).reshape(-1),
    ] + [
        np.asarray(data["per_dim_delta"][d][start:end], dtype=np.float32).reshape(-1)
        for d in dims
    ]
    adv_mat = np.stack(adv_rows, axis=0)
    vmax = max(1e-4, float(np.max(np.abs(adv_mat))))

    fig, ax = plt.subplots(figsize=(12, 4.4))
    im = ax.imshow(adv_mat, aspect="auto", interpolation="nearest", vmin=-vmax, vmax=vmax, cmap="RdBu_r")
    ax.set_yticks(range(len(adv_labels)))
    ax.set_yticklabels(adv_labels)
    ax.set_xlabel("AudioVAE Latent Frame (~80ms / frame)")
    ax.set_title(f"Frame-Level Advantage & Per-Dimension Local Credit (step {data['step']}, utt {utterance_idx})")
    fig.colorbar(im, ax=ax, label="Signed Advantage / Delta")
    fig.tight_layout()
    adv_png = output_dir / f"frame_advantage_heatmap_step{data['step']:04d}_u{utterance_idx}.png"
    fig.savefig(adv_png, dpi=150)
    plt.close(fig)
    return local_png, adv_png


def plot_gradient_attribution_heatmap(grad_attr_json: Path, output_png: Path) -> Path:
    """Render Stage-4 per-frame `||dL/dv_pred(mode) - dL/dv_pred(base)||_2` heatmap across modes."""
    data = json.loads(grad_attr_json.read_text(encoding="utf-8"))
    fmaps = data.get("frame_maps")
    if not fmaps:
        raise ValueError(f"No frame_maps in {grad_attr_json}; enable gradient_attribution.save_frame_maps=true")

    modes = [m for m in fmaps.keys() if m != "no_local_credit"]
    rows = [np.asarray(fmaps[m]["dL_dv_diff_l2"], dtype=np.float32).reshape(-1) for m in modes]
    mat = np.stack(rows, axis=0)

    fig, ax = plt.subplots(figsize=(12, 3.8))
    im = ax.imshow(mat, aspect="auto", interpolation="nearest", cmap="magma")
    ax.set_yticks(range(len(modes)))
    ax.set_yticklabels(modes)
    ax.set_xlabel("Packed AudioVAE Latent Frame")
    ax.set_title("Gradient Attribution: ||dL/dv_pred(mode) - dL/dv_pred(no_local_credit)||_2")
    fig.colorbar(im, ax=ax, label="L2 Velocity Gradient Shift")
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=150)
    plt.close(fig)
    return output_png


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path)
    parser.add_argument("--trace-json", type=Path)
    parser.add_argument("--grad-attr-json", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--utterance-idx", type=int, default=0)
    args = parser.parse_args()

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.train_jsonl:
        p = plot_global_reward_curves(args.train_jsonl, out / "global_reward_curves.png")
        print(f"Wrote {p}")
    if args.trace_json:
        p1, p2 = plot_local_reward_and_advantage_heatmaps(
            args.trace_json, out, utterance_idx=args.utterance_idx
        )
        print(f"Wrote {p1} and {p2}")
    if args.grad_attr_json:
        p = plot_gradient_attribution_heatmap(args.grad_attr_json, out / "gradient_attribution_heatmap.png")
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
