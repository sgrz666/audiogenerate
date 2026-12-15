"""Post-hoc GPU gradient check only. No update, model selection or pseudo-label training."""

import json
import os
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from sft.model import DenseSFT, load_network
from sft.rl.group_credit import Unit, compare_units, aligned
from sft.rl.local_alignment import project_span_to_frames
from sft.rl.local_credit import compute_multireward_local_advantages
from sft.rl.losses.events import event_loss, split_credit
from sft.rl.policy import apply_sft_checkpoint
from sft.rl.pronunciation import excerpt
from sft.rl.rewards import RewardScorer
from sft.rl.replay import build_replay_rows
from sft.rl.rollout import PromptCache, rollout_utterance


def main():
    d = Path(os.environ["JOB"]) / "runs/rl_v4"
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--polyphone", action="store_true")
    args = parser.parse_args()
    text, label, idx = ("他在银行工作", "xing2", 3) if args.polyphone else ("明天再来", "tian1", 1)
    candidates = [
        r
        for r in map(json.loads, (d / "conflict_probes/probes.jsonl").read_text().splitlines())
        if r["text"] == text and r["requested"] == label
    ]
    net, base = load_network(os.environ["BASE"], "cuda")
    apply_sft_checkpoint(net, os.environ["ADAPTER"])
    for stage in ("joint", "conflict"):
        apply_sft_checkpoint(net, d / stage / "checkpoints/step_00000016.pt")
    net.requires_grad_(False)
    net.pronunciation_adapter.requires_grad_(True)
    dense = DenseSFT(net, base).eval()
    prompt = json.loads(Path("calibration/controlled.jsonl").read_text().splitlines()[0])
    cache = PromptCache(net, base, prompt_seed=17)
    scorer = RewardScorer()
    batch, units = [], []
    for c in candidates:
        case = dict(
            prompt,
            text=c["text"],
            pronunciation=[dict(start=idx, end=idx + 1, text=text[idx], pinyin=label)],
        )
        r = rollout_utterance(net, cache, case, c["seed"])
        samples, sr = sf.read(d / "conflict_probes" / c["wav"], dtype="float32")
        if r.sample_rate != sr or not np.array_equal(samples, r.waveform):
            raise ValueError("Regenerated waveform differs from independently scored probe")
        batch.append(r)
        sc = scorer.score(samples, sr, c["text"], r.prompt_wav)
        spans = aligned(sc, 0.35)
        a, b = excerpt(spans, idx, idx + 1, sc["duration_s"])
        first, last = project_span_to_frames(a, b, duration_s=sc["duration_s"], valid_frames=r.valid_frames)
        evidence = c["uncalibrated_acoustics"]
        assert len(evidence["choices"]) == 2
        margin = evidence["margin"] * (1 if evidence["choices"].index(label) == 0 else -1)
        units.append([Unit("phoneme", idx, idx + 1, first, last, margin, spans[idx][2], margin < 0)])
    from dataclasses import asdict

    traces = [
        [dict(asdict(u), z=z, support=n) for u, z, n in group]
        for group in compare_units(units, 2, {"phoneme": 0.5})
    ]
    _, events = split_credit({}, traces, {"phoneme": 1}, 2)
    assert len(events) == 2 and events[0]["credit"] * events[1]["credit"] < 0
    rows = build_replay_rows(batch, dense)
    torch.manual_seed(123)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = dense(rows, replay=True)
    pred = result["prediction"]
    mask = result["valid_mask"]
    values = torch.zeros_like(mask, dtype=torch.float32)
    confidence = values.clone()
    for ev in events:
        offset = sum(result["counts"][: ev["candidate"]]) * mask.shape[-1]
        sl = slice(offset + ev["first"], offset + ev["last"])
        values.flatten()[sl] = ev["z"]
        confidence.flatten()[sl] = ev["confidence"]
    inp = {"phoneme": dict(quality=values, valid_mask=confidence > 0, confidence=confidence)}
    _, centered, _, _ = compute_multireward_local_advantages(
        torch.zeros(2, device="cuda"),
        inp,
        mask,
        counts=result["counts"],
        dim_configs={"phoneme": dict(alpha=0.2)},
    )
    loss, stats = event_loss(
        pred,
        pred.detach(),
        result["target_velocity"],
        mask,
        result["counts"],
        events,
        dict(m_plus=0.1, m_minus=0.1, rho=0.5),
    )
    g, adapter = torch.autograd.grad(loss, (pred, net.pronunciation_adapter.up.weight))
    assert not centered.any() and not g[confidence == 0].any() and adapter.norm() > 0
    signed = (g.float() * (pred.detach().float() - result["target_velocity"])).sum(-1)
    assert (signed[values > 0] > 0).all() and (signed[values < 0] < 0).all()
    out = dict(
        offline_only=True,
        post_hoc_contrast=True,
        optimizer_steps=0,
        example=text,
        requested=label,
        events=events,
        stats=stats,
        centered_norm=float(centered.norm()),
        event_norm=float(g.float().norm()),
        outside_norm=float(g[confidence == 0].float().norm()),
        mpa_up_norm=float(adapter.norm()),
    )
    print(json.dumps(out, ensure_ascii=False))
    with (d / ("polyphone_probe.json" if args.polyphone else "event_probe.json")).open("x") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
