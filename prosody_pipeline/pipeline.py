import os
from pathlib import Path
import subprocess

import numpy as np
import soundfile as sf

from .controller.pause_controller import join, measure_pauses
from .controller.rate_controller import action, budget
from .planner.instruction_builder import build
from .planner.schema import validate
from .quality.audio_validator import inspect_audio
from .quality.rate_corrector import stretch
from .quality.prosody_metrics import acoustics
from .utils import digest, fingerprint, mono, read, save


def flags(m, cfg):
    issues = []
    if m["cer"] > cfg["max_cer"] or m.get("length_delta"):
        issues.append("content")
    if m["similarity"] < cfg["min_similarity"]:
        issues.append("speaker")
    if abs(m["deviation"]) > cfg["keep"]:
        issues.append("rate")
    if max(m["pauses_ms"], default=0) > 1500:
        issues.append("silence")
    if m["peak"] >= 1:
        issues.append("peak")
    return issues


def score(m, cfg):
    issues = flags(m, cfg)
    return (
        "content" in issues,
        m["cer"],
        "silence" in issues,
        "speaker" in issues,
        abs(m["deviation"]),
        -m["similarity"],
    )


def process(engine, analyzer, row, profile, emb, cfg, out, key, initial=None):
    sr = engine.sr
    tag = f"{row['segment_id']:04d}"
    dest = out / "segments_corrected" / (tag + ".wav")
    info = dest.with_suffix(".json")
    if info.exists() and dest.exists():
        cached = read(info)
        if cached["key"] == key and cached["sha"] == fingerprint(dest):
            return sf.read(dest, dtype="float32")[0], cached
    candidates = []
    attempts = []
    dev = 0

    def measure(x):
        return inspect_audio(analyzer, mono(x, sr), row, profile, cfg)

    for i in range(cfg["retries"] + 1):
        inst = build(row, dev)
        seed = cfg["seed"] + i
        path = out / "segments_raw" / f"{tag}-{i}.wav"
        entry = dict(seed=seed, instruction=inst, file=path.name)
        attempts.append(entry)
        if i == 0 and initial is not None:
            x = initial
            entry["instruction"] = row["instruction"]
        else:
            x = engine.synthesize(row["normalized_text"], inst, emb, seed)
        sf.write(path, x, sr, subtype="FLOAT")
        try:
            m = measure(x)
            entry["raw"] = m
            candidates.append((m, x, i, "raw"))
            dev = m["deviation"]
            mode = action(dev, cfg)
            if mode == "stretch" and "content" not in flags(m, cfg):
                y = stretch(x, sr, m["spans"], 1 / (1 + dev))
                fixed = measure(y)
                entry["corrected"] = fixed
                candidates.append((fixed, y, i, "corrected"))
            if any(not flags(c[0], cfg) for c in candidates):
                break
            if mode != "retry" and not set(flags(m, cfg)) - {"rate", "peak"}:
                break
        except (ValueError, subprocess.SubprocessError) as exc:
            entry["error"] = str(exc)
    if not candidates:
        save(info.with_suffix(".failed.json"), attempts)
        raise ValueError(f"No usable audio in segment {tag}")
    best, wave, index, stage = min(candidates, key=lambda c: score(c[0], cfg))
    sf.write(dest, wave, sr, subtype="FLOAT")
    record = dict(
        key=key,
        sha=fingerprint(dest),
        attempts=attempts,
        chosen=index,
        stage=stage,
        metrics=best,
        warnings=flags(best, cfg),
    )
    save(info, record)
    return wave, record


def run(engine, analyzer, text, rows, folder, out, cfg):
    folder, out = Path(folder), Path(out)
    profile = read(folder / "speaker_profile.json")
    emb = folder / "speaker_embedding.pt"
    if not profile["valid_rate"] or profile["embedding_sha"] != fingerprint(emb):
        raise ValueError("Missing or untrusted profile")
    plan = validate(text, rows, cfg["max_chars"])
    targets = budget(plan, profile["rate"])
    model = Path(os.environ["BASE"]) / "model.safetensors"
    identity = [str(model.resolve()), model.stat().st_size, model.stat().st_mtime_ns]
    key = digest("v2", cfg, profile, identity)
    for sub in ("segments_raw", "segments_corrected"):
        (out / sub).mkdir(exist_ok=True, parents=True)
    run_id = digest(key, targets)
    if (out / "run_manifest.json").exists() and read(out / "run_manifest.json")[
        "id"
    ] != run_id:
        raise ValueError("Changed input. Choose a new output directory.")
    manifest = dict(
        id=run_id, model=identity, profile=profile["key"], config=cfg, status="running"
    )
    save(out / "run_manifest.json", manifest)
    save(out / "plan.json", plan)
    save(out / "rate_budget.json", targets)
    records, waves = [], []
    for row in targets:
        try:
            wave, record = process(
                engine, analyzer, row, profile, emb, cfg, out, digest(key, row)
            )
        except Exception:
            manifest.update(status="failed", failed_segment=row["segment_id"])
            save(out / "run_manifest.json", manifest)
            raise
        records.append(record)
        waves.append(wave)
        print(row["segment_id"], record["warnings"], flush=True)
    return finish(waves, records, targets, engine.sr, profile, cfg, out, manifest)


def finish(waves, records, targets, sr, profile, cfg, out, manifest):
    y, bounds = join(waves, targets, sr)
    loudness = acoustics(mono(y, sr))["lufs"]
    y *= min(0.97 / float(abs(y).max()), 10 ** ((cfg["target_lufs"] - loudness) / 20))
    metrics = [r["metrics"] for r in records]
    total = sum(r["chars"] for r in targets)
    rate = total / sum(m["active_seconds"] for m in metrics)
    error = sum(m["cer"] * r["chars"] for m, r in zip(metrics, targets)) / total
    blocked = any(
        "content" in r["warnings"] or "silence" in r["warnings"] for r in records
    )
    name = "review.wav" if blocked else "final.wav"
    sf.write(out / name, y, sr, subtype="PCM_24")
    measure_pauses(sf.read(out / name, dtype="float32")[0], bounds, sr)
    stats = dict(
        chars=total,
        rate=rate,
        reference=profile["rate"],
        cer=error,
        deviation=rate / profile["rate"] - 1,
        within_5=sum(abs(m["deviation"]) <= 0.05 for m in metrics) / len(metrics),
        pause_mae_ms=float(
            np.mean([abs(b["measured_ms"] - b["target_ms"]) for b in bounds])
        )
        if bounds
        else None,
        boundaries=bounds,
        segments=metrics,
        warnings=[r["warnings"] for r in records],
    )
    stats["drift"] = {
        k: max(values) - min(values) if values else None
        for k in ("f0", "lufs", "similarity", "rate")
        for values in [[m[k] for m in metrics if m.get(k) is not None]]
    }
    stats["gates"] = {
        "rate": abs(stats["deviation"]) <= cfg["keep"],
        "within_5": stats["within_5"] >= 0.90,
        "cer": error <= cfg["max_cer"],
        "pause": stats["pause_mae_ms"] is None or stats["pause_mae_ms"] <= 50,
    }
    save(out / "metrics.json", stats)
    manifest.update(
        status="review"
        if blocked
        else "warning"
        if any(stats["warnings"]) or not all(stats["gates"].values())
        else "ok",
        audio=name,
    )
    save(out / "run_manifest.json", manifest)
    report = [
        f"# {name}\n",
        f"朗读字数 {total}，片段数 {len(records)}，参考语速 {profile['rate']:.2f} 字/秒。",
        f"语速误差在 5% 内的片段占 {stats['within_5']:.1%}。段间停顿平均绝对误差 {stats['pause_mae_ms']} 毫秒。\n",
        f"有效语速 {rate:.2f} 字/秒，偏差 {stats['deviation']:.2%}，CER {error:.2%}",
        "段号 | 语速偏差 | CER | 音色相似度 | 警告",
        "---|---|---|---|---",
    ]
    report += [
        f"{i} | {m['deviation']:.1%} | {m['cer']:.1%} | {m['similarity']:.3f} | {w}"
        for i, (m, w) in enumerate(zip(metrics, stats["warnings"]), 1)
    ]
    (out / "quality_report.md").write_text("\n".join(report), encoding="utf8")
    return stats
