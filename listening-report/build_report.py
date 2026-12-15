from collections import defaultdict
from pathlib import Path
import json
import os
from statistics import mean, pstdev
from urllib.parse import quote

SITE = Path(__file__).resolve().parent
ROOT = SITE.parent
EVIDENCE = SITE / "evidence"
LATEST = EVIDENCE / "latest"
RUNS = LATEST / "runs/rl"
STUDY = EVIDENCE / "exam-v1"
DATASETS = LATEST / "datasets/hsk_a"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig") as source:
        return [json.loads(line) for line in source if line.strip()]


def url(path):
    return quote(Path(os.path.relpath(path, SITE)).as_posix(), safe="/")


def audio(path):
    return url(path) if path.is_file() and path.stat().st_size > 44 else None


def links(folder, names):
    return [[label, url(folder / file)] for label, file in names if (folder / file).is_file()]


def latest_clip(run, row, label):
    return dict(label=label, src=audio(run / row["wav"]), sec=row.get("duration_s"),
                cer=row.get("cer"), sim=row.get("campplus_sim"), mos=row.get("mos"),
                transcript=row.get("transcript"), seed=row.get("seed"))


def gt(case_id):
    return audio(EVIDENCE / "gt" / f"{case_id}.wav")


def run_info(run):
    config_path = run / "resolved_config.json"
    if not config_path.is_file():
        return {}
    c = read(config_path)
    p = read(run / "policy_summary.json")
    r = read(run / "report.json")
    train = rows(run / "train.jsonl")
    schedules = {t["schedule_stage"]: t["active_weights"] for t in train if "active_weights" in t}
    last = train[-1] if train else {}
    return dict(mode=p["mode"], parameters=p["total_trainable"], steps=r["updates_applied"],
                totalSteps=r["steps"], peak=r["peak_gpu_gb"], replay=c["replay_mode"],
                reduction=c["loss_reduction"], scheduler=c["reward_scheduler"],
                credit=c.get("credit_assignment"), loca=c.get("loca"), nft=c.get("nft"),
                config=c, groups=sum(t["rollout_count"] for t in train),
                content=sum(bool(t.get("content_has_signal")) for t in train),
                schedules=schedules, grad=last.get("grad_norms"), delta=r.get("param_deltas"),
                invariants=r.get("invariants"), version=r.get("policy_version"))


LATEST_NAMES = [
    ("e0_base", "E0", "Base · 零样本克隆", "Ming 0.5B 官方基座，固定 A 参考。"),
    ("e1_sft_a_best", "E1", "SFT · A_best", "加载历史音色 A SFT 的完整适配器，作为 RL 初始化。"),
    ("e2_grow", "E2", "GROW", "句级组内优势，latent 回放，按有效帧归约。"),
    ("e3_grow_loca", "E3", "GROW + LoCA", "加入逐帧信用分配和双侧阈值。"),
    ("e4_diffusion_nft", "E4", "DiffusionNFT", "正负速度分支，独立旧策略用于采样。"),
    ("e5_nft_joyai_dynamic", "E5", "NFT + JoyAI", "JoyAI 动态奖励比例与全局 batch 标准差。"),
    ("e6_loca_joyai_dynamic", "E6", "LoCA + JoyAI", "结合 LoCA 与 JoyAI 动态奖励。"),
    ("e7_hsk_curriculum", "E7", "LoCA + HSK 课程", "三阶段加入语速、停顿、自然度和数字奖励。"),
    ("ablation_grow_waveform_reencode", "消融 A", "波形重编码", "拼接参考和生成波形，单次 VAE 编码。"),
    ("ablation_grow_utterance_mean", "消融 B", "按句归约", "每句内部按帧平均，再按句等权平均。"),
    ("ablation_loca_credit_only", "消融 C", "仅局部信用", "开启 LoCA 局部信用，关闭双侧阈值。"),
    ("ablation_loca_thresh_only", "消融 D", "仅双侧阈值", "开启 LoCA 双侧阈值，关闭局部信用。"),
]


def latest_data():
    comparison = read(RUNS / "comparison_e0_e7.json")
    cases = {}
    for row in rows(DATASETS / "pilot_eval.jsonl"):
        case_id = row["id"]
        track = gt(case_id)
        if row["split"] == "validation" and not track:
            raise ValueError(f"Missing pilot GT: {case_id}")
        cases[case_id] = dict(id=case_id, text=row["text"], kind=row["split"],
                              gt=track, tracks=[])
    experiments = []
    for (folder, code, title, desc), key in zip(LATEST_NAMES, comparison["summaries"], strict=True):
        run = RUNS / folder
        result = read(run / "eval_after_summary.json")
        if result != comparison["summaries"][key]:
            raise ValueError(f"Inconsistent summary: {folder}")
        evaluation = rows(run / "eval_after.jsonl")
        assert {(r["sample_id"], r["seed"]) for r in evaluation} == {(case_id, 71) for case_id in cases}
        for row in evaluation:
            case = cases[row["sample_id"]]
            assert row["text"] == case["text"]
            clip = latest_clip(run, row, f"{code} · {title}")
            assert clip["src"], f"Missing WAV: {folder}/{row['wav']}"
            case["tracks"].append(clip)
        experiments.append(dict(code=code, title=title, desc=desc, result=result,
                                info=run_info(run), evidence=links(run, [
                                    ("完整配置", "resolved_config.json"), ("训练日志", "train.jsonl"),
                                    ("逐条结果", "eval_after.jsonl"), ("指标汇总", "eval_after_summary.json")])))
    return dict(cases=list(cases.values()), experiments=experiments,
                paired=comparison["paired_vs_E1"])


def engineering_data():
    result = []
    mapping = {"smoke_grow_head_only": "输出投影冒烟", "legacy_head_only_4x4": "历史 4×4 复现",
               "verify_dit_lora": "DiT LoRA", "verify_ar_lora": "AR LoRA",
               "verify_ar_dit_lora": "AR + DiT LoRA", "verify_dit_full": "DiT 全量",
               "verify_full": "全量参数", "verify_ar_dit_lora_resumed": "AR + DiT LoRA 续训",
               "verify_nft_resumed": "DiffusionNFT 续训"}
    for folder, title in mapping.items():
        run = RUNS / folder
        cases = defaultdict(list)
        for stage, label in [("before", "更新前"), ("after", "更新后")]:
            file = run / f"eval_{stage}.jsonl"
            if file.exists():
                for row in rows(file):
                    cases[(row["sample_id"], row["seed"], row["text"])].append(latest_clip(run, row, label))
        result.append(dict(title=title, info=run_info(run), cases=[
            dict(id=i, seed=s, text=t, gt=gt(i), tracks=tracks) for (i, s, t), tracks in cases.items()],
            rollouts=[[p.stem, audio(p)] for p in sorted((run / "rollouts").rglob("*.wav"))],
            evidence=links(run, [("已解析配置", "resolved_config.json"), ("训练报告", "report.json"),
                                  ("逐步日志", "train.jsonl"), ("CAM++ 复核", "campplus_verification.json")])))
    return result


STUDY_NAMES = ["Base 克隆", "A/B/C SFT", "拒绝采样 SFT", "Base + GROW", "A/B/C SFT + GROW",
               "A/B/C SFT + LoCA", "A/B/C SFT + DiffusionNFT"]


def exam_data():
    clean = {r["id"] for r in rows(STUDY / "inputs/benchmark_clean.jsonl")}
    cases = {r["id"]: dict(id=r["id"], text=r["text"], kind=r["split"], role=r["role"],
                          gt=gt(f"exam-v1-{r['id']}"), hint=r.get("pinyin_hint") or r.get("reading_hint"),
                          tracks=[]) for r in rows(STUDY / "inputs/eval.jsonl")}
    refs = {}
    for r in rows(STUDY / "inputs/eval.jsonl")[:3]:
        path = ROOT / "refs" / Path(r["reference_wav"]).name
        refs[r["role"]] = dict(label=f"{r['role']} 音色 · {r['reference_id']}", src=audio(path),
                                transcript=r["reference_text"])
    arms = []
    for i, title in enumerate(STUDY_NAMES):
        code = f"E{i}"
        directory = STUDY / "eval" / code
        records = rows(directory / "utterances.jsonl")
        assert {r["id"] for r in records} == set(cases) and len(records) == len(cases)
        assert (STUDY / "job" / f"{code}.exit").read_text().strip() == "0"
        totals = {}
        for key, subset in [("all", records), ("p1", [r for r in records if r["split"] == "benchmark"]),
                            ("hard", [r for r in records if r["split"] == "hard"]),
                            ("clean", [r for r in records if r["id"] in clean])]:
            scores = [r["score"] for r in subset]
            chars = sum(s["characters"] for s in scores)
            edits = sum(sum(s[k] for k in ("substitutions", "insertions", "deletions")) for s in scores)
            totals[key] = dict(count=len(scores), cer=edits / chars, deletions=sum(s["deletions"] for s in scores),
                               severe=sum(s["severe"] for s in scores), edits=edits, chars=chars)
        report = read(directory / "report.json")
        train_dir = STUDY / "training" / code
        train_report = train_dir / "training_report.json"
        train_config = train_dir / "config.json"
        assert abs(report["micro_cer"] - totals["all"]["cer"]) < 1e-10
        for row in records:
            score = row["score"]
            src = audio(directory / row["wav"])
            if src:
                cases[row["id"]]["tracks"].append(dict(label=f"{code} · {title}", src=src,
                    seed=row["seed"], sec=row["seconds"], transcript=score["transcript"],
                    cer=score["cer"], sim=score.get("sim_cosine"), mos=score.get("mos")))
        arms.append(dict(code=code, title=title, result=totals, report=report,
                         training=read(train_report) if train_report.is_file() else {},
                         trainingConfig=read(train_config) if train_config.is_file() else {},
                         info=read(directory / "config.json"), evidence=links(directory, [
                             ("评测配置", "config.json"), ("完整逐条评测", "utterances.jsonl"),
                             ("汇总报告", "report.json")]) + links(STUDY / "training" / code, [
                                 ("训练配置", "config.json"), ("训练日志", "train.jsonl"),
                                 ("训练报告", "training_report.json")])))
    playable = [c for c in cases.values() if c["tracks"]]
    assert all(len(c["tracks"]) == len(arms) for c in playable)
    assert len(playable) == 39
    assert len(refs) == 3 and all(r["src"] for r in refs.values())
    return dict(experiments=arms, references=list(refs.values()), cases=playable)


def legacy_data():
    runs = []
    for directory in sorted((EVIDENCE / "legacy").glob("a-grow-*")):
        groups = defaultdict(list)
        rollouts = []
        for row in rows(directory / "utterances.jsonl"):
            clip = dict(label="更新前" if row["stage"] == "before" else "更新后",
                        src=audio(directory / row["wav"]), cer=row.get("cer"), sec=row.get("seconds"),
                        transcript=row.get("transcript"), seed=row.get("seed"))
            if row["stage"] in ("before", "after"):
                groups[(row["sample_id"], row["seed"], row["text"])].append(clip)
            else:
                rollouts.append([row["wav"], clip["src"]])
        runs.append(dict(id=directory.name, cases=[
            dict(id=i, seed=s, text=t, gt=gt(i), tracks=v) for (i, s, t), v in groups.items()],
            rollouts=rollouts, report=read(directory / "report.json"),
            evidence=links(directory, [("训练配置", "config.json"), ("报告", "report.json"),
                                       ("逐步更新", "updates.json"), ("独立复测", "verification.json")])))
    assert len(runs) == 2
    return runs


def baseline_data():
    result = {}
    repeats = []
    local_wav = {}
    for dir in (ROOT / "整理汇报/音频", ROOT / "audio"):
        for p in dir.rglob("*.wav"):
            local_wav.update({tuple(p.relative_to(dir).parts): p})
    for dir in sorted((ROOT / "results").iterdir()):
        if not dir.is_dir() or not list(dir.glob("*.jsonl")):
            continue
        groups = []
        for p in sorted(dir.glob("*.jsonl")):
            if p.name.endswith((".metrics.jsonl", ".eval.jsonl")):
                continue
            evaluated = rows(p)
            clips = []
            repeat_cpm = defaultdict(list)
            for r in evaluated:
                reference = str(r.get("out_wav") or r.get("wav") or "")
                if "/audio/" in reference:
                    key = tuple(reference.split("/audio/", 1)[-1].split("/"))
                    if key in local_wav:
                        clips.append(dict(label=f"{r.get('voice_id', '')} · {r.get('text_id', r.get('item_id', ''))}",
                                          transcript=r.get("text"), src=url(local_wav[key]), seed=r.get("seed"),
                                          sec=r.get("duration_s", r.get("dur_s"))))
                if dir.name == "P3" and r.get("status") == "ok":
                    repeat_cpm[(r["text_id"], r["voice_id"])].append(r["chars_per_min"])
            if repeat_cpm:
                valid = [v for v in repeat_cpm.values() if len(v) > 1]
                repeats.append(dict(id=p.stem, groups=len(valid), draws=sum(map(len, valid)),
                                    avgStd=mean(pstdev(v) for v in valid)))
            groups.append(dict(id=p.stem, rows=len(evaluated), ok=sum(r.get("status") == "ok" for r in evaluated),
                               clips=clips, evidence=url(p)))
        result[dir.name] = groups
    plus = read(ROOT / "results/P2plus/summary.json")
    plus_cases = {}
    for r in plus["manifest"]:
        def waveform(key):
            return audio(local_wav[tuple(r[key].split("/audio/", 1)[1].split("/"))])
        plus_cases[r["level"]] = dict(id=r["target_sample_id"], text=r["target_text"],
                                     gt=waveform("target_gt_wav"), tracks=[
                                         dict(label=f"克隆参考 · {r['ref_sample_id']}", src=waveform("ref_wav"),
                                              transcript=r["ref_text"])])
    for p in sorted((ROOT / "results/P2plus").glob("*.jsonl")):
        if p.name.endswith(".eval.jsonl"):
            continue
        for r in rows(p):
            if r.get("sub") == "baseline" and r.get("status") == "ok":
                key = tuple(r["out_wav"].split("/audio/", 1)[1].split("/"))
                plus_cases[r["level"]]["tracks"].append(dict(label=f"{p.stem} · 默认语速",
                    src=audio(local_wav[key]), sec=r.get("dur_s"), seed=r.get("seed")))
    return dict(phases=result, repeats=repeats, plusCases=list(plus_cases.values()),
                plusRate=plus["02_rate"], metrics={phase: read(ROOT / "results" / f"metrics_{phase}.json")
                                        for phase in ("P0", "P1")},
                refs=[dict(label=p.stem, src=audio(p)) for p in sorted((ROOT / "refs").glob("*.wav"))])


def main():
    manifest = dict(latest=latest_data(), engineering=engineering_data(), exam=exam_data(),
                    legacy=legacy_data(), baseline=baseline_data())
    path = SITE / "data.js"
    path.write_text("window.listeningReport = " + json.dumps(manifest, ensure_ascii=False, separators=(",", ":")) +
                    ";\n", encoding="utf-8")
    print(f"Built {path.name}: {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
