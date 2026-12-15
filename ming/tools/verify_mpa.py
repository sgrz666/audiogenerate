"""Real-Ming regression and controlled pronunciation probes, independent of optimization."""

import argparse
import json
import os
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

from sft.model import DenseSFT, load_network
from sft.rl.policy import apply_sft_checkpoint
from sft.rl.rollout import PromptCache, rollout_utterance
from sft.rl.replay import verify_rollout_replay_consistency
from sft.rl.rewards import RewardScorer, mono_16k
from sft.rl.group_credit import aligned
from sft.rl.pronunciation import excerpt
from sft.rl.tone_ctc import ToneCTC
from pronunciation_adapter import attach


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--export", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = Path(os.environ["JOB"])
    args.output.mkdir(exist_ok=False, parents=True)
    net, base = load_network(args.export or os.environ["BASE"], "cuda")
    net.eval()
    if not args.export:
        apply_sft_checkpoint(net, os.environ["ADAPTER"])
    dense = DenseSFT(net, base, speaker_dropout=0).eval()
    cache = PromptCache(net, base, prompt_seed=17)
    case = json.loads((root / "datasets/hsk_a/smoke_train.jsonl").read_text().splitlines()[0])

    def generate(text, i, label, seed):
        controls = [dict(text=text[i], start=i, end=i + 1, pinyin=label)] if label else []
        r = rollout_utterance(net, cache, dict(case, text=text, pronunciation=controls), seed)
        if not r.stopped:
            raise RuntimeError("decode cap reached")
        return r

    if not args.export:
        original = generate("他在银行工作", 3, None, 71)
        attach(net, dict(dropout=0.0))
        net.eval()
        for label in (None, "hang2"):
            test = generate("他在银行工作", 3, label, 71)
            assert torch.equal(test.gen_latent, original.gen_latent)
            assert np.array_equal(test.waveform, original.waveform)
        print(
            "Native inference unchanged with adapter absent, disabled and zero initialization", flush=True
        )
        if args.parent:
            apply_sft_checkpoint(net, args.parent)
        if args.checkpoint:
            apply_sft_checkpoint(net, args.checkpoint)
        net.eval()
    assert hasattr(net, "pronunciation_adapter")
    values = []
    scorer = RewardScorer(use_mos=True, use_vad=True, reward_profile="quality_first")
    scorer.rate_centers = True
    acoustic = ToneCTC(root / "assets_v4/hanziflow")
    for text, i, pair in [
        ("他在银行工作", 3, ["hang2", "xing2"]),
        ("我们一起听音乐", 6, ["yue4", "le4"]),
        ("今天的书很贵", 3, ["shu1", "shu4"]),
        ("请你坐下", 2, ["zuo4", "zou3"]),
        ("他准备买车", 3, ["mai3", "mai4"]),
        ("我想去北京", 2, ["qu4", "zhu4"]),
        ("明天再来", 1, ["tian1", "tian2"]),
    ][: 3 if args.short else None]:
        for seed in (71, 101):
            for label in (None, *pair):
                r = generate(text, i, label, seed)
                consistency = verify_rollout_replay_consistency(r, dense)
                assert consistency["history_max_abs"] < 0.05 and consistency["cond_rel_rms"] < 0.15, (
                    consistency
                )
                wav = f"{text}_{label or 'off'}_{seed}.wav"
                sf.write(args.output / wav, r.waveform, r.sample_rate, subtype="FLOAT")
                sc = scorer.score(r.waveform, r.sample_rate, text, r.prompt_wav, stopped=r.stopped)
                spans = aligned(sc, 0.35)
                evidence = None
                if i in spans:
                    a, b = excerpt(spans, i, i + 1, sc["duration_s"])
                    audio = mono_16k(r.waveform, r.sample_rate)
                    evidence = acoustic.evidence(audio[int(a * 16000) : int(b * 16000)], pair)
                values.append(
                    dict(
                        text=text,
                        index=i,
                        requested=label,
                        seed=seed,
                        wav=wav,
                        replay=consistency,
                        uncalibrated_acoustics=evidence,
                        transcript=sc["transcript"],
                        non_target_edits=sum(
                            e["operation"] != "match" and e["reference_index"] != i for e in sc["edits"]
                        ),
                        **{
                            k: sc[k]
                            for k in ("cer", "sim", "prosody", "speaking_rate", "mos", "duration_s")
                        },
                    )
                )
                with (args.output / "probes.jsonl").open("a", encoding="utf8") as f:
                    print(json.dumps(values[-1], ensure_ascii=False, allow_nan=False), file=f)
    items = [x for x in values if x["requested"] and x["uncalibrated_acoustics"]]
    report = dict(
        utterances=len(values),
        measurable=len(items),
        human_calibrated=False,
        proxy_matches=sum(x["requested"] == x["uncalibrated_acoustics"]["predicted"] for x in items),
        max_replay_relative_rms=max(x["replay"]["cond_rel_rms"] for x in values),
    )
    print(json.dumps(report))
    (args.output / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
