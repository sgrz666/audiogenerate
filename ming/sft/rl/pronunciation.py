"""Competing Mandarin readings scored on the same acoustic span, independent of CER."""

import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import torch
from torch.nn import functional as F

from sft.rl.group_credit import aligned
from sft.rl.rewards import mono_16k, normalize_text


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def competition(logits, candidates, vocab):
    """Log P(target|audio) minus best competing CTC log likelihood, blank=0."""
    if logits.ndim != 2 or not torch.isfinite(logits).all():
        raise ValueError("Expected finite [time, vocabulary] logits")
    if len(set(vocab.values())) != len(vocab):
        raise ValueError("Ambiguous CTC token IDs")
    sequences = [tuple(vocab[p] for p in reading.split()) for reading in candidates]
    if len(set(sequences)) != len(sequences) or len(sequences) < 2 or not all(sequences):
        raise ValueError("Need distinct competing pronunciations")
    ids = torch.tensor([p for seq in sequences for p in seq], dtype=torch.long)
    if ids.min() <= 0 or ids.max() >= logits.shape[1]:
        raise ValueError("Invalid CTC vocabulary")
    probs = logits.float().log_softmax(-1)[:, None].expand(-1, len(sequences), -1)
    values = -F.ctc_loss(
        probs, ids, [len(logits)] * len(sequences), [len(seq) for seq in sequences], reduction="none"
    )
    if not torch.isfinite(values).all():
        return None
    return float(values[0] - values[1:].max()), candidates[int(values.argmax())]


class AcousticCTC:
    """Trusted local TorchScript model: float32 mono [1,N] at 16 kHz -> [1,T,V]."""

    def __init__(self, options):
        self.vocab = json.loads(Path(options["vocab"]).read_text(encoding="utf8"))
        self.model = torch.jit.load(options["model"], map_location="cpu").eval()
        self.identity = {key: digest(options[key]) for key in ("model", "vocab")}

    @torch.inference_mode()
    def predict(self, samples, candidates):
        if not len(samples):
            return None
        try:
            logits = self.model(torch.as_tensor(samples).float()[None])[0]
            return competition(logits, candidates, self.vocab)
        except KeyError:
            return None  # Missing tones or a missing competitor are not wins.


def calibrate(backend, labels):
    """Re-score independent HSK synthesis excerpts with human-transcribed actual readings."""
    correct = total = covered = 0
    seen, readings, targets = set(), set(), set()
    for line in Path(labels).read_text(encoding="utf8").splitlines():
        import soundfile as sf

        row = json.loads(line)
        if not isinstance(row.get("reviewer"),str) or not row["reviewer"].strip():
            raise ValueError("Human reviewer missing")
        if row.get("actual") == "unknown":
            targets.add(normalize_text(row["text"]))
            total += 1
            continue
        if not row.get("actual"):
            raise ValueError("Unreviewed calibration row")
        if row["split"] != "calibration" or row["source"] != "hsk_synthesis" or not row["reviewer"]:
            raise ValueError("Expected human-reviewed HSK synthesis calibration clips")
        path = Path(labels).parent / row["clip"]
        sha = digest(path)
        if sha in seen or row["actual"] not in row["candidates"]:
            raise ValueError("Duplicate clip or invalid human label")
        if len(set(row["candidates"])) < 2:
            raise ValueError("Calibration requires competing readings")
        seen.add(sha)
        readings.add(row["actual"])
        targets.add(normalize_text(row["text"]))
        audio, rate = sf.read(path, dtype="float32")
        answer = backend.predict(mono_16k(audio, rate), row["candidates"])
        total += 1
        if answer is not None and answer[0] != 0:
            covered += 1
            correct += int(answer[1] == row["actual"])
    return dict(
        total=total,
        covered=covered,
        distinct=len(readings),
        accuracy=correct / max(covered, 1),
        coverage=covered / max(total, 1),
        labels=digest(labels),
        **backend.identity,
    ), targets


def verified_backend(options, cases):
    if options.get("backend")=="hanziflow":
        if not Path(options["labels"]).is_file():
            raise ValueError("Missing independent human calibration labels")
        from sft.rl.tone_ctc import ToneCTC
        backend=ToneCTC(options["model"])
    else:
        backend = AcousticCTC(options)
    report, heldout = calibrate(backend, options["labels"])
    if any(normalize_text(c["text"]) in heldout for c in cases):
        raise ValueError("Calibration and experiment text overlap")
    if (
        report["covered"] < options.get("min_clips", 30)
        or report["distinct"] < 2
        or report["accuracy"] < options.get("min_accuracy", 0.9)
        or report["coverage"] < options.get("min_coverage", 0.8)
    ):
        raise ValueError(f"Insufficient pronunciation calibration: {report}")
    return backend, report


def excerpt(spans, i, j, duration):
    """Expand narrow CTC emission peaks, bounded by neighboring peaks and 120 ms."""
    a, b = spans[i][0], spans[j - 1][1]
    left = spans.get(i - 1)
    right = spans.get(j)
    return (
        max(0.0, a - 0.12, (left[1] + a) * 0.5 if left else 0.0),
        min(duration, b + 0.12, (right[0] + b) * 0.5 if right else duration),
    )


def annotate(backend, case, score, rollout, threshold):
    """Only the acoustic comparison determines correctness. Timings locate the excerpt."""
    units = []
    spans = aligned(score, threshold) if rollout.stopped else {}
    samples = mono_16k(rollout.waveform, rollout.sample_rate) if spans else None
    for item in case.get("readings", []):
        i, j = item["start"], item["end"]
        if not (
            item.get("reviewed") is True
            and 0 <= i < j <= len(score["reference_normalized"])
            and score["reference_normalized"][i:j] == item["text"]
        ):
            raise ValueError("Expected a reviewed reading at normalized target offsets")
        if any(k not in spans or spans[k][3] != spans[i][3] + k - i for k in range(i, j)):
            continue
        a, b = excerpt(spans, i, j, score["duration_s"])
        choices = [item["target"], *item["alternatives"]]
        answer = backend.predict(samples[int(a * 16000) : math.ceil(b * 16000)], choices)
        if answer is None or answer[0] == 0:
            continue
        margin, predicted = answer
        units.append(
            dict(
                start=i,
                end=j,
                a=a,
                b=b,
                margin=margin,
                actual=predicted,
                target=choices[0],
                confidence=min(spans[k][2] for k in range(i, j)),
            )
        )
    # Compare whole utterances only when the same complete target set was measured.
    full = bool(units) and len(units) == len(case.get("readings", []))
    score.update(
        pronunciation_units=units,
        polyphone_available=bool(units),
        pronunciation_requested=len(case.get("readings", [])),
        polyphone_accuracy=fmean(x["margin"] > 0 for x in units) if units else None,
        phoneme=fmean(x["margin"] for x in units) if full else None,
    )
    score["reward_valid"]["phoneme"] = full


def attach_focus(dataset, options):
    """Attach time intervals only from reviewed, correctly pronounced training audio."""
    weight = float(options["weight"])
    if not math.isfinite(weight) or weight <= 1:
        raise ValueError("Expected finite focus weight > 1")
    path = Path(options["annotations"])
    records = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    index = {r["id"]: r for r in records}
    if not records or len(index) != len(records):
        raise ValueError("Missing or duplicate focus annotations")
    published = {}
    if options.get("public_source") == "AISHELL-3/train/content.txt":
        lock = Path(__file__).resolve().parents[2] / "configs/rl_v4/aishell_subset.json"
        published = {Path(x["path"]).stem:x for x in json.loads(lock.read_text(encoding="utf8"))
                     if x["path"].startswith("train/wav/")}
        dataset.fingerprint = hashlib.sha256((dataset.fingerprint+digest(lock)).encode()).hexdigest()
    if not set(index).issubset({row["_id"] for row in dataset.rows}):
        raise ValueError("Focus annotations contain unknown recording IDs")
    for row in dataset.rows:
        if row["_id"] not in index:
            if options.get("allow_unfocused",False):
                continue
            raise ValueError("Missing focus annotations")
        r = index[row["_id"]]
        reviewer=r.get("reviewer")
        approved=isinstance(reviewer,str) and bool(reviewer.strip())
        entry=published.get(row["_id"])
        if entry and r.get("annotation_source")=="AISHELL-3/train/content.txt":
            controls=row.get("pronunciation",[])
            approved=(entry["sha256"]==r["sha256"]
                      and entry["text_sha256"]==hashlib.sha256(r["text"].encode()).hexdigest()
                      and len(controls)==len(r["spans"])==1
                      and controls[0]["start"]==entry["index"]
                      and controls[0]["pinyin"]==r["spans"][0]["target"]==entry["target"])
        if (
            r["split"] != "train"
            or not approved
            or r["text"] != row["text"]
            or digest(row["audio"]) != r["sha256"]
            or not r["spans"]
        ):
            raise ValueError("Unverified pronunciation SFT row")
        for span in r["spans"]:
            if not span["target"] or span["actual"] != span["target"]:
                raise ValueError("Only verified correct pronunciations can receive focus weight")
        row["_focus"] = (r["spans"], weight, dataset.sample_rate)
    dataset.fingerprint = hashlib.sha256((dataset.fingerprint + digest(path)).encode()).hexdigest()


def focused_flow(rows, counts, details):
    """Reweight real AudioVAE frames and use the same distributed sum/count reduction."""
    errors = details["frame_error"]
    weights = details["valid_mask"].float()
    for row, chunk in zip(rows, weights.split(counts)):
        if "_focus" not in row:
            continue
        spans, weight, rate = row["_focus"]
        duration = row["_waveform"].numel() / rate
        length = int(chunk.sum())
        for s in spans:
            a, b = s["start_s"], s["end_s"]
            if not 0 <= a < b <= duration:
                raise ValueError("Invalid focus interval")
            chunk.view(-1)[math.floor(a * length / duration) : math.ceil(b * length / duration)] = weight
    weights = weights.masked_fill(~details["valid_mask"], 0.0)
    return (errors * weights).sum(), weights.sum()
