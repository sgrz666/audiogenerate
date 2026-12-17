"""Conservative post-generation choice. No GT or target-speaker measurements."""

import math


def choose_take(original, candidate, target_ms):
    """Keep A on missing metrics, new ASR differences or a worse pace match."""
    if candidate.get("reached_decode_limit"):
        return False, "decode limit"
    if not target_ms or not all(math.isfinite(t) and t > 0 for t in target_ms):
        return False, "invalid target"
    for row in (original, candidate):
        if not row.get("asr") or len(row.get("ms", [])) != len(target_ms):
            return False, "unscored"
        if not all(math.isfinite(v) and v > 0 for v in row["ms"]):
            return False, "bad alignment"
        if not all(
            math.isfinite(row.get(k, math.nan))
            for k in ("cer", "ref_sim", "hf", "clip", "peak")
        ):
            return False, "unscored"
    if candidate["cer"] and candidate["asr"] != original["asr"]:
        return False, "ASR changed"
    if candidate["ref_sim"] < original["ref_sim"] - 0.03:
        return False, "speaker drift"
    if (
        candidate["peak"] >= 1
        or candidate["clip"] > 0
        or candidate["hf"] > max(0.04, original["hf"])
    ):
        return False, "audio risk"

    def error(row):
        return abs(sum(target_ms) / sum(row["ms"]) - 1)

    if error(candidate) >= error(original):
        return False, "no pace gain"
    return True, "closer pace"
