import re
import unicodedata


def normalize(text):
    # Expand the whole numeric entity before counting spoken characters.
    text = unicodedata.normalize("NFKC", text)
    if re.search(r"\d", text):
        import cn2an

        text = cn2an.transform(text, "an2cn")
    return text


def spoken(text):
    return "".join(c for c in normalize(text) if c.isalnum())


def validate(text, rows, limit=80):
    start = 0
    plan = []
    for index, item in enumerate(rows, 1):
        r = dict(item)
        raw = r["text"]
        if r["segment_id"] != index or not text.startswith(raw, start):
            raise ValueError(f"Original text mismatch at {start}")
        norm = normalize(raw.strip())
        n = len(spoken(norm))
        if not 0 < n <= limit:
            raise ValueError(f"Invalid segment length {n} at {start}")
        if not isinstance(r["emphasis"], list) or any(
            not isinstance(w, str) or not spoken(w) or w not in raw
            for w in r["emphasis"]
        ):
            raise ValueError("Invalid emphasis")
        for k, lo, hi in [
            ("relative_speed", 0.85, 1.15),
            ("emotion_intensity", 0, 1),
            ("pause_after_ms", 0, 5000),
        ]:
            if type(r[k]) not in (float, int) or not lo <= r[k] <= hi:
                raise ValueError(k)
        for k in ("emotion", "instruction"):
            if not isinstance(r[k], str) or not r[k].strip():
                raise ValueError(k)
        if any("<|" in s for s in (norm, r["emotion"], r["instruction"])):
            raise ValueError("Reserved Ming token in input")
        r.update(start=start, end=start + len(raw), normalized_text=norm, chars=n)
        start += len(raw)
        plan.append(r)
    if start != len(text) or not plan:
        raise ValueError("Incomplete plan")
    return plan
