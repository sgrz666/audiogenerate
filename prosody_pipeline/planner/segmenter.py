import re
from .schema import spoken


def rules(text, limit=80):
    rows = []
    rest = text
    while rest:
        ends = [
            m.end()
            for m in re.finditer(
                r'[。！？；，、：,!?;…]+[”」』）"]*\s*|\n+', rest[: limit * 3]
            )
        ]
        if len(rest) <= limit * 3:
            ends.append(len(rest))
        ok = []
        for end in ends:
            n = len(spoken(rest[:end]))
            if n > limit:
                break
            if n:
                ok.append(end)
            if n >= 60:
                break
        if not ok:
            raise ValueError("No safe split. Provide a JSON plan with shorter clauses.")
        end = next(
            (
                e
                for e in ok
                if len(spoken(rest[:e])) >= 20
                and re.search(r'[。！？!?][”」』）"]*\s*$', rest[:e])
            ),
            ok[-1],
        )
        raw, rest = rest[:end], rest[end:]
        rows.append(
            dict(
                segment_id=len(rows) + 1,
                text=raw,
                emotion="平静",
                emotion_intensity=0.3,
                relative_speed=1,
                emphasis=[],
                pause_after_ms=400
                if re.search("[。！？][”」』）]*$", raw.strip())
                else 200,
                instruction="用清晰自然的普通话朗读。",
            )
        )
    return rows
