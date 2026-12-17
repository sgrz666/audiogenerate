"""Freeze test pairs and validation groups before any training."""

from common import J, pool, read, save, accepted
import sys
import re
import collections

mode = sys.argv[1]
rows = pool()
if mode == "pilot":
    rows = rows[:260]
if mode == "full":
    assert len(rows) == int(sys.argv[2])


def key(t):
    return re.sub(r"[^一-龥a-z0-9]", "", t.lower())


seen = set()
eligible = []
for r in rows:
    if not accepted(r) or key(r["text"]) in seen:
        continue
    eligible.append(r)
    seen.add(key(r["text"]))
if mode == "pilot":
    held = []
    tests = []
    for level in (2, 3, 4, 5):
        opts = sorted(
            [
                r
                for r in eligible
                if r["level"] == level and not r["cer"] and 2.5 <= r["seconds"] <= 10
            ],
            key=lambda r: -r["similarity"],
        )
        for gt in opts:
            refs = [
                r
                for r in opts
                if r["exam"] == gt["exam"]
                and r["group"] != gt["group"]
                and r["seconds"] >= 3
            ]
            if refs:
                tests.append(dict(gt=gt, ref=refs[0]))
                held.extend([gt, refs[0]])
                break
    assert len(tests) >= 3
    exclusions = {r["group"] for r in held}
    val = []
    for level in range(1, 7):
        choices = [
            r
            for r in eligible
            if r["level"] == level and r["group"] not in exclusions and not r["cer"]
        ]
        for r in choices:
            if r["group"] not in exclusions:
                val.append(r)
                exclusions.add(r["group"])
            if sum(a["level"] == level for a in val) >= 3:
                break
    assert not (J / "held.json").exists()
    save("held.json", dict(tests=tests, val=val, exclude=sorted(exclusions)))
held = read("held.json")
if mode == "full":
    replacement = next(r for r in eligible if r["id"] == "HSK4-5_Q18_U02")
    assert replacement["group"] not in {
        r["group"] for rows in read("pilot/data.json").values() for r in rows
    }
    next(t for t in held["tests"] if t["gt"]["level"] == 4)["ref"] = replacement
    held["exclude"].append(replacement["group"])
    save("evaluation.json", held["tests"])
train = [r for r in eligible if r["group"] not in held["exclude"]]
if mode == "pilot":
    train = [
        r
        for i in range(10)
        for level in range(1, 7)
        for r in [x for x in train if x["level"] == level][i : i + 1]
    ]


def pairs(items):
    candidate = []
    for r in items:
        options = [
            a
            for a in items
            if a["group"] != r["group"]
            and a["level"] == r["level"]
            and a["seconds"] <= 12
        ]
        if not options:
            continue
        options.sort(
            key=lambda a: (
                a["exam"] != r["exam"],
                abs(a["seconds"] - 6),
                -a["similarity"],
            )
        )
        r["prompt"] = options[0]["id"]
        candidate.append(r)
    return candidate


train = pairs(train)
val = pairs(held["val"])
assert not ({r["group"] for r in train} & set(held["exclude"]))
assert all(r["exam"] != "HSK6-2" for r in train + val)
manifest = dict(train=train, val=val)
for name, items in manifest.items():
    print(
        name,
        len(items),
        round(sum(r["seconds"] for r in items), 1),
        collections.Counter(r["level"] for r in items),
    )
print("tests", [(t["gt"]["id"], t["ref"]["id"]) for t in held["tests"]])
save(mode + "/data.json", manifest)
