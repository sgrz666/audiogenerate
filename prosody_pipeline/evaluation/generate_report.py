import csv
import random
import shutil
from pathlib import Path
from statistics import mean
from ..utils import save


def report(root, records):
    summary = {}
    lines = [
        "# Ming-Prosody 配对试验",
        "",
        "组别 | 样本 | 平均音色相似度 | 平均 CER | 平均绝对语速偏差 | 语速误差≤5% | 句内停顿 MAE (ms)",
        "---|---|---|---|---|---|---",
    ]
    for group in "ABCD":
        rows = [r for r in records if r["group"] == group]
        d = dict(
            n=len(rows),
            similarity=mean(r["similarity"] for r in rows),
            cer=mean(r["cer"] for r in rows),
            rate_mae=mean(abs(r["deviation"]) for r in rows),
            within_5=mean(abs(r["deviation"]) <= 0.05 for r in rows),
            pause_mae=mean(
                abs(r["pause_ms"] - r["target_ms"]) for r in rows if r["target_ms"]
            ),
        )
        summary[group] = d
        lines.append(
            f"{group} | {len(rows)} | {d['similarity']:.3f} | {d['cer']:.2%} | {d['rate_mae']:.2%} | {d['within_5']:.2%} | {d['pause_mae']:.1f}"
        )
    lines += [
        "",
        "A 完整克隆，B 独立音色，C 韵律指令，D 闭环校正。",
        "短句语速与各自参考比较。停顿统计使用能量检测，未检出计 0。人工听评待完成。",
    ]
    save(root / "summary.json", summary)
    (root / "report.md").write_text("\n".join(lines), encoding="utf8")
    blind = root / "blind"
    blind.mkdir(exist_ok=True)
    shutil.copyfile(Path(__file__).with_name("listen.html"), blind / "index.html")
    pairs = []
    for r in records:
        if r["group"] != "C" or r["case"] not in (0, 1, 2, 3, 4, 6, 8, 9, 10, 11):
            continue
        match = next(
            t
            for t in records
            if t["voice"] == r["voice"]
            and t["seed"] == r["seed"]
            and (
                (t["case"] == r["case"] + 1 and t["group"] == "C")
                if r["case"] in (4, 6)
                else (t["case"] == r["case"] and t["group"] == "B")
            )
        )
        pairs.append([r, match])
    rng = random.Random(123)
    rng.shuffle(pairs)
    key = {}
    with (blind / "ratings.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "编号",
                "左侧重音或情绪",
                "右侧重音或情绪",
                "音色一致性1-5",
                "自然度1-5",
                "备注",
            ]
        )
        for i, pair in enumerate(pairs, 1):
            rng.shuffle(pair)
            writer.writerow([i, "", "", "", "", ""])
            for side, r in zip("LR", pair):
                name = f"{i:03d}-{side}.wav"
                shutil.copyfile(r["file"], blind / name)
                key[name] = r["file"]
    save(root / "blind_key.json", key)
