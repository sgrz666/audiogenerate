"""Build the standalone paired listening page in the SFT archive."""

import hashlib
import json
import shutil
import re
from pathlib import Path
import soundfile as sf

base = Path("../../hsk6_baseline/HSK6-2_Q44_U02")


def read(f):
    return Path(f).read_text(encoding="utf8")


def data(f):
    return json.loads(read(f))


metrics = data("metrics.json")
previous = data(base / "metrics.json")
audit = data("audit.json")
positions = data("positions.json")
original = data(base / "positions.json")
parts = data("cfg0.5.json")["parts"]
for name in ("gt", "ref"):
    assert metrics[name]["sha256"] == previous[name]["sha256"]
for filename in ("ref.txt", "input.txt", "instruction.txt"):
    assert read(filename) == read(base / filename)
for name, record in metrics.items():
    f = Path(name + ".wav")
    assert hashlib.sha256(f.read_bytes()).hexdigest() == record["sha256"]
    if name not in ["gt", "ref"]:
        before = data(base / (name + ".json"))
        after = data(name + ".json")
        assert (
            after["args"] == before["args"]
            and after["parts"] == parts == before["parts"]
            and after["seed"] == before["seed"]
        )
        assert len(audit[name]["clips"]) == len(parts)
        assert all(sf.info(x["file"]).subtype == "FLOAT" for x in after["checks"])
        positions["base_" + name] = original[name]
        shutil.copyfile(base / (name + "_listen.wav"), "base_" + name + "_listen.wav")
for name, offsets in positions.items():
    assert (
        len(offsets) == len(parts)
        and sorted(set(offsets)) == offsets
        and offsets[-1] < sf.info(name + "_listen.wav").duration
    )


def player(name, label, m):
    return f'<div><b>{label}</b>　{m["seconds"]:.2f} 秒<audio aria-label="{label}" controls preload="metadata" id="{name}" src="{name}_listen.wav"></audio></div>'


html = read(base / "index.html")
html = html.replace("HSK 6 · 第二卷 · 第 44 题", "HSK 6 · 女声 B 微调前后对照")
html = html.replace(
    "</style>",
    "section{grid-template-columns:1fr 1fr} h2{font-size:17px;margin:10px 0 0} @media(max-width:660px){section{grid-template-columns:1fr}}</style>",
)
cards = (
    "<section>"
    + player("gt", "真人原音 · Q44", metrics["gt"])
    + player("ref", "克隆参考 · Q37", metrics["ref"])
    + "</section>"
)
for key, title in [
    ("cfg0.5", "TTS · CFG 0.5"),
    ("cfg2.0", "TTS · CFG 2.0"),
    ("freeform0.5", "FREEFORM · CFG 0.5"),
]:
    cards += (
        f"<h2>{title}</h2><section>"
        + player("base_" + key, "原始基座", previous[key])
        + player(key, "SFT · B_best", metrics[key])
        + "</section>"
    )
html = (
    html[: html.index("<section>")] + cards + html[html.index("<p><small>选择段号") :]
)
html = (
    html[: html.index("const times=")]
    + "const times="
    + json.dumps(positions)
    + html[html.index(",parts=") :]
)
for path in re.findall('src="([^"]+)"', html):
    assert Path(path).is_file()
Path("index.html").write_text(html, encoding="utf8")
