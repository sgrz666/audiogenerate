"""Build the offline IndexTTS and Ming listening comparison."""

from pathlib import Path
import hashlib
import json
import shutil
import soundfile as sf

base = Path("../../hsk6_baseline/HSK6-2_Q44_U02")
sft = Path("../../hsk6_sft/HSK6-2_Q44_U02")


def read(path):
    return Path(path).read_text(encoding="utf8")


def data(path):
    return json.loads(read(path))


e = data("evaluation.json")
for f, sha in e["sha256"].items():
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == sha
    if f != "index.wav":
        assert (base / f).read_bytes() == Path(f).read_bytes()
assert read("input.txt") == read(base / "input.txt")
positions = {"gt": data(base / "positions.json")["gt"], "index": e["positions"][:-1]}
for key, src in [("ming", base), ("sft", sft)]:
    positions[key] = data(src / "positions.json")["cfg0.5"]
    shutil.copyfile(src / "cfg0.5_listen.wav", key + "_listen.wav")
for key in ("ref", "gt"):
    shutil.copyfile(base / (key + "_listen.wav"), key + "_listen.wav")
for key, t in positions.items():
    assert (
        len(t) == len(set(t)) == 11
        and t == sorted(t)
        and t[-1] < sf.info(key + "_listen.wav").duration
    )


def player(k, title):
    path = k + "_listen.wav"
    return f'<section><div><b>{title}</b>{sf.info(path).duration:.2f} 秒</div><audio controls preload="metadata" id="{k}" aria-label="{title}" src="{path}"></audio></section>'


cards = "".join(
    player(*args)
    for args in [
        ("ref", "克隆参考 · 第 37 题"),
        ("gt", "真人原音 · 第 44 题"),
        ("index", "IndexTTS 2.5"),
        ("ming", "Ming 0.5B · CFG 0.5"),
        ("sft", "Ming 女声 SFT · CFG 0.5"),
    ]
)
html = read(base / "index.html")
html = html.replace("HSK 6 · 第二卷 · 第 44 题", "HSK 6 · IndexTTS 与 Ming 同文试听")
html = (
    html[: html.index("<section>")] + cards + html[html.index("<p><small>选择段号") :]
)
html = (
    html[: html.index("<details>")]
    + '<p>11 个对照位置按原文对齐，IndexTTS 使用原生切分，定位点可能略有偏差。<a href="index.wav">下载原始合成音频</a></p>'
    + html[html.index("<script>") :]
)
html = (
    html[: html.index("const times=")]
    + "const times="
    + json.dumps(positions)
    + html[html.index(",parts=") :]
)
Path("index.html").write_text(html, encoding="utf8")
