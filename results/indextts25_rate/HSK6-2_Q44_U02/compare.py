"""Build listening controls and a summary without modifying the baseline."""

import hashlib
import json
import shutil
from pathlib import Path
import soundfile as sf

base = Path("../../indextts25/HSK6-2_Q44_U02")


def read(p):
    return Path(p).read_text(encoding="utf8")


def data(p):
    return json.loads(read(p))


factors = data("rates.json")
controls = data("control_timing.json")
base_meta = data(base / "index.json")
base_eval = data(base / "evaluation.json")
positions = {"gt": data("../../hsk6_baseline/HSK6-2_Q44_U02/positions.json")["gt"]}
for file in ("gt.wav", "ref.wav", "input.txt", "gt_original.txt", "ref.txt"):
    assert Path(file).read_bytes() == (base / file).read_bytes()
for f in ("gt_listen.wav", "ref_listen.wav", "index_listen.wav", "index.wav"):
    shutil.copyfile(base / f, f)
gt = sf.info("gt.wav").duration
summary = {}


def player(k, path, title):
    meta = sf.info(path)
    return f'<section><div><b>{title}</b>{meta.duration:.2f} 秒 · {meta.samplerate} Hz</div><audio controls preload="metadata" id="{k}" aria-label="{title}" src="{path}"></audio></section>'


cards = player("ref", "ref_listen.wav", "克隆参考 · 第 37 题") + player(
    "gt", "gt_listen.wav", "真人原音 · 第 44 题"
)
for k, title in [
    ("index", "默认"),
    ("active", "同组有效发音"),
    ("short", "6.5 秒短参考"),
    ("science", "第 37 题科普长文"),
    ("pause", "同组发音速度 + 标点补停顿"),
    ("group", "同组整体语速"),
]:
    directory = Path(".") if k == "index" else Path(k)
    record = base_eval if k == "index" else data(directory / "evaluation.json")
    timing = controls["base"] if k == "index" else data(directory / "timing.json")
    meta = base_meta if k == "index" else data(directory / "index.json")
    factor = meta["options"]["duration_factor"]
    if k != "index":
        assert factor == factors["factors"]["active" if k == "pause" else k]["factor"]
    assert meta["parts"] == base_meta["parts"] and meta["seed"] == 42
    assert len(record["native"]) == 4 and len(record["aligned"]) == 11
    assert (
        hashlib.sha256((directory / "index.wav").read_bytes()).hexdigest()
        == record["sha256"]["index.wav"]
    )
    positions[k] = record["positions"][:-1]
    assert len(set(positions[k])) == 11 and positions[k] == sorted(positions[k])
    a = record["summary"]
    assert positions[k][-1] < a["seconds"] and a["listen_peak"] < 1
    stats = dict(
        duration_factor=factor,
        seconds=a["seconds"],
        overall_cps=a["overall_cps"],
        speed_error_gt=gt / a["seconds"] - 1,
        speed_error_group=a["overall_cps"] / factors["factors"]["group"]["target"] - 1,
        **timing,
        active_error_group=timing["active_cps"] / factors["factors"]["active"]["target"]
        - 1,
        sim_gt=a["sim_gt"],
        sim_ref=a["sim_ref"],
        cer=a["cer"],
        native_cer=a["native_cer"],
        differences=a["differences"],
        lf_rise=a["median_rise"],
        full_scale=a["full_scale"],
        max_pause_ms=max(a["pauses_ms"], default=0),
    )
    summary[k] = stats
    cards += player(
        k, (directory / "index_listen.wav").as_posix(), f"{factor:.2f} · {title}"
    )
Path("summary.json").write_text(
    json.dumps(
        dict(
            gt=dict(seconds=gt, overall_cps=385 / gt, **controls["gt"]),
            variants=summary,
        ),
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf8",
)
html = read(base / "index.html")
html = html.replace("HSK 6 · IndexTTS 与 Ming 同文试听", "HSK 6 · IndexTTS 语速对照")
html = (
    html[: html.index("<section>")] + cards + html[html.index("<p><small>选择段号") :]
)
html = html.replace("下载原始合成音频", "下载默认参数原音")
html = (
    html[: html.index("const times=")]
    + "const times="
    + json.dumps(positions)
    + html[html.index(",parts=") :]
)
Path("index.html").write_text(html, encoding="utf8")
