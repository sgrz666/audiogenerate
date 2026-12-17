"""Adapt the pinned IndexTTS-2.5-Pro training helpers, without loading the UI."""

from pathlib import Path
import subprocess
import sys

repo = Path(sys.argv[1])
revision = "6f1c2fb3184d4befe14fcd7b99540d8ec34670df"
dest = Path("vendor")
dest.mkdir(exist_ok=True)


def get(path):
    return subprocess.check_output(
        ["git", "-C", str(repo), "show", revision + ":" + path]
    ).decode()


for name in ("LICENSE", "LICENSE_ZH.txt", "LICENSE-ADDITIONS.txt", "NOTICE"):
    (dest / name).write_text(get(name), encoding="utf8")
notice = (
    "# Adapted 2026-12-16 for HSK B, from SrQingChen/IndexTTS-2.5-Pro "
    + revision
    + "; see NOTICE and LICENSE-ADDITIONS.txt.\n"
)
forward = get("webui_app/training/forward.py")
# Official BASECFM lacks the fork's singing-specific arguments.
forward = (
    forward[: forward.index("        return core.forward(x1,")]
    + """        return core.forward(x1,x_lens,prompt_lens,mu_in,style)
"""
    + forward[forward.rindex("    finally:") :]
)
(dest / "forward.py").write_text(notice + forward, encoding="utf8")
f = get("webui_app/training/features.py")
# Only the Chinese encoder and speech feature extraction. Never import WebUI services.
text = f[f.index("def encode_text") : f.index("def f0_to_mel_grid")]
method = f[
    f.index("    def extract(self, audio_path") : f.index(
        "        if singing:", f.index("    def extract(self, audio_path")
    )
]
out = (
    notice
    + """from __future__ import annotations
import os,time,re
HARD_MAX_SEC,MAX_TRAIN_SEC,FEATURE_VERSION=24,20,1
"""
    + text
    + """
class FeatureExtractor:
    def __init__(self,tts):
        self.tts,self.device=tts,tts.device
"""
    + method
    + "        return out\n"
)
(dest / "features.py").write_text(out, encoding="utf8")
for path in dest.glob("*.py"):
    compile(path.read_text(encoding="utf8"), str(path), "exec")
