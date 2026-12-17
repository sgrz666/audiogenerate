"""Read only CtrlSpeech's duration tensor from the pinned CC BY-NC 4.0 checkpoint."""

import hashlib
import json
import struct

import requests
from safetensors.torch import load, save_file

repo = "zhisheng01/CtrlSpeech"
rev = "3a6d5088538ccb2f208d3ebe52dafa80728eada3"
url = f"https://huggingface.co/{repo}/resolve/{rev}/control-600m/model.safetensors"


def read(a, n):
    with requests.get(
        url + f"?offset={a}",
        headers={"Range": f"bytes={a}-{a + n - 1}"},
        stream=True,
        timeout=60,
    ) as r:
        r.raise_for_status()
        assert r.headers["Content-Range"].startswith(f"bytes {a}-{a + n - 1}/")
        return r.content


b = read(0, 2000000)
size = struct.unpack("<Q", b[:8])[0]
header = json.loads(b[8 : 8 + size])
(key,) = [k for k in header if k.endswith("duration_embedding.weight")]
meta = header[key]
a, z = meta["data_offsets"]
data = read(8 + size + a, z - a)
if (
    hashlib.sha256(data).hexdigest()
    != "eef6f8051f61d1a1a3ffbb13dfe46194b7d6ae9f9db761ba734ef167b975f2af"
):
    raise ValueError("Unexpected CtrlSpeech duration tensor")
meta["data_offsets"] = [0, len(data)]
h = json.dumps({"table": meta}).encode()
h += b" " * (-len(h) % 8)
table = load(struct.pack("<Q", len(h)) + h + data)
print(url, key, meta, hashlib.sha256(data).hexdigest())
save_file(
    table,
    "ctrl_nc.safetensors",
    metadata={"url": url, "key": key, "license": "CC-BY-NC-4.0"},
)
