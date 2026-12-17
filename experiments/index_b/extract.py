import time
import sys
from common import J, engine, seed, pool, accepted
import torch
from vendor.features import FeatureExtractor

seed(42)
m = engine()
print(
    "targets",
    [k for k, w in m.s2mel.models["cfm"].named_parameters() if "layers.0." in k][:12],
)
fe = FeatureExtractor(m)
directory = J / "cache"
directory.mkdir(exist_ok=True)
count = 0
until = time.time() + 1200
while time.time() < until:
    rows = pool()
    for r in rows:
        if not accepted(r):
            continue
        dst = directory / (r["id"] + ".pt")
        if dst.exists():
            continue
        x = fe.extract(r["audio"], r["text"])
        assert (
            x["lang_token"] == 1 and 0 <= x["codes"].min() and x["codes"].max() < 8192
        )
        assert all(
            torch.isfinite(v).all() for v in x.values() if isinstance(v, torch.Tensor)
        )
        tmp = dst.with_suffix(".part")
        torch.save(x, tmp)
        tmp.replace(dst)
        count += 1
        if count % 20 == 1:
            print(
                count,
                r["id"],
                x["codes"].shape,
                x["style"].shape,
                x["emo_vec"].shape,
                x["mel"].shape,
                x["mu_prompt"].shape,
            )
    if len(rows) >= int(sys.argv[1]):
        break
    time.sleep(3)
print("extracted", count, len(rows))
