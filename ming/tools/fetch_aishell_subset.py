"""Fetch only the 64 manifest-pinned AISHELL-3 recordings and labels."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

BASE = "https://huggingface.co/datasets/AISHELL/AISHELL-3/resolve/f20d5db4a31fe779ef07bb1af4ea92da5c786622/"


def fetch(folder, path, sha=None):
    target = folder / Path(path).name
    if target.is_file():
        content = target.read_bytes()
    else:
        with urlopen(BASE + path, timeout=120) as r:
            content = r.read()
    if sha and hashlib.sha256(content).hexdigest() != sha:
        raise ValueError(f"Incorrect recording {path}")
    if not target.exists():
        with target.open("xb") as stream:
            stream.write(content)
    return content


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rows = json.loads(Path("configs/rl_v4/aishell_subset.json").read_text())
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda x: fetch(args.out, x["path"], x["sha256"]), rows))
    for split in ("test", "train"):
        labels = args.out / split
        labels.mkdir(exist_ok=True)
        corpus = fetch(labels, split + "/content.txt").decode("utf8").splitlines()
        table = {x.split()[0]: x.split()[1:] for x in corpus if x.strip()}
        out = []
        for r in rows:
            if not r["path"].startswith(split + "/"):
                continue
            fields = table[Path(r["path"]).name]
            text = "".join(fields[::2])
            if (
                hashlib.sha256(text.encode()).hexdigest() != r["text_sha256"]
                or fields[1::2][r["index"]] != r["target"]
            ):
                raise ValueError(f"Invalid annotation for {r['path']}")
            out.append(
                dict(
                    file=r["path"],
                    text=text,
                    index=r["index"],
                    ch=text[r["index"]],
                    target=r["target"],
                    choices=r["choices"],
                    pinyin=fields[1::2],
                    split=split,
                )
            )
        with (args.out / (split + ".jsonl")).open("x", encoding="utf8") as stream:
            for row in out:
                print(json.dumps(row, ensure_ascii=False), file=stream)


if __name__ == "__main__":
    main()
