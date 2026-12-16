"""Command line entry point for single-speaker Chinese reading."""

import argparse
import os
from pathlib import Path

from .planner.llm_annotator import annotate
from .planner.schema import validate
from .planner.segmenter import rules
from .utils import config, DEFAULT, read, save, fingerprint


def main():
    parser = argparse.ArgumentParser(prog="ming-prosody")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("analyze", "plan", "synthesize"):
        p = commands.add_parser(command)
        p.add_argument("--config", default=DEFAULT)
        p.add_argument("--output", type=Path, required=True)
        if command == "analyze":
            p.add_argument("--reference", type=Path, required=True)
            p.add_argument(
                "--transcript", help="Manually verified reference transcript"
            )
            continue
        p.add_argument("--text-file", type=Path, required=True)
        p.add_argument("--mode", choices=("json", "rules", "llm"), default="json")
        p.add_argument("--plan", type=Path)
        p.add_argument("--confirm-service")
        if command == "synthesize":
            source = p.add_mutually_exclusive_group(required=True)
            source.add_argument("--profile", type=Path)
            source.add_argument("--reference", type=Path)
    args = parser.parse_args()
    cfg = config(args.config)
    if args.command != "analyze":
        text = args.text_file.read_text(encoding="utf-8-sig")
        if args.mode == "json":
            if not args.plan:
                parser.error("Supply --plan or explicitly select --mode rules or llm")
            rows = read(args.plan)
            if isinstance(rows, dict):
                rows = rows.get("segments", [rows])
        elif args.mode == "rules":
            rows = rules(text, cfg["max_chars"])
        else:
            rows = annotate(text, args.confirm_service)
        plan = validate(text, rows, cfg["max_chars"])
        if args.command == "plan":
            save(args.output, plan)
            return
    from .reference.alignment import Analyzer
    from .reference.profile import analyze
    from .synthesis.ming_engine import MingEngine
    from .pipeline import run

    a = Analyzer()
    if args.command == "analyze":
        d = analyze(a, args.reference, args.output, cfg, args.transcript)
        if not d["valid_rate"]:
            parser.error("Reference rate needs review")
        print(f"{d['rate']:.3f} chars/s")
    else:
        if args.reference:
            args.profile = Path("profiles") / fingerprint(args.reference)
            analyze(a, args.reference, args.profile, cfg)
        run(
            MingEngine(os.environ["BASE"], cfg["device"]),
            a,
            text,
            plan,
            args.profile,
            args.output,
            cfg,
        )
        print(read(args.output / "run_manifest.json")["status"])


if __name__ == "__main__":
    main()
