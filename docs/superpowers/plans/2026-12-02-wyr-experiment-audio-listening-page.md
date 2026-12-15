# WYR Experiment Audio Listening Page Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Copy the verified audio and evaluation evidence for the two approved Ming experiments into `wyr` and provide an offline listening page with traceable experiment metadata.

**Architecture:** Keep source-relative audio paths under `wyr/audio`, copy only selected small metadata records and hash-verified reference clips, then build a browser-ready JavaScript manifest from those local files. A dependency-free `index.html` consumes the manifest and renders searchable, filterable audio rows and experiment summaries.

**Tech Stack:** Python 3 standard library, static HTML/CSS/JavaScript, OpenSSH `ssh`/`scp`, tar, `unittest`.

---

### Task 1: Add focused manifest parsing tests

**Files:**
- Create: `wyr/tests/test_build_manifest.py`
- Test: `wyr/build_manifest.py`

- [ ] **Step 1: Write tests for source path normalization and absent metadata**

```python
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_manifest import build_audio_records, normalize_source_path


class ManifestTests(unittest.TestCase):
    def test_normalizes_windows_source_paths(self):
        self.assertEqual(
            normalize_source_path(r"ming_0.5b_sft\本机边界42\0_0_17.wav"),
            "ming_0.5b_sft/本机边界42/0_0_17.wav",
        )

    def test_keeps_audio_without_evidence_and_attaches_matching_csv(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root / "audio" / "ming_0.5b_sft" / "batch" / "0_0_17.wav"
            audio.parent.mkdir(parents=True)
            audio.write_bytes(b"wav")
            unmatched = root / "audio" / "ming_tiny_sft" / "batch" / "unmatched.wav"
            unmatched.parent.mkdir(parents=True)
            unmatched.write_bytes(b"wav")
            source_csv = root / "metadata" / "abc.csv"
            source_csv.parent.mkdir(parents=True)
            with source_csv.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=["path", "role", "exact", "target_cosine"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "path": r"ming_0.5b_sft\batch\0_0_17.wav",
                        "role": "B",
                        "exact": "1",
                        "target_cosine": "0.66",
                    }
                )

            records = build_audio_records(root / "audio", [source_csv])
            matching = next(item for item in records if item["audio"].endswith("0_0_17.wav"))
            missing = next(item for item in records if item["audio"].endswith("unmatched.wav"))

            self.assertEqual(matching["speaker"], "B")
            self.assertTrue(matching["metrics"]["exact_text_match"])
            self.assertEqual(matching["metrics"]["target_voice_similarity"], 0.66)
            self.assertIsNone(missing["text"])
            self.assertEqual(missing["metadata_status"], "not_recorded")


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the tests and confirm the missing module fails**

Run: `python -m unittest discover -s wyr\tests -v`

Expected: FAIL because `build_manifest.py` does not exist.

### Task 2: Implement the local metadata manifest builder

**Files:**
- Create: `wyr/build_manifest.py`
- Test: `wyr/tests/test_build_manifest.py`

- [ ] **Step 1: Implement the tested path and CSV association helpers**

Use `argparse`, `csv`, `hashlib`, `json`, and `pathlib`. Normalize both slash styles, associate records by path relative to the selected experiment directory, and never infer content from filenames. Parse available speaker role, transcript, seed, boundary, exact/head/tail checks, cosine similarity, Tiny manual acceptability, voice-likeness, and source timing fields. Return one record per WAV with `audio`, `text`, `speaker`, `metrics`, `metadata_status`, `experiment`, `batch`, and `evidence` keys. Missing values remain `None` and set `metadata_status` to `not_recorded`.

- [ ] **Step 2: Add experiment-level summaries from the source records**

Read `ABC逐条实测.csv` and `Tiny四版本逐条人工解盲.csv`; derive counts and means from the parsed rows rather than hardcoding summary values. Keep Tiny blind-listening versions separate and mark human judgments as human evaluation. Add the documented training variants, reference IDs, and inference settings to the experiment descriptors with source filenames in `evidence`.

- [ ] **Step 3: Emit a file-protocol-safe manifest**

Write `wyr/audio_manifest.js` as a classic script assigning `window.WYR_AUDIO_MANIFEST`. Serialize with `ensure_ascii=False` and escape `<` as `\\u003c`; store audio URLs relative to `wyr/index.html`. Do not use `fetch`, ES modules, or remote assets so the page works when opened directly from disk.

- [ ] **Step 4: Run the focused tests**

Run: `python -m unittest discover -s wyr\tests -v`

Expected: PASS for path normalization, evidence association, and explicit missing-data behavior.

### Task 3: Transfer and verify only approved audio and evidence

**Files:**
- Create: `wyr/audio/ming_0.5b_sft/**`
- Create: `wyr/audio/ming_tiny_sft/**`
- Create: `wyr/audio/references/**`
- Create: `wyr/metadata/**`

- [ ] **Step 1: Create a remote tar containing regular WAV files from only the two approved directories**

Run on the remote host through SSH:

```sh
cd /data/shangguanrz/projectsss/speakgenerate/wyr-sgrz/hh2/experiments
find ming_0.5b_sft ming_tiny_sft -type f -iname '*.wav' -print0 |
  tar --null -T - -czf /tmp/wyr-approved-experiments.tar.gz
```

Expected: the archive contains 407 WAV files and no `.pt` files; `rl-ming` is absent.

- [ ] **Step 2: Copy the archive and selected small evidence files into `wyr/metadata`**

Copy the archive with `scp` and extract into `wyr/audio`. Copy these evidence files into matching paths beneath `wyr/metadata`:

```text
ming_0.5b_sft/ABC逐条实测.csv
ming_0.5b_sft/0.5B机器初选/清单.csv
ming_0.5b_sft/0.5B逐条首尾复查.csv
ming_0.5b_sft/本机边界42/首次生成逐条结果.csv
ming_0.5b_sft/筛选记录.csv
ming_0.5b_sft/五组首尾修复听审与时长.csv
ming_tiny_sft/保全与集中训练计划.md
ming_tiny_sft/tiny_holdout.jsonl
ming_tiny_sft/Tiny四版本逐条人工解盲.csv
ming_tiny_sft/Tiny四版本同题机器转写.csv
ming_tiny_sft/长稿复听人工验收.csv
ming_tiny_sft/三音色分段样卷/Tiny三音色整卷听核反馈.json
ming_tiny_sft/三音色分段样卷/tiny_lora_1129.json
ming_tiny_sft/三音色分段样卷/tiny_training_1129.json
ming_tiny_sft/本轮训练与验证成果/tiny_lora_1129/holdout_sft/run.jsonl
ming_tiny_sft/本轮训练与验证成果/tiny_training_1129/holdout_base/run.jsonl
ming_tiny_sft/本轮训练与验证成果/tiny_training_1129/holdout_sft/run.jsonl
ming_tiny_sft/本轮训练与验证成果/tiny_training_1129/ming05_holdout/run.jsonl
ming_tiny_sft/official_frontend_replay/single_request_results.jsonl
ming_tiny_sft/split_only_replay/single_request_results.jsonl
```

Also copy `/data/shangguanrz/projectsss/speakgenerate/wyr-sgrz/hh2/evaluation/六等级候选模型复测/cloud1129/cloud_reference_manifest.json`. Candidate reference WAVs share filenames across several audit directories; compare each candidate's SHA-256 with the manifest and copy only an exact match.

- [ ] **Step 3: Compare the local audio tree to a fresh remote inventory**

For every selected relative path, compare source and local byte size and SHA-256. Require exactly 202 WAVs under `ming_0.5b_sft`, 205 under `ming_tiny_sft`, and 407 total. Report missing, extra, or mismatching files explicitly and do not continue on a mismatch.

- [ ] **Step 4: Remove only the temporary archive created for this transfer**

After verification, remove the exact `/tmp/wyr-approved-experiments.tar.gz` archive on the remote host and its local staging copy. Keep the source experiments untouched.

### Task 4: Build and verify the offline listening page

**Files:**
- Create: `wyr/index.html`
- Create: `wyr/README.md`
- Create: generated `wyr/audio_manifest.js`
- Modify: `wyr/build_manifest.py`

- [ ] **Step 1: Create the static page shell and load the local manifest**

Use semantic HTML and a local `<script src="audio_manifest.js"></script>`. Provide experiment, batch/version, and speaker filters plus text/file search. Include compact experiment summary cards and a responsive list of audio records.

- [ ] **Step 2: Render each row with playback and evidence**

Render `<audio controls preload="none">`, file name, source-relative path, text, speaker/reference label, and available metric chips. Display “未测” for absent evaluation values and “来源未记录” when no source record could be joined. Keep blind human judgments distinct from machine checks.

- [ ] **Step 3: Add reference comparison and usage documentation**

Show the A/B/C reference sample IDs and text with local playback when hash-verified. Document that the page can be opened by double-clicking `wyr/index.html`, how to rebuild `audio_manifest.js`, data source limitations, and the 0.5B/Tiny metric definitions.

- [ ] **Step 4: Rebuild the manifest and rerun all tests**

Run: `python wyr\build_manifest.py`

Run: `python -m unittest discover -s wyr\tests -v`

Expected: manifest generation succeeds and all tests pass.

- [ ] **Step 5: Validate page output and data integrity**

Check that the manifest contains 407 generated-audio records plus only verified references, all local audio URLs resolve, the 144 ABC records and 72 Tiny blind-listening records are represented, the documented aggregate values are derived correctly, and no checkpoint files exist under `wyr/audio`. Open `wyr/index.html` locally and verify filtering, search, one clip from each experiment, and each reference player.
