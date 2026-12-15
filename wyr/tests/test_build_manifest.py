import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_manifest import (
    _build_experiment_summaries,
    _read_reference_manifest,
    build_audio_records,
    normalize_source_path,
)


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
            reference = root / "audio" / "references" / "reference.wav"
            reference.parent.mkdir(parents=True)
            reference.write_bytes(b"reference")
            role_audio = root / "audio" / "ming_tiny_sft" / "A" / "role.wav"
            role_audio.parent.mkdir(parents=True)
            role_audio.write_bytes(b"wav")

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
            matching = next(
                item for item in records if item["audio"].endswith("0_0_17.wav")
            )
            missing = next(
                item for item in records if item["audio"].endswith("unmatched.wav")
            )
            role_record = next(
                item for item in records if item["audio"].endswith("role.wav")
            )

            self.assertEqual(matching["speaker"], "B")
            self.assertEqual(matching["batch"], "ming_0.5b_sft/batch")
            self.assertTrue(matching["metrics"]["exact_text_match"])
            self.assertEqual(matching["metrics"]["target_voice_similarity"], 0.66)
            self.assertIsNone(missing["text"])
            self.assertEqual(missing["metadata_status"], "not_recorded")
            self.assertEqual(role_record["speaker"], "A")
            self.assertEqual(len(records), 3)

    def test_attaches_tiny_holdout_text_and_speaker_from_run_log(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root / "audio" / "ming_tiny_sft" / "holdout_sft" / "paper01_1.wav"
            audio.parent.mkdir(parents=True)
            audio.write_bytes(b"wav")
            source = root / "metadata" / "ming_tiny_sft" / "holdout_sft" / "run.jsonl"
            source.parent.mkdir(parents=True)
            source.write_text(
                '{"case_id":"paper01_1","category":"A","text":"测试文本","seed":17}\n',
                encoding="utf-8",
            )

            record = build_audio_records(root / "audio", [source])[0]

            self.assertEqual(record["text"], "测试文本")
            self.assertEqual(record["speaker"], "A")
            self.assertEqual(record["seed"], 17)

    def test_missing_reference_manifest_is_an_error(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)

            with self.assertRaises(FileNotFoundError):
                _read_reference_manifest(root / "metadata", root / "audio")

    def test_missing_abc_evaluation_source_is_an_error(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):
                _build_experiment_summaries(Path(temp), [])


if __name__ == "__main__":
    unittest.main()
