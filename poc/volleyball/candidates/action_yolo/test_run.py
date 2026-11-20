"""Focused tests for schema, label mapping, and honest error reporting."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import run


class ResultTests(unittest.TestCase):
    """Test inference records without requiring the optional detector runtime."""

    def test_map_spike_and_preserve_unmapped_detection(self):
        """Retain native evidence and abstain rather than guess a mapping."""
        detections = [
            {"native_label": "defense", "score": 0.9, "bbox_norm": [0.1, 0.2, 0.3, 0.4]},
            {"native_label": "spike", "score": 0.8, "bbox_norm": [0.2, 0.3, 0.4, 0.5]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "frame.jpg").write_bytes(b"fixture")
            sample = {
                "id": "vb-001",
                "preview_path": "frame.jpg",
                "preview_sha256": hashlib.sha256(b"fixture").hexdigest(),
                "luna": {"action": "tip"},
            }
            row = run.infer(sample, root, lambda _: detections, {}, None)
            self.assertEqual(row["schema"], "volleyball-poc-result/1.0")
            self.assertEqual(row["status"], "ok")
            self.assertEqual(
                row["predictions"],
                [
                    {"label": "attack", "score": 0.8, "bbox_norm": [0.2, 0.3, 0.4, 0.5]},
                ],
            )
            self.assertEqual(row["extras"]["native_detections"], detections)

            for output, reason in (
                (detections[:1], "unmapped_native_labels"),
                ([], "no_detection"),
            ):
                row = run.infer(sample, root, lambda _: output, {}, None)
                self.assertEqual(row["status"], "abstained")
                self.assertEqual(row["extras"]["abstention_reason"], reason)
                self.assertEqual(row["predictions"], [])

            sample["preview_sha256"] = "wrong"
            row = run.infer(sample, root, lambda _: detections, {}, None)
            self.assertEqual(row["status"], "error")
            self.assertEqual(row["extras"]["error_stage"], "preview")
            self.assertIn("SHA-256", row["error"])
            self.assertEqual(row["predictions"], [])

    def test_missing_checkpoint_writes_all_failure_rows_and_exits_nonzero(self):
        """A missing checkpoint yields one explicit error per sample."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, output = root / "manifest.json", root / "result.jsonl"
            ids = ["vb-001", "vb-002"]
            manifest.write_text(
                json.dumps({
                    "sample_count": len(ids),
                    "images": [{"id": sample_id} for sample_id in ids],
                })
            )
            result = subprocess.run(
                [
                    sys.executable,
                    run.__file__,
                    "--manifest",
                    str(manifest),
                    "--weights",
                    str(root / "missing.pt"),
                    "--output",
                    str(output),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 1)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual([row["sample_id"] for row in rows], ids)
            for row in rows:
                self.assertEqual(row["status"], "error")
                self.assertEqual(row["extras"]["error_stage"], "setup")
                self.assertIsNone(row["latency_ms"])
                self.assertEqual(row["predictions"], [])
                self.assertIn("FileNotFoundError", row["error"])
