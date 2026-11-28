"""Exercise the VLM output adapter without MLX or model weights."""

import json
import tempfile
import unittest
from pathlib import Path

from run import Sample, process, samples_from


class StubVLM:
    """Return a fixed model response or simulate an inference failure."""

    provenance = {}

    def __init__(self, response: str | Exception) -> None:
        """Store the model response."""
        self.response = response

    def infer(self, _sample: Sample) -> tuple[str, dict]:
        """
        Return the configured response.

        Returns:
            Model text and empty telemetry.
        """
        if isinstance(self.response, Exception):
            raise self.response
        return self.response, {}


class AdapterTest(unittest.TestCase):
    """Verify common-schema mapping and uncertainty behavior."""

    sample = Sample("vb-001", Path("preview.jpg"), "sha256")

    def test_multiple_regions_and_fenced_json(self) -> None:
        """Normalize and keep all actor boxes without inventing identities."""
        raw = """```json
        {"action":"block","confidence":0.8,"action_notes":"hands over net",
         "ball_in_frame":true,"regions":[
           {"bbox":[250,200,500,700],"role":"support","evidence":"raised arms"},
           {"bbox":[550,100,750,600],"role":"primary","evidence":"hands over tape"}]}
        ```"""
        result = process(StubVLM(raw), self.sample)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["predictions"][0]["bbox_norm"], [0.55, 0.1, 0.75, 0.6])
        self.assertEqual(len(result["players"]), 2)
        self.assertIsNone(result["players"][0]["identity_id"])
        self.assertEqual(result["extras"]["raw_text"], raw)
        self.assertTrue(result["extras"]["ball_in_frame"])

    def test_native_bbox_2d_key_is_accepted(self) -> None:
        """Normalize Qwen's native bbox_2d region spelling."""
        raw = json.dumps({
            "action": "serve", "confidence": 0.9, "action_notes": None,
            "ball_in_frame": True,
            "regions": [
                {"bbox_2d": [100, 100, 400, 700],
                 "role": "primary", "evidence": "serve motion"}
            ],
        })
        result = process(StubVLM(raw), self.sample)

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["predictions"][0]["bbox_norm"], [0.1, 0.1, 0.4, 0.7])

    def test_model_and_threshold_abstentions(self) -> None:
        """Keep model output when the action is withheld."""
        for action, score, reason in [(None, None, "ambiguous"), ("pass", 0.6, "low_self_score")]:
            with self.subTest(reason=reason):
                result = process(StubVLM(json.dumps({
                    "action": action, "confidence": score, "action_notes": None,
                    "ball_in_frame": None, "regions": [],
                })), self.sample)
                self.assertEqual(result["status"], "abstained")
                self.assertEqual(result["predictions"], [])
                self.assertEqual(result["extras"]["abstention_reason"], reason)
                self.assertIsNone(result["extras"]["ball_in_frame"])

    def test_malformed_and_invalid_responses(self) -> None:
        """Reject malformed JSON, unknown actions, and invalid geometry."""
        for response, parsed in [
            ("preface {}", False),
            ('{"action":"set","action":"dig"}', False),
            ('{"action":"other","confidence":0.9,"action_notes":null,'
             '"ball_in_frame":true,"regions":[]}', True),
            ('{"action":"set","confidence":0.9,"action_notes":null,"ball_in_frame":true,'
             '"regions":[{"bbox":[91,0,90,100],"role":"primary","evidence":"hands"}]}', True),
        ]:
            with self.subTest(response=response):
                result = process(StubVLM(response), self.sample)
                self.assertEqual(result["status"], "error")
                self.assertEqual(result["predictions"], [])
                self.assertEqual(result["extras"]["raw_text"], response)
                self.assertEqual(result["extras"]["parsed_output"] is not None, parsed)
                self.assertIn("response", result["error"])

    def test_inference_failure(self) -> None:
        """Write an error row without inventing model output."""
        result = process(StubVLM(FileNotFoundError("missing preview")), self.sample)
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["extras"]["raw_text"])
        self.assertIn("inference", result["error"])

    def test_manifest_supplies_only_image_fields(self) -> None:
        """Exclude all comparison labels from the inference input."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "schema": "volleyball-poc-dataset/1.0", "sample_count": 1,
                "images": [{
                    "id": "vb-001", "preview_path": "preview.jpg", "preview_sha256": "sha256",
                    "luna": {"action": "tip"}, "raw_path": "do-not-read.CR3",
                }],
            }))
            self.assertEqual(
                samples_from(manifest), [Sample("vb-001", root / "preview.jpg", "sha256")]
            )
