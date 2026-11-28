"""Focused tests for SigLIP result mapping and abstention."""

import math
import unittest

import run


class ResultTests(unittest.TestCase):
    """Exercise native-score preservation and uncertainty."""

    def test_native_scores_and_ranking(self):
        """Retain native values and order action means."""
        logits = list(range(-16, 17))
        predictions, native = run.rank_scores(logits)
        self.assertEqual(len(predictions), 11)
        self.assertEqual(predictions[0]["label"], "crowd")
        self.assertEqual(native["serve"][0]["logit"], -16)
        self.assertAlmostEqual(native["serve"][0]["sigmoid"], 1 / (1 + math.exp(16)))
        self.assertAlmostEqual(predictions[0]["score"], sum(
            item["sigmoid"] for item in native["crowd"]) / 3)

    def test_abstention_default_and_margin(self):
        """Default to abstaining and honor an explicit margin."""
        logits = [0.0] * 33
        default = run.result_for_logits("vb-001", logits, 10.0, {}, None)
        self.assertEqual(default["status"], "abstained")
        self.assertEqual(len(default["predictions"]), 11)
        self.assertEqual(default["extras"]["abstention"]["reason"], "no calibrated threshold")
        self.assertEqual(run.result_for_logits("vb-001", logits, 1, {}, 0.01)["status"],
                         "abstained")
        logits[0:3] = [3.0] * 3
        self.assertEqual(run.result_for_logits("vb-001", logits, 1, {}, 0.01)["status"], "ok")

    def test_invalid_scores_rejected(self):
        """Reject invalid or incomplete model output."""
        with self.assertRaises(ValueError):
            run.rank_scores([0.0])
        with self.assertRaises(ValueError):
            run.rank_scores([float("nan")] * 33)


if __name__ == "__main__":
    unittest.main()
