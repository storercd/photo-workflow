"""Tests for volleyball POC result aggregation."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

module_path = Path(__file__).parents[1] / "poc/volleyball/aggregate_results.py"
module_spec = importlib.util.spec_from_file_location(
    "aggregate_volleyball_results", module_path
)
assert module_spec is not None and module_spec.loader is not None
aggregate_module = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(aggregate_module)


def result(sample_id: str, model_id: str, label: str) -> dict:
    """Return a minimal valid action result."""
    return {
        "schema": "volleyball-poc-result/1.0",
        "sample_id": sample_id,
        "track": "action",
        "model_id": model_id,
        "status": "ok",
        "latency_ms": 10.0,
        "predictions": [{"label": label, "score": 0.9}],
        "players": [],
        "extras": {},
        "error": None,
    }


def test_aggregate_reports_action_disagreement(tmp_path: Path) -> None:
    """Verify differing action candidates are surfaced."""
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"images":[{"id":"vb-001"}]}')
    results = tmp_path / "results"
    results.mkdir()
    (results / "a.jsonl").write_text(json.dumps(result("vb-001", "a", "serve")) + "\n")
    (results / "b.jsonl").write_text(json.dumps(result("vb-001", "b", "set")) + "\n")

    report = aggregate_module.aggregate(manifest, results)

    assert report["action_disagreement_count"] == 1
    assert report["action_disagreements"]["vb-001"] == {"a": "serve", "b": "set"}


def test_duplicate_sample_model_is_rejected(tmp_path: Path) -> None:
    """
    Verify one model cannot emit two records for the same sample.

    Raises:
        AssertionError: If duplicate records are unexpectedly accepted.
    """
    source = tmp_path / "candidate.jsonl"
    records = [result("vb-001", "a", "serve"), result("vb-001", "a", "set")]

    try:
        aggregate_module.validate_results(records, {"vb-001"}, source)
    except aggregate_module.ResultError as error:
        assert "duplicate" in str(error)
    else:
        raise AssertionError("duplicate candidate record was accepted")
