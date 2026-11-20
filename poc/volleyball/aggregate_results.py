#!/usr/bin/env python3
"""Validate and aggregate volleyball POC model results."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

VALID_TRACKS = {"action", "player"}
VALID_STATUS = {"ok", "no_subject", "abstained", "error"}


class ResultError(ValueError):
    """A candidate result violates the shared POC contract."""


def parse_args() -> argparse.Namespace:
    """
    Parse aggregation arguments.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).parent / "dataset/manifest.json",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path(__file__).parent / "results",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "dataset/aggregate.json",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """
    Load non-empty JSONL records.

    Returns:
        Parsed result objects.

    Raises:
        ResultError: If a line is invalid JSON or not an object.
    """
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ResultError(f"{path}:{line_number}: invalid JSON: {error}") from error
        if not isinstance(record, dict):
            raise ResultError(f"{path}:{line_number}: expected a JSON object")
        records.append(record)
    return records


def validate_results(  # noqa: C901
    records: list[dict[str, Any]], sample_ids: set[str], source: Path
) -> None:
    """
    Validate candidate records against the sample manifest.

    Raises:
        ResultError: If records violate the shared contract.
    """
    seen: set[tuple[str, str, str]] = set()
    for index, record in enumerate(records, start=1):
        location = f"{source}:record {index}"
        missing = {
            "schema",
            "sample_id",
            "track",
            "model_id",
            "status",
            "predictions",
            "players",
            "extras",
            "error",
        } - record.keys()
        if missing:
            raise ResultError(f"{location}: missing field(s): {', '.join(sorted(missing))}")
        if record["schema"] != "volleyball-poc-result/1.0":
            raise ResultError(f"{location}: unsupported schema {record['schema']!r}")
        if record["sample_id"] not in sample_ids:
            raise ResultError(f"{location}: unknown sample_id {record['sample_id']!r}")
        if record["track"] not in VALID_TRACKS:
            raise ResultError(f"{location}: invalid track {record['track']!r}")
        if record["status"] not in VALID_STATUS:
            raise ResultError(f"{location}: invalid status {record['status']!r}")
        if not isinstance(record["predictions"], list) or not isinstance(
            record["players"], list
        ):
            raise ResultError(f"{location}: predictions and players must be arrays")
        if not isinstance(record["extras"], dict):
            raise ResultError(f"{location}: extras must be an object")
        key = (record["sample_id"], record["track"], record["model_id"])
        if key in seen:
            raise ResultError(f"{location}: duplicate sample/model/track record")
        seen.add(key)
        if record["status"] == "error" and not record["error"]:
            raise ResultError(f"{location}: error status requires an error message")


def top_label(record: dict[str, Any]) -> str | None:
    """Return the highest-scoring action label from one result."""
    predictions = record.get("predictions") or []
    if not predictions:
        return None
    scored = sorted(
        (
            (float(prediction.get("score", 0.0)), str(prediction.get("label", "")))
            for prediction in predictions
            if prediction.get("label")
        ),
        reverse=True,
    )
    return scored[0][1] if scored else None


def aggregate_file(
    path: Path, records: list[dict[str, Any]], sample_ids: set[str]
) -> dict[str, Any]:
    """
    Summarize one candidate file.

    Returns:
        Candidate-level metrics and model identifiers.
    """
    validate_results(records, sample_ids, path)
    models = sorted({str(record["model_id"]) for record in records})
    tracks = sorted({str(record["track"]) for record in records})
    statuses = Counter(str(record["status"]) for record in records)
    actions = Counter(top_label(record) for record in records if record["track"] == "action")
    player_observations = sum(
        len(record["players"]) for record in records if record["track"] == "player"
    )
    latencies = sorted(
        float(record["latency_ms"])
        for record in records
        if record.get("latency_ms") is not None
    )
    p50 = latencies[len(latencies) // 2] if latencies else None
    p95_index = max(0, int(len(latencies) * 0.95) - 1)
    p95 = latencies[p95_index] if latencies else None
    return {
        "file": path.name,
        "models": models,
        "tracks": tracks,
        "records": len(records),
        "unique_samples": len({record["sample_id"] for record in records}),
        "statuses": dict(sorted(statuses.items())),
        "top_action_counts": {
            str(label) if label is not None else "none": count
            for label, count in sorted(
                actions.items(), key=lambda item: str(item[0])
            )
        },
        "player_observations": player_observations,
        "latency_ms": {"p50": p50, "p95": p95},
    }


def aggregate(manifest_path: Path, results_path: Path) -> dict[str, Any]:
    """
    Build the aggregate report.

    Returns:
        Aggregate candidate and coverage information.

    """
    manifest = json.loads(manifest_path.read_text())
    sample_ids = {str(image["id"]) for image in manifest["images"]}
    candidates: list[dict[str, Any]] = []
    disagreements: dict[str, dict[str, str]] = defaultdict(dict)
    all_records: list[dict[str, Any]] = []
    for path in sorted(results_path.glob("*.jsonl")):
        records = load_jsonl(path)
        candidates.append(aggregate_file(path, records, sample_ids))
        for record in records:
            all_records.append(record)
            label = top_label(record)
            if record["track"] == "action" and label is not None:
                disagreements[record["sample_id"]][record["model_id"]] = label
    disagreements = {
        sample_id: model_labels
        for sample_id, model_labels in disagreements.items()
        if len(set(model_labels.values())) > 1
    }
    return {
        "schema": "volleyball-poc-aggregate/1.0",
        "manifest": str(manifest_path),
        "sample_count": len(sample_ids),
        "candidate_files": candidates,
        "action_disagreement_count": len(disagreements),
        "action_disagreements": dict(sorted(disagreements.items())),
        "total_result_records": len(all_records),
    }


def main() -> None:
    """Validate all candidate files and write the aggregate."""
    arguments = parse_args()
    result = aggregate(arguments.manifest, arguments.results)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"validated {result['total_result_records']} records from "
        f"{len(result['candidate_files'])} file(s)"
    )


if __name__ == "__main__":
    main()
