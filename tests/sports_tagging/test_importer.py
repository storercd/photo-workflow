"""External V2 import tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from photo_workflow.sports_tagging.importer import (
    import_records,
    load_records,
    load_v1_migration_records,
)
from photo_workflow.sports_tagging.schema import SportsTagError


def payload() -> dict:
    """Return a strict V2 external record."""
    return {
        "file": "20261104_210000_00_CDS12345-hash.jpg",
        "sport": "volleyball",
        "status": "abstained",
        "action": None,
        "confidence_action": None,
        "action_notes": "ambiguous contact",
        "observed_players": ["07"],
        "ball_in_frame": None,
        "provenance": {"source": "external", "run_id": "test"},
    }


def test_load_records_rejects_unknown_v2_fields(tmp_path: Path) -> None:
    """Keep external producers on the exact V2 contract."""
    path = tmp_path / "labels.json"
    path.write_text(json.dumps([{**payload(), "action_family": "net"}]))

    with pytest.raises(SportsTagError, match="action_family"):
        load_records(path)


def test_import_records_halts_on_matching_or_model_errors(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Never skip a failed external record within a batch."""
    record = load_records_file = payload()
    record["status"] = "error"
    record["observed_players"] = []
    record["error"] = "provider failed"
    path = tmp_path / "labels.json"
    path.write_text(json.dumps([load_records_file]))
    records = load_records(path)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SportsTagError, match="provider failed"):
        import_records(records, [tmp_path], dry_run=True)


def test_loads_v1_only_through_explicit_migration_path(tmp_path: Path) -> None:
    """Keep V1 historical while enforcing V2 as the normal producer contract."""
    path = tmp_path / "legacy.json"
    path.write_text(
        json.dumps(
            [
                {
                    "file": "image-hash.jpg",
                    "action": "set",
                    "primary_player": 8,
                    "involved_players": [2],
                    "observed_players": [2, 8],
                    "ball_in_frame": True,
                    "confidence_action": 0.9,
                    "confidence_primary_player": 0.95,
                }
            ]
        )
    )

    migrated = load_v1_migration_records(
        path,
        "volleyball",
        provenance_run_id="migration-test",
    )

    assert migrated[0].action_family == "setup"
    assert migrated[0].observed_players == ("02", "08")
