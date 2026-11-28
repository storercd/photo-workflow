"""V2 schema and migration tests."""

from __future__ import annotations

import pytest

from photo_workflow.sports_tagging.schema import (
    SportsTagError,
    migrate_v1_record,
    validate_record,
)


def v2_record(**overrides: object) -> dict:
    """
    Build one valid V2 record.

    Returns:
        A normalized fixture payload.
    """
    return {
        "file": "CDS12345.jpg",
        "sport": "volleyball",
        "status": "ok",
        "action": "attack",
        "confidence_action": 0.91,
        "action_notes": None,
        "observed_players": ["7", 3, "07"],
        "ball_in_frame": True,
        "provenance": {"source": "test"},
        **overrides,
    }


def test_validates_and_derives_action_family() -> None:
    """Normalize player values and derive families without accepting an input family."""
    record = validate_record(v2_record())

    assert record.observed_players == ("07", "03")
    assert record.action_family == "net"


def test_rejects_supplied_action_family() -> None:
    """Keep family a writer-derived field."""
    with pytest.raises(SportsTagError, match="action_family"):
        validate_record(v2_record(action_family="net"))


def test_rejects_forced_low_confidence_action() -> None:
    """Require low-confidence actions to be explicit abstentions."""
    with pytest.raises(SportsTagError, match="at least 0.7"):
        validate_record(v2_record(confidence_action=0.69))


def test_migrates_v1_players_to_one_list() -> None:
    """Map the historical V1 fields into the V2 ownership model."""
    migrated = migrate_v1_record(
        {
            "file": "image.jpg",
            "action": "set",
            "action_notes": "setter",
            "primary_player": 8,
            "involved_players": [2],
            "observed_players": [2, 8],
            "ball_in_frame": True,
            "confidence_action": 0.9,
            "confidence_primary_player": 0.95,
        },
        "volleyball",
        {"run_id": "migration"},
    )

    assert migrated.observed_players == ("02", "08")
    assert migrated.action_family == "setup"
    assert migrated.provenance["v1_audit"]["primary_player"] == 8


def test_migration_preserves_low_v1_confidence_as_abstention() -> None:
    """Convert a valid but sub-threshold V1 action to V2 abstention."""
    record = {
        "file": "image.jpg",
        "action": "pass",
        "primary_player": None,
        "involved_players": [],
        "observed_players": [],
        "ball_in_frame": True,
        "confidence_action": 0.6,
        "confidence_primary_player": None,
    }

    migrated = migrate_v1_record(record, "volleyball", {"run_id": "migration"})

    assert migrated.status == "abstained"
    assert migrated.action is None
    assert migrated.provenance["v1_audit"]["confidence_action"] == 0.6
