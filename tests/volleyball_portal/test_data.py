"""Tests for portal input normalization, filtering, persistence, and metrics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from photo_workflow.volleyball_portal.data import PortalData


def test_loads_manifest_and_arbitrary_partial_results(portal_root: Path) -> None:
    """Load all samples while retaining actionable input errors."""
    data = PortalData.load(portal_root)

    assert len(data.samples) == 2
    assert data.model_ids == ("action_siglip", "action_yolo", "player_parseq", "player_vlm")
    result = data.sample_result("vb-002", "player_vlm")
    assert result is not None
    assert result.status == "error"
    assert result.error == "model unavailable"
    assert any("invalid JSON" in issue.message for issue in data.issues)
    assert any("unknown sample_id" in issue.message for issue in data.issues)


def test_resolves_previews_from_optional_asset_root(portal_root: Path, tmp_path: Path) -> None:
    """Allow ignored previews to remain in a coordinator or other worktree."""
    asset_root = tmp_path / "coordinator-poc"
    asset_previews = asset_root / "dataset" / "previews"
    asset_previews.mkdir(parents=True)
    (asset_previews / "vb-001.jpg").write_bytes(b"preview")

    data = PortalData.load(portal_root, asset_root)

    assert data.samples[0].preview_path == asset_previews / "vb-001.jpg"


def test_filters_disagreement_low_confidence_and_unreviewed(portal_root: Path) -> None:
    """Classify samples from candidate outputs without relying on Luna."""
    data = PortalData.load(portal_root)

    assert [sample.sample_id for sample in data.filtered_samples("disagreement")] == ["vb-001"]
    assert [sample.sample_id for sample in data.filtered_samples("low-confidence")] == ["vb-001"]
    assert len(data.filtered_samples("unreviewed")) == 2


def test_review_events_are_append_only_and_latest_wins(portal_root: Path) -> None:
    """Persist complete review history while exposing the latest event."""
    data = PortalData.load(portal_root)
    data.append_review("vb-001", {"action": "tip", "primary_player": "7"})
    data.append_review("vb-001", {"action": "attack", "primary_player": "7"})

    lines = data.reviews_path.read_text(encoding="utf-8").splitlines()
    reloaded = PortalData.load(portal_root)

    assert len(lines) == 2
    assert json.loads(lines[0])["action"] == "tip"
    assert reloaded.reviews["vb-001"]["action"] == "attack"


def test_summary_compares_models_and_luna_against_human_only(portal_root: Path) -> None:
    """Compute candidate agreement and a clearly separate Luna comparison."""
    data = PortalData.load(portal_root)
    data.append_review(
        "vb-001",
        {"action": "block", "primary_player": "7", "observed_players": ["7"]},
    )

    summary = data.summary()

    assert summary["reviewed_count"] == 1
    assert summary["models"]["action_yolo"]["action_compared"] == 1
    assert summary["models"]["action_yolo"]["action_correct"] == 0
    assert summary["models"]["action_siglip"]["action_correct"] == 1
    assert summary["models"]["player_parseq"]["primary_player_correct"] == 1
    assert summary["models"]["player_parseq"]["player_set_exact"] == 1
    assert summary["models"]["player_parseq"]["player_set_precision"] == 1.0
    assert summary["models"]["player_parseq"]["player_set_recall"] == 1.0
    assert "not ground truth" in summary["luna_comparison_baseline"]["label"]
    assert summary["luna_comparison_baseline"]["action_correct"] == 0


def test_rejects_unknown_sample_review(portal_root: Path) -> None:
    """Avoid creating reviews that cannot be associated with the manifest."""
    data = PortalData.load(portal_root)

    with pytest.raises(ValueError, match="unknown sample_id"):
        data.append_review("vb-999", {"action": "attack"})


def test_loads_v2_run_and_applies_review_overrides(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Open production V2 output and write authoritative human overrides."""
    raw = tmp_path / "image.CR3"
    raw.write_bytes(b"raw")
    sidecar = raw.with_suffix(".xmp")
    sidecar.write_text("<xmp/>")
    manifest = tmp_path / "run.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": "photo-action-tagging-v2-run/1.0",
                "completed": True,
                "records": [
                    {
                        "file": raw.name,
                        "sport": "volleyball",
                        "status": "ok",
                        "action": "pass",
                        "confidence_action": 0.9,
                        "action_notes": None,
                        "observed_players": ["05"],
                        "ball_in_frame": True,
                        "provenance": {"input_path": str(raw), "source": "local"},
                    }
                ],
            }
        )
    )
    preview = tmp_path / "upright.jpg"
    Image.new("RGB", (80, 50), "blue").save(preview)
    monkeypatch.setattr(
        "photo_workflow.volleyball_portal.data.load_oriented_preview",
        lambda path: preview.read_bytes(),
    )
    applied: list[dict] = []
    monkeypatch.setattr(
        "photo_workflow.volleyball_portal.data.apply_record",
        lambda path, record, backup: applied.append(record.as_dict()),
    )
    monkeypatch.setattr(
        "photo_workflow.volleyball_portal.data.finish_batch",
        lambda path: None,
    )

    data = PortalData.load_v2_run(manifest)
    data.append_review(
        raw.name,
        {
            "action": "set",
            "action_notes": "",
            "observed_players": ["09"],
            "ball_in_frame": True,
            "notes": "human correction",
        },
    )

    assert data.apply_v2_reviews() == 1
    assert applied[0]["action"] == "set"
    assert applied[0]["observed_players"] == ["09"]
    assert applied[0]["provenance"]["human_override"]["notes"] == "human correction"


def test_partial_v2_review_preserves_unmentioned_model_values(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Treat only explicitly reviewed V2 fields as overrides."""
    raw = tmp_path / "image.CR3"
    raw.write_bytes(b"raw")
    manifest = tmp_path / "run.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": "photo-action-tagging-v2-run/1.0",
                "completed": True,
                "records": [
                    {
                        "file": raw.name,
                        "sport": "volleyball",
                        "status": "ok",
                        "action": "pass",
                        "confidence_action": 0.9,
                        "action_notes": "original note",
                        "observed_players": ["05"],
                        "ball_in_frame": True,
                        "provenance": {"input_path": str(raw), "source": "local"},
                    }
                ],
            }
        )
    )
    preview = tmp_path / "upright.jpg"
    Image.new("RGB", (80, 50), "blue").save(preview)
    monkeypatch.setattr(
        "photo_workflow.volleyball_portal.data.load_oriented_preview",
        lambda path: preview.read_bytes(),
    )
    applied: list[dict] = []
    monkeypatch.setattr(
        "photo_workflow.volleyball_portal.data.apply_record",
        lambda path, record, backup: applied.append(record.as_dict()),
    )
    monkeypatch.setattr("photo_workflow.volleyball_portal.data.finish_batch", lambda path: None)
    data = PortalData.load_v2_run(manifest)
    data.append_review(raw.name, {"action": "set"})

    data.apply_v2_reviews()

    assert applied[0]["action"] == "set"
    assert applied[0]["action_notes"] == "original note"
    assert applied[0]["observed_players"] == ["05"]
    assert applied[0]["ball_in_frame"] is True


def test_rejects_incomplete_v2_run(tmp_path: Path) -> None:
    """Do not review or apply a halted production batch."""
    manifest = tmp_path / "run.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": "photo-action-tagging-v2-run/1.0",
                "completed": False,
                "records": [],
            }
        )
    )

    with pytest.raises(ValueError, match="incomplete or failed"):
        PortalData.load_v2_run(manifest)
