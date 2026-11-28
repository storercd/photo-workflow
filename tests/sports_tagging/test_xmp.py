"""V2 XMP ownership and migration tests."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from photo_workflow.sports_tagging.schema import validate_record
from photo_workflow.sports_tagging.xmp import apply_record, read_keywords

XMP = """<x:xmpmeta xmlns:x='adobe:ns:meta/'>
<rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'>
 <rdf:Description rdf:about='' xmlns:dc='http://purl.org/dc/elements/1.1/'
  xmlns:lr='http://ns.adobe.com/lightroom/1.0/'>
  <dc:subject><rdf:Bag>{items}</rdf:Bag></dc:subject>
  <lr:weightedFlatSubject><rdf:Bag>{items}</rdf:Bag></lr:weightedFlatSubject>
  <lr:hierarchicalSubject><rdf:Bag>{items}</rdf:Bag></lr:hierarchicalSubject>
 </rdf:Description>
</rdf:RDF>
</x:xmpmeta>
"""


def write_xmp(path: Path, tags: list[str]) -> None:
    """Write a minimal Lightroom keyword sidecar."""
    items = "".join(f"<rdf:li>{tag}</rdf:li>" for tag in tags)
    path.write_text(XMP.format(items=items))


@pytest.mark.skipif(shutil.which("exiftool") is None, reason="ExifTool is required")
def test_writes_v2_and_removes_v1_player_tags(tmp_path: Path) -> None:
    """Replace only managed values and retain unrelated keywords."""
    xmp_path = tmp_path / "image.xmp"
    backup_dir = tmp_path / "backups"
    write_xmp(
        xmp_path,
        [
            "Project: EHS",
            "Action: Dig",
            "PrimaryPlayer: 06",
            "InvolvedPlayer: 10",
            "Player: 06",
            "BallInFrame: True",
            "ActionNotes: custom",
        ],
    )
    record = validate_record(
        {
            "file": "image.CR3",
            "sport": "volleyball",
            "status": "ok",
            "action": "block",
            "confidence_action": 0.8,
            "action_notes": None,
            "observed_players": ["03", "09"],
            "ball_in_frame": True,
            "provenance": {"source": "test"},
        }
    )

    apply_record(xmp_path, record, backup_dir)

    keywords = read_keywords(xmp_path)
    assert all(
        set(values)
        == {
            "Project: EHS",
            "Sport: Volleyball",
            "Action: Block",
            "ActionFamily: Net",
            "ObservedPlayers: 03, 09",
            "ActionNotes: custom",
        }
        for values in keywords.values()
    )
    assert len(list(backup_dir.iterdir())) == 1


@pytest.mark.skipif(shutil.which("exiftool") is None, reason="ExifTool is required")
def test_dry_run_does_not_write(monkeypatch, tmp_path: Path) -> None:
    """Allow preflight without side effects."""
    xmp_path = tmp_path / "image.xmp"
    write_xmp(xmp_path, ["Project: Test"])
    record = validate_record(
        {
            "file": "image.CR3",
            "sport": "volleyball",
            "status": "abstained",
            "action": None,
            "confidence_action": None,
            "action_notes": None,
            "observed_players": [],
            "ball_in_frame": None,
            "provenance": {"source": "test"},
        }
    )
    monkeypatch.setattr(
        "photo_workflow.sports_tagging.xmp._write_keywords",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected write")),
    )

    apply_record(xmp_path, record, tmp_path / "backups", dry_run=True)
    assert not (tmp_path / "backups").exists()
