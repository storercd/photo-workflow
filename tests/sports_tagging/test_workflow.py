"""V2 folder selection and hard-stop workflow tests."""

from __future__ import annotations

from pathlib import Path

from photo_workflow.sports_tagging.schema import SportsTagRecord
from photo_workflow.sports_tagging.workflow import run_folder


class StubTagger:
    """Return a deterministic record without loading MLX."""

    run_id = "run-test"

    def analyze(
        self,
        raw_path: Path,
        xmp_path: Path,
        sport: str,
        selection: dict,
    ) -> SportsTagRecord:
        """
        Analyze one fixture.

        Returns:
            A successful V2 result.
        """
        return SportsTagRecord(
            raw_path.name,
            sport,
            "ok",
            "serve",
            0.9,
            "visible serve",
            ("05",),
            True,
            {"source": "test", "selection": selection},
        )


def test_run_folder_respects_minimum_stars_and_writes_manifest(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Select 2+ stars and complete a dry-run manifest without MLX."""
    first = tmp_path / "a.CR3"
    second = tmp_path / "b.CR3"
    for path in (first, second):
        path.write_bytes(b"raw")
        path.with_suffix(".xmp").write_text(
            "<xmp Project: Test Sport: Volleyball/>"
        )
    monkeypatch.setattr(
        "photo_workflow.sports_tagging.workflow.read_photo_ratings",
        lambda paths: {first: (3, None), second: (1, None)},
    )
    monkeypatch.setattr(
        "photo_workflow.sports_tagging.workflow.resolve_sport",
        lambda paths, override: override or "volleyball",
    )
    monkeypatch.setattr(
        "photo_workflow.sports_tagging.workflow.apply_record",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "photo_workflow.sports_tagging.workflow.validate_sidecar",
        lambda path: None,
    )

    result = run_folder(
        tmp_path,
        min_stars=2,
        sport_override="volleyball",
        dry_run=True,
        tagger=StubTagger(),
    )

    assert [path.name for path in result.selected] == ["a.CR3"]
    assert result.manifest_path.is_file()
