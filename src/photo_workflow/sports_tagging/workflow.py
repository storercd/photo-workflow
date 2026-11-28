"""Folder-scale V2 sports analysis and XMP application."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from photo_workflow.editor.metadata import read_photo_ratings
from photo_workflow.sports_tagging.qwen import QwenSportsTagger
from photo_workflow.sports_tagging.schema import (
    SportsTagError,
    SportsTagRecord,
    validate_record,
)
from photo_workflow.sports_tagging.xmp import (
    apply_record,
    finish_batch,
    read_keywords,
    validate_sidecar,
)

LOGGER = logging.getLogger(__name__)
RAW_SUFFIXES = frozenset({".cr2", ".cr3"})
SUPPORTED_FILTER_STARS = frozenset(range(6))


class Tagger(Protocol):
    """Required selected-model interface."""

    run_id: str

    def analyze(
        self,
        raw_path: Path,
        xmp_path: Path,
        sport: str,
        selection: dict[str, Any],
    ) -> SportsTagRecord:
        """Analyze one RAW and return a V2 record."""


@dataclass(frozen=True)
class FolderRun:
    """Summary of one V2 folder run."""

    run_id: str
    sport: str
    selected: tuple[Path, ...]
    records: tuple[SportsTagRecord, ...]
    manifest_path: Path


def select_folder(folder: Path, min_stars: int, *, limit: int | None = None) -> list[Path]:
    """
    Select supported RAWs using the editor's minimum-star semantics.

    Returns:
        Stable filename-ordered RAW paths.

    Raises:
        SportsTagError: If the folder/filter is invalid or no image matches.
    """
    if not folder.is_dir():
        raise SportsTagError(f"not a folder: {folder}")
    if min_stars not in SUPPORTED_FILTER_STARS:
        raise SportsTagError("--min-stars must be between 0 and 5")
    if limit is not None and limit < 1:
        raise SportsTagError("--max-files must be positive")
    paths = sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.casefold() in RAW_SUFFIXES
    )
    ratings = read_photo_ratings(paths)
    selected = [path for path in paths if ratings[path][0] >= min_stars]
    if not selected:
        raise SportsTagError(f"no CR2/CR3 files have at least {min_stars} stars")
    return selected[:limit] if limit is not None else selected


def resolve_sport(paths: list[Path], override: str | None) -> str:
    """
    Resolve one supported folder sport and reject ambiguity/missing metadata.

    Returns:
        The lowercase supported sport.

    Raises:
        SportsTagError: If sport is absent, unsupported, or mixed.
    """
    if override is not None:
        sport = override.strip().casefold()
        if sport != "volleyball":
            raise SportsTagError(f"unsupported sport: {override!r}")
        return sport
    sports = set()
    for raw_path in paths:
        xmp_path = raw_path.with_suffix(".xmp")
        if not xmp_path.is_file():
            raise SportsTagError(f"missing XMP sidecar: {xmp_path}")
        values = {
            tag.partition(":")[2].strip().casefold()
            for tags in read_keywords(xmp_path).values()
            for tag in tags
            if tag.partition(":")[0].strip() == "Sport"
        }
        if not values:
            raise SportsTagError(f"no Sport tag and no --sport override: {raw_path}")
        if len(values) != 1:
            raise SportsTagError(f"ambiguous Sport tags: {raw_path}")
        sports.update(values)
    if sports != {"volleyball"}:
        raise SportsTagError(f"unsupported or mixed Sport tags: {sorted(sports)}")
    return "volleyball"


def run_folder(  # noqa: C901
    folder: Path,
    *,
    min_stars: int = 0,
    sport_override: str | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    resume_from: Path | None = None,
    tagger: Tagger | None = None,
) -> FolderRun:
    """
    Analyze and tag one filtered RAW folder, halting on the first error.

    Returns:
        The completed or dry-run folder result.

    Raises:
        SportsTagError: If preflight, inference, validation, or XMP writing fails.
    """
    folder = folder.resolve()
    selected = select_folder(folder, min_stars, limit=limit)
    sport = resolve_sport(selected, sport_override)
    selected_sidecars = [path.with_suffix(".xmp") for path in selected]
    for xmp_path in selected_sidecars:
        validate_sidecar(xmp_path)
    model = tagger or QwenSportsTagger()
    resumed_records: list[SportsTagRecord] = []
    if resume_from is not None:
        resume_manifest = json.loads(resume_from.read_text())
        if resume_manifest.get("schema") != "photo-action-tagging-v2-run/1.0":
            raise SportsTagError("resume manifest is not a V2 run")
        if resume_manifest.get("completed"):
            raise SportsTagError("resume manifest is already completed")
        if resume_manifest.get("selection", {}).get("folder") != str(folder.resolve()):
            raise SportsTagError("resume manifest belongs to a different folder")
        resumed_records = [
            validate_record(value) for value in resume_manifest.get("records", [])
        ]
        run_id = str(resume_manifest["run_id"])
        run_root = resume_from.parent
    else:
        run_id = model.run_id
        run_root = folder / ".photo-workflow-sports-v2" / run_id
    backup_dir = run_root / "xmp-originals"
    manifest_path = run_root / "run.json"
    selection = {
        "folder": str(folder.resolve()),
        "min_stars": min_stars,
        "max_files": limit,
        "files": [str(path) for path in selected],
        "sport": sport,
    }
    records: list[SportsTagRecord] = list(resumed_records)
    completed_files = {record.file for record in resumed_records}
    run_root.mkdir(parents=True, exist_ok=True)
    try:
        for raw_path in selected:
            if raw_path.name in completed_files:
                continue
            record = validate_record(
                model.analyze(raw_path, raw_path.with_suffix(".xmp"), sport, selection).as_dict()
            )
            if record.status == "error":
                raise SportsTagError(f"{raw_path.name}: {record.error}")
            apply_record(
                raw_path.with_suffix(".xmp"),
                record,
                backup_dir,
                dry_run=dry_run,
            )
            records.append(record)
            LOGGER.info(
                "%s/%s %s: %s",
                len(records),
                len(selected),
                raw_path.name,
                record.status,
            )
            _write_manifest(
                manifest_path,
                run_id,
                sport,
                selection,
                records,
                completed=False,
            )
    except Exception as error:
        _write_manifest(
            manifest_path,
            run_id,
            sport,
            selection,
            records,
            completed=False,
            failure=str(error),
        )
        raise SportsTagError(f"V2 batch halted: {error}") from error
    _write_manifest(manifest_path, run_id, sport, selection, records, completed=True)
    if not dry_run:
        finish_batch(backup_dir)
    return FolderRun(run_id, sport, tuple(selected), tuple(records), manifest_path)


def _write_manifest(
    path: Path,
    run_id: str,
    sport: str,
    selection: dict[str, Any],
    records: list[SportsTagRecord],
    *,
    completed: bool,
    failure: str | None = None,
) -> None:
    path.write_text(
        json.dumps(
            {
                "schema": "photo-action-tagging-v2-run/1.0",
                "run_id": run_id,
                "created_at": datetime.now(UTC).isoformat(),
                "completed": completed,
                "sport": sport,
                "selection": selection,
                "records": [record.as_dict() for record in records],
                **({"failure": failure} if failure else {}),
            },
            indent=2,
        )
        + "\n"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Parse sports-tagging command arguments.

    Returns:
        Parsed command-line values.
    """
    parser = argparse.ArgumentParser(
        prog="photo-workflow-sports-tags",
        description="Analyze and write Sports Tagging V2 metadata for a filtered RAW folder.",
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("--sport", help="Required unless every XMP already has Sport metadata.")
    parser.add_argument("--min-stars", type=int, default=0)
    parser.add_argument("--max-files", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume-from", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """
    Run a V2 folder tagging batch.

    Raises:
        SystemExit: If preflight, analysis, or XMP writing halts the batch.
    """
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        result = run_folder(
            args.folder,
            min_stars=args.min_stars,
            sport_override=args.sport,
            limit=args.max_files,
            dry_run=args.dry_run,
            resume_from=args.resume_from,
        )
    except SportsTagError as error:
        LOGGER.error("%s", error)
        raise SystemExit(1) from error
    except (OSError, subprocess.CalledProcessError) as error:
        LOGGER.error("%s", error)
        raise SystemExit(1) from error
    LOGGER.info(
        "%s %s sidecar(s)%s; manifest: %s",
        result.run_id,
        len(result.records),
        " matched" if args.dry_run else " updated",
        result.manifest_path,
    )


if __name__ == "__main__":
    main()
