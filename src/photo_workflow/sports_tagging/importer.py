"""Import externally produced Sports Tagging V2 results."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from photo_workflow.action_tags import base_name_from_label_file, find_xmp
from photo_workflow.config import load_config
from photo_workflow.sports_tagging.schema import (
    SportsTagError,
    SportsTagRecord,
    migrate_v1_record,
    validate_record,
)
from photo_workflow.sports_tagging.xmp import apply_record, finish_batch, validate_sidecar

LOGGER = logging.getLogger(__name__)


def load_records(label_path: Path) -> list[SportsTagRecord]:
    """
    Strictly load a V2 external label file.

    Returns:
        Validated V2 records in file order.

    Raises:
        SportsTagError: If JSON or any record is invalid.
    """
    try:
        value = json.loads(label_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise SportsTagError(f"{label_path}: cannot read V2 JSON: {error}") from error
    if not isinstance(value, list):
        raise SportsTagError(f"{label_path}: V2 label file must contain an array")
    records = [validate_record(record) for record in value]
    names = [record.file for record in records]
    if len(names) != len(set(names)):
        raise SportsTagError(f"{label_path}: duplicate file records are not allowed")
    return records


def load_v1_migration_records(
    label_path: Path,
    sport: str,
    *,
    provenance_run_id: str,
) -> list[SportsTagRecord]:
    """
    Convert a historical V1 file once for migration through the V2 writer.

    Returns:
        Validated V2 records.

    Raises:
        SportsTagError: If the V1 JSON or a migration is invalid.
    """
    try:
        value = json.loads(label_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise SportsTagError(f"{label_path}: cannot read V1 migration JSON: {error}") from error
    if not isinstance(value, list):
        raise SportsTagError(f"{label_path}: V1 migration file must contain an array")
    return [
        migrate_v1_record(
            record,
            sport,
            {
                "run_id": provenance_run_id,
                "source": "v1-migration",
                "original_file": label_path.name,
            },
        )
        for record in value
    ]


def import_records(
    records: list[SportsTagRecord],
    search_roots: list[Path],
    *,
    dry_run: bool = False,
) -> Path:
    """
    Apply V2 records to matching sidecars and retain backups until success.

    Returns:
        Path to the import manifest.

    Raises:
        SportsTagError: On the first validation, lookup, or write failure.
    """
    run_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}"
    run_root = search_roots[0] / ".photo-workflow-sports-v2-import" / run_id
    backup_dir = run_root / "xmp-originals"
    manifest_path = run_root / "run.json"
    run_root.mkdir(parents=True, exist_ok=True)
    completed = []
    try:
        pairs = []
        for record in records:
            if record.status == "error":
                raise SportsTagError(
                    f"{record.file}: external result reports error: {record.error}"
                )
            base_name = base_name_from_label_file(record.file)
            xmp_path = find_xmp(base_name, search_roots)
            if xmp_path is None:
                raise SportsTagError(f"{record.file}: no matching XMP sidecar found")
            validate_sidecar(xmp_path)
            pairs.append((record, xmp_path))
        for record, xmp_path in pairs:
            apply_record(xmp_path, record, backup_dir, dry_run=dry_run)
            completed.append(record)
            _write_manifest(manifest_path, run_id, completed, False)
    except Exception as error:
        _write_manifest(manifest_path, run_id, completed, False, str(error))
        raise SportsTagError(f"V2 import halted: {error}") from error
    _write_manifest(manifest_path, run_id, completed, True)
    if not dry_run:
        finish_batch(backup_dir)
    return manifest_path


def _write_manifest(
    path: Path,
    run_id: str,
    records: list[SportsTagRecord],
    completed: bool,
    failure: str | None = None,
) -> None:
    path.write_text(
        json.dumps(
            {
                "schema": "photo-action-tagging-v2-import/1.0",
                "run_id": run_id,
                "completed": completed,
                "records": [record.as_dict() for record in records],
                **({"failure": failure} if failure else {}),
            },
            indent=2,
        )
        + "\n"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Parse V2 import arguments.

    Returns:
        Parsed command-line values.
    """
    parser = argparse.ArgumentParser(
        prog="photo-workflow-import-sports-tags-v2",
        description="Apply a strict Sports Tagging V2 label file to XMP sidecars.",
    )
    parser.add_argument("label_file", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """
    Import a V2 file using configured camera/archive roots.

    Raises:
        SystemExit: If validation or application fails.
    """
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_config()
    try:
        records = load_records(args.label_file)
        manifest = import_records(
            records,
            [config.workflow.camera_root, config.workflow.archive_root],
            dry_run=args.dry_run,
        )
    except (SportsTagError, OSError, subprocess.CalledProcessError) as error:
        LOGGER.error("%s", error)
        raise SystemExit(1) from error
    LOGGER.info(
        "%s: %s V2 record(s)%s; manifest: %s",
        args.label_file.name,
        len(records),
        " matched" if args.dry_run else " updated",
        manifest,
    )


def migration_main(argv: list[str] | None = None) -> None:
    """
    One-time V1-to-V2 conversion and XMP migration.

    Raises:
        SystemExit: If migration loading, matching, or writing fails.
    """
    parser = argparse.ArgumentParser(
        prog="photo-workflow-migrate-sports-tags-v1",
        description="One-time migration from V1 labels through the V2 writer.",
    )
    parser.add_argument("label_file", type=Path)
    parser.add_argument("--sport", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_config()
    run_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}"
    try:
        records = load_v1_migration_records(
            args.label_file,
            args.sport,
            provenance_run_id=run_id,
        )
        manifest = import_records(
            records,
            [config.workflow.camera_root, config.workflow.archive_root],
            dry_run=args.dry_run,
        )
    except (SportsTagError, OSError, subprocess.CalledProcessError) as error:
        LOGGER.error("%s", error)
        raise SystemExit(1) from error
    LOGGER.info(
        "%s: %s V1 record(s)%s; manifest: %s",
        args.label_file.name,
        len(records),
        " matched" if args.dry_run else " migrated",
        manifest,
    )


if __name__ == "__main__":
    main()
