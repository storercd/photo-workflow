"""Atomic Lightroom XMP updates for Sports Tagging V2."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from photo_workflow.sports_tagging.schema import SportsTagError, SportsTagRecord

KEYWORD_FIELDS = ("XMP-dc:Subject", "XMP-lr:WeightedFlatSubject", "XMP-lr:HierarchicalSubject")
V1_PLAYER_TAG_NAMES = frozenset({"PrimaryPlayer", "InvolvedPlayer", "Player"})
V2_TAG_NAMES = frozenset({"Sport", "Action", "ActionFamily", "ObservedPlayers"})
REMOVED_V1_TAG_NAMES = V1_PLAYER_TAG_NAMES | {"BallInFrame"}
REQUIRED_TAG_NAME = "Project"


def read_keywords(xmp_path: Path) -> dict[str, list[str]]:
    """
    Read all managed Lightroom keyword lists.

    Returns:
        Keyword values by ExifTool field.
    """
    result = subprocess.run(
        ["exiftool", "-json", *(f"-{name}" for name in KEYWORD_FIELDS), str(xmp_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    entry = json.loads(result.stdout)[0]
    return {
        name: _normalize_keyword_value(entry.get(name.split(":", 1)[1], []))
        for name in KEYWORD_FIELDS
    }


def _normalize_keyword_value(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if value in (None, ""):
        return []
    return [str(value)]


def validate_sidecar(xmp_path: Path) -> None:
    """
    Validate that an existing XMP can participate in a V2 batch.

    Raises:
        SportsTagError: If the sidecar is missing or lacks a Project tag.
    """
    if not xmp_path.is_file():
        raise SportsTagError(f"missing XMP sidecar: {xmp_path}")
    values = read_keywords(xmp_path)
    if not any(
        tag.partition(":")[0].strip() == REQUIRED_TAG_NAME
        for tags in values.values()
        for tag in tags
    ):
        raise SportsTagError(f"no '{REQUIRED_TAG_NAME}:' tag found in {xmp_path}")


def managed_v2_tags(record: SportsTagRecord) -> list[str]:
    """
    Build the XMP keywords owned by a successful V2 record.

    Returns:
        Managed V2 keyword strings.
    """
    tags = [f"Sport: {record.sport.capitalize()}"]
    if record.status == "ok" and record.action is not None:
        tags.extend(
            [
                f"Action: {record.action.capitalize()}",
                f"ActionFamily: {record.action_family.capitalize()}",
            ]
        )
    if record.observed_players:
        tags.append(f"ObservedPlayers: {', '.join(record.observed_players)}")
    return tags


def merge_v2_keywords(existing: list[str], new_tags: list[str]) -> list[str]:
    """
    Remove V1/V2 managed values and append the new V2 state.

    Returns:
        Merged keyword values.
    """
    owned = V2_TAG_NAMES | REMOVED_V1_TAG_NAMES
    retained = []
    for tag in existing:
        name, separator, _ = tag.partition(":")
        if not separator or name.strip() not in owned:
            retained.append(tag)
    return retained + new_tags


def apply_record(
    xmp_path: Path,
    record: SportsTagRecord,
    backup_dir: Path,
    *,
    dry_run: bool = False,
) -> None:
    """
    Atomically replace V2-managed XMP tags and migrate V1 player tags.

    Raises:
        SportsTagError: If the sidecar is ineligible or verification fails.
    """
    if record.status == "error":
        raise SportsTagError(f"refusing to write errored record: {record.error}")
    validate_sidecar(xmp_path)
    existing = read_keywords(xmp_path)
    new_tags = managed_v2_tags(record)
    merged = {
        field: merge_v2_keywords(values, new_tags)
        for field, values in existing.items()
    }
    if dry_run:
        return
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = backup_dir / f"{xmp_path.name}.{len(list(backup_dir.iterdir())):04d}.original"
    shutil.copy2(xmp_path, backup)
    _write_keywords(xmp_path, merged)
    actual = read_keywords(xmp_path)
    for field, expected in merged.items():
        expected_owned = [tag for tag in expected if _tag_name(tag) in V2_TAG_NAMES]
        actual_owned = [tag for tag in actual[field] if _tag_name(tag) in V2_TAG_NAMES]
        stale_v1 = [tag for tag in actual[field] if _tag_name(tag) in REMOVED_V1_TAG_NAMES]
        if actual_owned != expected_owned or stale_v1:
            raise SportsTagError(f"XMP verification failed for {xmp_path} ({field})")


def finish_batch(backup_dir: Path) -> None:
    """Remove retained originals only after the complete batch succeeds."""
    if backup_dir.exists():
        shutil.rmtree(backup_dir)


def _tag_name(tag: str) -> str:
    return tag.partition(":")[0].strip()


def _write_keywords(xmp_path: Path, keywords: dict[str, list[str]]) -> None:
    arguments = []
    for field, values in keywords.items():
        if values:
            arguments.extend(f"-{field}={value}" for value in values)
        else:
            arguments.append(f"-{field}=")
    subprocess.run(
        ["exiftool", "-overwrite_original", *arguments, str(xmp_path)],
        check=True,
        capture_output=True,
        text=True,
    )
