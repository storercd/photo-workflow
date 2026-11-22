#!/usr/bin/env python3
"""Build a reproducible volleyball POC dataset from Luna V1 labels."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

BASE_NAME_PATTERN = re.compile(r"^(?P<date>\d{8})_\d{6}_\d{2}_CDS\d+")
DEFAULT_SEED = 20261119


def parse_args() -> argparse.Namespace:
    """
    Parse dataset-builder arguments.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, default=Path("/Volumes/photo-archive"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "dataset")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--skip-previews",
        action="store_true",
        help="Write the manifest without extracting embedded RAW previews.",
    )
    return parser.parse_args()


def load_records(labels_dir: Path) -> list[dict[str, Any]]:
    """
    Load and annotate all Luna V1 records.

    Returns:
        Luna records with their source file names.

    Raises:
        ValueError: If a label file is not a JSON array.
    """
    records: list[dict[str, Any]] = []
    for label_path in sorted(labels_dir.glob("*.json")):
        payload = json.loads(label_path.read_text())
        if not isinstance(payload, list):
            raise ValueError(f"{label_path}: expected a JSON array")
        for record in payload:
            records.append({**record, "_label_file": label_path.name})
    return records


def locate_raw(record: dict[str, Any], archive_root: Path) -> Path:
    """
    Resolve a Luna V1 file name to an archived Canon RAW.

    Returns:
        The single matching RAW path.

    Raises:
        ValueError: If the file name is invalid or does not map to one RAW.
    """
    match = BASE_NAME_PATTERN.match(record["file"])
    if match is None:
        raise ValueError(f"unrecognized Luna file name: {record['file']}")
    date = match.group("date")
    base_name = match.group(0)
    date_dirs = sorted(
        (archive_root / date[:4] / date[4:6]).glob(f"{date}*volleyball")
    )
    matches = [
        candidate
        for directory in date_dirs
        if directory.is_dir()
        for candidate in directory.rglob(f"{base_name}*.CR3")
    ]
    if len(matches) != 1:
        raise ValueError(
            f"{record['file']}: expected one RAW match, found {len(matches)}: {matches}"
        )
    return matches[0]


def action_quotas(records: list[dict[str, Any]], count: int) -> dict[str, int]:
    """
    Allocate the sample proportionally with at least one item per action.

    Returns:
        Number of samples to select for each action.
    """
    action_counts = Counter(str(record["action"]) for record in records)
    actions = sorted(action_counts)
    exact = {
        action: count * action_counts[action] / len(records)
        for action in actions
    }
    quotas = {action: max(1, math.floor(exact[action])) for action in actions}
    remainder = count - sum(quotas.values())
    order = sorted(actions, key=lambda action: (exact[action] % 1, action), reverse=True)
    index = 0
    while remainder != 0:
        action = order[index % len(order)]
        if remainder > 0:
            if quotas[action] < action_counts[action]:
                quotas[action] += 1
                remainder -= 1
        else:
            if quotas[action] > 1:
                quotas[action] -= 1
                remainder += 1
        index += 1
    return quotas


def sample_records(
    records: list[dict[str, Any]], count: int, seed: int
) -> list[dict[str, Any]]:
    """
    Stratify by action while round-robining across Luna event files.

    Returns:
        The selected records in deterministic shuffled order.

    Raises:
        ValueError: If there are too few records for a requested action quota.
    """
    quotas = action_quotas(records, count)
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    by_action_and_event: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_action_and_event[(record["action"], record["_label_file"])].append(record)
    for candidates in by_action_and_event.values():
        candidates.sort(key=lambda record: record["file"])
        rng.shuffle(candidates)

    for action, quota in sorted(quotas.items()):
        events = sorted(
            (event, candidates)
            for (candidate_action, event), candidates in by_action_and_event.items()
            if candidate_action == action
        )
        rng.shuffle(events)
        action_sample: list[dict[str, Any]] = []
        remaining = list(events)
        while len(action_sample) < quota:
            next_remaining: list[tuple[str, list[dict[str, Any]]]] = []
            for event, candidates in remaining:
                if len(action_sample) < quota and candidates:
                    action_sample.append(candidates.pop())
                if candidates:
                    next_remaining.append((event, candidates))
            remaining = next_remaining
            if not remaining and len(action_sample) < quota:
                raise ValueError(f"not enough records for action {action}")
        selected.extend(action_sample)
    rng.shuffle(selected)
    return selected


def extract_preview(raw_path: Path, preview_path: Path) -> None:
    """
    Extract the camera's embedded preview as a portal/model JPEG.

    Raises:
        ValueError: If the embedded preview is not a JPEG.
    """
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["exiftool", "-b", "-PreviewImage", str(raw_path)],
        check=True,
        capture_output=True,
    )
    if not result.stdout.startswith(b"\xff\xd8"):
        raise ValueError(f"{raw_path}: embedded PreviewImage is not a JPEG")
    orientation = raw_orientation(raw_path)
    preview_path.write_bytes(apply_orientation(result.stdout, orientation))


def raw_orientation(raw_path: Path) -> int:
    """
    Read the display orientation from a copied/local RAW file.

    Returns:
        EXIF orientation 1-8, defaulting to 1 when absent.
    """
    result = subprocess.run(
        ["exiftool", "-n", "-s3", "-Orientation", str(raw_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    try:
        orientation = int(result.stdout.strip() or "1")
    except ValueError:
        orientation = 1
    return orientation if 1 <= orientation <= 8 else 1


def apply_orientation(jpeg: bytes, orientation: int) -> bytes:
    """
    Physically normalize a JPEG with an EXIF orientation value.

    Returns:
        JPEG bytes in display orientation with no transform required by readers.
    """
    transpose = {
        2: Image.Transpose.FLIP_LEFT_RIGHT,
        3: Image.Transpose.ROTATE_180,
        4: Image.Transpose.FLIP_TOP_BOTTOM,
        5: Image.Transpose.TRANSPOSE,
        6: Image.Transpose.ROTATE_270,
        7: Image.Transpose.TRANSVERSE,
        8: Image.Transpose.ROTATE_90,
    }.get(orientation)
    if transpose is None:
        return jpeg
    with Image.open(io.BytesIO(jpeg)) as image:
        oriented = image.transpose(transpose).convert("RGB")
        output = io.BytesIO()
        oriented.save(output, format="JPEG", quality=95, subsampling=0)
    return output.getvalue()


def sha256(path: Path) -> str:
    """
    Hash a binary file.

    Returns:
        The hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_dataset(arguments: argparse.Namespace) -> Path:
    """
    Create the manifest and optional embedded previews.

    Returns:
        Path to the generated manifest.
    """
    records = load_records(arguments.labels)
    selected = sample_records(records, arguments.count, arguments.seed)
    output = arguments.output.resolve()
    previews = output / "previews"
    manifest_records: list[dict[str, Any]] = []
    for index, record in enumerate(selected, start=1):
        raw_path = locate_raw(record, arguments.archive_root)
        image_id = f"vb-{index:03d}"
        preview_name = f"{image_id}-{raw_path.stem}.jpg"
        preview_path = previews / preview_name
        if not arguments.skip_previews:
            extract_preview(raw_path, preview_path)
        manifest_records.append(
            {
                "id": image_id,
                "raw_path": str(raw_path),
                "preview_path": (
                    str(preview_path.relative_to(output))
                    if preview_path.exists()
                    else None
                ),
                "preview_sha256": (
                    sha256(preview_path)
                    if preview_path.exists()
                    else None
                ),
                "orientation": 1,
                "model_input_oriented": not arguments.skip_previews,
                "luna": {
                    key: value
                    for key, value in record.items()
                    if not key.startswith("_")
                },
                "luna_source": record["_label_file"],
            }
        )

    action_counts = Counter(record["luna"]["action"] for record in manifest_records)
    event_counts = Counter(record["luna_source"] for record in manifest_records)
    player_records = sum(
        bool(
            record["luna"]["primary_player"] is not None
            or record["luna"]["involved_players"]
            or record["luna"]["observed_players"]
        )
        for record in manifest_records
    )
    manifest = {
        "schema": "volleyball-poc-dataset/1.0",
        "seed": arguments.seed,
        "sample_count": len(manifest_records),
        "archive_root": str(arguments.archive_root),
        "label_directory": str(arguments.labels),
        "selection": {
            "method": "proportional action stratification with event round-robin",
            "source_records": len(records),
            "action_counts": dict(sorted(action_counts.items())),
            "event_counts": dict(sorted(event_counts.items())),
            "records_with_player_labels": player_records,
        },
        "images": manifest_records,
    }
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest_path


def main() -> None:
    """Build the dataset."""
    arguments = parse_args()
    manifest_path = build_dataset(arguments)
    manifest = json.loads(manifest_path.read_text())
    print(
        f"wrote {manifest['sample_count']} samples to {manifest_path} "
        f"({manifest['selection']['records_with_player_labels']} with player labels)"
    )


if __name__ == "__main__":
    main()
