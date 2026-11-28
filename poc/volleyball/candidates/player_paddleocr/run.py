"""Benchmark person detection and jersey OCR on the shared preview manifest."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from evidence import (
    appearance_embedding,
    jersey_candidates,
    link_identities,
    parse_config,
    team_candidates,
)
from models import OCR_MODELS, YOLO_SHA, YOLO_URL, JerseyOCR, PersonDetector, prepare_models

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "player_paddleocr/yolox-s-pp-ocrv5-mobile-1"
SCORE_SEMANTICS = {
    "detector": "YOLOX objectness times COCO person score",
    "jersey": "PaddleOCR recognition confidence, not calibrated for jerseys",
    "team": "fraction of central torso pixels within 24 CIE76 units of palette",
    "identity": "min of anchor evidence; appearance links additionally capped and downweighted",
}


def points_norm(box, width, height):
    return [round(v / d, 7) for v, d in zip(box, (width, height) * 2)]


def torso_box(box):
    x, y, right, bottom = box
    w, h = right - x, bottom - y
    return x + round(.10 * w), y + round(.10 * h), x + round(.90 * w), y + round(.57 * h)


def read_preview(preview_root, sample):
    if not sample.get("preview_path"):
        raise ValueError(f"{sample['id']}: no preview path in the manifest")
    data = (preview_root / sample["preview_path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != sample["preview_sha256"]:
        raise ValueError(f"{sample['id']}: preview checksum mismatch")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"{sample['id']}: preview could not be decoded")
    return image


def observe(image, detector, ocr, teams, embeddings_enabled):
    timed = time.perf_counter()
    detections = list(detector.predict(image))
    detector_ms = (time.perf_counter() - timed) * 1000
    ocr_ms = 0.0
    height, width = image.shape[:2]
    people, embeddings = [], {}
    for box, detection_score in detections:
        x, y, right, bottom = crop = torso_box(box)
        torso = image[y:bottom, x:right]
        jersey, reads, team, palette_scores, role = [], [], [], [], None
        reason = "torso_too_small_or_detector_confidence_low"
        if detection_score >= .45 and torso.shape[0] >= 32 and torso.shape[1] >= 24:
            timed = time.perf_counter()
            reads = ocr.predict(torso)
            ocr_ms += (time.perf_counter() - timed) * 1000
            jersey, reason = jersey_candidates(reads)
            if teams:
                team, role, palette_scores = team_candidates(torso, teams)
                if team and embeddings_enabled:
                    embeddings[len(people)] = appearance_embedding(torso)
        people.append({
            "bbox_norm": points_norm(box, width, height),
            "detector_confidence": detection_score,
            "jersey_candidates": jersey,
            "team_candidates": team,
            "role": role,
            "identity_id": None,
            "identity_score": None,
            "evidence": {
                "detector": {"label": "person"},
                "torso_bbox_norm": points_norm(crop, width, height),
                "ocr": {"raw_reads": reads, "abstained": reason},
                "team_colors": {"configured": bool(teams), "ranked_palettes": palette_scores},
                "identity": {"abstained": "no_unique_roster_anchor"} if teams else {"abstained": "game_not_configured"},
            },
        })
    return people, embeddings, {"detector": round(detector_ms, 2), "ocr": round(ocr_ms, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "dataset/manifest.json")
    parser.add_argument("--preview-root", type=Path, help="Alternate dataset directory containing previews/")
    parser.add_argument("--output", type=Path, default=ROOT / "results/player_paddleocr.jsonl")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--appearance", action="store_true", help="Enable within-game appearance links to roster anchors")
    args = parser.parse_args()
    config_data = args.config.read_bytes() if args.config else None
    games = parse_config(json.loads(config_data)) if config_data is not None else {}
    if args.appearance and args.config is None:
        parser.error("--appearance requires --config")
    manifest = json.loads(args.manifest.read_text())
    samples = manifest["images"]
    if (manifest["schema"] != "volleyball-poc-dataset/1.0"
        or len(samples) != manifest["sample_count"] or len(samples) != len({s["id"] for s in samples})):
        raise ValueError("Invalid manifest schema, count or repeated sample IDs")
    cv2.setNumThreads(2)
    prepare_models()
    detector, ocr = PersonDetector(), JerseyOCR()
    provenance = {
        "detector": {"weights": YOLO_URL, "sha256": YOLO_SHA, "license": "Apache-2.0"},
        "ocr": {"revisions": OCR_MODELS, "license": "Apache-2.0"},
        "runtime": {"device": "CPU", "hardware": platform.machine(), "os": platform.platform(),
                    "python": platform.python_version(), "threads_per_backend": 2,
                    "packages": {name: importlib.metadata.version(name) for name in
                                 ("numpy", "opencv-contrib-python", "paddleocr", "paddlepaddle", "paddlex")}},
        "preprocessing": "EXIF-oriented preview; 640px YOLOX letterbox; central upper-body crop; OCR resize up to 3x, max side 384px",
        "config_sha256": hashlib.sha256(config_data).hexdigest() if config_data is not None else None,
        "appearance": "spatial_lab_histogram" if args.appearance else None,
    }
    rows, embeddings = [], {}
    for index, sample in enumerate(samples, 1):
        start = time.perf_counter()
        event = Path(sample["raw_path"]).parent.name
        row = {
            "schema": "volleyball-poc-result/1.0", "sample_id": sample["id"], "track": "player",
            "model_id": MODEL_ID, "status": "error", "latency_ms": 0.0, "predictions": [], "players": [],
            "extras": {"game_id": event, "score_semantics": SCORE_SEMANTICS, "provenance": provenance},
            "error": None,
        }
        try:
            image = read_preview(args.preview_root or args.manifest.parent, sample)
            people, features, stages = observe(image, detector, ocr, games.get(event), args.appearance)
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            row["error"] = f"{type(error).__name__}: {error}"
            print(f"{sample['id']}: {row['error']}", flush=True)
        else:
            row["players"] = people
            row["extras"]["stage_latency_ms"] = stages
            embeddings.update({(sample["id"], slot): feature for slot, feature in features.items()})
            row["status"] = "abstained" if people else "no_subject"
        row["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
        rows.append(row)
        if index % 10 == 0:
            print(f"{index}/{len(samples)} samples processed", flush=True)

    link_identities(rows, embeddings, games)
    for row in rows:
        if any(p["jersey_candidates"] or p["team_candidates"] or p["identity_id"] for p in row["players"]):
            row["status"] = "ok"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".jsonl.part")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    temporary.replace(args.output)
    statuses = Counter(row["status"] for row in rows)
    print(f"{args.output}: {dict(statuses)}", flush=True)
    return int(bool(statuses["error"]))


if __name__ == "__main__":
    raise SystemExit(main())
