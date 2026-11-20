"""Benchmark a pinned, trusted volleyball action checkpoint on local previews."""

import argparse
import hashlib
import json
import platform
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

POC = Path(__file__).resolve().parents[2]
REVISION = "40b7853bfb9922082a3262a3cdbdf8adc4d42103"
SOURCE = f"https://github.com/chuphal-11/VOLLEYTRACK/blob/{REVISION}/mod/action_detection_3.pt"
CHECKPOINT = "action_detection_3.pt"
GIT_BLOB_SHA1 = "f09f8000c6362b981865d7d09fd85ccd4b5a49fa"
WEIGHTS_SHA256 = "ec622eb2122613d2b62e64ee95c55c0e36cede69e1d353d7873695b80562c996"
NATIVE_TO_V1 = {
    "block": "block",
    "serve": "serve",
    "set": "set",
    "spike": "attack",
}


def load_detector(weights, settings, provenance):
    """
    Verify the pinned checkpoint before importing the optional runtime.

    Returns:
        A callable that runs detection on a single preview.

    Raises:
        ValueError: The checkpoint does not match the pinned Git blob.
        RuntimeError: MPS is requested but unavailable.
    """
    data = weights.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != WEIGHTS_SHA256:
        raise ValueError(f"{weights}: SHA-256 {digest} does not match the pinned checkpoint")
    provenance["weights_sha256"] = digest

    import torch  # noqa: PLC0415
    import ultralytics  # noqa: PLC0415

    provenance["runtime"].update(torch=torch.__version__, ultralytics=ultralytics.__version__)
    if settings["device"] == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable; use --device cpu")
    if settings["device"] == "cpu":
        torch.set_num_threads(4)
    model = ultralytics.YOLO(str(weights), task="detect")
    provenance["native_classes"] = model.names
    provenance["architecture"] = "YOLOv8l"
    provenance["checkpoint_license"] = model.ckpt.get("license")
    provenance["checkpoint_training_args"] = {
        key: model.ckpt.get("train_args", {}).get(key)
        for key in ("model", "data", "epochs", "imgsz")
    }

    def detect(preview):
        boxes = model.predict(str(preview), **settings, verbose=False, save=False)[0].boxes
        if boxes is None:
            return []
        return [
            {
                "class_id": int(class_id),
                "native_label": model.names[int(class_id)],
                "score": confidence,
                "bbox_norm": box,
            }
            for class_id, confidence, box in zip(
                boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxyn.tolist(), strict=True
            )
        ]

    return detect


def classify(detections):
    """
    Map equivalent native actions; keep ambiguous classes out of V1 predictions.

    Returns:
        The frame status and scored V1 boxes.
    """
    mapped = [
        {
            "label": NATIVE_TO_V1[detection["native_label"].lower()],
            "score": detection["score"],
            "bbox_norm": detection["bbox_norm"],
        }
        for detection in sorted(detections, key=lambda item: -item["score"])
        if detection["native_label"].lower() in NATIVE_TO_V1
    ]
    return ("ok" if mapped else "abstained"), mapped


def checked_preview(sample, root):
    """
    Resolve and verify the preview without reading the RAW archive.

    Returns:
        The verified JPEG path.

    Raises:
        ValueError: The manifest lacks a preview path or its checksum does not match.
    """
    if not sample.get("preview_path"):
        raise ValueError("manifest has no preview path")
    preview = root / sample["preview_path"]
    if hashlib.sha256(preview.read_bytes()).hexdigest() != sample.get("preview_sha256"):
        raise ValueError("preview SHA-256 does not match manifest")
    return preview


def infer(sample, root, detect, provenance, setup_error):
    """
    Produce one common-schema record, including failed or abstained samples.

    Returns:
        The result for the specified sample.
    """
    start = perf_counter()
    error, stage = setup_error, "setup" if setup_error else "preview"
    status, predictions, detections = "error", [], []
    if error is None:
        try:
            preview = checked_preview(sample, root)
            stage = "inference"
            detections = detect(preview)
            status, predictions = classify(detections)
        except (OSError, ValueError, RuntimeError) as exc:
            error = f"{type(exc).__name__}: {exc}"
    extras = {
        "provenance": provenance,
        "score_semantics": "Native post-NMS detection confidence, not calibrated; valid per box.",
        "native_detections": detections,
    }
    if error is not None:
        extras["error_stage"] = stage
    if status == "abstained":
        extras["abstention_reason"] = "unmapped_native_labels" if detections else "no_detection"
    return {
        "schema": "volleyball-poc-result/1.0",
        "sample_id": sample["id"],
        "track": "action",
        "model_id": "volleytrack/action_detection_3",
        "status": status,
        "latency_ms": round((perf_counter() - start) * 1000, 3) if not setup_error else None,
        "predictions": predictions,
        "players": [],
        "extras": extras,
        "error": error,
    }


def main():
    """
    Run all manifest samples in order without reading Luna annotations.

    Returns:
        Exit status; nonzero if one or more samples could not run.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=POC / "dataset/manifest.json")
    parser.add_argument("--weights", type=Path, default=POC / "results" / CHECKPOINT)
    parser.add_argument("--output", type=Path, default=POC / "results/action_yolo.jsonl")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    manifest_data = args.manifest.read_bytes()
    manifest = json.loads(manifest_data)
    samples = manifest["images"]
    if len(samples) != manifest["sample_count"] or len({s["id"] for s in samples}) != len(samples):
        parser.error("manifest sample count or unique IDs do not match")
    settings = {"device": args.device, "imgsz": 640, "conf": 0.25, "iou": 0.7, "max_det": 100}
    provenance = {
        "weights_source": SOURCE,
        "weights_revision": REVISION,
        "weights_git_blob_sha1": GIT_BLOB_SHA1,
        "weights_sha256": None,
        "publisher_license": "MIT (repository declaration; weight training rights unverified)",
        "runtime_license": "AGPL-3.0 (Ultralytics)",
        "runtime": {
            "python": platform.python_version(),
            "os": platform.platform(),
            "cpu": platform.processor(),
        },
        "preprocessing": {"input": "embedded RAW JPEG; Ultralytics letterbox", **settings},
        "manifest_sha256": hashlib.sha256(manifest_data).hexdigest(),
    }
    start = perf_counter()
    detect, setup_error = None, None
    try:
        detect = load_detector(args.weights, settings, provenance)
    except (OSError, ValueError, RuntimeError, ImportError, AttributeError) as exc:
        setup_error = f"{type(exc).__name__}: {exc}"
        print(f"Setup failed: {setup_error}", file=sys.stderr)
    provenance["setup_ms"] = round((perf_counter() - start) * 1000, 3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with args.output.open("w", encoding="utf-8") as output:
        for sample in samples:
            row = infer(sample, args.manifest.parent, detect, provenance, setup_error)
            output.write(json.dumps(row, allow_nan=False) + "\n")
            counts[row["status"]] += 1
    print(f"{dict(counts)}; {perf_counter() - start:.2f} s total; {args.output}")
    return int(bool(counts["error"]))


if __name__ == "__main__":
    sys.exit(main())
