#!/usr/bin/env python3
"""Run the pinned local volleyball VLM against hash-verified dataset previews."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import sys
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MODEL = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
REVISION = "fdcc572e8b05ba9daeaf71be8c9e4267c826ff9b"
PROMPT_VERSION = "volleyball-vlm/1.0"
DEFAULT_PROMPT_PATH = Path(__file__).with_name("prompt.txt")
PROMPT = DEFAULT_PROMPT_PATH.read_text().strip()
LABELS = frozenset("serve pass set attack dig block tip reset celebration huddle crowd".split())
MIN_SCORE = 0.7
MAX_TOKENS = 420
MAX_PIXELS = 768 * 28 * 28
SCORE_SEMANTICS = "VLM self-report, uncalibrated; not an estimated probability of correctness"


@dataclass(frozen=True)
class Sample:
    """Only fields needed for inference, not comparison labels."""

    sample_id: str
    preview: Path
    sha256: str | None
    orientation: int = 1


def samples_from(manifest: Path, dataset_root: Path | None = None) -> list[Sample]:
    """
    Read the fixed sample order and image references, excluding comparison fields.

    Returns:
        Ordered image inputs.

    Raises:
        ValueError: If the manifest schema, count, or IDs are inconsistent.
    """
    payload = json.loads(manifest.read_text())
    if payload["schema"] != "volleyball-poc-dataset/1.0":
        raise ValueError("unsupported dataset schema")
    root = dataset_root or manifest.parent
    samples = [
        Sample(
            row["id"],
            root / (row["preview_path"] or ""),
            row["preview_sha256"],
            int(row.get("orientation", 1)),
        )
        for row in payload["images"]
    ]
    unique_ids = {sample.sample_id for sample in samples}
    if len(samples) != payload["sample_count"] or len(unique_ids) != len(samples):
        raise ValueError("inconsistent sample count or duplicate sample IDs")
    return samples


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def decode(raw: str) -> Any:
    """
    Decode a single JSON value, optionally surrounded by one Markdown fence.

    Returns:
        Parsed output before schema validation.
    """
    text = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fence:
        text = fence[1]
    return json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_invalid_constant)


def _bbox(region: Any) -> list[float]:
    if not isinstance(region, dict):
        raise ValueError("expected region with bbox, role, and evidence")
    bbox_key = next((key for key in ("bbox", "bbox_2d") if key in region), None)
    if bbox_key is None or set(region) - {bbox_key, "role", "evidence"}:
        raise ValueError("expected region with bbox, role, and evidence")
    if region["role"] not in ("primary", "support"):
        raise ValueError("invalid region role")
    evidence = region["evidence"]
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError("expected visible region evidence")
    bbox = region[bbox_key]
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise ValueError("expected four bbox coordinates")
    if not all(type(v) is int and 0 <= v <= 1000 for v in bbox):
        raise ValueError("bbox coordinates must be integers between 0 and 1000")
    x1, y1, x2, y2 = bbox
    if x1 >= x2 or y1 >= y2:
        raise ValueError("bbox must have positive area")
    return [v / 1000 for v in bbox]


def _valid_score(score: Any) -> bool:
    return type(score) in (int, float) and 0 <= score <= 1 and math.isfinite(score)


def _action(payload: Any) -> tuple[str | None, float | None]:
    expected = {"action", "confidence", "action_notes", "ball_in_frame", "regions"}
    if not isinstance(payload, dict) or set(payload) not in (expected, expected | {"action_family"}):
        raise ValueError("unexpected action response fields")
    label, score = payload["action"], payload["confidence"]
    family = payload.get("action_family")
    family_values = {
        "net": {"attack", "block", "tip"},
        "setup": {"pass", "set"},
        "backcourt": {"dig"},
        "serve": {"serve"},
        "inactive": {"reset"},
        "reaction": {"celebration", "huddle"},
        "crowd": {"crowd"},
    }
    if label is None and score is None:
        if family is not None and family != "unknown":
            raise ValueError("abstained action must have unknown action_family")
        return None, None
    if not isinstance(label, str) or label not in LABELS or not _valid_score(score):
        raise ValueError("invalid V1 action or confidence")
    if family is not None and label not in family_values.get(str(family), set()):
        raise ValueError("action and action_family disagree")
    return label, score


def adapt(record: dict[str, Any], parsed: Any) -> None:
    """
    Validate the model response and map it into the common action schema.

    Raises:
        ValueError: If the response fields or region geometry are invalid.
    """
    label, score = _action(parsed)
    notes, ball, regions = parsed["action_notes"], parsed["ball_in_frame"], parsed["regions"]
    if notes is not None and not isinstance(notes, str):
        raise ValueError("action_notes must be a string or null")
    if ball is not None and not isinstance(ball, bool):
        raise ValueError("ball_in_frame must be a boolean or null")
    if not isinstance(regions, list) or len(regions) > 3:
        raise ValueError("regions must be a list of up to three player regions")
    boxes = [_bbox(region) for region in regions]
    record["players"] = [
        {
            "bbox_norm": box,
            "detector_confidence": None,
            "jersey_candidates": [],
            "team_candidates": [],
            "role": "player",
            "identity_id": None,
            "identity_score": None,
            "evidence": {"action_role": region["role"], "visual": region["evidence"]},
        }
        for region, box in zip(regions, boxes, strict=True)
    ]
    record["extras"].update(action_notes=notes, ball_in_frame=ball)
    if label is None or score is None or score < MIN_SCORE:
        record["status"] = "abstained"
        record["extras"]["abstention_reason"] = "ambiguous" if label is None else "low_self_score"
        return
    primary = next(
        (box for region, box in zip(regions, boxes, strict=True) if region["role"] == "primary"),
        None,
    )
    record["predictions"] = [{"label": label, "score": score, "bbox_norm": primary}]
    record["status"] = "ok"


class LocalVLM:
    """MLX Metal inference using the immutable, cached model snapshot."""

    def __init__(
        self,
        prompt: str = PROMPT,
        prompt_version: str = PROMPT_VERSION,
    ) -> None:
        """
        Load the checkpoint, prepare the processor, and format the image-only prompt.

        Raises:
            RuntimeError: If MLX Metal is not available.
        """
        import mlx.core as mx  # noqa: PLC0415
        from huggingface_hub import snapshot_download  # noqa: PLC0415
        from mlx_vlm import generate, load  # noqa: PLC0415
        from mlx_vlm.prompt_utils import apply_chat_template  # noqa: PLC0415

        if not mx.metal.is_available():
            raise RuntimeError("this candidate requires MLX Metal on Apple Silicon")
        snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
        self.model, self.processor = load(snapshot)
        self.formatted_prompt = apply_chat_template(
            self.processor, self.model.config, prompt, num_images=1
        )
        self.mx = mx
        self.generate = generate
        device_info = mx.device_info()
        self.provenance = {
            "weights": MODEL,
            "revision": REVISION,
            "license": "Apache-2.0",
            "quantization": {"bits": 4, "group_size": 64},
            "runtime": {
                "mlx-vlm": version("mlx-vlm"),
                "mlx": version("mlx"),
                "huggingface-hub": version("huggingface-hub"),
                "transformers": version("transformers"),
                "pillow": version("Pillow"),
                "torch": version("torch"),
                "torchvision": version("torchvision"),
                "python": platform.python_version(),
                "device": "Metal",
                "chip": device_info["device_name"],
                "unified_memory_bytes": device_info["memory_size"],
                "metal_recommended_working_set_bytes": device_info[
                    "max_recommended_working_set_size"
                ],
                "system": platform.platform(),
            },
            "prompt_version": prompt_version,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "prompt": prompt,
            "formatted_prompt": self.formatted_prompt,
            "preprocessing": {
                "orientation": "manifest override after EXIF transpose",
                "mode": "RGB",
                "max_pixels": MAX_PIXELS,
            },
            "generation": {"temperature": 0.0, "max_tokens": MAX_TOKENS},
            "self_score_abstention_below": MIN_SCORE,
        }

    def infer(self, sample: Sample) -> tuple[str, dict[str, Any]]:
        """
        Hash-check and orient a preview, then greedily generate the raw response.

        Returns:
            Raw generation and inference telemetry.

        Raises:
            ValueError: If the preview hash is missing or does not match.
        """
        from io import BytesIO  # noqa: PLC0415

        from PIL import Image, ImageOps  # noqa: PLC0415

        if not sample.sha256:
            raise ValueError("preview SHA-256 is missing from the manifest")
        data = sample.preview.read_bytes()
        if hashlib.sha256(data).hexdigest() != sample.sha256:
            raise ValueError("preview SHA-256 does not match the manifest")
        with Image.open(BytesIO(data)) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
            transpose = {
                2: Image.Transpose.FLIP_LEFT_RIGHT,
                3: Image.Transpose.ROTATE_180,
                4: Image.Transpose.FLIP_TOP_BOTTOM,
                5: Image.Transpose.TRANSPOSE,
                6: Image.Transpose.ROTATE_270,
                7: Image.Transpose.TRANSVERSE,
                8: Image.Transpose.ROTATE_90,
            }.get(sample.orientation)
            if transpose is not None:
                image = image.transpose(transpose)
        self.mx.reset_peak_memory()
        output = self.generate(
            self.model,
            self.processor,
            self.formatted_prompt,
            image=[image],
            max_tokens=MAX_TOKENS,
            max_pixels=MAX_PIXELS,
            temperature=0.0,
            verbose=False,
        )
        return output.text, {
            "oriented_size": list(image.size),
            "prompt_tokens": output.prompt_tokens,
            "generation_tokens": output.generation_tokens,
            "mlx_peak_bytes": self.mx.get_peak_memory(),
        }


def process(vlm: LocalVLM, sample: Sample) -> dict[str, Any]:
    """
    Return one result; isolate input, inference, and response failures per sample.

    Returns:
        Common result row including diagnostics.
    """
    start = perf_counter()
    record: dict[str, Any] = {
        "schema": "volleyball-poc-result/1.0",
        "sample_id": sample.sample_id,
        "track": "action",
        "model_id": MODEL,
        "status": "error",
        "latency_ms": 0,
        "predictions": [],
        "players": [],
        "extras": {
            "provenance": vlm.provenance,
            "preview_sha256": sample.sha256,
            "score_semantics": SCORE_SEMANTICS,
            "raw_text": None,
            "parsed_output": None,
        },
        "error": None,
    }
    stage = "inference"
    try:
        raw, telemetry = vlm.infer(sample)
        record["extras"].update(raw_text=raw, telemetry=telemetry)
        stage = "response"
        parsed = decode(raw)
        # Reject numeric overflow anywhere in the payload before retaining it as JSON.
        json.dumps(parsed, allow_nan=False)
        record["extras"]["parsed_output"] = parsed
        adapt(record, parsed)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        record["error"] = f"{stage}: {type(exc).__name__}: {exc}"
        print(f"{sample.sample_id}: {record['error']}", file=sys.stderr, flush=True)
    record["latency_ms"] = round((perf_counter() - start) * 1000, 3)
    return record


def main() -> None:
    """Run one batch and stream JSONL rows in manifest order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "dataset/manifest.json")
    parser.add_argument(
        "--dataset-root", type=Path, help="Override the preview paths' base directory."
    )
    parser.add_argument("--output", type=Path, default=ROOT / "results/action_vlm.jsonl")
    parser.add_argument("--limit", type=int, help="Only process the first N previews.")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--prompt-version")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    samples = samples_from(args.manifest, args.dataset_root)[:args.limit]
    prompt = args.prompt_file.read_text().strip() if args.prompt_file else PROMPT
    prompt_version = (
        args.prompt_version
        or (f"file:{args.prompt_file.name}" if args.prompt_file else PROMPT_VERSION)
    )
    vlm = LocalVLM(prompt, prompt_version)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        for index, sample in enumerate(samples, start=1):
            record = process(vlm, sample)
            print(json.dumps(record, allow_nan=False), file=file, flush=True)
            print(
                f"{index}/{len(samples)} {sample.sample_id} {record['status']} "
                f"{record['latency_ms'] / 1000:.2f}s",
                file=sys.stderr,
                flush=True,
            )


if __name__ == "__main__":
    main()
