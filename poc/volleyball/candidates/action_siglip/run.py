#!/usr/bin/env python3
"""Zero-shot SigLIP 2 action ranking for the volleyball POC."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

MODEL_ID = "google/siglip2-base-patch16-224"
REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
PROMPT_VERSION = "volleyball-v1.0"
PROMPTS = {
    "serve": [
        "A volleyball player tossing the ball to serve.",
        "A volleyball player swinging an arm to serve the ball.",
        "A volleyball player following through after a serve.",
    ],
    "pass": [
        "A volleyball player receiving a serve with a forearm pass.",
        "A volleyball player passing the ball with both forearms.",
        "A volleyball player making a controlled first contact pass.",
    ],
    "set": [
        "A volleyball player setting the ball with hands overhead.",
        "A volleyball setter pushing the ball upward with both hands.",
        "A volleyball player preparing a set for an attacker.",
    ],
    "attack": [
        "A volleyball player jumping and spiking the ball.",
        "A volleyball attacker swinging hard at the ball above the net.",
        "A volleyball player making a powerful overhead attack.",
    ],
    "dig": [
        "A volleyball player diving to dig a hard hit ball.",
        "A volleyball defender sprawling low to save the ball.",
        "A volleyball player making an emergency defensive dig.",
    ],
    "block": [
        "Volleyball players jumping with hands above the net to block.",
        "A volleyball player blocking an attack at the net.",
        "Two volleyball players reaching over the net for a block.",
    ],
    "tip": [
        "A volleyball player gently tipping the ball over the net.",
        "A volleyball player using fingertips for a soft attack.",
        "A volleyball setter dumping the ball over the net.",
    ],
    "reset": [
        "Volleyball players repositioning between plays on the court.",
        "Volleyball players getting ready for the next point.",
        "Volleyball players moving on the court without touching the ball.",
    ],
    "celebration": [
        "Volleyball players celebrating an exciting point.",
        "A volleyball team cheering after winning a point.",
        "Volleyball players reacting with excitement on the court.",
    ],
    "huddle": [
        "Volleyball teammates gathered together in a calm huddle.",
        "A volleyball team talking together in a circle.",
        "Volleyball players in a team huddle between points.",
    ],
    "crowd": [
        "Spectators watching a volleyball game from the stands.",
        "A volleyball team's bench watching a match.",
        "A crowd of fans at an indoor volleyball match.",
    ],
}
BASE = Path(__file__).resolve().parents[2]


def rank_scores(logits: list[float]) -> tuple[list[dict], dict]:
    """
    Map all native prompt logits to ranked per-action mean sigmoid scores.

    Returns:
        Ranked predictions and per-prompt native scores.

    Raises:
        ValueError: If logits are missing or non-finite.
    """
    expected = sum(map(len, PROMPTS.values()))
    if len(logits) != expected or not all(math.isfinite(x) for x in logits):
        raise ValueError(f"expected {expected} finite logits")
    predictions = []
    native = {}
    offset = 0
    for label, prompts in PROMPTS.items():
        values = logits[offset : offset + len(prompts)]
        scores = [1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))
                  for x in values]
        native[label] = [
            {"prompt": prompt, "logit": logit, "sigmoid": score}
            for prompt, logit, score in zip(prompts, values, scores, strict=True)
        ]
        predictions.append({"label": label, "score": statistics.fmean(scores)})
        offset += len(prompts)
    predictions.sort(key=lambda prediction: prediction["score"], reverse=True)
    return predictions, native


def result_for_logits(sample_id: str, logits: list[float], latency_ms: float,
                      provenance: dict, min_margin: float | None) -> dict:
    """
    Produce the common result with an explicit uncalibrated abstention policy.

    Returns:
        Common-schema result with all native scores.
    """
    predictions, native = rank_scores(logits)
    margin = predictions[0]["score"] - predictions[1]["score"]
    status = "ok" if min_margin is not None and margin >= min_margin else "abstained"
    return {
        "schema": "volleyball-poc-result/1.0",
        "sample_id": sample_id,
        "track": "action",
        "model_id": MODEL_ID,
        "status": status,
        "latency_ms": latency_ms,
        "predictions": predictions,
        "players": [],
        "extras": {
            "score_semantics": (
                "mean of native sigmoid prompt scores; not calibrated action probabilities"
            ),
            "native_prompt_scores": native,
            "top_margin": margin,
            "abstention": {
                "min_margin": min_margin,
                "reason": (
                    "no calibrated threshold" if min_margin is None
                    else "top margin below threshold" if status == "abstained"
                    else None
                ),
            },
            "provenance": provenance,
        },
        "error": None,
    }


def parse_args() -> argparse.Namespace:
    """
    Parse the isolated candidate's command-line options.

    Returns:
        Parsed command-line options.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=BASE / "dataset/manifest.json")
    parser.add_argument("--output", type=Path, default=BASE / "results/action_siglip.jsonl")
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--min-margin", type=float, default=None,
                        help="Experimental uncalibrated top-score margin; default abstains.")
    args = parser.parse_args()
    if args.min_margin is not None and not 0 <= args.min_margin <= 1:
        parser.error("--min-margin must be between 0 and 1")
    return args


def main() -> int:
    """
    Run the pinned model locally on each manifest image.

    Returns:
        Zero on success, otherwise one.

    Raises:
        ValueError: If the manifest has inconsistent sample IDs or count.
        RuntimeError: If MPS is explicitly requested but unavailable.
    """
    args = parse_args()
    import PIL  # noqa: PLC0415
    import torch  # noqa: PLC0415
    import transformers  # noqa: PLC0415
    from PIL import Image, ImageOps  # noqa: PLC0415
    from transformers import AutoModel, AutoProcessor  # noqa: PLC0415

    manifest = json.loads(args.manifest.read_text())
    images = manifest["images"]
    if len(images) != manifest["sample_count"] or len({i["id"] for i in images}) != len(images):
        raise ValueError("manifest sample count or unique IDs are invalid")
    available = torch.backends.mps.is_available()
    device = ("mps" if available else "cpu") if args.device == "auto" else args.device
    if device == "mps" and not available:
        raise RuntimeError("MPS requested but unavailable")
    started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL_ID, revision=REVISION).to(device).eval()
    prompts = [text for entries in PROMPTS.values() for text in entries]
    with torch.inference_mode():
        text_inputs = processor(
            text=prompts, padding="max_length",
            max_length=model.config.text_config.max_position_embeddings,
            truncation=True, return_tensors="pt",
        ).to(device)
        text_features = model.get_text_features(**text_inputs)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    if device == "mps":
        torch.mps.synchronize()
    setup_ms = (time.perf_counter() - started) * 1000
    provenance = {
        "weights": MODEL_ID,
        "revision": REVISION,
        "license": "Apache-2.0",
        "model_url": f"https://huggingface.co/{MODEL_ID}/tree/{REVISION}",
        "prompt_version": PROMPT_VERSION,
        "device": device,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "pillow": PIL.__version__,
        "preprocessing": (
            "manifest embedded JPEG, EXIF transpose, RGB, checkpoint processor (224x224)"
        ),
        "setup_ms": setup_ms,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    temp = args.output.with_name(args.output.name + ".tmp")
    with temp.open("w") as out:
        for item in images:
            start = time.perf_counter()
            try:
                if not item["preview_path"] or not item["preview_sha256"]:
                    raise ValueError("manifest preview path or SHA-256 missing")
                path = args.manifest.parent / item["preview_path"]
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != item["preview_sha256"]:
                    raise ValueError("preview SHA-256 mismatch")
                with Image.open(path) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    inputs = processor(images=image, return_tensors="pt").to(device)
                with torch.inference_mode():
                    features = model.get_image_features(**inputs)
                    features = features / features.norm(dim=-1, keepdim=True)
                    logits = features @ text_features.T * model.logit_scale.exp() + model.logit_bias
                    values = logits[0].cpu().tolist()
                latency = (time.perf_counter() - start) * 1000
                result = result_for_logits(item["id"], values, latency, provenance, args.min_margin)
            except (OSError, ValueError, RuntimeError) as exc:
                failures += 1
                result = {
                    "schema": "volleyball-poc-result/1.0", "sample_id": item["id"],
                    "track": "action", "model_id": MODEL_ID, "status": "error",
                    "latency_ms": (time.perf_counter() - start) * 1000,
                    "predictions": [], "players": [], "extras": {"provenance": provenance},
                    "error": f"{type(exc).__name__}: {exc}",
                }
                print(f"{item['id']}: {result['error']}", file=sys.stderr)
            out.write(json.dumps(result, allow_nan=False) + "\n")
            out.flush()
            print(f"{item['id']}: {result['status']}", flush=True)
    temp.replace(args.output)
    print(f"Wrote {len(images)} results ({failures} errors) to {args.output}")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
