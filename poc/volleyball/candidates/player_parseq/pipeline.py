#!/usr/bin/env python3
"""Local, uncertainty-preserving volleyball player identification experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageStat

DETECTOR = "PekingU/rtdetr_v2_r18vd"
POSE = "usyd-community/vitpose-plus-small"
EMBEDDER = "facebook/dinov2-small"
PARSEQ_REVISION = "1902db043c029a7e03a3818c616c06600af574be"
MODEL_ID = "player-parseq/rtdetrv2-vitpose-parseq-tiny-dinov2"


def load_config(path: Path | None) -> dict:
    if path is None:
        return {}
    config = json.loads(path.read_text())
    if set(config) != {"games"} or not isinstance(config["games"], dict):
        raise ValueError("config must contain a games object keyed by manifest luna_source")
    for event, game in config["games"].items():
        if not isinstance(game, dict) or not isinstance(game.get("teams"), dict):
            raise ValueError(f"{event}: expected teams object")
        for team, data in game["teams"].items():
            if not isinstance(data, dict):
                raise ValueError(f"{event}/{team}: invalid team")
            for kind in ("jersey_colors", "libero_colors"):
                colors = data.get(kind, [])
                if not isinstance(colors, list) or any(
                    not isinstance(c, str) or re.fullmatch(r"#[0-9a-fA-F]{6}", c) is None
                    for c in colors
                ):
                    raise ValueError(f"{event}/{team}: {kind} must be a list of #RRGGBB colors")
            roster = data.get("roster", {})
            if not isinstance(roster, dict) or any(
                re.fullmatch(r"[0-9]{1,2}", str(k)) is None or not isinstance(v, str)
                for k, v in roster.items()
            ):
                raise ValueError(f"{event}/{team}: roster must map 1-2 digit numbers to names")
    return config["games"]


def torso_box(box: list[float], points: dict[int, tuple[float, float, float]]) -> tuple[list[int], str]:
    """Use shoulders and hips only when all four are visible; otherwise conservative box crop."""
    x1, y1, x2, y2 = box
    if all(i in points and points[i][2] >= 0.35 for i in (5, 6, 11, 12)):
        xy = [points[i] for i in (5, 6, 11, 12)]
        left, right = min(p[0] for p in xy), max(p[0] for p in xy)
        top, bottom = min(p[1] for p in xy), max(p[1] for p in xy)
        if right - left >= 8 and bottom - top >= 8:
            pad_x, pad_y = (right - left) * 0.12, (bottom - top) * 0.08
            return [int(max(x1, left - pad_x)), int(max(y1, top - pad_y)),
                    int(min(x2, right + pad_x)), int(min(y2, bottom + pad_y))], "pose"
    return [int(x1 + .15 * (x2 - x1)), int(y1 + .18 * (y2 - y1)),
            int(x2 - .15 * (x2 - x1)), int(y1 + .62 * (y2 - y1))], "box_fallback"


def legibility(image: Image.Image) -> dict:
    gray = image.convert("L")
    contrast = ImageStat.Stat(gray).stddev[0]
    edges = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).stddev[0]
    passed = image.width >= 32 and image.height >= 32 and contrast >= 12 and edges >= 8
    return {"passed": passed, "width": image.width, "height": image.height,
            "contrast_stddev": round(contrast, 2), "edge_stddev": round(edges, 2),
            "method": "size-contrast-edge heuristic; not a calibrated legibility model"}


def team_evidence(image: Image.Image, game: dict | None) -> tuple[list, str | None, dict]:
    # Central patch reduces contamination from the background and arms.
    rgb = np.asarray(image.resize((32, 32)).convert("RGB"), dtype=np.float32)[8:24, 8:24]
    median = np.median(rgb.reshape(-1, 3), axis=0)
    evidence = {"median_rgb": [round(float(x), 1) for x in median], "method": "central median RGB"}
    if not game:
        return [], None, evidence
    matches = []
    for team, data in game["teams"].items():
        for kind, role in (("jersey_colors", "player"), ("libero_colors", "libero")):
            for color in data.get(kind, []):
                target = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)])
                distance = float(np.linalg.norm(median - target) / math.sqrt(3 * 255**2))
                matches.append((distance, team, role, color))
    matches.sort()
    evidence["color_matches"] = [
        {"team": team, "role": role, "color": color, "rgb_distance": round(d, 4)}
        for d, team, role, color in matches
    ]
    if not matches:
        return [], None, evidence
    best = matches[0]
    competitors = [x for x in matches[1:] if x[1:3] != best[1:3]]
    margin = competitors[0][0] - best[0] if competitors else None
    accepted = best[0] <= .20 and (margin is None or margin >= .06)
    evidence["accepted"] = accepted
    evidence["margin"] = None if margin is None else round(margin, 4)
    return ([{"team": best[1], "score": round(1 - best[0], 4)}] if accepted else []), (
        best[2] if accepted else None), evidence


def identity(event: str, teams: list, candidates: list, game: dict | None) -> tuple[str | None, float | None, str | None]:
    if not teams or not candidates or candidates[0]["score"] < .90 or not game:
        return None, None, None
    team = teams[0]["team"]
    number = candidates[0]["text"]
    # Names are optional evidence, not required for a jersey anchor.
    name = game["teams"][team].get("roster", {}).get(number)
    ident = f"{event}:{team}:{number}"
    return ident, min(teams[0]["score"], candidates[0]["score"]), name


def link_appearances(records: list[dict], embeddings: list[tuple[int, int, str, np.ndarray]]) -> None:
    """Add tentative nearest-neighbour links only within a game, never assert identity."""
    for ri, pi, event, vector in embeddings:
        current = records[ri]["players"][pi]
        options = []
        for rj, pj, other_event, other in embeddings:
            if rj == ri or event != other_event:
                continue
            target = records[rj]["players"][pj]
            if current["identity_id"] and target["identity_id"] and current["identity_id"] != target["identity_id"]:
                continue
            if current["team_candidates"] and target["team_candidates"] and current["team_candidates"][0]["team"] != target["team_candidates"][0]["team"]:
                continue
            options.append((float(np.dot(vector, other)), rj, pj))
        options.sort(reverse=True)
        if options and options[0][0] >= .85 and (len(options) == 1 or options[0][0] - options[1][0] >= .03):
            score, rj, pj = options[0]
            current["evidence"]["appearance_links"] = [{
                "sample_id": records[rj]["sample_id"], "player_index": pj,
                "cosine_similarity": round(score, 4), "kind": "tentative",
            }]


class Models:
    def __init__(self, source: Path, device: str):
        import scipy  # noqa: F401 - ViTPose's image processor requires SciPy.
        import torch
        from transformers import (
            AutoImageProcessor,
            AutoModel,
            RTDetrV2ForObjectDetection,
            VitPoseForPoseEstimation,
        )

        sys.path.insert(0, str(source))
        from strhub.models.utils import create_model

        self.torch = torch
        self.device = torch.device(device)
        self.det_processor = AutoImageProcessor.from_pretrained(DETECTOR)
        self.detector = RTDetrV2ForObjectDetection.from_pretrained(DETECTOR).eval().to(self.device)
        self.pose_processor = AutoImageProcessor.from_pretrained(POSE)
        pose, loading = VitPoseForPoseEstimation.from_pretrained(POSE, output_loading_info=True)
        if loading["missing_keys"] or loading["mismatched_keys"]:
            raise RuntimeError(f"pose checkpoint is incomplete: {loading}")
        self.pose = pose.eval().to(self.device)
        self.embed_processor = AutoImageProcessor.from_pretrained(EMBEDDER)
        self.embedder = AutoModel.from_pretrained(EMBEDDER).eval().to(self.device)
        self.ocr = create_model("parseq-tiny", pretrained=True).eval().to(self.device)
        self.revisions = {
            "detector": self.detector.config._commit_hash,
            "pose": self.pose.config._commit_hash,
            "embedding": self.embedder.config._commit_hash,
            "parseq_source": PARSEQ_REVISION,
        }

    def process(self, image: Image.Image, event: str, game: dict | None) -> tuple[list, list]:
        from torchvision import transforms

        torch = self.torch
        with torch.inference_mode():
            inputs = self.det_processor(images=image, return_tensors="pt").to(self.device)
            outputs = self.detector(**inputs)
            detections = self.det_processor.post_process_object_detection(
                outputs, target_sizes=torch.tensor([(image.height, image.width)]), threshold=.5
            )[0]
            boxes = []
            scores = []
            for box, score, label in zip(detections["boxes"], detections["scores"], detections["labels"]):
                if int(label) != 0:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box]
                box = [max(0., x1), max(0., y1), min(float(image.width), x2), min(float(image.height), y2)]
                if box[2] - box[0] >= 16 and box[3] - box[1] >= 32:
                    boxes.append(box)
                    scores.append(float(score))
            if not boxes:
                return [], []
            coco = np.array([[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in boxes])
            poses = []
            for start in range(0, len(boxes), 16):
                subset = coco[start:start + 16]
                inputs = self.pose_processor(image, boxes=[subset], return_tensors="pt").to(self.device)
                dataset_index = torch.zeros(len(subset), dtype=torch.long, device=self.device)
                result = self.pose_processor.post_process_pose_estimation(
                    self.pose(**inputs, dataset_index=dataset_index), boxes=[subset], threshold=0.0
                )[0]
                poses.extend(result)
            if len(poses) != len(boxes):
                raise RuntimeError(f"pose count {len(poses)} does not match detector count {len(boxes)}")
            players, crops, eligible = [], [], []
            for index, (box, score, pose) in enumerate(zip(boxes, scores, poses)):
                points = {int(label): (float(xy[0]), float(xy[1]), float(conf))
                          for label, xy, conf in zip(pose["labels"], pose["keypoints"], pose["scores"])}
                crop_box, crop_method = torso_box(box, points)
                crop = image.crop(crop_box)
                gate = legibility(crop)
                teams, role, colors = team_evidence(crop, game)
                players.append({
                    "bbox_norm": [round(box[0] / image.width, 6), round(box[1] / image.height, 6),
                                  round(box[2] / image.width, 6), round(box[3] / image.height, 6)],
                    "detector_confidence": round(score, 4), "jersey_candidates": [],
                    "team_candidates": teams, "role": role, "identity_id": None, "identity_score": None,
                    "evidence": {"torso_box_pixels": crop_box, "torso_method": crop_method,
                                 "legibility": gate, "team_color": colors, "appearance_links": []},
                })
                crops.append(image.crop(tuple(int(v) for v in box)))
                if gate["passed"]:
                    eligible.append((index, crop))
            transform = transforms.Compose([transforms.Resize((32, 128)), transforms.ToTensor(),
                                            transforms.Normalize(.5, .5)])
            for start in range(0, len(eligible), 32):
                batch = eligible[start:start + 32]
                pixels = torch.stack([transform(crop) for _, crop in batch]).to(self.device)
                probs = self.ocr(pixels).softmax(-1)
                texts, confidence = self.ocr.tokenizer.decode(probs)
                for (idx, _), text, token_probs in zip(batch, texts, confidence):
                    score = float(token_probs.prod())
                    players[idx]["evidence"]["ocr_raw"] = {"text": text, "score": round(score, 4)}
                    if re.fullmatch(r"[0-9]{1,2}", text):
                        players[idx]["jersey_candidates"] = [{"text": text, "score": round(score, 4)}]
                        ident, strength, name = identity(event, players[idx]["team_candidates"], players[idx]["jersey_candidates"], game)
                        players[idx]["identity_id"], players[idx]["identity_score"] = ident, strength
                        if name is not None:
                            players[idx]["evidence"]["roster_name"] = name
            vectors = []
            for start in range(0, len(crops), 16):
                inputs = self.embed_processor(images=crops[start:start + 16], return_tensors="pt").to(self.device)
                features = self.embedder(**inputs).last_hidden_state[:, 0]
                features = torch.nn.functional.normalize(features, dim=1)
                vectors.extend(features.cpu().numpy())
            return players, vectors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--manifest", type=Path, default=root / "dataset/manifest.json")
    parser.add_argument("--preview-root", type=Path, help="Override the directory containing manifest-relative preview paths")
    parser.add_argument("--output", type=Path, default=root / "results/player_parseq.jsonl")
    parser.add_argument("--parseq-source", type=Path, required=True, help="Checkout of PARSeq at the documented revision")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    import subprocess
    revision = subprocess.run(["git", "-C", str(args.parseq_source), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if revision != PARSEQ_REVISION:
        raise ValueError(f"PARSeq source revision must be {PARSEQ_REVISION}, got {revision}")
    games = load_config(args.config)
    manifest = json.loads(args.manifest.read_text())
    models = Models(args.parseq_source, args.device)
    records, embeddings = [], []
    provenance = {
        "detector": DETECTOR, "pose": POSE, "ocr": "baudm/parseq parseq-tiny",
        "embedding": EMBEDDER, "revisions": models.revisions,
        "licenses": "RT-DETRv2, ViTPose and DINOv2 model cards: Apache-2.0; PARSeq code: Apache-2.0; PARSeq weights: no separate license stated",
        "device": args.device, "torch": models.torch.__version__,
        "preprocessing": "COCO person >=0.5; shoulder/hip torso or box fallback; heuristic gate; PARSeq greedy; DINOv2 whole-person CLS",
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest() if args.config else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("")
    for item in manifest["images"]:
        started = time.monotonic()
        row = {"schema": "volleyball-poc-result/1.0", "sample_id": item["id"], "track": "player",
               "model_id": MODEL_ID, "status": "ok", "latency_ms": None, "predictions": [], "players": [],
               "extras": {"provenance": provenance, "score_semantics": "Detector and OCR model scores are uncalibrated; color score is 1-normalized RGB distance; identity and appearance links are heuristic, not probabilities."}, "error": None}
        try:
            path = (args.preview_root or args.manifest.parent) / item["preview_path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["preview_sha256"]:
                raise ValueError("preview SHA-256 mismatch")
            with Image.open(path) as source:
                image = source.convert("RGB")
            players, vectors = models.process(image, item["luna_source"], games.get(item["luna_source"]))
            row["players"] = players
            if not players:
                row["status"] = "no_subject"
            for pi, vector in enumerate(vectors):
                embeddings.append((len(records), pi, item["luna_source"], vector))
        except Exception as exc:
            row["status"] = "error"
            row["error"] = {"type": type(exc).__name__, "message": str(exc)}
        row["latency_ms"] = round((time.monotonic() - started) * 1000, 1)
        records.append(row)
        with args.output.open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(f'{item["id"]}: {row["status"]} {len(row["players"])} people', flush=True)
    link_appearances(records, embeddings)
    with args.output.open("w") as stream:
        for row in records:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    print(f"Wrote {len(records)} results to {args.output}")


if __name__ == "__main__":
    main()
