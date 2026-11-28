"""Local RF-DETR + Qwen jersey reader for the shared volleyball POC."""

import argparse
import hashlib
import json
import math
import platform
import re
import sys
import time
from importlib.metadata import version
from pathlib import Path

POC = Path(__file__).resolve().parents[2]
MODEL = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
REVISION = "fdcc572e8b05ba9daeaf71be8c9e4267c826ff9b"
FALLBACK_MODEL = "mlx-community/SmolVLM-500M-Instruct-4bit"
FALLBACK_REVISION = "462811eef5e83cee4df69ef545b31cd6adf0cc50"
DETECTOR_URL = "https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth"
DETECTOR_SHA256 = "d8d6b9ee57d4d0ed2b1f305163624712a0532cb7bce0c747317984fc5457440d"
PROMPT_VERSION = "player-jersey-v1"
SCENE_PROMPT_VERSION = "player-scene-tiles-v1"
MAX_TOKENS = 192
THRESHOLD = 0.4
MIN_EDGE = 64
DIGITS = re.compile(r"[0-9]{1,2}")
PROMPT = """Inspect only the central subject in this volleyball photo crop.
Ignore numbers on other people, signs, bleachers, shorts and logos. Transcribe
the whole number on the front or back jersey only if physically legible; never
complete a visibly partial number or choose a number just because of a roster.
If unreadable, absent, cropped, or not a jersey return an empty jersey array.
If genuinely ambiguous between exact 1-2 digit readings, give up to two, best
first. Do not remove leading zeroes. Describe only visible evidence in a few words.
Use configured colors to suggest a team only if consistent with the crop;
otherwise return an empty teams array. A contrasting jersey alone does not mean
libero: require an unambiguous configured libero color match for that team.
Return only compact JSON with these fields and no code fences:
{"jersey":[{"text":"12","score":0.8}],"region":"front|back|unknown",
"color":"observed jersey color or unknown","teams":[{"team":"configured ID","score":0.7}],
"role":"player|libero|non_player|unknown","evidence":"short visual evidence"}
Example values above are format only, never copy them as predictions."""
SCENE_PROMPT = """Inspect this volleyball photo as a whole scene. Identify players who are
ON the playing court, inside the boundary lines, and part of the play.
Ignore everyone outside the court even if their number is clearly readable:
bench players, players standing along the sideline or behind the end line,
players in the substitution zone, warm-up players, anyone behind the
scorer's table, spectators, coaches, and officials.

For each on-court player, transcribe the whole number on the front or back
jersey only if physically legible. Never complete a visibly partial number
and never choose a number because of a roster. If a number is unreadable,
absent, or cropped, do not report it; instead note it briefly in evidence
as a partial read. Reporting no numbers is a valid result.
Scan the court systematically from left to right and inspect every on-court
person separately, including smaller or more distant players. Do not stop
after the first few obvious reads. Check both the front and back of each
jersey where visible, and distinguish similar digits carefully.

A contrasting jersey alone does not mean libero: mark role "libero" only
on an unambiguous configured libero color match for that team.

Return only compact JSON, no code fences:
{"players":[{"text":"12","region":"front|back|unknown",
"role":"player|libero|unknown","evidence":"short visual evidence"}]}
If no on-court player has a legible number, return {"players":[]}."""


def prompt_for(teams: dict) -> str:
    """
    Build the prompt from independent hints, not sample annotations.

    Returns:
        The complete text prompt.
    """
    hints = [
        {"team": team, **{k: spec[k] for k in ("colors", "libero_colors", "roster") if k in spec}}
        for team, spec in sorted(teams.items())
    ]
    return PROMPT + "\nIndependent game hints (empty means unknown): " + json.dumps(hints)


def read_hints(path: Path | None) -> dict:
    """
    Load optional game-level colors and jersey rosters.

    Returns:
        Hints keyed by manifest event filename.

    Raises:
        ValueError: If the hint structure or roster numbers are invalid.
    """
    if path is None:
        return {}
    games = json.loads(path.read_text())
    if not isinstance(games, dict):
        raise ValueError("Hints must be an object keyed by manifest event filename")
    for teams in games.values():
        if not isinstance(teams, dict):
            raise ValueError("Each game must map team IDs to hints")
        for team, spec in teams.items():
            if not team or not isinstance(spec, dict):
                raise ValueError("Each team must have a nonempty ID and a hint object")
            for key, values in spec.items():
                if key not in {"colors", "libero_colors", "roster"} or not isinstance(values, list):
                    raise ValueError(f"{team}: invalid hint field {key!r}")
                if any(
                    not isinstance(value, str)
                    or not value.strip()
                    or (key == "roster" and not DIGITS.fullmatch(value))
                    for value in values
                ):
                    raise ValueError(f"{team}: invalid {key!r} entries")
    return games


def candidates(value: object, key: str, valid) -> list[dict]:
    """
    Validate and deduplicate model candidates in model order.

    Returns:
        Normalized candidates.

    Raises:
        ValueError: If a candidate list or member is malformed.
    """
    if not isinstance(value, list):
        raise ValueError(f"{key} candidates are not an array")
    choices = []
    seen = set()
    for choice in value:
        if not isinstance(choice, dict):
            raise ValueError(f"invalid {key} candidate")
        text, score = choice.get(key), choice.get("score")
        if not isinstance(text, str) or not valid(text):
            raise ValueError(f"invalid {key} candidate: {text!r}")
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError(f"invalid {key} score: {score!r}")
        if text not in seen:
            choices.append({key: text, "score": score})
            seen.add(text)
    return choices


def parse(raw: str, hints: dict) -> tuple[list[dict], list[dict], str, dict]:
    """
    Normalize a response without promoting ungrounded claims.

    Returns:
        Jersey candidates, team candidates, role, and evidence.

    Raises:
        ValueError: If the generated text is not a valid structured response.
    """
    text = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    data = json.loads(fence.group(1) if fence else text)
    if not isinstance(data, dict):
        raise ValueError("response is not an object")
    jerseys = candidates(data.get("jersey"), "text", DIGITS.fullmatch)
    teams = candidates(data.get("teams"), "team", lambda team: bool(team))
    teams = [candidate for candidate in teams if candidate["team"] in hints]
    region, role = data.get("region"), data.get("role")
    if region not in ("front", "back", "unknown"):
        raise ValueError(f"invalid jersey region: {region!r}")
    if role not in ("player", "libero", "non_player", "unknown"):
        raise ValueError(f"invalid role: {role!r}")
    if not isinstance(data.get("color"), str) or not isinstance(data.get("evidence"), str):
        raise ValueError("color and evidence must be strings")
    evidence = {
        "region": region,
        "jersey_color": data["color"],
        "visual_observation": data["evidence"],
        "model_role_claim": role,
    }
    if role == "libero":
        observed = data["color"].strip().casefold()
        matching = {
            team
            for team, spec in hints.items()
            if observed in {color.strip().casefold() for color in spec.get("libero_colors", [])}
        }
        team_conflict = any(
            observed in {color.strip().casefold() for color in spec.get("colors", [])}
            for spec in hints.values()
        )
        if len(teams) != 1 or matching != {teams[0]["team"]} or team_conflict:
            role = "unknown"
    if role == "non_player":
        jerseys, teams = [], []
    if region == "unknown":
        jerseys = []
    return jerseys[:2], teams[:2], role, evidence


def parse_scene(raw: str) -> list[dict]:
    """
    Parse whole-scene on-court player output.

    Returns:
        Portal-compatible player observations without invented boxes.

    Raises:
        ValueError: If the generated text violates the scene schema.
    """
    text = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    data = json.loads(fence.group(1) if fence else text)
    if not isinstance(data, dict) or not isinstance(data.get("players"), list):
        raise ValueError("scene response must contain a players array")
    players = []
    seen = set()
    for item in data["players"]:
        if not isinstance(item, dict):
            raise ValueError("scene player must be an object")
        number = item.get("text")
        region = item.get("region")
        role = item.get("role")
        evidence = item.get("evidence")
        if not isinstance(number, str) or not DIGITS.fullmatch(number):
            raise ValueError(f"invalid scene jersey: {number!r}")
        if region not in ("front", "back", "unknown"):
            raise ValueError(f"invalid scene region: {region!r}")
        if role not in ("player", "libero", "unknown"):
            raise ValueError(f"invalid scene role: {role!r}")
        if not isinstance(evidence, str):
            raise ValueError("scene evidence must be a string")
        if number in seen:
            continue
        seen.add(number)
        players.append(
            {
                "bbox_norm": None,
                "detector_confidence": None,
                "jersey_candidates": [{"text": number}],
                "team_candidates": [],
                "role": role,
                "identity_id": None,
                "identity_score": None,
                "evidence": {
                    "region": region,
                    "visual_observation": evidence,
                    "ocr_status": "read",
                },
            }
        )
    return players


def scene_tiles(image) -> list[tuple[str, object]]:
    """
    Split a frame into overlapping court-side tiles for small-number recall.

    Returns:
        Named left and right image tiles with 12% horizontal overlap.
    """
    width, height = image.size
    return [
        ("left", image.crop((0, 0, round(width * 0.56), height))),
        ("right", image.crop((round(width * 0.44), 0, width, height))),
    ]


def boxes(detections, width: int, height: int) -> list[tuple]:
    """Return rank-ordered person boxes and their OCR eligibility."""
    selected = []
    for box, score, label in zip(
        detections.xyxy, detections.confidence, detections.class_id, strict=True
    ):
        if label != 1:  # RF-DETR's COCO class ID for person.
            continue
        x1 = max(0, math.floor(box[0]))
        y1 = max(0, math.floor(box[1]))
        x2 = min(width, math.ceil(box[2]))
        y2 = min(height, math.ceil(box[3]))
        w, h = x2 - x1, y2 - y1
        if w > 0 and h > 0:
            selected.append((float(score), (x1, y1, x2, y2), w >= MIN_EDGE and h >= MIN_EDGE))
    # Prefer large, high-confidence crops rather than distant spectators.
    return sorted(
        selected,
        key=lambda item: item[0] * (item[1][2] - item[1][0]) * (item[1][3] - item[1][1]),
        reverse=True,
    )


def inspect_image(image, detector, read_crop, hints: dict, max_crops: int) -> tuple:
    """
    Read bounded person crops while preserving every proposal.

    Returns:
        Sample status, player observations, and any sample-level error.
    """
    width, height = image.size
    people = boxes(detector.predict(image, threshold=THRESHOLD), width, height)
    players = []
    used = 0
    for score, box, eligible in people:
        x1, y1, x2, y2 = box
        player = {
            "bbox_norm": [x1 / width, y1 / height, x2 / width, y2 / height],
            "detector_confidence": score,
            "jersey_candidates": [],
            "team_candidates": [],
            "role": "unknown",
            "identity_id": None,
            "identity_score": None,
            "evidence": {},
        }
        players.append(player)
        if not eligible or used >= max_crops:
            player["evidence"]["ocr_status"] = "small_crop" if not eligible else "crop_budget"
            continue
        used += 1
        # Keep the whole subject to handle dives, jumps, and cropped bodies.
        crop = image.crop(box)
        crop.thumbnail((560, 560))
        evidence = {"crop_size": list(crop.size)}
        try:
            raw = read_crop(crop, hints)
        except RuntimeError as exc:
            evidence.update(ocr_status="inference_error", error=str(exc))
        else:
            evidence["raw_output"] = raw
            try:
                jerseys, teams, role, observed = parse(raw, hints)
            except ValueError as exc:
                evidence.update(ocr_status="parse_error", error=str(exc))
            else:
                evidence.update(observed, ocr_status="read" if jerseys else "unreadable")
                player.update(jersey_candidates=jerseys, team_candidates=teams, role=role)
        player["evidence"] = evidence
    statuses = {p["evidence"]["ocr_status"] for p in players}
    if not players:
        return "no_subject", players, None
    if "read" in statuses:
        return "ok", players, None
    if statuses & {"inference_error", "parse_error"}:
        return "error", players, "One or more crop reads failed and no number was returned"
    return "abstained", players, None


def main() -> None:
    """
    Run local inference and write a record for each selected sample.

    Raises:
        ValueError: If a manifest input cannot be verified.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=POC / "dataset/manifest.json")
    parser.add_argument("--preview-root", type=Path, help="Defaults to the manifest's directory")
    parser.add_argument("--output", type=Path, default=POC / "results/player_vlm.jsonl")
    parser.add_argument("--hints", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sample-id")
    parser.add_argument("--max-crops", type=int, default=3)
    parser.add_argument(
        "--mode",
        choices=("scene", "scene-whole", "crop"),
        default="scene",
        help="scene=default overlapping tiles; scene-whole=single frame; crop=detector",
    )
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--model", choices=("qwen7b", "smol500m"), default="qwen7b")
    parser.add_argument("--weights", type=Path, help="Local RF-DETR Nano checkpoint for crop mode")
    args = parser.parse_args()
    if args.max_crops < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--max-crops and --limit must be positive")
    if args.mode == "crop" and args.weights is None:
        parser.error("--weights is required in crop mode")
    hints = read_hints(args.hints)
    manifest = json.loads(args.manifest.read_text())
    rows = manifest["images"][: args.limit]
    if args.sample_id:
        rows = [row for row in rows if row["id"] == args.sample_id]
        if not rows:
            parser.error(f"Unknown sample ID: {args.sample_id}")
    if manifest["schema"] != "volleyball-poc-dataset/1.0":
        parser.error("Unsupported dataset schema")
    if unknown := set(hints) - {row["luna_source"] for row in manifest["images"]}:
        parser.error(f"Unknown event hints: {sorted(unknown)}")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    import mlx.core as mx  # noqa: PLC0415
    from mlx_vlm import generate, load  # noqa: PLC0415
    from mlx_vlm.prompt_utils import apply_chat_template  # noqa: PLC0415
    from PIL import Image, ImageOps  # noqa: PLC0415

    start = time.perf_counter()
    detector = None
    weights_sha = None
    if args.mode == "crop":
        import torch  # noqa: PLC0415
        from rfdetr import RFDETRNano  # noqa: PLC0415

        with args.weights.open("rb") as source:
            weights_sha = hashlib.file_digest(source, "sha256").hexdigest()
        if weights_sha != DETECTOR_SHA256:
            parser.error("RF-DETR weights SHA-256 does not match the Nano COCO checkpoint")
        torch.set_num_threads(2)
        detector = RFDETRNano(pretrain_weights=str(args.weights.resolve()), device=args.device)
    model_id, revision = (
        (MODEL, REVISION)
        if args.model == "qwen7b"
        else (
            FALLBACK_MODEL,
            FALLBACK_REVISION,
        )
    )
    model, processor = load(model_id, revision=revision)
    print(f"Loaded detector and VLM in {time.perf_counter() - start:.1f}s", flush=True)

    def read_crop(crop, team_hints):
        prompt_text = SCENE_PROMPT if args.mode != "crop" else prompt_for(team_hints)
        prompt = apply_chat_template(processor, model.config, prompt_text, num_images=1)
        return generate(
            model, processor, prompt, image=[crop], max_tokens=MAX_TOKENS, temperature=0
        ).text

    provenance = {
        "checkpoint": model_id,
        "revision": revision,
        "license": "Apache-2.0",
        "prompt_version": SCENE_PROMPT_VERSION if args.mode != "crop" else PROMPT_VERSION,
        "max_tokens": MAX_TOKENS,
        "ml_backend": "MLX Metal",
        "runtime": {p: version(p) for p in ("mlx-vlm", "mlx", "torch", "rfdetr", "transformers")},
        "python": platform.python_version(),
        "detector": "RFDETRNano/COCO" if args.mode == "crop" else None,
        "detector_checkpoint": DETECTOR_URL,
        "detector_checkpoint_sha256": weights_sha,
        "detector_license": "Apache-2.0",
        "detector_device": args.device,
        "detector_threshold": THRESHOLD,
        "max_crops": args.max_crops,
        "min_crop_edge_px": MIN_EDGE,
        "max_crop_edge_px": 560,
        "crop_selection": "confidence times visible box area",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        for row in rows:
            started = time.perf_counter()
            # The event filename is only a key into separately configured hints.
            game_hints = hints.get(row["luna_source"], {})
            try:
                preview = (args.preview_root or args.manifest.parent) / row["preview_path"]
                with preview.open("rb") as source:
                    digest = hashlib.file_digest(source, "sha256").hexdigest()
                if digest != row["preview_sha256"]:
                    raise ValueError("preview SHA-256 does not match manifest")
                with Image.open(preview) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                if args.mode == "scene":
                    raw_output = []
                    players_by_number = {}
                    for tile_name, tile in scene_tiles(image):
                        tile_prompt = SCENE_PROMPT + (
                            f"\nThis is the {tile_name} overlapping portion of a larger scene. "
                            "Evaluate every visible person, but report only likely on-court players."
                        )
                        raw = generate(
                            model,
                            processor,
                            apply_chat_template(
                                processor,
                                model.config,
                                tile_prompt,
                                num_images=1,
                            ),
                            image=[tile],
                            max_tokens=MAX_TOKENS,
                            temperature=0,
                        ).text
                        raw_output.append({"tile": tile_name, "output": raw})
                        for player in parse_scene(raw):
                            number = player["jersey_candidates"][0]["text"]
                            players_by_number.setdefault(number, player)
                    players = list(players_by_number.values())
                    status = "ok" if players else "abstained"
                    error = None
                elif args.mode == "scene-whole":
                    raw_output = read_crop(image, game_hints)
                    players = parse_scene(raw_output)
                    status = "ok" if players else "abstained"
                    error = None
                else:
                    raw_output = None
                    status, players, error = inspect_image(
                        image, detector, read_crop, game_hints, args.max_crops
                    )
            except (OSError, ValueError, RuntimeError) as exc:
                status, players, error = "error", [], f"{type(exc).__name__}: {exc}"
            record = {
                "schema": "volleyball-poc-result/1.0",
                "sample_id": row["id"],
                "track": "player",
                "model_id": model_id,
                "status": status,
                "latency_ms": round(1000 * (time.perf_counter() - started), 1),
                "predictions": [],
                "players": players,
                "extras": {
                    "provenance": provenance,
                    "score_semantics": (
                        "RF-DETR confidence and uncalibrated VLM self-reported scores"
                    ),
                    "primed_teams": sorted(game_hints),
                    "mode": args.mode,
                    "raw_output": raw_output,
                    "tile_count": 2 if args.mode == "scene" else None,
                },
                "error": error,
            }
            output.write(json.dumps(record, allow_nan=False) + "\n")
            output.flush()
            print(
                f"{row['id']} {status} ({len(players)} detections) {record['latency_ms']:.0f} ms",
                file=sys.stderr,
                flush=True,
            )
    print(f"MLX peak allocator usage: {mx.get_peak_memory() / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
