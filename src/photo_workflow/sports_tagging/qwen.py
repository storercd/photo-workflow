"""Selected local Qwen pipelines for V2 action and player analysis."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any
from uuid import uuid4

from photo_workflow.editor.metadata import extract_preview
from photo_workflow.sports_tagging.schema import (
    SportsTagError,
    SportsTagRecord,
    normalize_player,
    validate_record,
)

MODEL = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
REVISION = "fdcc572e8b05ba9daeaf71be8c9e4267c826ff9b"
ACTION_PROMPT_VERSION = "action-baseline"
PLAYER_PROMPT_VERSION = "player-scene-tiles-v1"
ACTION_THRESHOLD = 0.7
ACTION_PARSE_RETRIES = 2
ACTION_MAX_TOKENS = 420
PLAYER_MAX_TOKENS = 192
PLAYER_PARSE_RETRIES = 2
ACTION_MAX_PIXELS = 768 * 28 * 28
PLAYER_PREVIEW_MAX_DIMENSION = 1800
ACTION_VALUES = frozenset(
    "serve pass set attack dig block tip reset celebration huddle crowd".split()
)


class QwenSportsTagger:
    """Load one selected local model and reuse it across both production tasks."""

    def __init__(self) -> None:
        """
        Load the pinned MLX checkpoint and selected prompts.

        Raises:
            SportsTagError: If MLX dependencies are unavailable or unsupported.
        """
        try:
            import mlx.core as mx  # noqa: PLC0415
            from huggingface_hub import snapshot_download  # noqa: PLC0415
            from mlx_vlm import generate, load  # noqa: PLC0415
            from mlx_vlm.prompt_utils import apply_chat_template  # noqa: PLC0415
        except ImportError as error:
            raise SportsTagError(
                "sports tagging dependencies are missing; reinstall photo-workflow"
            ) from error
        if not mx.metal.is_available():
            raise SportsTagError("sports tagging requires Apple MLX/Metal")
        resources = files("photo_workflow.sports_tagging.resources")
        self.action_prompt = resources.joinpath("action-prompt.txt").read_text().strip()
        self.player_prompt = resources.joinpath("player-prompt.txt").read_text().strip()
        snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
        self.model, self.processor = load(snapshot)
        self.action_formatted = apply_chat_template(
            self.processor, self.model.config, self.action_prompt, num_images=1
        )
        self.mx = mx
        self.generate = generate
        self.apply_chat_template = apply_chat_template
        self.run_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}"

    def analyze(
        self,
        raw_path: Path,
        xmp_path: Path,  # noqa: ARG002
        sport: str,
        selection: dict[str, Any],
    ) -> SportsTagRecord:
        """
        Analyze one RAW with the selected action and player prompts.

        Returns:
            A validated V2 record suitable for XMP application.

        Raises:
            SportsTagError: If input extraction or model output is invalid.
        """
        from io import BytesIO  # noqa: PLC0415

        from PIL import Image, ImageOps  # noqa: PLC0415

        preview = load_oriented_preview(raw_path)
        with Image.open(BytesIO(preview)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        action_result = self._analyze_action(image)
        player_result = self._analyze_players(image)
        if action_result["status"] == "error":
            detail = action_result.get("attempts", [])
            suffix = f"; outputs={detail!r}" if detail else ""
            raise SportsTagError(action_result["error"] + suffix)
        if player_result["status"] == "error":
            detail = player_result.get("attempts", [])
            suffix = f"; outputs={detail!r}" if detail else ""
            raise SportsTagError(player_result["error"] + suffix)
        provenance = self._provenance(selection, raw_path, action_result, player_result)
        value = {
            "file": raw_path.name,
            "sport": sport,
            "status": action_result["status"],
            "action": action_result["action"],
            "confidence_action": action_result["confidence"],
            "action_notes": action_result["action_notes"],
            "observed_players": player_result["observed_players"],
            "ball_in_frame": action_result["ball_in_frame"],
            "provenance": provenance,
        }
        return validate_record(value)

    def _analyze_action(self, image) -> dict[str, Any]:  # noqa: C901
        attempts = []
        for _attempt in range(ACTION_PARSE_RETRIES + 1):
            raw = self.generate(
                self.model,
                self.processor,
                self.action_formatted,
                image=[image],
                max_tokens=ACTION_MAX_TOKENS,
                max_pixels=ACTION_MAX_PIXELS,
                temperature=0.0,
                verbose=False,
            ).text
            attempts.append(raw)
            try:
                payload = _decode_json(raw)
                expected = {"action", "confidence", "action_notes", "ball_in_frame", "regions"}
                if not isinstance(payload, dict) or set(payload) != expected:
                    raise SportsTagError("action output did not match the V2 task schema")
                notes = _nullable_string(payload["action_notes"])
                ball = _nullable_bool(payload["ball_in_frame"])
                regions = payload["regions"]
                if not isinstance(regions, list) or len(regions) > 3:
                    raise SportsTagError("action regions must contain at most three entries")
                action = payload["action"]
                confidence = payload["confidence"]
            except (SportsTagError, TypeError, ValueError):
                continue
            break
        else:
            salvaged = next(
                (
                    (candidate, payload)
                    for candidate in attempts
                    if (payload := _decode_action_core(candidate)) is not None
                ),
                None,
            )
            if salvaged is None:
                return {
                    "status": "error",
                    "error": (
                        f"action output remained invalid after "
                        f"{ACTION_PARSE_RETRIES + 1} attempts"
                    ),
                    "attempts": attempts,
                }
            raw, payload = salvaged
            notes = _nullable_string(payload["action_notes"])
            ball = _nullable_bool(payload["ball_in_frame"])
            action = payload["action"]
            confidence = payload["confidence"]
            if action is None:
                return {
                    "status": "abstained",
                    "action": None,
                    "confidence": None,
                    "action_notes": notes,
                    "ball_in_frame": ball,
                    "raw": raw,
                    "attempts": attempts,
                }
        if action is None:
            return {
                "status": "abstained",
                "action": None,
                "confidence": None,
                "action_notes": notes,
                "ball_in_frame": ball,
                "raw": raw,
                "attempts": attempts,
            }
        if action not in ACTION_VALUES or not _valid_score(confidence):
            return {
                "status": "error",
                "error": f"invalid action response: {action!r}/{confidence!r}",
                "attempts": attempts,
            }
        if confidence < ACTION_THRESHOLD:
            return {
                "status": "abstained",
                "action": None,
                "confidence": None,
                "action_notes": notes,
                "ball_in_frame": ball,
                "raw": raw,
                "attempts": attempts,
            }
        return {
            "status": "ok",
            "action": action,
            "confidence": float(confidence),
            "action_notes": notes,
            "ball_in_frame": ball,
            "raw": raw,
            "attempts": attempts,
        }

    def _analyze_players(self, image) -> dict[str, Any]:  # noqa: C901
        numbers: dict[str, dict[str, Any]] = {}
        raw_outputs = []
        width, height = image.size
        tiles = [
            ("left", image.crop((0, 0, round(width * 0.56), height))),
            ("right", image.crop((round(width * 0.44), 0, width, height))),
        ]
        for name, tile in tiles:
            prompt = (
                self.player_prompt
                + f"\nThis is the {name} overlapping portion of a larger scene. "
                "Evaluate every visible person, but report only likely on-court players."
            )
            formatted = self.apply_chat_template(
                self.processor, self.model.config, prompt, num_images=1
            )
            tile_result = None
            attempts = []
            for _attempt in range(PLAYER_PARSE_RETRIES + 1):
                raw = self.generate(
                    self.model,
                    self.processor,
                    formatted,
                    image=[tile],
                    max_tokens=PLAYER_MAX_TOKENS,
                    temperature=0.0,
                    verbose=False,
                ).text
                attempts.append(raw)
                try:
                    payload = _decode_json(raw)
                    players = (
                        payload.get("players")
                        if isinstance(payload, dict)
                        else payload
                        if isinstance(payload, list)
                        else None
                    )
                    if not isinstance(players, list):
                        raise SportsTagError("player output omitted players array")
                except (SportsTagError, TypeError, ValueError):
                    continue
                tile_result = (raw, players)
                break
            if tile_result is None:
                salvaged = next(
                    (
                        players
                        for candidate in attempts
                        if (players := _decode_player_core(candidate)) is not None
                    ),
                    None,
                )
                if salvaged is not None:
                    players = salvaged
                    raw_outputs.append(
                        {"tile": name, "raw": attempts[-1], "salvaged": True}
                    )
                    for item in players:
                        if not isinstance(item, dict):
                            continue
                        try:
                            number = normalize_player(item.get("text"))
                        except SportsTagError:
                            continue
                        numbers.setdefault(number, item)
                    continue
                return {
                    "status": "error",
                    "error": (
                        f"player output remained invalid after "
                        f"{PLAYER_PARSE_RETRIES + 1} attempts"
                    ),
                    "attempts": attempts,
                }
            raw, players = tile_result
            raw_outputs.append({"tile": name, "raw": raw})
            for item in players:
                if not isinstance(item, dict) or set(item) != {
                    "text",
                    "region",
                    "role",
                    "evidence",
                }:
                    return {"status": "error", "error": "player output did not match schema"}
                if item["region"] not in {"front", "back", "unknown"}:
                    return {"status": "error", "error": "invalid player jersey region"}
                if item["role"] not in {"player", "libero", "unknown"}:
                    return {"status": "error", "error": "invalid player role"}
                try:
                    number = normalize_player(item["text"])
                except SportsTagError:
                    continue
                numbers.setdefault(number, item)
        return {
            "status": "ok",
            "observed_players": sorted(numbers, key=lambda value: int(value)),
            "raw": raw_outputs,
        }

    def _provenance(
        self,
        selection: dict[str, Any],
        raw_path: Path,
        action_result: dict[str, Any],
        player_result: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "source": "local",
            "model": MODEL,
            "revision": REVISION,
            "quantization": {"bits": 4, "group_size": 64},
            "pipeline": "volleyball-v2",
            "action_prompt_version": ACTION_PROMPT_VERSION,
            "action_prompt_sha256": hashlib.sha256(self.action_prompt.encode()).hexdigest(),
            "player_prompt_version": PLAYER_PROMPT_VERSION,
            "player_prompt_sha256": hashlib.sha256(self.player_prompt.encode()).hexdigest(),
            "created_at": datetime.now(UTC).isoformat(),
            "orientation": "normalized",
            "selection": selection,
            "input_path": str(raw_path.resolve()),
            "action_raw": action_result.get("raw"),
            "player_raw": player_result.get("raw"),
            "action_threshold": ACTION_THRESHOLD,
        }


def load_oriented_preview(raw_path: Path) -> bytes:
    """
    Extract and physically orient one RAW preview for model/portal use.

    Returns:
        Upright JPEG bytes.

    Raises:
        SportsTagError: If no supported embedded preview can be read.
    """
    orientation = _raw_orientation(raw_path)
    from io import BytesIO  # noqa: PLC0415

    from PIL import Image  # noqa: PLC0415

    tags = (
        ("PreviewImage", "JpgFromRaw")
        if raw_path.suffix.lower() == ".cr3"
        else ("PreviewImage",)
    )
    error: Exception | None = None
    data = b""
    for tag in tags:
        try:
            data = extract_preview(raw_path, tag)
            break
        except (RuntimeError, ValueError, subprocess.CalledProcessError) as current:
            error = current
    if not data:
        raise SportsTagError(f"no embedded preview found in {raw_path}: {error}")
    with Image.open(BytesIO(data)) as source:
        normalized = source.convert("RGB")
        if orientation != 1:
            normalized = normalized.transpose(_pillow_orientation(orientation))
        if max(normalized.size) > PLAYER_PREVIEW_MAX_DIMENSION:
            normalized.thumbnail(
                (PLAYER_PREVIEW_MAX_DIMENSION, PLAYER_PREVIEW_MAX_DIMENSION)
            )
        output = BytesIO()
        normalized.save(output, format="JPEG", quality=95, subsampling=0)
        return output.getvalue()


def _raw_orientation(raw_path: Path) -> int:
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


def _pillow_orientation(orientation: int):
    from PIL import Image  # noqa: PLC0415

    try:
        return {
            2: Image.Transpose.FLIP_LEFT_RIGHT,
            3: Image.Transpose.ROTATE_180,
            4: Image.Transpose.FLIP_TOP_BOTTOM,
            5: Image.Transpose.TRANSPOSE,
            6: Image.Transpose.ROTATE_270,
            7: Image.Transpose.TRANSVERSE,
            8: Image.Transpose.ROTATE_90,
        }[orientation]
    except KeyError as error:
        raise SportsTagError(f"unsupported orientation: {orientation}") from error


def _decode_json(raw: str) -> Any:
    text = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise SportsTagError(f"model returned invalid JSON: {error}") from error


def _decode_action_core(raw: str) -> dict[str, Any] | None:
    """
    Salvage explicit action fields when optional region output is malformed.

    Returns:
        A minimal action payload without regions, or None when core fields are absent.
    """
    text = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    fields: dict[str, Any] = {}
    action_match = re.search(r'"action"\s*:\s*(null|"[^"]*")', text)
    confidence_match = re.search(
        r'"confidence"\s*:\s*(null|-?(?:\d+(?:\.\d+)?|\.\d+))',
        text,
    )
    notes_match = re.search(r'"action_notes"\s*:\s*(null|"(?:[^"\\]|\\.)*")', text)
    ball_match = re.search(r'"ball_in_frame"\s*:\s*(true|false|null)', text)
    if not all((action_match, confidence_match, notes_match, ball_match)):
        return None
    try:
        fields["action"] = json.loads(action_match.group(1))
        fields["confidence"] = json.loads(confidence_match.group(1))
        fields["action_notes"] = json.loads(notes_match.group(1))
        fields["ball_in_frame"] = json.loads(ball_match.group(1))
    except json.JSONDecodeError:
        return None
    fields["regions"] = []
    return fields


def _decode_player_core(raw: str) -> list[dict[str, Any]] | None:
    """
    Extract complete player objects from a token-truncated scene response.

    Returns:
        Complete leading player objects, or None when none are recoverable.
    """
    matches = re.finditer(
        r'\{"text"\s*:\s*"[^"]+"\s*,\s*"region"\s*:\s*'
        r'"(?:front|back|unknown)"\s*,\s*"role"\s*:\s*'
        r'"(?:player|libero|unknown)"\s*,\s*"evidence"\s*:\s*'
        r'"(?:[^"\\]|\\.)*"\}',
        raw,
    )
    players = []
    for match in matches:
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            players.append(value)
    return players or None


def _nullable_string(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise SportsTagError("model note must be a string or null")
    return value.strip() or None


def _nullable_bool(value: Any) -> bool | None:
    if value is not None and not isinstance(value, bool):
        raise SportsTagError("model ball_in_frame must be boolean or null")
    return value


def _valid_score(value: Any) -> bool:
    return type(value) in (int, float) and 0 <= value <= 1


def _validate_action_region(region: Any) -> None:
    if not isinstance(region, dict):
        raise SportsTagError("action region must be an object")
    bbox = region.get("bbox_2d", region.get("bbox"))
    if (
        isinstance(bbox, list)
        and len(bbox) == 5
        and (bbox[-1] == region.get("role") or bbox[-1] == 1000)
    ):
        bbox = bbox[:4]
    if (
        not isinstance(bbox, list)
        or len(bbox) != 4
        or not all(type(value) is int and 0 <= value <= 1000 for value in bbox)
    ):
        raise SportsTagError("action region bbox must contain four 0..1000 integers")
    if region.get("role") not in {"primary", "support"}:
        raise SportsTagError("action region has invalid role")
    if not isinstance(region.get("evidence"), str) or not region["evidence"].strip():
        raise SportsTagError("action region is missing evidence")
