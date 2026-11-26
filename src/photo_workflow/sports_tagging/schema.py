"""Validation and one-time V1 migration for Sports Tagging V2."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

SUPPORTED_SPORTS = frozenset({"volleyball"})
VALID_ACTIONS = frozenset(
    "serve pass set attack dig block tip reset celebration huddle crowd".split()
)
VALID_STATUSES = frozenset({"ok", "abstained", "error"})
ACTION_FAMILIES = {
    "attack": "net",
    "block": "net",
    "tip": "net",
    "pass": "setup",
    "set": "setup",
    "dig": "backcourt",
    "serve": "serve",
    "reset": "inactive",
    "celebration": "reaction",
    "huddle": "reaction",
    "crowd": "crowd",
}
V2_FIELDS = frozenset(
    {
        "file",
        "sport",
        "status",
        "action",
        "confidence_action",
        "action_notes",
        "observed_players",
        "ball_in_frame",
        "provenance",
        "error",
    }
)


class SportsTagError(ValueError):
    """A V2 record or tagging operation is invalid."""


@dataclass(frozen=True)
class SportsTagRecord:
    """Validated, model-independent V2 tag result."""

    file: str
    sport: str
    status: str
    action: str | None
    confidence_action: float | None
    action_notes: str | None
    observed_players: tuple[str, ...]
    ball_in_frame: bool | None
    provenance: dict[str, Any]
    error: str | None = None

    @property
    def action_family(self) -> str:
        """Return the deterministic coarse action family."""
        return derive_action_family(self.action)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable V2 record."""
        return {
            "file": self.file,
            "sport": self.sport,
            "status": self.status,
            "action": self.action,
            "confidence_action": self.confidence_action,
            "action_notes": self.action_notes,
            "observed_players": list(self.observed_players),
            "ball_in_frame": self.ball_in_frame,
            "provenance": self.provenance,
            **({"error": self.error} if self.error is not None else {}),
        }


def derive_action_family(action: str | None) -> str:
    """
    Derive the V2 action family without model input.

    Returns:
        The family label, or ``unknown`` when action is absent.

    Raises:
        SportsTagError: If an unknown action reaches derivation.
    """
    if action is None:
        return "unknown"
    try:
        return ACTION_FAMILIES[action]
    except KeyError as error:
        raise SportsTagError(f"unsupported action: {action!r}") from error


def normalize_player(value: Any) -> str:
    """
    Normalize one readable one- or two-digit jersey number.

    Returns:
        A zero-padded jersey identifier.

    Raises:
        SportsTagError: If the value is not a one- or two-digit identifier.
    """
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise SportsTagError(f"invalid observed player: {value!r}")
    text = str(value).strip()
    if not text.isdigit() or not 1 <= int(text) <= 99:
        raise SportsTagError(f"invalid observed player: {value!r}")
    return f"{int(text):02d}"


def validate_record(value: Any) -> SportsTagRecord:  # noqa: C901
    """
    Validate and normalize a strict V2 input record.

    Returns:
        A normalized V2 record.

    Raises:
        SportsTagError: If required fields, types, or status invariants are invalid.
    """
    if not isinstance(value, dict):
        raise SportsTagError("V2 record must be an object")
    unknown = sorted(set(value) - V2_FIELDS)
    if unknown:
        raise SportsTagError(f"unhandled V2 field(s): {', '.join(unknown)}")
    missing = sorted(V2_FIELDS - {"error"} - set(value))
    if missing:
        raise SportsTagError(f"missing V2 field(s): {', '.join(missing)}")
    file = value["file"]
    sport = value["sport"]
    status = value["status"]
    action = value["action"]
    confidence = value["confidence_action"]
    notes = value["action_notes"]
    players = value["observed_players"]
    ball = value["ball_in_frame"]
    provenance = value["provenance"]
    error = value.get("error")
    if not isinstance(file, str) or not file.strip():
        raise SportsTagError("file must be a nonempty string")
    if sport not in SUPPORTED_SPORTS:
        raise SportsTagError(f"unsupported sport: {sport!r}")
    if status not in VALID_STATUSES:
        raise SportsTagError(f"invalid status: {status!r}")
    if status == "error":
        if action is not None or confidence is not None:
            raise SportsTagError("error record must not contain an action or confidence")
        if players != []:
            raise SportsTagError("error record must not contain observed players")
        if not isinstance(error, str) or not error.strip():
            raise SportsTagError("error record must provide an error message")
    elif error is not None:
        raise SportsTagError("non-error record must not provide error")
    if status == "ok":
        if action not in VALID_ACTIONS:
            raise SportsTagError(f"ok record has invalid action: {action!r}")
        if not _valid_confidence(confidence) or confidence < 0.7:
            raise SportsTagError("ok record action confidence must be at least 0.7")
    else:
        if action is not None or confidence is not None:
            raise SportsTagError(f"{status} record must have null action and confidence")
    if notes is not None and not isinstance(notes, str):
        raise SportsTagError("action_notes must be a string or null")
    if ball is not None and not isinstance(ball, bool):
        raise SportsTagError("ball_in_frame must be a boolean or null")
    if not isinstance(players, list):
        raise SportsTagError("observed_players must be an array")
    normalized_players = tuple(dict.fromkeys(normalize_player(item) for item in players))
    if not isinstance(provenance, dict) or not provenance:
        raise SportsTagError("provenance must be a nonempty object")
    return SportsTagRecord(
        file=file.strip(),
        sport=str(sport),
        status=str(status),
        action=action,
        confidence_action=float(confidence) if confidence is not None else None,
        action_notes=notes.strip() if isinstance(notes, str) and notes.strip() else None,
        observed_players=normalized_players,
        ball_in_frame=ball,
        provenance=provenance,
        error=error,
    )


def _valid_confidence(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1


def migrate_v1_record(
    record: dict[str, Any], sport: str, provenance: dict[str, Any]
) -> SportsTagRecord:
    """
    Convert one historical V1 record into V2 exactly once.

    Returns:
        A validated V2 migration record.

    Raises:
        SportsTagError: If required V1 fields are invalid.
    """
    expected = {
        "file",
        "action",
        "action_notes",
        "primary_player",
        "involved_players",
        "observed_players",
        "ball_in_frame",
        "confidence_action",
        "confidence_primary_player",
    }
    unknown = sorted(set(record) - expected)
    if unknown:
        raise SportsTagError(f"unhandled V1 migration field(s): {', '.join(unknown)}")
    required = expected - {"action_notes"}
    missing = sorted(required - set(record))
    if missing:
        raise SportsTagError(f"missing V1 migration field(s): {', '.join(missing)}")
    action = record["action"]
    confidence = record["confidence_action"]
    if action not in VALID_ACTIONS or not _valid_confidence(confidence):
        status = "error"
        error = "V1 action/confidence is invalid"
    else:
        status = "ok" if confidence >= 0.7 else "abstained"
        error = None
    migrated = {
        "file": record["file"],
        "sport": sport,
        "status": status,
        "action": action if status == "ok" else None,
        "confidence_action": confidence if status == "ok" else None,
        "action_notes": record.get("action_notes"),
        "observed_players": record["observed_players"],
        "ball_in_frame": record["ball_in_frame"],
        "provenance": {
            **provenance,
            "source": "v1-migration",
            "v1_audit": {
                "primary_player": record["primary_player"],
                "involved_players": record["involved_players"],
                "confidence_primary_player": record["confidence_primary_player"],
                "confidence_action": record["confidence_action"],
            },
        },
        **({"error": error} if error is not None else {}),
    }
    return validate_record(migrated)
