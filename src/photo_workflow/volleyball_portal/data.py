"""Defensive loading, review persistence, and metrics for the volleyball portal."""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from photo_workflow.sports_tagging.qwen import load_oriented_preview
from photo_workflow.sports_tagging.schema import validate_record
from photo_workflow.sports_tagging.xmp import apply_record, finish_batch

ACTION_VALUES = (
    "serve",
    "pass",
    "set",
    "attack",
    "dig",
    "block",
    "tip",
    "reset",
    "celebration",
    "huddle",
    "crowd",
)


@dataclass(frozen=True)
class LoadIssue:
    """A non-fatal issue encountered while loading candidate output."""

    source: str
    message: str


@dataclass(frozen=True)
class Sample:
    """One manifest sample and its Luna comparison baseline."""

    sample_id: str
    preview_path: Path
    raw_path: Path
    luna: dict[str, Any]
    orientation: int = 1
    model_input_oriented: bool = True


@dataclass(frozen=True)
class CandidateResult:
    """One normalized candidate result."""

    sample_id: str
    model_id: str
    track: str
    status: str
    predictions: tuple[dict[str, Any], ...]
    players: tuple[dict[str, Any], ...]
    extras: dict[str, Any]
    error: str | None
    source: str

    @property
    def top_action(self) -> dict[str, Any] | None:
        """Highest-scoring action prediction, preserving source order on ties."""
        candidates = [prediction for prediction in self.predictions if prediction.get("label")]
        if not candidates:
            return None
        return max(candidates, key=lambda item: _number(item.get("score"), -1.0))


@dataclass
class PortalData:
    """Loaded portal state for one POC directory."""

    root: Path
    samples: list[Sample]
    results: dict[str, dict[str, CandidateResult]]
    reviews: dict[str, dict[str, Any]]
    issues: list[LoadIssue]
    manifest_path: Path
    results_dir: Path
    reviews_path: Path
    asset_root: Path
    v2_run_manifest: Path | None = None
    v2_records: dict[str, dict[str, Any]] = field(default_factory=dict)
    v2_preview_dir: Path | None = None

    @classmethod
    def load(cls, root: Path, asset_root: Path | None = None) -> PortalData:
        """
        Load the manifest, arbitrary JSONL results, and latest human review events.

        Returns:
            Loaded portal state.

        Raises:
            ValueError: If required manifest fields have invalid types.
        """
        root = root.resolve()
        resolved_asset_root = (
            _resolve_asset_root(asset_root) if asset_root else _discover_asset_root(root)
        )
        manifest_path = root / "dataset" / "manifest.json"
        results_dir = root / "results"
        reviews_path = root / "dataset" / "reviews.jsonl"
        manifest = _read_json_object(manifest_path)
        images = manifest.get("images")
        if not isinstance(images, list):
            raise ValueError("manifest 'images' must be an array")
        samples = [
            _parse_sample(root, resolved_asset_root, item, index)
            for index, item in enumerate(images)
        ]
        sample_ids = {sample.sample_id for sample in samples}
        results, issues = _load_results(results_dir, sample_ids)
        reviews, review_issues = _load_reviews(reviews_path, sample_ids)
        issues.extend(review_issues)
        return cls(
            root=root,
            samples=samples,
            results=results,
            reviews=reviews,
            issues=issues,
            manifest_path=manifest_path,
            results_dir=results_dir,
            reviews_path=reviews_path,
            asset_root=resolved_asset_root,
        )

    @classmethod
    def load_v2_run(cls, manifest_path: Path) -> PortalData:
        """
        Load one completed local V2 run for optional human correction.

        Returns:
            Portal data backed by the V2 run manifest and generated upright previews.

        Raises:
            ValueError: If the run schema or a V2 record is invalid.
        """
        manifest_path = manifest_path.resolve()
        manifest = _read_json_object(manifest_path)
        if manifest.get("schema") != "photo-action-tagging-v2-run/1.0":
            raise ValueError("expected a photo-action-tagging-v2-run manifest")
        raw_records = manifest.get("records")
        if not isinstance(raw_records, list):
            raise ValueError("V2 run records must be an array")
        if not manifest.get("completed"):
            raise ValueError("V2 run is incomplete or failed; it cannot be reviewed/applied")
        preview_dir = manifest_path.parent / "review-previews"
        preview_dir.mkdir(parents=True, exist_ok=True)
        samples = []
        results: dict[str, dict[str, CandidateResult]] = defaultdict(dict)
        v2_records: dict[str, dict[str, Any]] = {}
        for index, raw_record in enumerate(raw_records, start=1):
            record = validate_record(raw_record)
            raw_path = Path(record.provenance.get("input_path", ""))
            if not raw_path.is_file():
                raise ValueError(f"V2 record {index} has a missing input_path")
            preview_path = preview_dir / f"{index:04d}-{raw_path.stem}.jpg"
            if not preview_path.is_file():
                preview_path.write_bytes(load_oriented_preview(raw_path))
            sample_id = record.file
            sample = Sample(
                sample_id=sample_id,
                preview_path=preview_path,
                raw_path=raw_path,
                luna={},
                orientation=1,
                model_input_oriented=True,
            )
            samples.append(sample)
            predictions = ()
            if record.action is not None:
                predictions = (
                    {
                        "label": record.action,
                        "score": record.confidence_action or 0.0,
                        "bbox_norm": None,
                    },
                )
            action_result = CandidateResult(
                sample_id,
                "Qwen V2",
                "action",
                record.status,
                predictions,
                (),
                record.provenance,
                record.error,
                manifest_path.name,
            )
            player_result = CandidateResult(
                sample_id,
                "Qwen V2",
                "player",
                "ok" if record.observed_players else "abstained",
                (),
                tuple(
                    {
                        "bbox_norm": None,
                        "jersey_candidates": [{"text": number}],
                        "team_candidates": [],
                        "role": "player",
                        "identity_id": None,
                        "identity_score": None,
                        "evidence": {"source": "v2"},
                    }
                    for number in record.observed_players
                ),
                record.provenance,
                None,
                manifest_path.name,
            )
            results[sample_id]["Qwen V2 · action"] = action_result
            results[sample_id]["Qwen V2 · player"] = player_result
            v2_records[sample_id] = record.as_dict()
        reviews_path = manifest_path.parent / "reviews.jsonl"
        reviews, review_issues = _load_reviews(
            reviews_path, {sample.sample_id for sample in samples}
        )
        return cls(
            root=manifest_path.parent,
            samples=samples,
            results=dict(results),
            reviews=reviews,
            issues=review_issues,
            manifest_path=manifest_path,
            results_dir=manifest_path.parent,
            reviews_path=reviews_path,
            asset_root=manifest_path.parent,
            v2_run_manifest=manifest_path,
            v2_records=v2_records,
            v2_preview_dir=preview_dir,
        )

    @property
    def model_ids(self) -> tuple[str, ...]:
        """All discovered candidate model/track IDs in stable order."""
        return tuple(
            sorted({
                model_id for sample_results in self.results.values() for model_id in sample_results
            })
        )

    def sample_result(self, sample_id: str, model_id: str) -> CandidateResult | None:
        """
        Return a candidate result for one sample, if available.

        Returns:
            The matching result, or ``None`` when it has not been produced.
        """
        return self.results.get(sample_id, {}).get(model_id)

    def append_review(self, sample_id: str, selections: dict[str, Any]) -> dict[str, Any]:
        """
        Append one review event durably, making it the current review for the sample.

        Returns:
            The complete review event.

        Raises:
            ValueError: If the sample is absent from the loaded manifest.
        """
        if sample_id not in {sample.sample_id for sample in self.samples}:
            raise ValueError(f"unknown sample_id: {sample_id}")
        event = {
            "schema": "volleyball-poc-review/1.0",
            "sample_id": sample_id,
            "reviewed_at": datetime.now(UTC).isoformat(),
            **selections,
        }
        line = json.dumps(event, ensure_ascii=True, sort_keys=True) + "\n"
        self.reviews_path.parent.mkdir(parents=True, exist_ok=True)
        with self.reviews_path.open("a", encoding="utf-8") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
        self.reviews[sample_id] = event
        return event

    def apply_v2_reviews(self) -> int:
        """
        Apply all current human overrides to V2 sidecars.

        Returns:
            Number of reviewed images written.

        Raises:
            ValueError: If this is not V2-run portal data.
        """
        if self.v2_run_manifest is None or not self.v2_records:
            raise ValueError("this portal is not loaded from a V2 run")
        backup_dir = self.v2_run_manifest.parent / "review-xmp-originals"
        applied = 0
        for sample in self.samples:
            review = self.reviews.get(sample.sample_id)
            if review is None:
                continue
            current = dict(self.v2_records[sample.sample_id])
            action = review.get("action", current.get("action"))
            notes = review.get("action_notes", current.get("action_notes"))
            observed_players = review.get(
                "observed_players",
                current.get("observed_players", []),
            )
            ball_in_frame = review.get("ball_in_frame", current.get("ball_in_frame"))
            current.update(
                {
                    "status": "ok" if action else "abstained",
                    "action": action,
                    "confidence_action": (
                        current.get("confidence_action")
                        if action == current.get("action")
                        else 1.0
                    )
                    if action
                    else None,
                    "action_notes": notes,
                    "observed_players": observed_players,
                    "ball_in_frame": ball_in_frame,
                }
            )
            provenance = dict(current["provenance"])
            provenance["human_override"] = {
                "reviewed_at": review.get("reviewed_at"),
                "notes": review.get("notes"),
            }
            current["provenance"] = provenance
            record = validate_record(current)
            apply_record(sample.raw_path.with_suffix(".xmp"), record, backup_dir)
            self.v2_records[sample.sample_id] = record.as_dict()
            applied += 1
        manifest = _read_json_object(self.v2_run_manifest)
        manifest["records"] = [
            self.v2_records[sample.sample_id] for sample in self.samples
        ]
        manifest["reviews_applied"] = datetime.now(UTC).isoformat()
        self.v2_run_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
        finish_batch(backup_dir)
        return applied

    def filtered_samples(self, mode: str) -> list[Sample]:
        """
        Filter samples by review and candidate disagreement criteria.

        Returns:
            Samples matching the requested filter.

        Raises:
            ValueError: If the filter name is unknown.
        """
        if mode == "all":
            return self.samples
        predicates = {
            "disagreement": self.has_model_disagreement,
            "low-confidence": self.has_low_confidence,
            "unreviewed": lambda sample_id: sample_id not in self.reviews,
        }
        predicate = predicates.get(mode)
        if predicate is None:
            raise ValueError(f"unknown filter mode: {mode}")
        return [sample for sample in self.samples if predicate(sample.sample_id)]

    def has_model_disagreement(self, sample_id: str) -> bool:
        """Return whether available candidate models disagree on action or player."""
        action_labels: set[str] = set()
        player_labels: set[str] = set()
        for result in self.results.get(sample_id, {}).values():
            top = result.top_action
            if top is not None:
                action_labels.add(str(top["label"]))
            if result.players:
                player_labels.update(_player_labels(result.players))
        return len(action_labels) > 1 or len(player_labels) > 1

    def has_low_confidence(self, sample_id: str, threshold: float = 0.6) -> bool:
        """Return whether any candidate output falls below the confidence threshold."""
        for result in self.results.get(sample_id, {}).values():
            top = result.top_action
            if top is not None and _number(top.get("score"), 0.0) < threshold:
                return True
            for player in result.players:
                confidence = _player_confidence(player)
                if confidence is not None and confidence < threshold:
                    return True
        return False

    def summary(self) -> dict[str, Any]:
        """
        Calculate disagreement and human-reviewed agreement/confusion summaries.

        Returns:
            A JSON-serializable summary.
        """
        reviewed = [sample for sample in self.samples if sample.sample_id in self.reviews]
        models: dict[str, dict[str, Any]] = {}
        for model_id in self.model_ids:
            stats = self._model_stats(model_id, reviewed)
            models[model_id] = stats
        return {
            "sample_count": len(self.samples),
            "reviewed_count": len(reviewed),
            "unreviewed_count": len(self.samples) - len(reviewed),
            "disagreement_count": sum(
                self.has_model_disagreement(sample.sample_id) for sample in self.samples
            ),
            "low_confidence_count": sum(
                self.has_low_confidence(sample.sample_id) for sample in self.samples
            ),
            "models": models,
            "luna_comparison_baseline": self._luna_stats(reviewed),
            "issues": [{"source": item.source, "message": item.message} for item in self.issues],
        }

    def _model_stats(self, model_id: str, reviewed: list[Sample]) -> dict[str, Any]:
        action_confusion: Counter[tuple[str, str]] = Counter()
        player_confusion: Counter[tuple[str, str]] = Counter()
        action_compared = action_correct = 0
        player_compared = player_correct = 0
        player_set_compared = player_set_exact = 0
        predicted_player_total = human_player_total = player_true_positive = 0
        for sample in reviewed:
            result = self.sample_result(sample.sample_id, model_id)
            review = self.reviews[sample.sample_id]
            if result is None:
                continue
            if result.top_action is not None and review.get("action"):
                predicted = str(result.top_action["label"])
                human = str(review["action"])
                action_compared += 1
                action_correct += predicted == human
                action_confusion[(predicted, human)] += 1
            if result.players and review.get("primary_player") not in (None, ""):
                predicted = _primary_player_label(result.players[0])
                human = str(review["primary_player"])
                player_compared += 1
                player_correct += predicted == human
                player_confusion[(predicted, human)] += 1
            if result.track == "player":
                predicted_numbers = set(_player_labels(result.players))
                human_numbers = {
                    str(value)
                    for value in review.get("observed_players", [])
                    if value not in (None, "")
                }
                player_set_compared += 1
                player_set_exact += predicted_numbers == human_numbers
                predicted_player_total += len(predicted_numbers)
                human_player_total += len(human_numbers)
                player_true_positive += len(predicted_numbers & human_numbers)
        return {
            "action_compared": action_compared,
            "action_correct": action_correct,
            "action_agreement": _ratio(action_correct, action_compared),
            "action_confusion": _serialize_confusion(action_confusion),
            "primary_player_compared": player_compared,
            "primary_player_correct": player_correct,
            "primary_player_agreement": _ratio(player_correct, player_compared),
            "primary_player_confusion": _serialize_confusion(player_confusion),
            "player_set_compared": player_set_compared,
            "player_set_exact": player_set_exact,
            "player_set_exact_agreement": _ratio(player_set_exact, player_set_compared),
            "player_set_predicted": predicted_player_total,
            "player_set_human": human_player_total,
            "player_set_true_positive": player_true_positive,
            "player_set_precision": _ratio(player_true_positive, predicted_player_total),
            "player_set_recall": _ratio(player_true_positive, human_player_total),
        }

    def _luna_stats(self, reviewed: list[Sample]) -> dict[str, Any]:
        confusion: Counter[tuple[str, str]] = Counter()
        compared = correct = 0
        for sample in reviewed:
            human = self.reviews[sample.sample_id].get("action")
            luna = sample.luna.get("action")
            if not human or not luna:
                continue
            compared += 1
            correct += str(luna) == str(human)
            confusion[(str(luna), str(human))] += 1
        return {
            "label": "Luna (comparison baseline only; not ground truth)",
            "action_compared": compared,
            "action_correct": correct,
            "action_agreement": _ratio(correct, compared),
            "action_confusion": _serialize_confusion(confusion),
        }


def _parse_sample(root: Path, asset_root: Path, value: Any, index: int) -> Sample:
    if not isinstance(value, dict):
        raise ValueError(f"manifest image {index} must be an object")
    sample_id = str(value.get("id") or f"missing-{index + 1}")
    luna = value.get("luna") if isinstance(value.get("luna"), dict) else {}
    preview = _path_from_manifest(asset_root, value.get("preview_path"))
    raw = _path_from_manifest(root / "dataset", value.get("raw_path"))
    return Sample(
        sample_id=sample_id,
        preview_path=preview,
        raw_path=raw,
        luna=luna,
        orientation=int(value.get("orientation", 1)),
        model_input_oriented=bool(value.get("model_input_oriented", False)),
    )


def _path_from_manifest(root: Path, value: Any) -> Path:
    if not isinstance(value, str) or not value:
        return Path()
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    return path


def _resolve_asset_root(root: Path) -> Path:
    root = root.resolve()
    return root if root.name == "dataset" else root / "dataset"


def _discover_asset_root(root: Path) -> Path:
    local_dataset = root / "dataset"
    if any((local_dataset / "previews").glob("*.jpg")):
        return local_dataset
    worktrees = root.parents[2] if len(root.parents) > 2 else None
    if worktrees is None or root.parent.name != "poc" or worktrees.name != "photo-workflow":
        return local_dataset
    candidates = [
        candidate
        for candidate in worktrees.glob("*/poc/volleyball/dataset")
        if candidate != local_dataset
    ]
    if not candidates:
        return local_dataset
    return max(candidates, key=lambda candidate: len(list((candidate / "previews").glob("*.jpg"))))


def _load_results(
    results_dir: Path, sample_ids: set[str]
) -> tuple[dict[str, dict[str, CandidateResult]], list[LoadIssue]]:
    results: dict[str, dict[str, CandidateResult]] = defaultdict(dict)
    issues: list[LoadIssue] = []
    if not results_dir.exists():
        return dict(results), issues
    for path in sorted(results_dir.glob("*.jsonl")):
        for line_number, value, parse_error in _iter_jsonl(path):
            source = f"{path.name}:{line_number}"
            if parse_error:
                issues.append(LoadIssue(source, parse_error))
                continue
            result = _parse_result(value, path.name, source)
            if result is None:
                issues.append(LoadIssue(source, "expected a JSON object"))
                continue
            if result.sample_id not in sample_ids:
                issues.append(LoadIssue(source, f"unknown sample_id {result.sample_id!r}"))
                continue
            results[result.sample_id][_result_id(result)] = result
    tracks_by_model: dict[str, set[str]] = defaultdict(set)
    for sample_results in results.values():
        for result in sample_results.values():
            tracks_by_model[result.model_id].add(result.track)
    normalized = {
        sample_id: {
            (
                result.model_id
                if len(tracks_by_model[result.model_id]) == 1
                else _result_id(result)
            ): result
            for result in sample_results.values()
        }
        for sample_id, sample_results in results.items()
    }
    return normalized, issues


def _parse_result(value: Any, filename: str, source: str) -> CandidateResult | None:
    if not isinstance(value, dict):
        return None
    predictions = value.get("predictions")
    players = value.get("players")
    normalized_predictions = (
        tuple(item for item in predictions if isinstance(item, dict))
        if isinstance(predictions, list)
        else ()
    )
    normalized_players = (
        tuple(item for item in players if isinstance(item, dict))
        if isinstance(players, list)
        else ()
    )
    model_id = str(value.get("model_id") or Path(filename).stem)
    track = str(value.get("track") or ("player" if normalized_players else "action"))
    status = str(value.get("status") or "ok")
    error = value.get("error")
    extras = value.get("extras") if isinstance(value.get("extras"), dict) else {}
    return CandidateResult(
        sample_id=str(value.get("sample_id") or ""),
        model_id=model_id,
        track=track,
        status=status,
        predictions=normalized_predictions,
        players=normalized_players,
        extras=extras,
        error=str(error) if error is not None else None,
        source=source,
    )


def _result_id(result: CandidateResult) -> str:
    """Return a stable portal key that preserves both tracks from one model."""
    return f"{result.model_id} · {result.track}"


def _load_reviews(
    path: Path, sample_ids: set[str]
) -> tuple[dict[str, dict[str, Any]], list[LoadIssue]]:
    reviews: dict[str, dict[str, Any]] = {}
    issues: list[LoadIssue] = []
    if not path.exists():
        return reviews, issues
    for line_number, value, parse_error in _iter_jsonl(path):
        source = f"{path.name}:{line_number}"
        if parse_error:
            issues.append(LoadIssue(source, parse_error))
        elif not isinstance(value, dict):
            issues.append(LoadIssue(source, "expected a JSON object"))
        elif value.get("sample_id") not in sample_ids:
            issues.append(LoadIssue(source, f"unknown sample_id {value.get('sample_id')!r}"))
        else:
            reviews[str(value["sample_id"])] = value
    return reviews, issues


def _iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                yield line_number, json.loads(line), None
            except json.JSONDecodeError as error:
                yield line_number, None, f"invalid JSON: {error.msg}"


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as stream:
            value = json.load(stream)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"missing manifest: {path}") from error
    if not isinstance(value, dict):
        raise ValueError("manifest root must be an object")
    return value


def _number(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _primary_player_label(player: dict[str, Any]) -> str:
    candidates = player.get("jersey_candidates")
    if isinstance(candidates, list) and candidates:
        valid = [item for item in candidates if isinstance(item, dict) and item.get("text")]
        if valid:
            best = max(valid, key=lambda item: _number(item.get("score"), -1.0))
            return str(best["text"])
    for key in ("identity_id", "jersey_number", "number"):
        if player.get(key) not in (None, ""):
            return str(player[key])
    return "abstained"


def _player_labels(players: tuple[dict[str, Any], ...]) -> tuple[str, ...]:
    """
    Extract the highest-confidence readable number from every player.

    Returns:
        Unique, numerically sorted jersey strings.
    """
    values = {
        text
        for player in players
        if (text := _primary_player_label(player)) != "abstained"
    }
    return tuple(
        sorted(values, key=lambda value: (int(value) if value.isdigit() else 10_000, value))
    )


def _player_confidence(player: dict[str, Any]) -> float | None:
    candidates = player.get("jersey_candidates")
    scores: list[float] = []
    if isinstance(candidates, list):
        scores.extend(
            _number(item.get("score"), 0.0)
            for item in candidates
            if isinstance(item, dict) and item.get("score") is not None
        )
    for key in ("identity_score", "detector_confidence"):
        if player.get(key) is not None:
            scores.append(_number(player[key], 0.0))
    return max(scores) if scores else None


def _serialize_confusion(confusion: Counter[tuple[str, str]]) -> list[dict[str, Any]]:
    return [
        {"predicted": predicted, "human": human, "count": count}
        for (predicted, human), count in sorted(confusion.items())
    ]
