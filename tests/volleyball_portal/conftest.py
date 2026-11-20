"""Shared fixtures for the volleyball portal tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image


@pytest.fixture
def portal_root(tmp_path: Path) -> Path:
    """
    Create a two-sample POC with valid, partial, error, and malformed results.

    Returns:
        Root directory for the isolated POC fixture.
    """
    dataset = tmp_path / "dataset"
    previews = dataset / "previews"
    results = tmp_path / "results"
    previews.mkdir(parents=True)
    results.mkdir()
    for sample_id in ("vb-001", "vb-002"):
        Image.new("RGB", (80, 50), color="navy").save(previews / f"{sample_id}.jpg")
    manifest = {
        "schema": "volleyball-poc-dataset/1.0",
        "images": [
            {
                "id": "vb-001",
                "preview_path": "previews/vb-001.jpg",
                "raw_path": "/archive/vb-001.CR3",
                "luna": {
                    "action": "attack",
                    "primary_player": 7,
                    "involved_players": [],
                    "observed_players": [7],
                    "ball_in_frame": True,
                    "confidence_action": 0.9,
                    "confidence_primary_player": 0.8,
                },
            },
            {
                "id": "vb-002",
                "preview_path": "previews/vb-002.jpg",
                "raw_path": "/archive/vb-002.CR3",
                "luna": {"action": "pass"},
            },
        ],
    }
    (dataset / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    records = [
        {
            "sample_id": "vb-001",
            "model_id": "action_yolo",
            "track": "action",
            "status": "ok",
            "predictions": [{"label": "attack", "score": 0.91, "bbox_norm": [0.1, 0.2, 0.8, 0.9]}],
            "players": [],
        },
        {
            "sample_id": "vb-001",
            "model_id": "action_siglip",
            "track": "action",
            "status": "ok",
            "predictions": [{"label": "block", "score": 0.55}],
            "players": [],
        },
        {
            "sample_id": "vb-001",
            "model_id": "player_parseq",
            "track": "player",
            "status": "ok",
            "predictions": [],
            "players": [
                {
                    "bbox_norm": [0.2, 0.1, 0.7, 0.95],
                    "jersey_candidates": [{"text": "7", "score": 0.82}],
                    "team_candidates": [{"team": "home", "score": 0.7}],
                    "role": "libero",
                    "identity_id": "home-7",
                    "identity_score": 0.8,
                }
            ],
        },
        {
            "sample_id": "vb-002",
            "model_id": "player_vlm",
            "track": "player",
            "status": "error",
            "error": "model unavailable",
        },
        {
            "sample_id": "not-in-manifest",
            "model_id": "action_vlm",
            "track": "action",
            "predictions": [],
        },
    ]
    jsonl = "\n".join(json.dumps(record) for record in records) + "\n{bad json\n"
    (results / "arbitrary-run.jsonl").write_text(jsonl, encoding="utf-8")
    return tmp_path
