"""Exercise crop selection and abstention without loading weights."""

import importlib.util
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

module_path = Path(__file__).with_name("run.py")
module_spec = importlib.util.spec_from_file_location("player_vlm_run", module_path)
assert module_spec is not None and module_spec.loader is not None
player_vlm_run = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(player_vlm_run)
inspect_image = player_vlm_run.inspect_image
parse = player_vlm_run.parse
parse_scene = player_vlm_run.parse_scene
scene_tiles = player_vlm_run.scene_tiles


def _reply(**overrides):
    return json.dumps({
        "jersey": [{"text": "07", "score": 0.9}],
        "region": "back",
        "color": "white",
        "teams": [{"team": "home", "score": 0.8}],
        "role": "libero",
        "evidence": "Two dark digits on white back",
        **overrides,
    })


class PlayerReaderTests(unittest.TestCase):
    """Test normalization, identity abstention, and error reporting."""

    def test_explicit_legibility_and_libero_gate(self):
        """Retain leading zeroes, but only corroborated team and libero claims."""
        jerseys, teams, role, evidence = parse(_reply(), {})
        assert jerseys == [{"text": "07", "score": 0.9}]
        assert not teams and role == "unknown" and evidence["model_role_claim"] == "libero"
        hints = {"home": {"libero_colors": ["White"]}}
        assert parse(_reply(), hints)[1:3] == ([{"team": "home", "score": 0.8}], "libero")
        hints["away"] = {"colors": ["white"]}
        assert parse(_reply(), hints)[2] == "unknown"
        assert not parse(_reply(region="unknown"), hints)[0]
        assert not parse(_reply(role="non_player"), hints)[0]

    def test_invalid_transcription_is_not_coerced(self):
        """Reject guesses outside the exact-digit contract."""
        for value in ("7?", "ABC", "123", "７", 7):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse(_reply(jersey=[{"text": value, "score": 0.9}]), {})

    def test_scene_prompt_preserves_whole_frame_read_without_box(self):
        """Keep all scene-level jersey reads without inventing detections."""
        players = parse_scene(
            json.dumps(
                {
                    "players": [
                        {
                            "text": "12",
                            "region": "back",
                            "role": "player",
                            "evidence": "visible from across the court",
                        },
                        {
                            "text": "5",
                            "region": "front",
                            "role": "player",
                            "evidence": "front number is clear",
                        },
                    ]
                }
            )
        )

        assert [player["jersey_candidates"][0]["text"] for player in players] == ["12", "5"]
        assert all(player["bbox_norm"] is None for player in players)

    def test_scene_tiles_overlap_left_and_right(self):
        """Cover small players with two magnified overlapping court tiles."""
        left, right = scene_tiles(Image.new("RGB", (100, 50)))

        assert left[0] == "left" and left[1].size == (56, 50)
        assert right[0] == "right" and right[1].size == (56, 50)

    def test_crop_budget_and_raw_error(self):
        """Keep valid detections and malformed output without assigning identity."""
        detections = SimpleNamespace(
            xyxy=[(10, 10, 100, 100), (-10, 0, 250, 280), (10, 10, 300, 300)],
            confidence=[0.99, 0.9, 0.99],
            class_id=[1, 1, 37],
        )
        detector = SimpleNamespace(predict=lambda *a, **k: detections)
        status, players, error = inspect_image(
            Image.new("RGB", (300, 300)), detector, lambda *a: "{broken", {}, 1
        )
        assert status == "error" and error
        assert len(players) == 2 and players[0]["bbox_norm"][0] == 0
        assert players[0]["evidence"]["raw_output"] == "{broken"
        assert players[1]["evidence"]["ocr_status"] == "crop_budget"
        assert all(p["identity_id"] is None for p in players)
