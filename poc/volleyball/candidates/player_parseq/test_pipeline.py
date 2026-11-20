import json

import numpy as np
import pytest
from PIL import Image

from pipeline import identity, legibility, link_appearances, load_config, team_evidence, torso_box


def test_pose_and_fallback_crops():
    box = [0, 0, 100, 200]
    points = {5: (25, 30, .9), 6: (75, 30, .9), 11: (30, 100, .9), 12: (70, 100, .9)}
    assert torso_box(box, points) == ([19, 24, 81, 105], "pose")
    points[12] = (70, 100, .1)
    assert torso_box(box, points)[1] == "box_fallback"


def test_legibility_rejects_tiny_and_uniform_crops():
    assert not legibility(Image.new("RGB", (20, 20), "white"))["passed"]
    assert not legibility(Image.new("RGB", (100, 100), "white"))["passed"]


def test_configured_libero_and_roster_anchor():
    game = {"teams": {"home": {"jersey_colors": ["#0000ff"], "libero_colors": ["#ff0000"],
                                "roster": {"6": "Player"}}}}
    teams, role, _ = team_evidence(Image.new("RGB", (80, 80), "red"), game)
    assert teams[0]["team"] == "home"
    assert role == "libero"
    assert identity("game", teams, [{"text": "6", "score": .95}], game) == ("game:home:6", .95, "Player")
    assert identity("game", teams, [{"text": "6", "score": .89}], game) == (None, None, None)
    assert team_evidence(Image.new("RGB", (80, 80), "red"), None)[:2] == ([], None)


def test_ambiguous_team_colors_abstain():
    game = {"teams": {"a": {"jersey_colors": ["#ff0000"]}, "b": {"jersey_colors": ["#ff0000"]}}}
    teams, role, evidence = team_evidence(Image.new("RGB", (80, 80), "red"), game)
    assert teams == [] and role is None and not evidence["accepted"]


def test_config_rejects_invalid_colors(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"games": {"game": {"teams": {"home": {"libero_colors": ["red"]}}}}}))
    with pytest.raises(ValueError, match="libero_colors"):
        load_config(path)


def test_appearance_links_never_link_same_frame_or_other_games():
    def player(identity_id=None):
        return {"identity_id": identity_id, "team_candidates": [], "evidence": {"appearance_links": []}}

    records = [{"sample_id": "a", "players": [player(), player()]},
               {"sample_id": "b", "players": [player()]},
               {"sample_id": "c", "players": [player()]}]
    vectors = [(0, 0, "g1", np.array([1., 0.])), (0, 1, "g1", np.array([1., 0.])),
               (1, 0, "g1", np.array([.99, .141])), (2, 0, "g2", np.array([1., 0.]))]
    link_appearances(records, vectors)
    assert records[0]["players"][0]["evidence"]["appearance_links"][0]["sample_id"] == "b"
    assert records[2]["players"][0]["evidence"]["appearance_links"] == []
