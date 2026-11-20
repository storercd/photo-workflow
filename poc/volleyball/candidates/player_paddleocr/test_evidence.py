import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from evidence import jersey_candidates, link_identities, parse_config, team_candidates
from run import read_preview


class EvidenceTests(unittest.TestCase):
    def test_preview_reader_rejects_mismatched_bytes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "preview.jpg").write_bytes(b"unexpected JPEG")
            sample = {"id": "vb-001", "preview_path": "preview.jpg",
                      "preview_sha256": hashlib.sha256(b"expected JPEG").hexdigest()}
            with self.assertRaisesRegex(ValueError, "preview checksum mismatch"):
                read_preview(root, sample)

    def test_digits_are_not_extracted_from_longer_or_mixed_text(self):
        reads = [{"text": t, "score": .99} for t in ("123", "B7", "７", "6 7")]
        self.assertEqual(jersey_candidates(reads), ([], "low_or_no_digit_score"))
        reads += [{"text": "07", "score": .96}, {"text": "7", "score": .90}]
        self.assertEqual(jersey_candidates(reads), ([{"text": "7", "score": .96}], None))
        self.assertEqual(jersey_candidates(reads + [{"text": "17", "score": .91}]), ([], "ambiguous_digits"))

    def test_libero_color_can_win_but_competing_teams_trigger_abstention(self):
        teams = parse_config({"games": {"game": {
            "home": {"ordinary_colors": ["#0000FF"], "libero_colors": ["#FFFF00"]},
            "away": {"ordinary_colors": ["#FF0000"]},
        }}})["game"]
        yellow = np.full((40, 35, 3), (0, 255, 255), np.uint8)
        accepted, role, _ = team_candidates(yellow, teams)
        self.assertEqual((accepted[0]["team"], role), ("home", "libero"))
        teams["away"][0]["player"] = teams["home"][0]["libero"]
        self.assertEqual(team_candidates(yellow, teams)[:2], ([], None))

    def test_appearance_can_only_link_to_unique_same_game_roster_anchor(self):
        games = {"game": {"home": ({}, {"7", "9"})}, "other": {"home": ({}, {"7", "9"})}}

        def player(jersey=None):
            return {"jersey_candidates": [{"text": jersey, "score": .95}] if jersey else [],
                    "team_candidates": [{"team": "home", "score": .9}], "role": "player",
                    "identity_id": None, "identity_score": None,
                    "evidence": {"ocr": {"abstained": None if jersey else "low_or_no_digit_score"}}}

        def frame(sample, *players, game="game"):
            return {"sample_id": sample, "extras": {"game_id": game}, "players": players}

        rows = [frame("a", player("7")), frame("b", player("7")), frame("c", player("9")),
                frame("d", player()), frame("e", player(), game="other"),
                frame("f", player("7"), player("7")), frame("g", player("8"))]
        vectors = {(s, 0): np.array([1., 0.]) for s in "abcde"}
        vectors["c", 0] = np.array([0., 1.])
        link_identities(rows, vectors, games)
        linked = rows[3]["players"][0]
        self.assertEqual(linked["identity_id"], "game/home:7")
        self.assertLess(linked["identity_score"], rows[0]["players"][0]["identity_score"])
        self.assertTrue(all(p["identity_id"] is None for r in rows[4:] for p in r["players"]))


if __name__ == "__main__":
    unittest.main()
