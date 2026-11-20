"""Jersey, palette, and conservative within-game appearance evidence."""

from collections import Counter, defaultdict
import re

import cv2
import numpy as np

DIGITS = re.compile(r"[0-9]{1,2}")
HEX = re.compile(r"#[a-fA-F0-9]{6}")


def jersey_candidates(reads):
    best = {}
    for read in reads:
        text = read["text"].strip()
        if DIGITS.fullmatch(text):
            number = str(int(text))
            best[number] = max(best.get(number, 0), read["score"])
    ranked = sorted(best.items(), key=lambda p: (-p[1], p[0]))
    if not ranked or ranked[0][1] < 0.82:
        return [], "low_or_no_digit_score"
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < 0.12:
        return [], "ambiguous_digits"
    return [{"text": ranked[0][0], "score": ranked[0][1]}], None


def parse_config(config):
    # Event IDs come from archive directories, not label files or label contents.
    games = {}
    for event, teams in config["games"].items():
        if not isinstance(teams, dict) or len(teams) < 2:
            raise ValueError(f"{event}: provide at least two competing teams")
        games[event] = {}
        for team, hints in teams.items():
            if not team or "/" in team or ":" in team:
                raise ValueError(f"{event}: invalid team ID")
            palettes = {}
            for role, key in (("player", "ordinary_colors"), ("libero", "libero_colors")):
                colors = hints.get(key, [])
                if not isinstance(colors, list) or not all(isinstance(s, str) and HEX.fullmatch(s) for s in colors):
                    raise ValueError(f"{event}/{team}: invalid {key}; expected #RRGGBB list")
                if colors:
                    rgb = np.array([[[int(s[i:i + 2], 16) for i in (1, 3, 5)] for s in colors]], np.float32) / 255
                    palettes[role] = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[0]
            if "player" not in palettes:
                raise ValueError(f"{event}/{team}: ordinary colors are required")
            roster = hints.get("roster", [])
            if not isinstance(roster, list) or not all(type(n) is int and 0 <= n <= 99 for n in roster):
                raise ValueError(f"{event}/{team}: roster must contain integer numbers 0–99")
            games[event][team] = (palettes, {str(n) for n in roster})
    return games


def team_candidates(torso, teams):
    # Central patch and fraction-of-pixels voting are less sensitive to a
    # few background/skin pixels than averaging the person box.
    patch = cv2.resize(torso, (40, 40), interpolation=cv2.INTER_AREA)[6:34, 8:32]
    lab = cv2.cvtColor(patch.astype(np.float32) / 255, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    ranked = []
    for team, (palettes, _) in teams.items():
        for role, palette in palettes.items():
            distances = np.linalg.norm(lab[:, None] - palette, axis=2).min(axis=1)
            ranked.append({"team": team, "role": role, "score": float(np.mean(distances <= 24))})
    ranked.sort(key=lambda c: -c["score"])
    if not ranked or ranked[0]["score"] < 0.45:
        return [], None, ranked
    if len(ranked) > 1 and ranked[0]["score"] - ranked[1]["score"] < 0.18:
        return [], None, ranked
    best = ranked[0]
    return [{"team": best["team"], "score": best["score"]}], best["role"], ranked


def appearance_embedding(torso):
    """Spatial Lab histogram of shirt only; intentionally no face descriptor."""
    lab = cv2.cvtColor(cv2.resize(torso, (48, 48)), cv2.COLOR_BGR2LAB)
    vector = np.concatenate([
        np.sqrt(cv2.calcHist([tile], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3).ravel())
        for band in np.split(lab, 2) for tile in np.split(band, 2, axis=1)
    ])
    return vector / np.linalg.norm(vector)


def link_identities(rows, embeddings, games):
    anchors = defaultdict(list)
    for row in rows:
        event, sample = row["extras"]["game_id"], row["sample_id"]
        proposed = []
        for slot, person in enumerate(row["players"]):
            jersey, team = person["jersey_candidates"], person["team_candidates"]
            if jersey and team and jersey[0]["text"] in games[event][team[0]["team"]][1]:
                number, team_id = jersey[0]["text"], team[0]["team"]
                key = f"{event}/{team_id}:{number}"
                score = min(jersey[0]["score"], team[0]["score"])
                proposed.append((slot, key, team_id, score))
        counts = Counter(key for _, key, _, _ in proposed)
        for slot, key, team, score in proposed:
            person = row["players"][slot]
            if counts[key] != 1:
                person["evidence"]["identity"] = {"abstained": "duplicate_anchor_in_frame"}
                continue
            person.update(identity_id=key, identity_score=score)
            person["evidence"]["identity"] = {"method": "color_ocr_roster_anchor"}
            anchors[event, team, person["role"]].append((sample, slot, key, score))

    for row in rows:
        event, sample = row["extras"]["game_id"], row["sample_id"]
        proposed = []
        for slot, person in enumerate(row["players"]):
            team = person["team_candidates"]
            if not team or person["jersey_candidates"] or (sample, slot) not in embeddings:
                continue
            if person["evidence"]["ocr"]["abstained"] != "low_or_no_digit_score":
                continue
            vector = embeddings[sample, slot]
            matches = defaultdict(list)
            for other_sample, other_slot, key, score in anchors[event, team[0]["team"], person["role"]]:
                if other_sample != sample and (other_sample, other_slot) in embeddings:
                    similarity = float(np.clip(vector @ embeddings[other_sample, other_slot], 0, 1))
                    matches[key].append((similarity, other_sample, other_slot, score))
            # One close-looking shirt is not enough; require two independent
            # anchored photos, plus a competing identity to measure ambiguity.
            ranked = sorted(((max(hits), key, hits) for key, hits in matches.items()), reverse=True)
            if len(ranked) < 2:
                continue
            (similarity, other_sample, other_slot, score), key, hits = ranked[0]
            if len({s for sim, s, _, _ in hits if sim >= 0.94}) < 2 or similarity - ranked[1][0][0] < 0.08:
                continue
            proposed.append((slot, key, min(score, team[0]["score"], similarity) * 0.8, {
                "method": "appearance_to_roster_anchor", "cosine": similarity,
                "next_identity_cosine": ranked[1][0][0], "anchor_sample": other_sample,
                "anchor_player_index": other_slot,
            }))
        counts = Counter(key for _, key, _, _ in proposed)
        used = {p["identity_id"] for p in row["players"] if p["identity_id"]}
        for slot, key, score, evidence in proposed:
            if counts[key] == 1 and key not in used:
                row["players"][slot].update(identity_id=key, identity_score=score)
                row["players"][slot]["evidence"]["identity"] = evidence
