"""Sport-specific ball candidates found with Hough circles and colour checks."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import ceil

import cv2
import numpy as np
from numpy.typing import NDArray

WORKING_WIDTH = 810
MIN_RADIUS_FRACTION = 0.0086
MAX_RADIUS_FRACTION = 0.0247
MIN_DISTANCE_FRACTION = 0.0185
HOUGH_PARAM1 = 100
HOUGH_PARAM2 = 18
MAX_SINGLE_COLOR_SHARE = 0.75
SENSITIVITY_LOW = 0
SENSITIVITY_MEDIUM = 50
SENSITIVITY_HIGH = 100
DEFAULT_SENSITIVITY = SENSITIVITY_MEDIUM
# Minimum share of the circle that must be (white, green, dark) at the low, medium, and
# high sensitivity anchors. Dark panels are what separate a ball from pale shoes and signs.
COLOR_SHARE_MINIMUMS = ((0.12, 0.08, 0.12), (0.10, 0.05, 0.10), (0.06, 0.04, 0.05))
BASKETBALL_MAX_RADIUS_FRACTION = 0.045


class BallType(StrEnum):
    """Available ball colour and size profiles."""

    VOLLEYBALL = "volleyball"
    BASKETBALL = "basketball"


def color_share_minimums(sensitivity: int) -> tuple[float, float, float]:
    """
    Interpolate the colour-share minimums for a 0 to 100 sensitivity.

    Returns:
        The minimum (white, green, dark) shares between the nearest preset anchors.
    """
    position = min(max(sensitivity, SENSITIVITY_LOW), SENSITIVITY_HIGH) / SENSITIVITY_MEDIUM
    lower = min(int(position), len(COLOR_SHARE_MINIMUMS) - 2)
    fraction = position - lower
    start, end = COLOR_SHARE_MINIMUMS[lower], COLOR_SHARE_MINIMUMS[lower + 1]
    white, green, dark = (a + (b - a) * fraction for a, b in zip(start, end, strict=True))
    return white, green, dark


@dataclass(frozen=True)
class BallCandidate:
    """A possible ball as a centre and radius, normalized to the image width."""

    center_x: float
    center_y: float
    radius: float


def detect_ball_candidates(
    image: NDArray[np.uint8],
    *,
    max_candidates: int = 3,
    sensitivity: int = DEFAULT_SENSITIVITY,
    ball_type: BallType = BallType.VOLLEYBALL,
) -> list[BallCandidate]:
    """
    Find round regions matching the selected ball's colour and size profile.

    Higher sensitivity (0 to 100) accepts paler or shadier balls but admits more false hits.

    Returns:
        Colour-verified circles, ordered by Hough support for volleyball and orange
        contrast for basketball.
    """
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        return []
    width = image.shape[1]
    scale = min(1.0, WORKING_WIDTH / width)
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 1.5)
    small_width = small.shape[1]
    found_circles = _hough_circles(gray, small_width, ball_type)
    if not found_circles:
        return []
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    if ball_type == BallType.BASKETBALL:
        return _basketball_candidates(hsv, found_circles, sensitivity, max_candidates)
    minimums = color_share_minimums(sensitivity)
    candidates: list[BallCandidate] = []
    for x, y, radius in found_circles:
        if _looks_like_ball(hsv, float(x), float(y), float(radius), minimums):
            candidates.append(
                BallCandidate(
                    float(x) / small_width,
                    float(y) / small.shape[0],
                    float(radius) / small_width,
                )
            )
            if len(candidates) == max_candidates:
                break
    return candidates


def _hough_circles(
    gray: NDArray[np.uint8], width: int, ball_type: BallType
) -> list[tuple[float, float, float]]:
    """
    Search the profile's radius ranges without changing volleyball's Hough parameters.

    Returns:
        Circle centers and radii in working-image pixels.
    """
    radius_ranges = [(MIN_RADIUS_FRACTION, MAX_RADIUS_FRACTION)]
    if ball_type == BallType.BASKETBALL:
        # Separate searches keep larger background circles from suppressing smaller balls.
        radius_ranges.append((MAX_RADIUS_FRACTION, BASKETBALL_MAX_RADIUS_FRACTION))
    circles: list[tuple[float, float, float]] = []
    for minimum, maximum in radius_ranges:
        found = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(1.0, MIN_DISTANCE_FRACTION * width),
            param1=HOUGH_PARAM1,
            param2=HOUGH_PARAM2,
            minRadius=max(1, int(minimum * width)),
            maxRadius=max(2, int(maximum * width)),
        )
        if found is not None:
            circles.extend((float(x), float(y), float(r)) for x, y, r in found[0])
    return circles


def _basketball_candidates(
    hsv: NDArray[np.uint8],
    circles: list[tuple[float, float, float]],
    sensitivity: int,
    max_candidates: int,
) -> list[BallCandidate]:
    """
    Rank orange circles and suppress overlapping results from the two radius searches.

    Returns:
        Up to `max_candidates` normalized basketball candidates.
    """
    height, width = hsv.shape[:2]
    scored: list[tuple[float, BallCandidate]] = []
    for x, y, radius in circles:
        score = _basketball_score(hsv, x, y, radius, sensitivity)
        if score is not None:
            scored.append((score, BallCandidate(x / width, y / height, radius / width)))
    scored.sort(key=lambda item: item[0], reverse=True)
    candidates: list[BallCandidate] = []
    for _, candidate in scored:
        if any(
            np.hypot(
                candidate.center_x - previous.center_x,
                (candidate.center_y - previous.center_y) * height / width,
            )
            < max(candidate.radius, previous.radius)
            for previous in candidates
        ):
            continue
        candidates.append(candidate)
        if len(candidates) == max_candidates:
            break
    return candidates


def _basketball_score(
    hsv: NDArray[np.uint8], cx: float, cy: float, radius: float, sensitivity: int
) -> float | None:
    """
    Score orange discs that stand out from their surroundings, excluding wooden floors.

    Returns:
        Colour support, or `None` when the circle does not resemble a basketball.
    """
    height, width = hsv.shape[:2]
    reach = int(ceil(radius * 1.5))
    x0, x1 = max(0, int(cx) - reach), min(width, int(cx) + reach + 1)
    y0, y1 = max(0, int(cy) - reach), min(height, int(cy) + reach + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    distance = (xx - cx) ** 2 + (yy - cy) ** 2
    disc = distance <= radius**2
    surround = (distance > (radius * 1.1) ** 2) & (distance <= (radius * 1.5) ** 2)
    if not disc.any() or not surround.any():
        return None
    hue, sat, val = (hsv[y0:y1, x0:x1, i] for i in range(3))
    orange = (hue >= 3) & (hue <= 25) & (sat >= 80) & (val >= 50)
    share = float(orange[disc].mean())
    background = float(orange[surround].mean())
    minimum = 0.60 - 0.002 * min(max(sensitivity, 0), 100)
    if share < minimum or share - background < 0.1:
        return None
    return share - background


def _looks_like_ball(
    hsv: NDArray[np.uint8],
    cx: float,
    cy: float,
    radius: float,
    minimums: tuple[float, float, float],
) -> bool:
    """
    Require white, green, and dark panels, and no colour dominating the disc.

    Returns:
        Whether the disc's colour mix resembles a volleyball.
    """
    img_h, img_w = hsv.shape[:2]
    reach = int(ceil(radius))
    x0, x1 = max(0, int(cx) - reach), min(img_w, int(cx) + reach + 1)
    y0, y1 = max(0, int(cy) - reach), min(img_h, int(cy) + reach + 1)
    if x1 <= x0 or y1 <= y0:
        return False
    yy, xx = np.mgrid[y0:y1, x0:x1]
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2
    total = int(disc.sum())
    if total == 0:
        return False
    hue, sat, val = (hsv[y0:y1, x0:x1, i] for i in range(3))
    masks = {
        "green": (hue >= 40) & (hue <= 100) & (sat >= 50) & (val >= 30),
        "white": (sat <= 70) & (val >= 130),
        "dark": val < 70,
    }
    shares = {name: float((mask & disc).sum()) / total for name, mask in masks.items()}
    min_white, min_green, min_dark = minimums
    return (
        shares["white"] >= min_white
        and shares["green"] >= min_green
        and shares["dark"] >= min_dark
        and max(shares.values()) <= MAX_SINGLE_COLOR_SHARE
    )
