"""Tests for volleyball candidate detection."""

import cv2
import numpy as np
import pytest

from photo_workflow.editor.ball import (
    COLOR_SHARE_MINIMUMS,
    BallType,
    color_share_minimums,
    detect_ball_candidates,
)


def _scene(ball_colors: tuple[tuple[int, int, int], tuple[int, int, int]]) -> np.ndarray:
    image = np.full((540, 810, 3), 90, dtype=np.uint8)
    cv2.circle(image, (400, 200), 18, ball_colors[0], -1)
    cv2.ellipse(image, (400, 200), (18, 18), 0, 20, 140, ball_colors[1], -1)
    cv2.ellipse(image, (400, 200), (18, 18), 0, 200, 300, ball_colors[1], -1)
    cv2.ellipse(image, (400, 200), (18, 18), 0, 320, 380, (20, 30, 40), -1)
    cv2.circle(image, (400, 200), 18, (30, 30, 30), 1)
    return image


def test_finds_green_and_white_ball() -> None:
    """A round white ball with green panels is returned in normalized coordinates."""
    candidates = detect_ball_candidates(_scene(((240, 240, 240), (20, 140, 60))))

    assert candidates
    assert candidates[0].center_x == pytest.approx(400 / 810, abs=0.02)
    assert candidates[0].center_y == pytest.approx(200 / 540, abs=0.02)


def test_rejects_round_object_without_panel_colors() -> None:
    """A plain white disc has no green panels, so it is not reported."""
    assert detect_ball_candidates(_scene(((240, 240, 240), (240, 240, 240)))) == []


def test_higher_sensitivity_accepts_what_lower_rejects() -> None:
    """A ball with only a sliver of green passes at high sensitivity but not low."""
    image = _scene(((240, 240, 240), (20, 140, 60)))
    cv2.circle(image, (400, 200), 18, (240, 240, 240), -1)
    cv2.ellipse(image, (400, 200), (18, 18), 0, 20, 42, (20, 140, 60), -1)
    cv2.ellipse(image, (400, 200), (18, 18), 0, 200, 222, (20, 30, 40), -1)
    cv2.ellipse(image, (400, 200), (18, 18), 0, 100, 160, (100, 100, 100), -1)

    assert detect_ball_candidates(image, sensitivity=0) == []
    assert detect_ball_candidates(image, sensitivity=100)


def test_color_share_minimums_interpolate_between_presets() -> None:
    """The slider passes through the presets and eases between them."""
    assert color_share_minimums(0) == COLOR_SHARE_MINIMUMS[0]
    assert color_share_minimums(50) == COLOR_SHARE_MINIMUMS[1]
    assert color_share_minimums(100) == COLOR_SHARE_MINIMUMS[2]
    assert color_share_minimums(25)[0] == pytest.approx(0.11)


@pytest.mark.parametrize("radius", [16, 28])
def test_basketball_profile_finds_orange_balls_without_volleyball_panels(radius: int) -> None:
    """Basketball accepts orange balls, including sizes above volleyball's range."""
    image = np.full((540, 810, 3), 90, dtype=np.uint8)
    cv2.circle(image, (400, 200), radius, (210, 100, 35), -1)
    cv2.line(image, (400 - radius, 200), (400 + radius, 200), (40, 30, 20), 2)
    cv2.circle(image, (400, 200), radius, (30, 30, 30), 1)

    assert detect_ball_candidates(image) == []
    candidates = detect_ball_candidates(image, ball_type=BallType.BASKETBALL)
    assert candidates
    assert candidates[0].center_x == pytest.approx(400 / 810, abs=0.01)
    assert candidates[0].center_y == pytest.approx(200 / 540, abs=0.01)
    assert candidates[0].radius == pytest.approx(radius / 810, abs=0.005)
    assert len(candidates) == 1


def test_basketball_rejects_circle_on_uniform_orange_floor() -> None:
    """Orange colour alone does not identify a ball on a similarly coloured floor."""
    image = np.full((540, 810, 3), (210, 100, 35), dtype=np.uint8)
    cv2.circle(image, (400, 200), 18, (40, 30, 20), 1)

    assert detect_ball_candidates(image, ball_type=BallType.BASKETBALL) == []


def test_explicit_volleyball_profile_matches_default() -> None:
    """Selecting volleyball retains exactly the original colour and size rules."""
    image = _scene(((240, 240, 240), (20, 140, 60)))
    assert detect_ball_candidates(image, ball_type=BallType.VOLLEYBALL) == (
        detect_ball_candidates(image)
    )
    assert detect_ball_candidates(image, ball_type=BallType.BASKETBALL) == []
