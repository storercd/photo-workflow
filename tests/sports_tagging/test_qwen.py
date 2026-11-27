"""Selected Qwen production adapter tests without model loading."""

from __future__ import annotations

from photo_workflow.sports_tagging.qwen import QwenSportsTagger
from photo_workflow.sports_tagging.schema import SportsTagError


class FakeImage:
    """Placeholder image accepted by the adapter test."""


def tagger() -> QwenSportsTagger:
    """
    Build a model-free tagger around a stub generation callable.

    Returns:
        A partially constructed production tagger for adapter-only tests.
    """
    value = QwenSportsTagger.__new__(QwenSportsTagger)
    value.action_formatted = "prompt"
    value.processor = object()
    value.model = type("Model", (), {"config": object()})
    value.player_prompt = ""
    value.apply_chat_template = lambda *args, **kwargs: "prompt"
    return value


def test_abstention_still_validates_regions() -> None:
    """
    Do not clear action tags after malformed abstained output.

    Raises:
        AssertionError: If malformed output is unexpectedly accepted.
    """
    runner = tagger()
    runner.generate = lambda *args, **kwargs: type(
        "Output",
        (),
        {
            "text": (
                '{"action":null,"confidence":null,"action_notes":null,'
                '"ball_in_frame":null,"regions":[{"bbox":[]}]}'
            )
        },
    )

    try:
        runner._analyze_action(FakeImage())
    except SportsTagError as error:
        assert "bbox" in str(error)
    else:
        raise AssertionError("malformed abstention was accepted")


def test_player_tile_accepts_bare_model_array(monkeypatch) -> None:
    """Normalize Qwen's equivalent bare player-list response shape."""
    runner = tagger()
    responses = iter(
        [
            type(
                "Output",
                (),
                {
                    "text": (
                        '[{"text":"12","region":"front","role":"player",'
                        '"evidence":"visible"}]'
                    )
                },
            ),
            type(
                "Output",
                (),
                {"text": '{"players":[]}'},
            ),
        ]
    )
    runner.generate = lambda *args, **kwargs: next(responses)
    image = FakeImage()
    image.size = (100, 50)
    image.crop = lambda box: image

    result = runner._analyze_players(image)

    assert result["status"] == "ok"
    assert result["observed_players"] == ["12"]
