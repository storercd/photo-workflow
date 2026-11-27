"""Selected Qwen production adapter tests without model loading."""

from __future__ import annotations

from photo_workflow.sports_tagging.qwen import QwenSportsTagger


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
    """Ignore optional malformed region evidence on an abstention."""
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

    result = runner._analyze_action(FakeImage())

    assert result["status"] == "abstained"


def test_null_action_with_qualitative_confidence_is_abstention() -> None:
    """Normalize Qwen's occasional null action plus low numeric confidence."""
    runner = tagger()
    runner.generate = lambda *args, **kwargs: type(
        "Output",
        (),
        {
            "text": (
                '{"action":null,"confidence":0.6,"action_notes":"ambiguous",'
                '"ball_in_frame":null,"regions":[]}'
            )
        },
    )

    assert runner._analyze_action(FakeImage())["status"] == "abstained"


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


def test_player_tile_ignores_invalid_jersey_tokens() -> None:
    """Discard out-of-range Qwen reads while retaining valid numbers."""
    runner = tagger()
    responses = iter(
        [
            type(
                "Output",
                (),
                {
                    "text": (
                        '{"players":[{"text":"125","region":"front","role":"player",'
                        '"evidence":"noisy read"},{"text":"12","region":"front",'
                        '"role":"player","evidence":"visible"}]}'
                    )
                },
            ),
            type("Output", (), {"text": '{"players":[]}'}),
        ]
    )
    runner.generate = lambda *args, **kwargs: next(responses)
    image = FakeImage()
    image.size = (100, 50)
    image.crop = lambda box: image

    result = runner._analyze_players(image)

    assert result["observed_players"] == ["12"]


def test_player_tile_salvages_complete_prefix_from_truncated_json() -> None:
    """Retain complete player objects before a token-truncated tail."""
    runner = tagger()
    raw = (
        '```json\n{"players":[{"text":"12","region":"front","role":"player",'
        '"evidence":"visible"},{"text":"8","region":"back","role":"player",'
        '"evidence":"visible'
    )
    responses = iter(
        [
            type("Output", (), {"text": raw}),
            type("Output", (), {"text": raw}),
            type("Output", (), {"text": raw}),
        ]
    )
    runner.generate = lambda *args, **kwargs: next(responses)
    image = FakeImage()
    image.size = (100, 50)
    image.crop = lambda box: image

    # Three attempts are made on the first tile, then the second needs a valid response.
    responses = iter(
        [
            type("Output", (), {"text": raw}),
            type("Output", (), {"text": raw}),
            type("Output", (), {"text": raw}),
            type("Output", (), {"text": '{"players":[]}'}),
        ]
    )
    runner.generate = lambda *args, **kwargs: next(responses)

    assert runner._analyze_players(image)["observed_players"] == ["12"]


def test_action_bbox_accepts_repeated_role_tail() -> None:
    """Normalize Qwen's common extra bbox role token."""
    runner = tagger()
    runner.generate = lambda *args, **kwargs: type(
        "Output",
        (),
        {
            "text": (
                '{"action":null,"confidence":null,"action_notes":"ambiguous",'
                '"ball_in_frame":null,"regions":[{"bbox_2d":[1,2,3,4,"primary"],'
                '"role":"primary","evidence":"stance"}]}'
            )
        },
    )

    assert runner._analyze_action(FakeImage())["status"] == "abstained"


def test_action_bbox_accepts_coordinate_scale_tail() -> None:
    """Discard Qwen's repeated 1000 scale token after four coordinates."""
    runner = tagger()
    runner.generate = lambda *args, **kwargs: type(
        "Output",
        (),
        {
            "text": (
                '{"action":null,"confidence":null,"action_notes":"ambiguous",'
                '"ball_in_frame":null,"regions":[{"bbox_2d":[1,2,3,4,1000],'
                '"role":"primary","evidence":"stance"}]}'
            )
        },
    )

    assert runner._analyze_action(FakeImage())["status"] == "abstained"


def test_action_salvages_core_when_optional_regions_loop() -> None:
    """Keep valid action core when optional region generation becomes malformed."""
    runner = tagger()
    runner.generate = lambda *args, **kwargs: type(
        "Output",
        (),
        {
            "text": (
                '```json\\n{"action":"set","confidence":0.9,'
                '"action_notes":"setting evidence","ball_in_frame":true,'
                '"regions":[{"bbox_2d":[1,2,3,4,"primary"]},'
            )
        },
    )

    result = runner._analyze_action(FakeImage())

    assert result["status"] == "ok"
    assert result["action"] == "set"
