"""Tests for the volleyball POC dataset builder."""

from __future__ import annotations

import importlib.util
import io
from collections import Counter
from pathlib import Path

from PIL import Image

module_path = Path(__file__).parents[1] / "poc/volleyball/build_dataset.py"
module_spec = importlib.util.spec_from_file_location("build_volleyball_dataset", module_path)
assert module_spec is not None and module_spec.loader is not None
build_dataset = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(build_dataset)
action_quotas = build_dataset.action_quotas
sample_records = build_dataset.sample_records
apply_orientation = build_dataset.apply_orientation


def records_for_sampling() -> list[dict]:
    """Return a small multi-action, multi-event sample."""
    return [
        {
            "file": f"{action}-{event}-{index}",
            "action": action,
            "_label_file": f"event-{event}.json",
        }
        for action, amount in {"serve": 6, "pass": 3, "dig": 1}.items()
        for index in range(amount)
        for event in (index % 2,)
    ]


def test_action_quotas_are_proportional_and_total_the_request() -> None:
    """Verify every action is represented without exceeding the total."""
    quotas = action_quotas(records_for_sampling(), 5)

    assert sum(quotas.values()) == 5
    assert set(quotas) == {"serve", "pass", "dig"}
    assert all(quota >= 1 for quota in quotas.values())


def test_sampling_is_reproducible_and_unique() -> None:
    """Verify the sample is deterministic and does not duplicate records."""
    records = records_for_sampling()

    first = sample_records(records, 5, 42)
    second = sample_records(records, 5, 42)

    assert first == second
    assert len({record["file"] for record in first}) == 5
    assert Counter(record["action"] for record in first) == Counter(
        {"serve": 3, "pass": 1, "dig": 1}
    )


def test_apply_orientation_produces_upright_pixels() -> None:
    """Rotate a landscape-encoded portrait preview using RAW orientation 8."""
    source = Image.new("RGB", (2, 3), "white")
    source.putpixel((0, 0), (255, 0, 0))
    output = io.BytesIO()
    source.save(output, format="JPEG", quality=100, subsampling=0)

    oriented = Image.open(io.BytesIO(apply_orientation(output.getvalue(), 8)))

    assert oriented.size == (3, 2)
    red, _, _ = oriented.getpixel((0, 1))
    assert red > 200
