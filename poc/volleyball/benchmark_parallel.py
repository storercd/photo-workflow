#!/usr/bin/env python3
"""Benchmark sequential, batched, and sharded local Qwen inference."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    """
    Parse benchmark arguments.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "dataset/manifest.json")
    parser.add_argument(
        "--preview-root", type=Path, default=ROOT / "dataset"
    )
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--mode", choices=("sequential", "batch"), default="sequential")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def load_input() -> tuple:
    """
    Load local MLX, Qwen, the action prompt, and PIL.

    Returns:
        Runtime dependencies and generation callables.
    """
    import mlx.core as mx  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from mlx_vlm import batch_generate, generate, load  # noqa: PLC0415
    from mlx_vlm.prompt_utils import apply_chat_template  # noqa: PLC0415
    from PIL import Image, ImageOps  # noqa: PLC0415

    revision = "fdcc572e8b05ba9daeaf71be8c9e4267c826ff9b"
    model_id = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
    prompt = (ROOT / "candidates/action_vlm/prompt.txt").read_text().strip()
    model, processor = load(snapshot_download(model_id, revision=revision, local_files_only=True))
    formatted = apply_chat_template(processor, model.config, prompt, num_images=1)
    return mx, Image, ImageOps, model, processor, formatted, generate, batch_generate


def orient(image, orientation: int):
    """
    Apply a legacy RAW orientation override.

    Returns:
        The oriented image.
    """
    from PIL import Image  # noqa: PLC0415

    transpose = {
        2: Image.Transpose.FLIP_LEFT_RIGHT,
        3: Image.Transpose.ROTATE_180,
        4: Image.Transpose.FLIP_TOP_BOTTOM,
        5: Image.Transpose.TRANSPOSE,
        6: Image.Transpose.ROTATE_270,
        7: Image.Transpose.TRANSVERSE,
        8: Image.Transpose.ROTATE_90,
    }.get(orientation)
    return image.transpose(transpose) if transpose is not None else image


def benchmark(args: argparse.Namespace) -> dict:
    """
    Run one benchmark mode and return reproducible timing/output data.

    Returns:
        Benchmark metadata, per-sample latency, and generated text.
    """
    mx, _, image_ops, model, processor, prompt, generate, batch_generate = load_input()
    manifest = json.loads(args.manifest.read_text())
    rows = manifest["images"][args.offset : args.offset + args.count]
    images = []
    for row in rows:
        from PIL import Image  # noqa: PLC0415

        with Image.open(args.preview_root / row["preview_path"]) as source:
            image = orient(
                image_ops.exif_transpose(source).convert("RGB"),
                row.get("orientation", 1),
            )
        images.append(image.copy())
    mx.reset_peak_memory()
    started = time.perf_counter()
    results = []
    if args.mode == "sequential":
        for row, image in zip(rows, images, strict=True):
            sample_start = time.perf_counter()
            output = generate(
                model,
                processor,
                prompt,
                image=[image],
                max_tokens=420,
                max_pixels=768 * 28 * 28,
                temperature=0.0,
                verbose=False,
            )
            results.append(
                {
                    "sample_id": row["id"],
                    "text": output.text,
                    "latency_ms": (time.perf_counter() - sample_start) * 1000,
                }
            )
    else:
        for start in range(0, len(rows), args.batch_size):
            batch_rows = rows[start : start + args.batch_size]
            batch_images = images[start : start + args.batch_size]
            batch_start = time.perf_counter()
            output = batch_generate(
                model,
                processor,
                images=batch_images,
                prompts=[prompt] * len(batch_images),
                max_tokens=420,
                temperature=0.0,
                group_by_shape=True,
                track_image_sizes=True,
                verbose=False,
            )
            batch_latency = (time.perf_counter() - batch_start) * 1000 / len(batch_rows)
            results.extend(
                {
                    "sample_id": row["id"],
                    "text": text,
                    "latency_ms": batch_latency,
                }
                for row, text in zip(batch_rows, output.texts, strict=True)
            )
    elapsed = time.perf_counter() - started
    return {
        "schema": "volleyball-qwen-parallel-benchmark/1.0",
        "mode": args.mode,
        "offset": args.offset,
        "count": len(results),
        "batch_size": args.batch_size if args.mode == "batch" else 1,
        "wall_seconds": elapsed,
        "samples_per_second": len(results) / elapsed,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "results": results,
    }


def main() -> None:
    """Run a benchmark and write JSON or print it."""
    args = parse_args()
    report = benchmark(args)
    output = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(output + "\n")
    else:
        print(output)


if __name__ == "__main__":
    main()
