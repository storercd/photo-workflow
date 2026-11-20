# Volleyball action VLM

This candidate prompts [Qwen2.5-VL-7B-Instruct-4bit][weights] using the V1
vocabulary and a single hash-verified preview. It does not import tags, read
RAWs during inference, send images to a service, or use Luna labels as model
inputs. Use human review to assess correctness; Luna is a comparison only.

## Run locally

From the repository root on Apple Silicon with Metal, `uv`, and Python 3.12:

```bash
VLM_ENV=poc/volleyball/candidates/action_vlm/.venv
uv venv --python 3.12 "$VLM_ENV"
uv pip install --python "$VLM_ENV/bin/python" \
  -r poc/volleyball/candidates/action_vlm/requirements.txt
"$VLM_ENV/bin/hf" download mlx-community/Qwen2.5-VL-7B-Instruct-4bit \
  --revision fdcc572e8b05ba9daeaf71be8c9e4267c826ff9b
"$VLM_ENV/bin/python" poc/volleyball/candidates/action_vlm/run.py
```

Use the common dataset builder to generate the previews if needed, or supply
`--dataset-root /path/to/volleyball/dataset` to reuse an already materialized
set. The runner resolves image paths under that directory and rejects hash
mismatches. Inference reads weights from the pre-downloaded snapshot only.
PyTorch and Torchvision are required by Transformers' Qwen processor loader;
model inference uses MLX, not PyTorch.
Output defaults to `poc/volleyball/results/action_vlm.jsonl` and will not
overwrite an existing result. Use `--output` to choose a new file or combine
it with `--limit 3` for a smoke run.

Run the dependency-free tests with:

```bash
python3 -m unittest discover -s poc/volleyball/candidates/action_vlm -p 'test_*.py'
```

## Output and limitations

Greedy decoding requests one JSON object. The runner validates it rather than
repairing malformed output: an ambiguous action or self-score under 0.7
abstains; a malformed response, image failure, or inference failure yields an
explicit `error` and no predictions. Scores are **uncalibrated self-reports**.
The image is EXIF-oriented and scaled by the processor with a 602,112-pixel
budget. Each row preserves the raw generation, parsed JSON, prompt and model
revision, image hash, runtime versions, and available telemetry.

An accepted action uses the first primary actor's bounding box if supplied.
Without that region its `bbox_norm` is null (frame-level prediction). Up to
three labeled player regions are preserved in `players`; their coordinates
are VLM estimates, not detector measurements, and no identities, jerseys,
teams, or detector scores are inferred. Ball visibility can be null when
unclear. Subtle contact distinctions and small/distant balls require human
adjudication.

[weights]: https://huggingface.co/mlx-community/Qwen2.5-VL-7B-Instruct-4bit/tree/fdcc572e8b05ba9daeaf71be8c9e4267c826ff9b
