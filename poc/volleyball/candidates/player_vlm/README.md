# RF-DETR + Qwen jersey reader

By default, this candidate sends Qwen the complete upright frame and asks for
legible jersey numbers only from on-court players. The prompt requires a
systematic left-to-right scan, so small/distant players are not skipped merely
because the first few reads are easy. The raw structured response is retained
for review.

`--mode crop` preserves the original RF-DETR Nano comparison: it ranks COCO
person detections by confidence times visible area and reads up to three crops
per frame. Distant subjects, non-player detections, and overlapping players
can still limit that legacy path.

Run on Apple Silicon from the repository root with the local dataset previews:

```bash
C=poc/volleyball/candidates/player_vlm
uv venv --python 3.12 "$HOME/.cache/volleyball-vlm-env"
. "$HOME/.cache/volleyball-vlm-env/bin/activate"
uv pip install -r "$C/requirements.txt"
curl -fL https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth \
  -o "$HOME/.cache/rf-detr-nano.pth"
hf download mlx-community/Qwen2.5-VL-7B-Instruct-4bit \
  --revision fdcc572e8b05ba9daeaf71be8c9e4267c826ff9b
python "$C/run.py"
# Legacy crop benchmark:
# python "$C/run.py" --mode crop --weights "$HOME/.cache/rf-detr-nano.pth"
python -m unittest poc.volleyball.candidates.player_vlm.test_run
```

Use `--preview-root /path/to/dataset` if JPEGs are in another local workspace.
The runner verifies preview hashes and never reads the RAW archive. It refuses
to overwrite an existing output file; use a different `--output` for reruns.
Both model checkpoints are Apache-2.0: the
[Qwen conversion](https://huggingface.co/mlx-community/Qwen2.5-VL-7B-Instruct-4bit)
of [Qwen2.5-VL-7B](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), and
[RF-DETR Nano](https://github.com/roboflow/rf-detr). Inference is local. The
optional `--model smol500m` checkpoint loaded, but returned free-form captions
on all nine smoke-test crops; it is not a suitable structured reader with
this prompt.

Optional `--hints` takes independently verified game-level metadata, not
Luna's player labels. Example shape (illustrative values, not real team data):

```json
{
  "labels-ehs-snohomish-2026-10-13.json": {
    "home": {"colors": ["red"], "libero_colors": ["white"], "roster": ["07", "12"]},
    "away": {"colors": ["black"], "libero_colors": ["blue"]}
  }
}
```

Unprimed predictions record observed jersey color but emit no named teams or
libero assignments. Primed libero claims must match one configured team's
libero color exactly (case-insensitive) with no conflicting standard jersey
color. Roster hints are never a substitute for legibility. An empty candidate
list is valid. VLM scores are self-reported, not probabilities, and read
coverage is not accuracy. Identity remains unresolved, including for crops
with readable numbers: no appearance association was validated against
reviewed temporal pairs or same-team lookalikes.
