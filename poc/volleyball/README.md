# Volleyball identification POC

This POC compares local, freely downloadable model candidates on the same
100-image sample. Luna V1 labels are sampling aids and comparison inputs, not
ground truth. Human review in the comparison portal is the primary evaluation
truth.

## Dataset

Build or reproduce the deterministic sample with:

```bash
uv run python poc/volleyball/build_dataset.py \
  --labels /Users/christopherstorer/Downloads/photo-action-tagging-v1/labels \
  --archive-root /Volumes/photo-archive
```

The committed manifest selects 100 unique RAW photos, using seed `20261119`.
Selection is proportional across Luna's eleven action values and round-robin
across the seven games. It currently covers 85 photos with at least one player
label. Generated embedded previews and run results are intentionally ignored
by git.

Dataset builds read EXIF orientation from each RAW and physically normalize the
extracted JPEG before writing its checksum. This keeps every model input and the
portal display in camera viewing orientation. Legacy manifests may instead
carry an `orientation` override; the portal applies it to the image and existing
boxes and explicitly warns that old candidate results were produced from the
unrotated input. Legacy model results should be rerun after rebuilding
orientation-normalized previews before using them for accuracy conclusions.

## Action candidates

The initial research shortlist is:

1. A volleyball-specific YOLO11 action detector, starting with the
   DL-Volleyball-Analysis five-action weights or an equivalent model trained
   from the cited public Roboflow data.
2. SigLIP 2 zero-shot classification, then a few-shot linear head using
   human-reviewed crops.
3. Qwen2.5-VL-7B constrained to the V1 volleyball taxonomy and JSON output.

YOLO11 has the strongest direct volleyball evidence and supplies per-player
boxes. SigLIP 2 is the permissively licensed, fast score-vector baseline.
Qwen2.5-VL is the expensive, general-purpose adjudicator for ambiguous frames.

Single-image action labels are `serve`, `pass`, `set`, `attack`, `dig`, `block`,
`tip`, `reset`, `celebration`, `huddle`, and `crowd`, from V1. Individual models
may preserve their native labels and scores and map into this taxonomy.

## Player candidates

The initial research shortlist is:

1. Person detection plus game-color/team assignment, legibility-gated PARSeq
   jersey OCR, and OSNet-style appearance embeddings for cross-image continuity.
2. The same detection/team layer with digit-constrained PaddleOCR, providing a
   simple no-training baseline.
3. A VLM-assisted reader for low-confidence or occluded jersey crops, with
   explicit roster and team/libero hints.

The jersey-number problem is separate from the identity problem. A confident
number plus team/roster is a strong identity anchor; a numberless frame can
only be associated through appearance continuity and must retain lower
confidence. A libero needs a separate contrasting-color rule and must not be
excluded from team assignment.

## Common output

Each candidate writes one JSON object per sample to an isolated JSONL file in
`poc/volleyball/results/`. The core schema is:

```json
{
  "schema": "volleyball-poc-result/1.0",
  "sample_id": "vb-001",
  "track": "action",
  "model_id": "candidate/model-version",
  "status": "ok",
  "latency_ms": 12.3,
  "predictions": [
    {
      "label": "attack",
      "score": 0.91,
      "bbox_norm": [0.2, 0.1, 0.8, 0.9]
    }
  ],
  "players": [],
  "extras": {},
  "error": null
}
```

`status` is `ok`, `no_subject`, `abstained`, or `error`. Candidate-native
scores are allowed when `extras.score_semantics` explains them. Model weights,
revision, license, runtime, prompt version, and relevant preprocessing belong
in `extras.provenance`.

Player observations use:

```json
{
  "bbox_norm": [0.2, 0.1, 0.8, 0.9],
  "detector_confidence": 0.94,
  "jersey_candidates": [{"text": "7", "score": 0.83}],
  "team_candidates": [{"team": "home", "score": 0.88}],
  "role": "player",
  "identity_id": "home-7",
  "identity_score": 0.83,
  "evidence": {}
}
```

Runs should preserve uncertainty and abstain instead of inventing a value.
Human review is stored separately from model output and from Luna tags.

## Local comparison portal

Launch the review UI from the repository root:

```bash
uv run photo-workflow-volleyball-portal --root poc/volleyball
```

If previews were generated in another worktree, point the portal at that POC
root without copying them:

```bash
uv run photo-workflow-volleyball-portal \
  --root poc/volleyball \
  --asset-root /path/to/other-worktree/poc/volleyball
```

`PHOTO_WORKFLOW_VOLLEYBALL_ASSET_ROOT` provides the same override. Relative
manifest preview paths resolve beneath the asset root's `dataset/` directory.

To review a completed production V2 run, pass its `run.json` manifest:

```bash
uv run photo-workflow-volleyball-portal \
  --v2-run /path/to/folder/.photo-workflow-sports-v2/<run-id>/run.json
```

This mode derives upright review previews from the selected RAWs. Save Review
persists human overrides, and **Apply reviews to XMP** writes only reviewed
records back through the same V2 validation and backup path.

The portal discovers every `results/*.jsonl` file, regardless of file or model
name, and tolerates malformed lines, absent samples, partial predictions,
abstentions, and explicit model errors. Expected candidate files include
`action_yolo.jsonl`, `action_siglip.jsonl`, `action_vlm.jsonl`,
`player_parseq.jsonl`, `player_paddleocr.jsonl`, and `player_vlm.jsonl`, but
that list is not required. Missing previews are shown as an empty image panel;
build_dataset.py can recreate the ignored previews when the archive is mounted.

Review fields cover action and action notes, primary/involved/observed players,
ball presence, team, libero/role, identity, and free-form notes. Reviews are
appended as complete events to ignored `dataset/reviews.jsonl`; the latest
event for each sample is displayed and used for evaluation. This log does not
modify RAW files, XMP sidecars, Luna data, or candidate output.

Navigation filters include all samples, candidate disagreement, low confidence
(below 0.60), and unreviewed images. The summary reports model agreement and
confusion against human reviews only. It also offers an optional Luna
comparison explicitly labeled as a baseline, not ground truth.

Use Left and Right arrows or the Previous/Next buttons to cycle samples.
Mouse-wheel and trackpad wheel events use the editor's accumulated 120-unit
behavior, with upward scrolling moving to the previous sample.

Simple mode is the default. It places a compact, color-coded summary in the
upper-left image corner showing one line per model, for example `Luna: 1, 7`
and `Qwen: 2, 7`. The **Actions** and **Players** controls independently hide
those summary sections. Select **Details** to show full result cards and
bounding boxes; player boxes then use large number badges at distinct corners.
Result-card text and borders use the same model color as the image boxes.

Run the focused tests with:

```bash
uv run pytest tests/volleyball_portal
```

To reproduce the Qwen performance comparison against the fixed local action
samples:

```bash
/path/to/vlm-env/bin/python poc/volleyball/benchmark_parallel.py \
  --mode sequential --count 12 --output /tmp/qwen-sequential.json
/path/to/vlm-env/bin/python poc/volleyball/benchmark_parallel.py \
  --mode batch --batch-size 4 --count 12 --output /tmp/qwen-batch.json
```

The batch mode intentionally records the MLX-VLM/Qwen compatibility result.
Two-process sharding is benchmarked by running the sequential mode twice with
`--offset 0 --count 6` and `--offset 6 --count 6` in parallel.

## Model and dataset provenance

- Luna V1: `docs/photo-action-tagging-v1.md`
- DL-Volleyball-Analysis:
  <https://github.com/DL-Volleyball-Analysis/volleyball-analysis>
- Roboflow volleyball actions:
  <https://universe.roboflow.com/current-sb7yp/volley-ball-actions>
- Roboflow volleyball dataset:
  <https://universe.roboflow.com/subobjecttraining/volleyball_dataset-djjkn>
- CVPR volleyball dataset:
  <https://github.com/mostafa-saad/deep-activity-rec>
- SigLIP 2:
  <https://huggingface.co/google/siglip2-base-patch16-224>
- OpenCLIP fallback:
  <https://github.com/mlfoundations/open_clip>
- Qwen2.5-VL:
  <https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct>
- Jersey-number pipeline:
  <https://github.com/mkoshkina/jersey-number-pipeline>
- PARSeq:
  <https://github.com/baudm/parseq>
- PaddleOCR:
  <https://github.com/PaddlePaddle/PaddleOCR>
- OSNet/deep-person-reid:
  <https://github.com/KaiyangZhou/deep-person-reid>

Licenses, weight accessibility, exact performance, and Apple MPS behavior are
acceptance checks in each implementation session, not assumptions from the
initial scan.
