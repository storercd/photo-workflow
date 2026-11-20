# YOLOX + PaddleOCR player baseline

This no-training, CPU-only baseline uses COCO YOLOX-S person boxes, a
proportional upper-body crop, PP-OCRv5 text detection, and English PP-OCRv5
recognition. A person box is not proof of a volleyball player. The candidate
does not identify the main actor or read any Luna annotation. All samples
are keyed by the committed manifest IDs; game IDs are RAW parent directory names.

## Run locally

On Apple Silicon, from this directory:

```bash
uv venv --no-project --python 3.12
uv pip sync --python .venv/bin/python --require-hashes requirements.txt
.venv/bin/python -m unittest -v
.venv/bin/python -u run.py
```

The lock targets the tested Python 3.12 environment. The first run downloads
public weights into `.models/`; inference stays local. The runner verifies the
manifest's preview hashes and reads only local JPEGs, never the RAW archive.
Pass `--preview-root /path/to/dataset` to reuse an existing `previews/`
directory. `--manifest` and `--output` override the default
manifest and `poc/volleyball/results/player_paddleocr.jsonl`. Results and
previews are intentionally ignored by Git.

| Component | Exact pin | License |
|---|---|---|
| Detector | [OpenCV Zoo YOLOX-S Nov 2022](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/object_detection_yolox), ONNX SHA-256 `c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063` | Apache-2.0 |
| Text detector | [PP-OCRv5_mobile_det](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det/tree/0d63e78e2b680928f6b1747d76a08db6e645efb7) | Apache-2.0 |
| Recognizer | [en_PP-OCRv5_mobile_rec](https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec/tree/267c36e24c331595590fe7bd72bde2436fd286f2) | Apache-2.0 |
| Inference packages | `opencv-contrib-python==4.10.0.84`, `paddleocr==3.3.2`, `paddlepaddle==3.2.2`, `paddlex==3.3.12` | Apache-2.0 |
| Numerical library | `numpy==1.26.4` | BSD-3-Clause |

## Priming and abstention

Pass `--config /path/to/teams.json` for independently supplied game palettes
and jersey-number rosters. Example (fictional data):

```json
{
  "games": {
    "20261101-example-volleyball": {
      "home": {"ordinary_colors": ["#173A7A"], "libero_colors": ["#E1B622"], "roster": [2, 7, 18]},
      "away": {"ordinary_colors": ["#A81F34"], "libero_colors": ["#E7E7E7"], "roster": [7, 8, 24]}
    }
  }
}
```

- Jersey OCR accepts only whole ASCII tokens of 1–2 digits, normalizes
  leading zeros, requires recognition score ≥0.82 and a ≥0.12 margin over
  any different digit token. Raw OCR reads remain separate evidence.
- Central torso Lab pixel votes score each configured team and role separately.
  The top palette needs ≥45% support and an 18 percentage-point lead.
  A winning contrasting palette yields `libero`, not a third team.
- Identity anchors require an accepted number and color-based team, a roster
  match, and no duplicate anchor in the frame. `--appearance` enables
  optional weaker cross-picture links using a spatial shirt-color histogram
  (no face or learned ReID model): two matching anchor photos, a competing
  identity, same game/team/role, and no conflicting ID in the frame. Appearance
  links do not become anchors. Without priming there are no team, role, or
  identity claims.
- `ok` means at least one accepted number, team, or identity; `abstained`
  means person boxes but no accepted player evidence. Scores are heuristic,
  not calibrated probabilities. Per-image latency includes loading, decoding,
  and inference, but excludes initialization and the optional cross-image pass.

## 100-image pilot

Apple M3 Pro (arm64), macOS 26.5.1, CPython 3.12.9, CPU with two threads per
backend. The run used 100 local, checksum-matched JPEGs and no game config.

| Metric | Result |
|---|---:|
| Completed | 100/100, zero errors |
| Images with person detections | 100/100 (940 boxes) |
| Images with accepted number candidates | 52/100 (117/940 boxes) |
| Images with all player evidence abstained | 48/100 |
| Team/libero and identity claims | 0 (unprimed) |
| Median / p95 per image | 610 ms / 1,201 ms |
| End-to-end wall time, including initialization | 116.35 s |

No installation or inference blocker remained. Keep this as the reproducible
unprimed OCR baseline, not a standalone player identifier. Coverage is not
accuracy: general-purpose person detection can include spectators, and OCR can
accept digits from logos or incidental text. Team/libero and roster-backed
appearance paths were checked with synthetic inputs, not evaluated on the
100 images. Human review is needed before comparing precision or trusting IDs.
