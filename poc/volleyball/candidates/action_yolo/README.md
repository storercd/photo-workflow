# Volleyball action detector: VolleyTrack YOLOv8l

This is the downloadable still-frame fallback for the shortlisted YOLO11m
detector. [DL-Volleyball-Analysis](https://github.com/DL-Volleyball-Analysis/volleyball-analysis/tree/main/training/action-recognition)
references local `best.pt` weights, but its repo and release assets did not
provide them. The linked Google Drive folder listed no downloadable files
anonymously. The two cited Roboflow export endpoints
(`actions-players/volleyball-actions/5/yolov11` and
`vbanalyzer/volleyball-action-recognition-k6tqv/6/yolov11`, on `api.roboflow.com`)
both returned HTTP 401, `This method requires your API key.` No models were
trained on Luna labels, and this run does not reproduce the YOLO11m paper metrics.

The [VolleyTrack checkpoint](https://github.com/chuphal-11/VOLLEYTRACK/blob/40b7853bfb9922082a3262a3cdbdf8adc4d42103/mod/action_detection_3.pt)
is an Ultralytics YOLOv8l frame detector. The checkpoint's training arguments point to
`Volleyball-Actions-3/data.yaml`, consistent with the name of the
[CC BY 4.0 Roboflow dataset](https://universe.roboflow.com/actions-players/volleyball-actions/dataset/3);
the exact export, lineage and training split were not independently verified.
The checkpoint records 45 epochs at image size 640.
VolleyTrack declares MIT for its repository; the checkpoint itself declares
AGPL-3.0, as does the [Ultralytics runtime](https://www.ultralytics.com/license).
Treat this as a local evaluation, not as evidence of production licensing clearance.

## Reproduce

From the repository root, using `uv`, Python 3.12.9 and `curl`:

```bash
uv venv --python 3.12.9 .venv-action-yolo
uv pip install --python .venv-action-yolo/bin/python \
  -r poc/volleyball/candidates/action_yolo/requirements.txt
mkdir -p poc/volleyball/results
curl -fL --retry 2 -C - \
  https://raw.githubusercontent.com/chuphal-11/VOLLEYTRACK/40b7853bfb9922082a3262a3cdbdf8adc4d42103/mod/action_detection_3.pt \
  -o poc/volleyball/results/action_detection_3.pt
git hash-object poc/volleyball/results/action_detection_3.pt
# Expected: f09f8000c6362b981865d7d09fd85ccd4b5a49fa
shasum -a 256 poc/volleyball/results/action_detection_3.pt
# Expected: ec622eb2122613d2b62e64ee95c55c0e36cede69e1d353d7873695b80562c996
```

Use the 100 previously extracted JPEGs next to their manifest. If using the
coordinator's local bundle, pass its `dataset/manifest.json` via `--manifest`;
preview paths are relative to that manifest. The runner never reads RAW files
and verifies every preview against the manifest checksum.

```bash
mkdir -p poc/volleyball/results/action_yolo_config/Ultralytics
YOLO_OFFLINE=true YOLO_AUTOINSTALL=false \
  YOLO_CONFIG_DIR="$PWD/poc/volleyball/results/action_yolo_config" \
  .venv-action-yolo/bin/python poc/volleyball/candidates/action_yolo/run.py \
  --manifest poc/volleyball/dataset/manifest.json --device cpu
python3 -m unittest discover -s poc/volleyball/candidates/action_yolo -v
```

Run on CPU by default; `--device mps` explicitly requests Apple Metal, with no
silent CPU fallback. The `.pt` uses Python pickle; the runner accepts only the
pinned upstream checkpoint and does not fetch or deserialize arbitrary model
files. Missing or invalid weights produce an `error` row for each manifest
sample and a nonzero process exit. Output goes to
`poc/volleyball/results/action_yolo.jsonl`, which is ignored by git.

## Interpretation

The detector supplies normalized `xyxy` boxes and uncalibrated post-NMS
confidences at image size 640, confidence cutoff 0.25, and IoU threshold 0.70.
Per-image latency includes preview hash verification, local decode, inference
and postprocessing; checkpoint setup is recorded separately. The highest
scoring mapped detection comes first, but ranking is not proof of the frame's
primary action.

`block`, `serve`, and `set` map directly; `spike` maps to `attack`.
`defense` is retained as native evidence but does not disambiguate a `pass`
from a `dig`. The detector abstains if it finds no mapped detection; this
does not imply an empty scene. It has no direct support for `tip`, `reset`,
`celebration`, `huddle`, or `crowd`. It is a four-action localization baseline,
not an eleven-action V1 replacement. Use human review to assess precision,
coverage, and domain shift from game video to these sideline stills.

## Pilot result

On an Apple M3 Pro CPU (four PyTorch threads, macOS 26.5.1), all 100
manifest-matching JPEGs ran without errors. Three frames had detections
(two `serve`, one `spike` mapped to `attack`); 97 had no detection at the
configured threshold. Median latency was 200 ms, p95 was 262 ms, and the run
took 52.7 s including 31.8 s of one-time setup. These counts report coverage,
not accuracy against human ground truth. At 3% coverage, this checkpoint and
configuration are not viable as the main action tagger.
