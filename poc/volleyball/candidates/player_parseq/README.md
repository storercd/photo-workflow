# Player PARSeq experiment

This still-image candidate uses COCO RT-DETRv2 person detection, ViTPose
shoulder/hip torso crops (or a box-relative fallback), a size/contrast/edge
gate, PARSeq-tiny scene-text OCR, and DINOv2 whole-person appearance
embeddings. The gate and all thresholds are uncalibrated heuristics. COCO
people may include spectators, officials and coaches. Detection is not a
volleyball-specific player classifier.

Scores are not calibrated probabilities. OCR's unrestricted greedy result is
kept in evidence; only a literal 1–2 digit output becomes a jersey candidate.
An identity anchor requires configured team/color evidence and OCR score
at least 0.90. Appearance links are tentative, game-scoped nearest neighbors
and do not propagate an identity. Similar uniforms, pose, view, lighting and
multiple people can cause incorrect links. There is no ground-truth accuracy
claim; review actual crops and links before using results.

## Initial run

On an Apple M3 Pro with MPS (macOS 26.5.1, torch 2.15.0), all 100
manifest images returned `ok`: 999 person detections, 205 digit candidates
across 76 images, and 45 tentative appearance links. Only 3 digit candidates
scored at least 0.90. No game configuration was supplied, so there were no
team assignments or identity anchors. The detections include possible
non-players and all counts are unreviewed, not accuracy or recall metrics.
Median per-image processing was 303 ms (33.2 s total, excluding model
loading and cross-image linking). Human review and calibrated sports-specific
detection/number recognition are necessary before considering viability.

## Run

Use an isolated Python environment; no production dependencies are changed.
The following versions are the packages selected for this experiment. Install
PyTorch and torchvision appropriate to the local hardware, then:

```bash
python -m pip install 'transformers==4.57.6' 'timm==1.0.31' \
  'pytorch-lightning==2.6.6' 'omegaconf==2.4.0' 'einops==0.8.2' \
  'nltk==3.10.4' 'scipy==1.18.1'
git clone https://github.com/baudm/parseq.git /path/to/parseq
git -C /path/to/parseq checkout 1902db043c029a7e03a3818c616c06600af574be
python poc/volleyball/candidates/player_parseq/pipeline.py \
  --parseq-source /path/to/parseq --device mps \
  --preview-root /path/to/dataset
```

Omit `--preview-root` when previews are next to the manifest. Use `--device
cpu` if MPS is unavailable. The runner checks preview SHA-256 values and the
PARSeq source revision, writes a row per image including explicit errors, and
rewrites the JSONL with tentative links after processing. Output is ignored by
git at `poc/volleyball/results/player_parseq.jsonl`. The HF model snapshot
revisions, torch version, device and configuration hash are recorded in each
row. Download weights only from the cited sources. The original Koshkina
pipeline and weights are not used.

## Optional game priming

Pass `--config /path/to/config.json`. Keys in `games` must exactly match a
manifest `luna_source` (used only as an event key, not for Luna labels):

```json
{
  "games": {
    "labels-example.json": {
      "teams": {
        "home": {
          "jersey_colors": ["#1a2b3c"],
          "libero_colors": ["#f0e0d0"],
          "roster": {"6": "Example player"}
        }
      }
    }
  }
}
```

Colors are approximate uniform RGB references, not learned classifiers. A
close, unambiguous color match is required; similar or absent colors abstain.
Role is only assigned from configured color evidence. Roster names are only
attached after a team/number anchor. Luna numbers are never used as team facts,
OCR inputs, identity anchors, or ground truth.

## Provenance and license caveats

* [RT-DETRv2 r18](https://huggingface.co/PekingU/rtdetr_v2_r18vd):
  model card Apache-2.0, COCO-pretrained.
* [ViTPose++ small](https://huggingface.co/usyd-community/vitpose-plus-small):
  model card Apache-2.0.
* [DINOv2 small](https://huggingface.co/facebook/dinov2-small): model card
  Apache-2.0; generic features, not a person-reidentification model.
* [PARSeq](https://github.com/baudm/parseq/tree/1902db043c029a7e03a3818c616c06600af574be):
  code Apache-2.0. The authors do not state a separate license for the released
  weights; do not assume weight or training-data commercial clearance.
  The published `parseq_tiny-e7a21b54.pt` is hash-checked by torch hub.

Upstream model and training-data terms must be independently reviewed before
deployment. This is a local research experiment, not evidence of production
fitness.
