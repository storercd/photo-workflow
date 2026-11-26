# Volleyball POC results

## Scope

Six local/free-model candidate runs completed on the same reproducible 100-image
sample. The sample is stratified across Luna V1's eleven action values and seven
volleyball games. Luna labels were used for sampling and comparison only, never
as training data or ground truth.

The machine was an Apple M3 Pro with 36 GiB unified memory. Model-specific setup,
licenses, prompts, weights, checksums, and commands are documented in each
candidate's `README.md`.

## Action identification

| Candidate | Valid rows | Accepted | Top/accepted labels matching Luna | Median latency | Assessment |
| --- | ---: | ---: | ---: | ---: | --- |
| SigLIP 2 | 100 | 0 (uncalibrated) | 28/100 raw top labels | 33.7 ms | Excellent local throughput and score vectors, but the zero-shot margin is not independently calibrated. |
| Qwen2.5-VL 7B MLX | 100 | 64 | 37/64 | 9.88 s | Strongest action candidate on the Luna comparison baseline. Accepting Qwen's native `bbox_2d` reduced schema errors from 63 to 6 and revealed 30 explicit abstentions. |
| VolleyTrack YOLO | 100 | 3 | 1/3 | 199.9 ms | Current public checkpoint is not viable as a primary tagger on these photos: 97 abstentions and only 3 detections. Publicly advertised original YOLO11 weights were unavailable. |

SigLIP's `100 abstained` status is intentional: it retained all scores but did
not claim a confidence threshold. Its displayed raw top labels can seed human
review and later threshold calibration.

Qwen's main baseline confusions are serve/set and tip/block. These are
semantically adjacent still-frame ambiguities and should be resolved by human
review rather than using Luna as truth. There are 20 images where accepted/raw
model action outputs disagree. Those are
available in the comparison portal's disagreement filter.

An evidence-first/action-family prompt experiment (`prompt-v2.txt`) did not
improve quality. It used longer definitions, explicit confusion boundaries, and
an action-family consistency check. It increased accepted decisions from 64 to
90 by suppressing abstention, but strict Luna agreement fell from 57.8% to
36.7% and grouped agreement fell from 68.8% to 47.8%; median latency rose from
9.88s to 11.13s. The baseline prompt remains selected. This confirms that Qwen's
useful abstentions are preferable to forcing a classification on ambiguous
still-frame action phases.

## Player and jersey identification

| Candidate | Valid rows | Person observations | Images with number output | Luna number-set intersection | Median latency | Assessment |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| RT-DETR + PaddleOCR | 100 | 940 | 52 | 37 | 612.6 ms | Fast, reproducible baseline with broad OCR coverage. Person detections may include spectators. |
| RT-DETRv2 + ViTPose + PARSeq + DINOv2 | 100 | 999 | 76 | 26 | 303.8 ms | Best digit-candidate coverage and appearance evidence, but only three candidates scored at least 0.90. |
| RF-DETR + Qwen2.5-VL 7B MLX | 100 | 885 | 37 | 20 | 13.03 s | Selective human-review candidate. Too slow for bulk OCR and sometimes describes a digit in text while abstaining structurally. |

**Decision:** use Qwen's overlapping **scene-tiles** method as the default player
recognizer. Keep whole-frame Qwen as the secondary option and crop-based Qwen as
a diagnostic option. On the 100-image rerun, tiles increased output coverage
from 178 number reads on 79 images to 236 reads on 94 images. Sample 36 reached
the expected `5,6,9,12`. The known tradeoff is reduced court-location precision,
so bench/sideline false positives require subsequent full-frame verification
and human review.

These intersections with Luna's readable-number sets are sampling diagnostics,
not precision. None of the six runs had supplied game rosters, team palette
primers, or libero colors, so no model made a verified team/libero claim. No
cross-image identity was promoted to a confirmed player identity.

## Findings

1. **Local action quality is unresolved without human review.** The portal is
   therefore the required next step. SigLIP provides the strongest throughput,
   Qwen the richest evidence, and the public YOLO checkpoint the weakest
   coverage on this domain.
2. **Jersey OCR needs crop quality and evidence gating more than a bigger
   language model.** PaddleOCR and PARSeq are practical candidates; Qwen is a
   selective second reader, not a bulk pipeline.
3. **Team and identity are separate stages.** Number, team, libero role, and
   cross-image identity should each retain independent confidence and evidence.
4. **Game priming is needed.** A follow-up evaluation should supply known jersey
   colors, libero colors, rosters, and team names before measuring team-aware
   identity quality.
5. **The V1 Luna schema is still historical external-process support.** A future
   production schema should allow region-level predictions, score vectors,
   abstention, model provenance, and separate human review rather than forcing a
   single label and confidence.

## Review portal

Launch from the repository root:

```bash
uv run --extra dev photo-workflow-volleyball-portal \
  --root poc/volleyball \
  --asset-root /Users/christopherstorer/github/copilot-worktrees/photo-workflow/storercd-miniature-engine/poc/volleyball
```

The portal discovers all six `results/*.jsonl` files, shows Luna as a comparison
baseline, supports action and player review, filters disagreements and
low-confidence/abstained cases, and persists human decisions separately to the
ignored `dataset/reviews.jsonl`.

No human-review labels existed at benchmark completion, so this report does not
claim winner-level accuracy or production readiness.

## Parallel-processing benchmark

On an Apple M3 Pro with 36 GiB unified memory, 12 action samples were processed
with `mlx-vlm` 0.8.0 and Qwen2.5-VL 7B 4-bit:

| Strategy | Wall time | Throughput | Peak MLX memory | Output stability |
| --- | ---: | ---: | ---: | ---: |
| One resident model, sequential requests | 116.5 s | 0.103 samples/s | 6.47 GB | baseline |
| Two resident model processes, six images each | 114.1 s | 0.105 samples/s | 12.94 GB combined | 12/12 exact text matches |
| Native `batch_generate` | failed before inference | n/a | n/a | n/a |

The sharded run added only **2.1% throughput** while doubling model memory.
Contention on the single Metal/GPU path dominated, so it is not the selected
default. Native batching at batch sizes 2 and 4 hit an `image_grid_thw` indexing
error in MLX-VLM/Qwen processing before generation.

Keep one resident model and sequential requests for correctness and memory
efficiency. Revisit true batching only after the MLX-VLM/Qwen processor supports
it; rerun the benchmark after runtime upgrades rather than assuming batching
will help.
