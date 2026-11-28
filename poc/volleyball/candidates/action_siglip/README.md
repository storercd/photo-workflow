# SigLIP 2 action candidate

Zero-shot, image-level ranking of the eleven V1 actions using the public
[`google/siglip2-base-patch16-224`](https://huggingface.co/google/siglip2-base-patch16-224)
checkpoint at revision `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`
(Apache-2.0). No training and no Luna labels are used for prompts or decisions.
The checkpoint is downloaded on first run; image inference is local.

Run from the repository root (the dependencies are isolated from the project):

```bash
uv run --no-project --python 3.12 \
  --with torch==2.7.1 --with transformers==4.51.3 \
  --with Pillow==11.2.1 --with sentencepiece==0.2.0 \
  python poc/volleyball/candidates/action_siglip/run.py
```

The manifest's previews must exist and match their SHA-256 hashes. See the
parent README for the dataset builder. Auto selects Apple MPS when available,
otherwise CPU; use `--device cpu` to force CPU. The model revision, software
versions, device, preprocessing and one-time model/text setup time are recorded
in every result. Per-image latency includes reading and hashing the JPEG,
preprocessing, image inference and copying scores to CPU; it excludes setup.

Each action has three fixed descriptions based on the V1 definitions. Native
prompt logits and sigmoid scores are retained alongside the mapping, and
`predictions` contains all eleven labels ranked by their mean prompt sigmoid.
These scores are neither calibrated action probabilities nor mutually
exclusive; images can contain several actions. The rank is a hypothesis, not a
player-level prediction. `status` defaults to `abstained` for every image
because no independently calibrated confidence threshold exists. An optional
`--min-margin` enables an **uncalibrated** top-two mean-score margin heuristic,
which must not be tuned against Luna or this evaluation manifest. Human review
or a separate labeled calibration set is needed before accepting predictions.

The JSONL output is intentionally git-ignored. Per-image failures are written
as `error` results and cause a nonzero exit; model initialization failures also
stop the run. No few-shot training is performed.

Focused tests: `python3 -m unittest discover -s poc/volleyball/candidates/action_siglip`.

## Pilot run

On an Apple M3 Pro (36 GiB memory), MPS, Python 3.12.9, PyTorch 2.11.0,
Transformers 4.51.3 and Pillow 11.2.1, the 100-image manifest produced 100
rankings and no errors. The default uncalibrated policy abstained on all 100.
Median image latency was 33.6 ms and p95 was 53.2 ms, with a 1,556.5 ms first
image and 4,904.1 ms setup (excluding checkpoint download). This demonstrates
local throughput, not action accuracy; viability for automatic labels remains
unproven until independent human review and calibration.
