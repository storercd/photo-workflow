# Live mode (developer note)

Live mode is a third editor mode next to Crop and Review. Photos arrive in a **Live
folder**, move through a staged background pipeline, and are viewed/cropped in the
editor. This note covers the framework and how a feature plugs in. The foundation ships
with **every feature off** and every stage a no-op; features are added one at a time.

## Layout

The Live folder defaults to the camera folder's path with only the last folder name
replaced by `live` (`photo_workflow.live.layout.default_live_folder`); override it in
Preferences → Live.

```text
live/
  incoming/                 landing folder for new uploads (not yet renamed)
  *.CR3 / *.CR2            RAW files copied straight into live/ are ingested like uploads
  2026/10/20261031/         date folder (same naming as memory-card import)
    input/                  renamed originals (+ .xmp sidecars)
    denoise/  mask/  lighting/  output/  export/    per-stage outputs
```

Renaming is the first thing that happens to a new file (`live/ingest.py` reuses
`memory_card_copy.build_capture_dir/build_target_filename`); an existing target is
overwritten. Clean empties the entire configured Cloudflare R2 bucket (including unrelated
objects), even when Cloud Sync is switched off, then wipes the whole Live folder, input
included. If no R2 settings are configured, it cleans only the Live folder. If bucket
cleanup fails, the local folder is left intact; some bucket objects may already be deleted.

## Stages

`FTP → Denoise → Mask → Lighting/Color → AutoCrop → Export → CloudSync`
(`photo_workflow.live.stages.StageId`). Every stage has a toggle. All are off by default except AutoCrop, which is on unless
the user switches it off to save processor time (a disabled AutoCrop passes through, so Export
and viewing use whatever crop already exists).
A stage starts on an image as soon as the image is eligible. Its input is the most
advanced earlier output that exists (disabled/missing/skipped stages are passed over, down
to the original), so later stages and the viewer always have something to use.
Export and CloudSync are *blocking*: while they are off, images wait there. Other stages
pass images through when off, but every image that has reached an off feature still counts
in that feature's queue as well as the one it is really at. The counts of off features blink
in the status panel, showing the work that turning them on would add.

Regenerating a stage's output (`pipeline.invalidate`) resets every downstream stage for
that image and re-runs them immediately; stale in-flight results are discarded. The photo
open in the editor is always served first (`pipeline.prioritize`), so regenerating it
never waits behind the rest of the queue.

## Failure model

A raised exception is retried with a short backoff (0.5 s, 1.5 s, 4 s). If it still
fails (or `PermanentStageError` is raised) the image is marked failed (grayed with a large
warning in the editor) and the **feature halts** with a red exclamation. Toggling the
feature off clears the error; toggling it on again retries the failed images. Everything
is logged to `~/Library/Logs/photo-workflow/live.log`. Non-fatal problems use
`job.warn(...)` / `host.warn(...)` and appear in the warning list (⚠ button).

## Idle Processing

An option (**off by default**) that only processes while you are idle. Switch it on with
the **Idle Processing** toggle button in the Live status panel or the checkbox in
Preferences → Live (they stay in sync and both persist `idle_processing`); the delay is set in
Preferences. The name is the single constant `IDLE_PROCESSING_LABEL` in `live/settings.py`. While the option is on, `IdleMonitor`
(`editor/live_ui.py`) holds the pipeline (`LivePipeline.set_held`) whenever the mouse
moved, or a click, key press or scroll happened, within the idle delay (default 3 s,
`idle_delay_seconds`). Once everything has been still for that long the hold is released
and waiting work starts at once. A hold only stops *new* jobs from starting, so running
jobs finish; arriving files are still ingested and queued. The status panel shows an italic
"Waiting for idle" line while held (counts do not blink for this).

## Writing a feature

Add one file, `src/photo_workflow/live/features/<name>.py`. Every non-underscore module in
that package is imported at start-up; nothing else needs editing.

```python
from photo_workflow.live.api import StageImplementation, StageJob, StageRegistry, StageResult
from photo_workflow.live.stages import StageId


class Denoise(StageImplementation):
    def process(self, job: StageJob) -> StageResult:
        out = job.output_path(suffix=".dng")   # live/.../denoise/<name>.dng, folder created
        ...                                    # read job.source, write out (overwrite is fine)
        return StageResult.done(out)           # last output is what later stages/viewer use

    # Optional, for features that run a service while enabled (e.g. the FTP server):
    def start(self, host): ...                 # host.ingest(path) hands over an upload
    def stop(self): ...


def register(registry: StageRegistry) -> None:
    registry.register(StageId.DENOISE, Denoise())
```

Rules: `process` runs on a worker thread (never touch Qt); read settings from
`job.settings` (credentials come from the system keychain); return
`StageResult.skipped()` when there is nothing to do; raise to fail. Lighting writes its
display-oriented JPEG to `output/` (`job.output_path("output", ".jpg")`); Export output is
never used for viewing. AutoCrop writes the crop into the photo's XMP sidecar.

Bump the class attribute `revision` (default 1) when a change makes earlier output out of
date; after a restart, photos finished by an older revision are regenerated along with
everything downstream.

## Preprocessing features

Three stage modules live in `live/features/`: `denoise.py`, `mask.py`, `lighting.py`.
Intermediates are 16-bit scene-linear sRGB TIFFs (`live/imaging.py`; RAW is developed with
LibRaw via `rawpy`: camera white balance, no tone curve, cropped to the active area).

- **Denoise** → `denoise/<name>.tif`: darktable's profiled denoise (automatic
  non-local means with the camera's noise profile) through `darktable-cli`
  (`live/darktable.py`; found via `DARKTABLE_CLI`, `PATH`, or `/Applications` or
  `~/Applications`). It is exported as a 16-bit sRGB TIFF with no tone mapping and decoded to
  linear. darktable is required for RAW files (a missing or failing install fails the stage).
  Non-RAW sources use a built-in non-local-means filter on a luma/chroma split.
- **Lighting/Color** ends with a neural cleanup (`live/neural.py`): SCUNet (torch + spandrel,
  Apple MPS when available, weights downloaded once to `~/.cache/photo-workflow/models`)
  removes colour speckle; its chroma is used with a 50/50 luma mix and a light unsharp mask.
  Takes roughly a minute per 24 MP photo. The auto lighting also applies a skin-tone adjustment.
- **Mask** → `mask/<name>.tif`: Apple Vision (`VNGenerateForegroundInstanceMaskRequest`,
  macOS only, `pyobjc-framework-Vision`) finds the main subject; everything outside it is
  scaled by -0.25 stop in linear light. No subject is an expected case, not a
  warning: the stage is `StageResult.skipped` (later stages use the earlier source) and the
  viewer shows a small amber "Mask not applied: no subject detected" badge (top right) for that
  photo while Mask is enabled. Real mask errors are still failures.
- **Camera look** (`imaging.match_camera_look`): linear data has no tone curve or picture
  style, so shown plainly it is dark and flat next to the camera's own JPEG. Wherever a
  RAW or linear intermediate becomes a display image (Lighting/Color input, Export without
  Lighting), a monotonic per-channel curve is fitted from it to the RAW's embedded JPEG
  and applied at full size, so the starting point matches the camera's rendering. It falls
  back to the plain sRGB encoding if the embedded preview is missing or a different shape.
- **Lighting/Color** → `output/<name>.jpg` (quality 95, 4:4:4, sRGB profile): reuses
  `editor/lighting.py` (`estimate_adjustment`/`apply_adjustment`/`gains_from_kelvin`). Settings:
  `auto_lighting` (default on) and `color_temperature` (Kelvin override, default none).

`live/detection.py` is the shared detection API: Mask publishes normalized subject (and ball)
boxes per photo and ball type; Automatic Cropping calls `get_detection(photo, ball_type=...)` or
`detect_photo(photo, source, ball_type=...)` (detects and caches when missing).

Right-click the editor's **Ball** button to select **Volleyball** (the default) or
**Basketball**, alongside ring color and sensitivity. The selection persists and also
controls ball detection for Mask and Automatic Cropping. Changing it clears the editor's
ball results and invalidates Mask and downstream Live outputs. Volleyball retains its
green/white/dark panel check and original circle sizes; basketball looks for orange circles
contrasting with their surroundings and searches a larger size range. This is a heuristic,
not a trained sports detector: occluded balls can be missed and similarly colored round
objects can produce false positives.
## Quick and full lighting

Lighting is two stages. **Lighting (quick)** tones the image in seconds and writes
`lighting/output/`. **Lighting (full)** (off by default) neural-cleans that JPEG and overwrites
it under the same name. Full is a `background` stage: later stages do not wait for it, and when it
finishes they are invalidated and rerun from its output, so AutoCrop, Export and Cloud Sync run
twice per photo.

Running jobs are cancelled cooperatively: when a stage is invalidated (for example a new white
balance), the old job raises `StageCancelled` at its next progress report instead of finishing,
and the stage reruns with the new settings.

## AutoCrop

`live/features/autocrop.py` computes a crop per photo and writes it to the XMP sidecar via
`editor/metadata.write_photo_crop(..., source="auto")`; scoring is the fixed, Qt-free
`live/autocrop_scoring.py` (spec: lead room, size, ball, thirds, edge tension, headroom).
Only ratios from Preferences → Live are used. Options: *include the ball* and *Force
automatic crop*; changing either (or the ratios) re-runs AutoCrop on every photo.

- **Manual vs auto:** sidecars carry `pwf:CropSource` (`manual`/`auto`, namespace in
  `editor/resources/photo_workflow_xmp.config`). `write_photo_crop` defaults to `manual`, so
  Crop mode needs no changes. A crop without a marker predates auto crop and counts as manual.
  `is_manual_crop` is what the stage checks; it always computes, but only overwrites a manual
  crop when Force is on.
- **Viewer indicator:** in Live mode the crop frame is blue with an "Auto crop" label while
  the sidecar is marked `auto`, and white with "Manual crop" otherwise. Any edit (crop or
  angle) saves as manual, so the frame flips to manual at once.
- **Detection:** the stage uses a `Detector`. The default (`SharedDetector`) reads
  `live.detection.get_detection(photo, ball_type=...)` (cached by Mask) or runs
  `detect_photo(photo, source, ball_type=...)`
  on the best source, and converts the normalized boxes to pixels of the photo's displayed
  size with `BoundingBox.to_pixels`. The ball is only used with the ball option; direction is
  unknown (0). With no subject, or no detection backend, the stage skips with a warning and
  leaves the sidecar untouched.

## Code map

| Module | Role |
| --- | --- |
| `live/stages.py` | stage ids, order, specs, subfolders |
| `live/pipeline.py` | Qt-free framework (state, invalidation, retries, snapshot) |
| `live/api.py` | extension interface above |
| `live/settings.py` | Live settings; secrets in keychain (`keyring`) |
| `editor/live_ui.py` | controller, status panel, hide/show tab, Clean confirmation |
| `editor/app.py` | Live mode toggle, Live photo list, failure overlay |

Finished stage progress is saved to `<live folder>/.pipeline-state.json` (`live/persistence.py`)
and restored at launch, so a restart does not redo finished work. A stage is redone when its
output file is missing, the original changed, its feature was toggled while the app was closed
(Denoise, Mask, Lighting/Color), or the AutoCrop options changed.

## FTP feature

`live/features/ftp.py` runs a `pyftpdlib` server while the FTP feature is on (off by
default; set the username, password and port in Preferences → Live). Point the camera at
the machine's LAN address and the configured port, passive mode, with the same login.
Uploads are staged in `incoming/.ftp-uploading` and moved to `incoming` only when the
transfer completes, then passed to `host.ingest`. Only loopback, private and link-local
peers may connect; the account can upload but not delete or create folders. A dropped
connection mid-upload is discarded and shown as a warning. Passive data ports are
60000–60099. The address and port to enter on the camera are shown under the FTP row of the
status panel while the server runs (`StageImplementation.status_text`, polled through
`LivePipeline.stage_info`) and logged at start; changing credentials or the port takes effect
after toggling FTP off and on.

## Export and Cloud Sync

**Export** (`features/export.py`) renders each photo's best source (the Lighting/Color JPEG,
else the Mask or Denoise 16-bit linear TIFF encoded to sRGB, else the RAW's largest embedded
JPEG; no RAW developer is bundled) with the crop and straighten angle from its XMP sidecar
(written by AutoCrop or by hand) into a q95 JPEG in `export/`. Saving a crop in the editor
re-runs Export and Cloud Sync for that photo.

**Cloud Sync** (`features/cloud_sync.py`) follows `storercd/photo-portal`'s `sync/sync.py`:
for each exported image it uploads `photos/{thumb,med,web,full}/<stem>-<hash>.jpg` (long
edges 600/1200/2000 px plus the untouched export) to the private R2 bucket from Live
settings, skipping keys that already exist and deleting keys of older exports. The only
filter is *Cloud Sync minimum stars* (`r2_min_rating`, read from the sidecar's
`xmp:Rating`): photos below it are deleted from the bucket. Saving a rating in the editor
re-runs Cloud Sync for that photo. Incomplete R2 settings halt the feature immediately.

## Bypass

Starred frames can skip the automatic result and go out as your own edit
(`live/bypass.py`; spec: Preferences → Live → *Bypass minimum stars*, **Off** by default,
3 or 4 suggested).

- **bypass-input/** (in the Live folder): every photo whose sidecar rating is at or above the
  threshold is hard-linked (copied across volumes) here with a copy of its sidecar, checked on
  each poll. Editing is optional. Dropping the rating below the threshold withdraws an
  untouched copy; a photo already sent is never staged again. Deleting a staged file keeps it
  out until the next restart.
- **bypass-output/**: point the Lightroom export preset here (JPEG, file name = original
  name). Files whose size and time stopped changing are sent straight to R2 by
  `CloudSync.send_direct` (needs Cloud Sync on and not halted; it waits while Idle Processing
  holds the pipeline). Failed uploads raise a warning and retry only once the file changes.
- **One canonical copy:** the upload uses the same `<stem>-<hash>` keys as the auto version and
  deletes the older keys of that stem, so the bypass replaces the auto version. The sent files
  are recorded in `.bypass-sent.json`; Cloud Sync skips any photo recorded there (even below the
  star filter), so a later auto export or re-run never overwrites it.
- **UI:** the status panel shows `↓ waiting in bypass-input  ↑ sent through bypass-output`
  with **In** and **Out** buttons that open the folders.

## Follow latest photo

The status panel's "Follow latest photo" checkbox (persisted as
`live/follow_latest`, off by default) jumps the viewer to the newest arrival.
It is skipped while there are unsaved edits.

## Investigation notes

### Rating and metadata propagation

- The rating lives only in the original's XMP sidecar (`input/<name>.xmp`, `xmp:Rating`); the
  editor writes it with `write_photo_rating`. No stage copies the sidecar: Denoise, Mask and
  Lighting write beside the original and AutoCrop writes the crop into the same sidecar, and
  Export and Cloud Sync read the sidecar when they run. So changing a rating never needs
  writing to staged copies or reprocessing; saving it just re-runs Cloud Sync for that photo
  (already wired in `_rating_save_finished`), which re-reads the sidecar.
- Gaps: the rating is **not** written into the exported JPEG (Export carries only the
  preview's EXIF), so the `full` tier in the bucket has no rating, and a rating changed after
  an export is only reflected through the filter. The bypass copy gets a *snapshot* of the
  sidecar at staging time, so ratings changed afterwards are not synced to it; Lightroom's
  export carries whatever rating it holds.
- Leaning (one small metadata file holding rating and crop, denoise excluded) matches how it
  already works: the sidecar *is* that file. If a rating in the exports is wanted, write
  `XMP:Rating` in `Export.save_jpeg`'s output (exiftool is already used elsewhere), with the
  crop already baked in.

Auto lighting speed was set aside for now.
