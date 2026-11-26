# photo-workflow

Daily photo processing workflows.

## Development

Create a Python 3.13 environment, then install the package and development tools:

```bash
python3.13 -m pip install -e .[dev]
```

Run checks:

```bash
ruff check .
pytest
```

## Dashboard

Launch the visual dashboard to run the workflow and open related tools without the
command line:

```bash
uv run photo-workflow-dashboard
```

The dashboard provides:

- **Launch** icons that open FastRawViewer, Photo Workflow Editor, Lightroom Classic,
  Photoshop, and Aftershoot with a click. Non-crop apps are opened by name via macOS
  Launch Services (`open -a`), so exact install paths aren't required.
- An **"Open last imported folder in supporting apps"** checkbox, enabled once an
  import has completed. When checked, launchers marked `supports_target_folder`
  (FastRawViewer and Photo Workflow Editor by default) open directly into the just-
  imported folder — FastRawViewer opens its first file, and the editor opens the
  folder itself. Uncheck it (or leave it off before any import) to open those apps
  normally. Other apps (Lightroom, Photoshop, Aftershoot) always open neutrally.
- An **Import Memory Card** button that runs the same steps as `photo-workflow-run`
  (rejected-folder assessment, memory-card import, video-note generation, and a disk
  space report), enabled automatically whenever a memory card is detected under
  `card_mount_root`.
- A **Purge Rejected…** button, enabled whenever `_Rejected` folders are found under
  the configured camera root. It opens a review dialog listing each folder with its
  reclaimable space so you can deselect any folders you want to keep before purging.

A live log panel at the bottom shows progress as each stage runs, and launch failures
(e.g. an app name that doesn't match what's installed) are reported in the status bar
and log instead of failing silently.

Configure the launcher icons in [photo-workflow.toml](photo-workflow.toml):

```toml
[[dashboard.apps]]
name = "Aftershoot"
app_name = "Aftershoot"

[[dashboard.apps]]
name = "Photo Workflow Editor"
command = ["photo-workflow-editor"]
supports_target_folder = true
```

Each entry needs exactly one of `app_name` (an installed macOS application name) or
`command` (an explicit command to run), plus an optional `supports_target_folder`
(defaults to `false`) to opt that launcher into the target-folder checkbox above.

## Workflow

The workflow now runs in three steps:

1. Detect a mounted memory card, copy its files to a temporary staging directory
	on the target volume, read their capture timestamps, move them into capture-date
	folders, verify the import, delete the copied files from the card, eject the card,
	and report remaining disk space.
2. Scan the dated camera folder for `.mp4` files. Short clips produce `.tif`
	transcription notes; longer clips produce `.tif` reminder cards containing
	five evenly spaced video frames. Generated cards are placed with the photos,
	and the videos are moved into the dated folder's `videos` subfolder.
3. Assess any `_Rejected` folders under the configured camera root, report the
	reclaimable disk space for each folder and the total, and optionally purge
	them.
4. Open the processed dated camera folder in Finder after all steps complete.

By default it uses today's folder under:

```bash
/Users/christopherstorer/working/camera/YYYYMMDD
```

You can override that base folder with [photo-workflow.toml](photo-workflow.toml):

```toml
[workflow]
camera_root = "/Users/christopherstorer/working/camera"

[memory_card_copy]
card_mount_root = "/Volumes"
low_disk_warning_gb = 30.0
low_disk_warning_percent = 5.0
copy_verification = "basic"
halt_on_insufficient_space = true
ignored_extensions = [".ctg", ".log", ".tmp"]

[video_notes]
max_duration_seconds = 10.0
transcription_model = "mlx-community/whisper-medium-mlx"
```

`copy_verification = "basic"` checks file existence and size after copy. Set it
to `"crc32"` to read both source and destination and compare CRC32 checksums.
`ignored_extensions` skips known non-media sidecar files during copy and delete.
`halt_on_insufficient_space = true` stops an import before copying when the target
volume has fewer free bytes than the planned source files require.
Imported filenames use `YYYYMMDD_HHMMSS_FF_original-name.ext`, where `FF` is
hundredths of a second. Capture time comes from `DateTimeOriginal`, `CreateDate`,
or `MediaCreateDate`, in that order. Files without usable metadata fall back to
their preserved filesystem modification time and produce a warning. A source
folder name is added only if two complete destination filenames still collide.

Staging directories are hidden under `camera_root` so final moves stay on the
same volume. They are removed after the run, including when an import fails.

Run it with:

```bash
uv run photo-workflow-run
```

Add `--purge-rejected` to delete the assessed `_Rejected` folders after the
report is logged:

```bash
uv run photo-workflow-run --purge-rejected
```

Remove unused `.jpg` camera companion files beneath a root folder with:

```bash
uv run photo-workflow-purge-jpegs /path/to/photos
```

The command reports the number of files and disk space recovered. Add
`--dry-run` to report what would be removed without deleting files. When the
root is omitted, it uses the configured `workflow.camera_root`.

### Import action tags

The historical external-process workflow is defined as
[Photo Action Tagging V1](docs/photo-action-tagging-v1.md). The production
contract is [Photo Action Tagging V2](docs/photo-action-tagging-v2.md); V2
includes the one-time migration mapping and removes V1 player tags on a
successful update.

For one-time historical V1 migration, import a V1 photo action label JSON file
into the `.xmp` sidecars of the matching RAW files:

```bash
uv run photo-workflow-import-action-tags labels-evcc-edmonds-2026-11-04.json
```

For production V2 tagging, use the selected local Qwen action and player
pipelines on the RAWs in one folder:

```bash
uv run photo-workflow-sports-tags /path/to/folder \
  --sport volleyball --min-stars 2
```

The command processes only CR2/CR3 files at the selected minimum star rating,
halts on the first failure, writes `Sport`, `Action`, `ActionFamily`, and
`ObservedPlayers`, and retains XMP originals until the batch completes. Add
`--dry-run` to verify the selected set without changing sidecars.

External V2 producers can apply the same strict writer path with:

```bash
uv run photo-workflow-import-sports-tags-v2 labels-v2.json
```

Use the dedicated one-time migration command for historical V1 JSON; it
converts the records through V2 and removes V1 player tags on successful write:

```bash
uv run photo-workflow-migrate-sports-tags-v1 labels-v1.json --sport volleyball
```

Each record's `file` is mapped to its sidecar by dropping everything after the `CDS#####` frame number (hash, virtual-copy `-2` markers) and searching the date folders (`YYYY/MM/YYYYMMDD*`) under
`workflow.camera_root`, then `workflow.archive_root`. Existing `Action`,
`ActionNotes` (from `action_notes`), `PrimaryPlayer`, `InvolvedPlayer`, `Player` and `BallInFrame` tags are removed
from `dc:subject`, `lr:weightedFlatSubject` and `lr:hierarchicalSubject`, then
replaced with the incoming values. Sidecars with no `Project:` tag are reported
as failures and left untouched. When two records map to the same sidecar (virtual copies), a warning is logged and `action_tags.duplicate_record_winner` (`"first"` by default, or `"last"`) decides which record's tags are kept. Any record field the importer does not know about aborts the run before anything is written. Use `--dry-run` to preview.

Run the steps individually with:

```bash
uv run photo-workflow-memory-card-copy
uv run photo-workflow-short-video-notes
uv run photo-workflow-benchmark-transcription
```

The benchmark command defaults to `video-test/` and compares `tiny`, `small`,
and `medium` MLX Whisper models. You can override both the folder and models:

```bash
uv run photo-workflow-benchmark-transcription video-test \
	mlx-community/whisper-tiny-mlx \
	mlx-community/whisper-small-mlx \
	mlx-community/whisper-medium-mlx
```

This workflow requires `exiftool`, `ffmpeg`, and `ffprobe` to be available on `PATH`.

## Rapid Crop Tool

Launch the folder-oriented crop editor with an optional starting folder or photo:

```bash
uv run photo-workflow-editor /path/to/photo/folder
```

When launched without arguments, the app remembers and reopens the folder and photo from
your last session. Folders and individual `.CR2` or `.CR3` photos can also be dropped onto the app
window. A dropped photo opens its parent folder with that photo selected. Pass `--debug` to display
the diagnostic status bar at the bottom of the window showing cache and worker states.

The app supports Canon `.CR2` and `.CR3` files and uses embedded JPEG previews.
For CR3, it uses the embedded `JpgFromRaw` preview (with `PreviewImage` fallback);
for CR2, it uses the embedded `PreviewImage`. Star-rating thresholds and
Lightroom color-label filters can be combined; the photo count indicates when
the visible list is filtered. Use the angle slider to rotate the image beneath
the crop, Auto to apply a detected horizon, or Show to select a suggested line.
The optional Live Preview displays the cropped result in place of the crop view
(still pannable); turn off "Live Preview replaces the crop view" in Preferences
to show it beside the crop view instead. Revert restores the
crop and angle from when the current photo was opened.

Use `Left`/`Right` to navigate, `L` to toggle ratio lock, `S` to toggle
snapping, `P` to toggle Live Preview, and `1`-`8` to select a configured ratio.
`A` auto-levels and `H` shows horizon candidates. `Command+O` opens a folder and
`Command+S` saves the current crop. Crop and rotation changes are written to
Lightroom-compatible XMP sidecars, creating one on the first edit when needed;
RAW files are not modified. ExifTool must be on `PATH`.

Configure ratios, the relative snap tolerance, ratio-switch growth behavior, the
Live Preview layout, and the optional Lightroom catalog in **Preferences**
(`Cmd+,`, or Tools > Preferences…). These are stored per user via `QSettings`
(not in the repo). On first launch, any existing `[crop_tool]` section in
`photo-workflow.toml` is imported once as a starting point; after that the TOML
section is ignored.

Pressing a ratio hotkey (`1`-`8`) after hand-drawing a crop grows the crop
outward to the preset ratio by default, keeping every edge you already
placed, up to the image bounds. Turn off "Grow crop" in Preferences to
instead shrink the crop to fit within its drawn bounds.

### Live mode (work in progress)

The toolbar's broadcast-tower button switches the editor to **Live mode**, which works on
photos in a Live folder (next to the camera folder, named `live`) and shows a status panel
for the staged Live pipeline. All Live features are off by default and are enabled one at a
time from the panel. Configure the folder and FTP/R2 credentials under Preferences → Live.
See [docs/live-mode.md](docs/live-mode.md) for the developer note on adding a stage.

## Fonts

The note renderer resolves fonts in this order:

1. `PHOTO_WORKFLOW_FONT_PATH`, if set
2. System font fallbacks
3. A cached downloaded font installed by this project

Install the default cached font once with:

```bash
uv run photo-workflow-install-font
```
