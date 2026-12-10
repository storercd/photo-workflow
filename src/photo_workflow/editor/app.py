"""Fast folder-oriented RAW crop application."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import qtawesome as qta
from PySide6.QtCore import (
    QBuffer,
    QByteArray,
    QEvent,
    QIODevice,
    QObject,
    QPoint,
    QProcess,
    QRectF,
    QRunnable,
    QSettings,
    QSize,
    Qt,
    QThreadPool,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QDesktopServices,
    QIcon,
    QImage,
    QImageIOHandler,
    QImageReader,
    QKeyEvent,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPixmap,
    QShortcut,
    QTransform,
)
from PySide6.QtWidgets import (
    QApplication,
    QColorDialog,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from photo_workflow.config import load_workflow_config
from photo_workflow.editor import toolbar_icons
from photo_workflow.editor.ball import (
    DEFAULT_SENSITIVITY,
    SENSITIVITY_HIGH,
    SENSITIVITY_LOW,
    SENSITIVITY_MEDIUM,
    BallCandidate,
    BallType,
    detect_ball_candidates,
)
from photo_workflow.editor.horizon import (
    HorizonCandidate,
    detect_horizon_candidates,
    qimage_to_rgb_array,
)
from photo_workflow.editor.lighting import (
    MAX_KELVIN,
    MIN_KELVIN,
    REFERENCE_KELVIN,
    LightingAdjustment,
    auto_light_image,
)
from photo_workflow.editor.lightroom import (
    find_lightroom_preview,
    xmp_lacks_catalog_edits,
)
from photo_workflow.editor.live_ui import LiveController, LiveDock, warning_rows
from photo_workflow.editor.metadata import (
    PhotoMetadata,
    extract_preview,
    read_as_shot_kelvin,
    read_photo_metadata,
    read_photo_notes,
    read_photo_ratings,
    read_photos_with_notes,
    write_photo_crop,
    write_photo_label,
    write_photo_notes,
    write_photo_rating,
)
from photo_workflow.editor.model import (
    AspectRatio,
    CropRect,
    aspect_ratio_for_crop,
    closest_aspect_ratio,
    crop_aspect_ratio,
    fit_crop_to_ratio,
    rotated_image_size,
    transform_crop_for_rotation,
)
from photo_workflow.editor.preferences import (
    CropPreferences,
    PreferencesDialog,
    is_mouse_binding,
    load_preferences,
    mouse_button_for_binding,
    save_preferences,
)
from photo_workflow.editor.view import CroppedPreview, CropView
from photo_workflow.live.darktable import terminate_active
from photo_workflow.live.features.mask import NO_SUBJECT_MESSAGE
from photo_workflow.live.layout import IMAGE_SUFFIXES
from photo_workflow.live.logs import configure_live_logging
from photo_workflow.live.settings import LiveSettings, load_live_settings, save_live_settings
from photo_workflow.live.stages import StageId

PREVIEW_TAGS_BY_SUFFIX = {
    ".cr2": ("PreviewImage",),
    ".cr3": ("JpgFromRaw", "PreviewImage"),
}
RAW_SUFFIXES = set(PREVIEW_TAGS_BY_SUFFIX)
DropTarget = tuple[Path, Path | None]
PREVIEW_CACHE_SIZE = 32
MAX_IN_FLIGHT_PREVIEWS = 3
PREFETCH_FORWARD_COUNT = 8
PREFETCH_REVERSE_COUNT = 4
SAVE_DELAY_MS = 350
PREVIEW_MAX_DIMENSION = 2560
RATIO_MATCH_TOLERANCE = 0.005
AUTO_LEVEL_KEY = Qt.Key.Key_A
SHOW_HORIZON_KEY = Qt.Key.Key_H
BALL_DETECTION_KEY = Qt.Key.Key_B
AUTO_LIGHT_KEY = Qt.Key.Key_E
WB_SLIDER_MIN_KELVIN = 3000
WB_SLIDER_MAX_KELVIN = 5000
DEFAULT_BALL_RING_COLOR = "#ff6b9d"
TOGGLE_LIVE_PREVIEW_KEY = Qt.Key.Key_P
XMP_DIRTY_WARNING = (
    "⚠ LIGHTROOM EDITS NOT SAVED TO XMP\nSave metadata in Lightroom (Cmd+S) first"
)
FLAG_COLOR_KEY = Qt.Key.Key_G
FULL_SCREEN_KEY = Qt.Key.Key_F
TOGGLE_TOOLBARS_KEY = Qt.Key.Key_Tab
COPY_PREVIOUS_CROP_KEY = Qt.Key.Key_C
NOTES_KEY = Qt.Key.Key_N
COLOR_LABELS = ("Red", "Yellow", "Green", "Blue", "Purple")
COLOR_LABEL_HEX = {
    "Red": "#e45858",
    "Yellow": "#e5bd48",
    "Green": "#55e39f",
    "Blue": "#5297e8",
    "Purple": "#aa70d6",
}
DEFAULT_FLAG_COLOR = "Red"
# Lightroom / FastRawViewer: 6 red, 7 yellow, 8 green, 9 blue.
REVIEW_COLOR_KEYS = {6: "Red", 7: "Yellow", 8: "Green", 9: "Blue"}


def shortcut_modifier() -> str:
    """Return the conventional modifier label for the current platform."""
    return "⌘" if sys.platform == "darwin" else "Ctrl+"


def key_hint(key: Qt.Key) -> str:
    """Return the platform-native tooltip label for a keyboard key."""
    return QKeySequence(key).toString(QKeySequence.SequenceFormat.NativeText)


class WorkerSignals(QObject):
    """Signals emitted by background preview and save jobs."""

    metadata = Signal(str, object)
    preview = Signal(str, object, bool)
    preview_source = Signal(str, str)
    preview_adjusted = Signal(str, object, object, object)
    as_shot_kelvin = Signal(str, float)
    xmp_dirty = Signal(str, bool)
    error = Signal(str, str)
    finished = Signal(str)
    saved = Signal(str, int, object, float, str)
    horizon = Signal(str, object, str, bool)
    ball = Signal(str, object, int, int, str)
    ratings = Signal(int, object, str)
    rating_progress = Signal(int, int, int)
    label_saved = Signal(str, object, str)
    notes_scanned = Signal(int, object)
    rating_saved = Signal(str, int, str)


class ClickableLabel(QLabel):
    """A label that emits a signal when clicked with the left mouse button."""

    clicked = Signal()

    def mouseReleaseEvent(self, event: object) -> None:
        """Emit `clicked` when the release occurs inside the label."""
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(
            event.position().toPoint()
        ):
            self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class RatingFilterPanel(QWidget):
    """Compact pair of rating filters with an overlay for the initial scan."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize a filter row and its scan-status veil."""
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.scan_overlay = QProgressBar(self)
        self.scan_overlay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scan_overlay.setStyleSheet(
            "QProgressBar { background: #202427; color: #f4f2ec; "
            "border: 1px solid #777; text-align: center; } "
            "QProgressBar::chunk { background: #3d5f7d; }"
        )
        self.scan_overlay.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.scan_overlay.hide()

    def resizeEvent(self, event: object) -> None:
        """Keep the scan-status veil stretched over the filter controls."""
        super().resizeEvent(event)
        self.scan_overlay.setGeometry(self.rect())
        if self.scan_overlay.isVisible():
            self.scan_overlay.raise_()

    def set_scanning(self, scanning: bool, message: str = "Scanning ratings") -> None:
        """Show or hide the scan progress bar over the filter row."""
        self.scan_overlay.setRange(0, 0 if scanning else 1)
        self.scan_overlay.setValue(0)
        self.scan_overlay.setFormat(message)
        self.scan_overlay.setVisible(scanning or message != "Scanning ratings")
        if self.scan_overlay.isVisible():
            self.scan_overlay.raise_()

    def set_progress(self, done: int, total: int) -> None:
        """Show how many photos have been scanned so far."""
        self.scan_overlay.setRange(0, max(total, 1))
        self.scan_overlay.setValue(done)
        self.scan_overlay.setFormat(f"Scanning {done}/{total}")
        self.scan_overlay.raise_()


def displayed_image_size(metadata: PhotoMetadata, rotation_angle: float) -> tuple[float, float]:
    """Return the crop-plane size after EXIF orientation and user rotation."""
    return rotated_image_size(metadata.image_width, metadata.image_height, rotation_angle)


def resolve_drop_path(path: Path) -> DropTarget | None:
    """
    Resolve a dropped folder or supported RAW file to folder and selection.

    Returns:
        The folder and optional photo to select, or `None` for unsupported paths.
    """
    if path.is_dir():
        return path, None
    if path.is_file() and path.suffix.lower() in RAW_SUFFIXES:
        return path.parent, path
    return None


def find_photo_index(photos: list[Path], selected_photo: Path | None) -> int:
    """
    Find the selected photo in a folder listing, defaulting to the first photo.

    Returns:
        The matching index or zero when no requested photo is found.
    """
    if selected_photo is None:
        return 0
    selected_path = selected_photo.resolve()
    return next(
        (index for index, photo in enumerate(photos) if photo.resolve() == selected_path),
        0,
    )


def prefetch_indices(
    photo_count: int,
    current_index: int,
    direction: int,
    *,
    forward_count: int = PREFETCH_FORWARD_COUNT,
    reverse_count: int = PREFETCH_REVERSE_COUNT,
) -> list[int]:
    """
    Return current-first indices; the forward count includes the current photo.

    Returns:
        The current index followed by bounded forward and reverse indices.

    Raises:
        ValueError: If the navigation direction is not -1 or 1.
    """
    if photo_count <= 0 or not 0 <= current_index < photo_count:
        return []
    if direction not in {-1, 1}:
        raise ValueError("Prefetch direction must be -1 or 1")

    indices = [current_index]
    indices.extend(
        candidate
        for step in range(1, forward_count)
        if 0 <= (candidate := current_index + direction * step) < photo_count
    )
    indices.extend(
        candidate
        for step in range(1, reverse_count + 1)
        if 0 <= (candidate := current_index - direction * step) < photo_count
    )
    return list(dict.fromkeys(indices))


class CropDropArea(QWidget):
    """Central app surface that accepts a folder or one RAW photo drop."""

    path_dropped = Signal(object)

    def __init__(self) -> None:
        """Enable drag-and-drop handling on the central window surface."""
        super().__init__()
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event: object) -> None:
        """Accept local URLs that resolve to a folder or supported RAW photo."""
        if self._dropped_path(event) is not None:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: object) -> None:
        """Emit the first supported folder or RAW photo from the drop."""
        resolved_path = self._dropped_path(event)
        if resolved_path is None:
            event.ignore()
        else:
            self.path_dropped.emit(resolved_path)
            event.acceptProposedAction()

    @staticmethod
    def _dropped_path(event: object) -> DropTarget | None:
        """
        Resolve the first supported local-file URL in a drag event.

        Returns:
            The resolved folder and optional photo, or `None` if unsupported.
        """
        mime_data = event.mimeData()
        if not mime_data.hasUrls():
            return None
        for url in mime_data.urls():
            if url.isLocalFile():
                resolved = resolve_drop_path(Path(url.toLocalFile()))
                if resolved is not None:
                    return resolved
        return None


def xmp_out_of_sync(catalog: Path, raw_path: Path) -> bool | None:
    """
    Return whether Lightroom develop edits are missing from the XMP.

    Lightroom's own dirty flag is ignored: it also fires for rating and label changes.

    Returns:
        `True` when edits are unsaved, `False` when in sync, `None` if not cataloged.
    """
    return xmp_lacks_catalog_edits(catalog, raw_path, raw_path.with_suffix(".xmp"))


class XmpStatusTask(QRunnable):
    """Re-check Lightroom's unsaved-metadata flag for one photo off the UI thread."""

    def __init__(self, raw_path: Path, lightroom_catalog: Path) -> None:
        """Initialize a status check for one RAW photo."""
        super().__init__()
        self.raw_path = raw_path
        self.lightroom_catalog = lightroom_catalog
        self.signals = WorkerSignals()

    def run(self) -> None:
        """Emit the flag; lookup failures are ignored."""
        try:
            dirty = xmp_out_of_sync(self.lightroom_catalog, self.raw_path)
        except Exception:
            return
        if dirty is not None:
            self.signals.xmp_dirty.emit(str(self.raw_path), dirty)


class PhotoLoadTask(QRunnable):
    """Read metadata and progressively extract preview images off the UI thread."""

    def __init__(
        self,
        raw_path: Path,
        lightroom_catalog: Path | None = None,
        temperature: float | None = None,
        live_source: Path | None = None,
        adjust_light: bool = True,
    ) -> None:
        """
        Initialize a task for one RAW photo, optionally forcing the color temperature.

        `live_source` is a Live pipeline output image shown instead of the RAW preview;
        `adjust_light` is off when that image already has lighting applied.
        """
        super().__init__()
        self.raw_path = raw_path
        self.lightroom_catalog = lightroom_catalog
        self.temperature = temperature
        self.live_source = live_source
        self.adjust_light = adjust_light
        self.reference_kelvin = REFERENCE_KELVIN
        self.signals = WorkerSignals()

    def run(self) -> None:
        """Load metadata, then emit quick and higher-quality preview images."""
        xmp_path = self.raw_path.with_suffix(".xmp")
        orientation = 1
        metadata = None
        try:
            metadata = read_photo_metadata(self.raw_path, xmp_path)
            orientation = metadata.orientation
            self.signals.metadata.emit(str(self.raw_path), metadata)
        except Exception as error:
            self.signals.error.emit(str(self.raw_path), str(error))
        self._emit_xmp_status()
        self._emit_as_shot_kelvin()
        self._emit_previews(orientation, metadata)
        self.signals.finished.emit(str(self.raw_path))

    def _emit_as_shot_kelvin(self) -> None:
        """Report the camera's white balance so auto lighting can use it as the neutral point."""
        try:
            kelvin = read_as_shot_kelvin(self.raw_path)
        except Exception:
            return
        if kelvin is not None:
            self.reference_kelvin = min(max(kelvin, MIN_KELVIN), MAX_KELVIN)
            self.signals.as_shot_kelvin.emit(str(self.raw_path), self.reference_kelvin)

    def _emit_xmp_status(self) -> None:
        """Report unsaved Lightroom edits; lookup failures are ignored."""
        if self.lightroom_catalog is None:
            return
        try:
            dirty = xmp_out_of_sync(self.lightroom_catalog, self.raw_path)
        except Exception:
            return
        if dirty is not None:
            self.signals.xmp_dirty.emit(str(self.raw_path), dirty)

    def _emit_previews(self, orientation: int, metadata: PhotoMetadata | None = None) -> None:
        """Emit a Live output, else a Lightroom cached preview, else the embedded preview."""
        if self._emit_live_preview():
            return
        reason = self._emit_lightroom_preview(metadata)
        if reason is None:
            return
        preview_tags = PREVIEW_TAGS_BY_SUFFIX[self.raw_path.suffix.lower()]
        for preview_index, tag in enumerate(preview_tags):
            try:
                image = decode_preview(
                    extract_preview(self.raw_path, tag),
                    fallback_orientation=orientation,
                )
            except Exception as error:
                if preview_index == len(preview_tags) - 1:
                    self.signals.error.emit(str(self.raw_path), str(error))
                continue
            if not image.isNull():
                self.signals.preview_source.emit(str(self.raw_path), f"Embedded {tag}{reason}")
                self.signals.preview.emit(str(self.raw_path), image, True)
                self._emit_adjusted_preview(image)
                break

    def _emit_live_preview(self) -> bool:
        """
        Emit the Live pipeline's output image for this photo, if it can be decoded.

        Returns:
            Whether a preview was emitted.
        """
        source = self.live_source
        if source is None or source.suffix.lower() not in IMAGE_SUFFIXES:
            return False
        try:
            image = decode_preview(source.read_bytes())
        except OSError:
            return False
        if image.isNull():
            return False
        self.signals.preview_source.emit(str(self.raw_path), f"Live {source.parent.name}")
        self.signals.preview.emit(str(self.raw_path), image, True)
        if self.adjust_light:
            self._emit_adjusted_preview(image)
        return True

    def _emit_adjusted_preview(self, image: QImage) -> None:
        """Emit an auto-lit copy of the embedded preview so the original stays untouched."""
        try:
            adjusted, adjustment = auto_light_image(image, self.temperature, self.reference_kelvin)
        except Exception as error:
            self.signals.error.emit(str(self.raw_path), f"Auto lighting failed: {error}")
            return
        self.signals.preview_adjusted.emit(
            str(self.raw_path), adjusted, adjustment, self.temperature
        )

    def _emit_lightroom_preview(self, metadata: PhotoMetadata | None) -> str | None:
        """
        Emit Lightroom's already-oriented cached preview when one exists.

        Returns:
            `None` when a preview was emitted, otherwise a debug-bar suffix naming
            why the embedded RAW preview is used instead.
        """
        if self.lightroom_catalog is None:
            return ""
        if metadata is None:
            return " (no metadata)"
        if is_cropped(metadata):
            return " (already cropped)"
        try:
            source = find_lightroom_preview(
                self.lightroom_catalog,
                self.raw_path,
                target_long_edge=PREVIEW_MAX_DIMENSION,
            )
            if source is None:
                return " (no Lightroom preview)"
            image = decode_preview(source.read_bytes())
        except Exception:
            return " (Lightroom lookup failed)"
        if image.isNull() or not matches_aspect(image, metadata):
            return " (Lightroom preview aspect mismatch)"
        self.signals.preview_source.emit(str(self.raw_path), f"Lightroom {source.name}")
        self.signals.preview.emit(str(self.raw_path), image, True)
        return None


class PhotoSaveTask(QRunnable):
    """Write one crop update using the application's single-threaded save pool."""

    def __init__(
        self,
        raw_path: Path,
        crop: CropRect,
        crop_angle: float,
        version: int,
    ) -> None:
        """Initialize a crop write snapshot."""
        super().__init__()
        self.raw_path = raw_path
        self.crop = crop
        self.crop_angle = crop_angle
        self.version = version
        self.signals = WorkerSignals()

    def run(self) -> None:
        """Write the XMP update and report success or failure."""
        xmp_path = self.raw_path.with_suffix(".xmp")
        try:
            write_photo_crop(
                self.raw_path,
                xmp_path,
                self.crop,
                crop_angle=self.crop_angle,
            )
            error = ""
        except Exception as exception:
            error = str(exception)
        self.signals.saved.emit(str(self.raw_path), self.version, self.crop, self.crop_angle, error)


class HorizonAnalysisTask(QRunnable):
    """Detect plausible horizon angles without blocking the interface."""

    def __init__(self, raw_path: Path, image: QImage, apply_best: bool) -> None:
        """Initialize an analysis job with an immutable preview snapshot."""
        super().__init__()
        self.raw_path = raw_path
        self.image = image.copy()
        self.apply_best = apply_best
        self.signals = WorkerSignals()

    def run(self) -> None:
        """Analyze the preview and report candidate angles or an error."""
        try:
            candidates = detect_horizon_candidates(qimage_to_rgb_array(self.image))
            error = ""
        except Exception as exception:
            candidates = []
            error = str(exception)
        self.signals.horizon.emit(str(self.raw_path), candidates, error, self.apply_best)


class BallDetectionTask(QRunnable):
    """Find ball candidates in a preview without blocking the interface."""

    def __init__(
        self, raw_path: Path, image: QImage, sensitivity: int,
        ball_type: BallType = BallType.VOLLEYBALL,
    ) -> None:
        """Initialize a job with an immutable preview snapshot."""
        super().__init__()
        self.raw_path = raw_path
        self.image = image.copy()
        self.sensitivity = sensitivity
        self.ball_type = ball_type
        self.signals = WorkerSignals()

    def run(self) -> None:
        """Detect candidates, reporting none if analysis fails."""
        try:
            candidates = detect_ball_candidates(
                qimage_to_rgb_array(self.image), sensitivity=self.sensitivity,
                ball_type=self.ball_type,
            )
        except Exception:
            candidates = []
        self.signals.ball.emit(
            str(self.raw_path), candidates, self.image.width(), self.sensitivity,
            self.ball_type.value,
        )


class PhotoLabelSaveTask(QRunnable):
    """Write one color-label update to a sidecar without touching crop fields."""

    def __init__(self, raw_path: Path, label: str | None) -> None:
        """Initialize a label write for one RAW photo's XMP sidecar."""
        super().__init__()
        self.raw_path = raw_path
        self.label = label
        self.signals = WorkerSignals()

    def run(self) -> None:
        """Write the color label and report success or failure."""
        xmp_path = self.raw_path.with_suffix(".xmp")
        try:
            write_photo_label(xmp_path, self.label)
            error = ""
        except Exception as exception:
            error = str(exception)
        self.signals.label_saved.emit(str(self.raw_path), self.label, error)


class NotesDialog(QDialog):
    """Roughly square, word-wrapped note editor where Enter accepts."""

    def __init__(self, parent: QWidget, text: str) -> None:
        """Create the dialog with `text` preselected."""
        super().__init__(parent)
        self.setWindowTitle("Notes")
        self.resize(420, 320)
        self.editor = QPlainTextEdit(text)
        self.editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.editor.installEventFilter(self)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Notes (Enter to save):"))
        layout.addWidget(self.editor)
        self.editor.selectAll()

    def eventFilter(self, watched: object, event: object) -> bool:
        """
        Accept on Enter; Shift+Enter is ignored so notes stay one paragraph.

        Returns:
            Whether the event was consumed.
        """
        if (
            watched is self.editor
            and isinstance(event, QKeyEvent)
            and event.type() == QEvent.Type.KeyPress
            and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        ):
            if not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self.accept()
            return True
        return super().eventFilter(watched, event)

    def text(self) -> str:
        """Return the entered note."""
        return self.editor.toPlainText()


class PhotoNotesSaveTask(QRunnable):
    """Write one notes keyword update to a sidecar."""

    def __init__(self, raw_path: Path, notes: str) -> None:
        """Initialize a notes write for one RAW photo's XMP sidecar."""
        super().__init__()
        self.raw_path = raw_path
        self.notes = notes
        self.signals = WorkerSignals()

    def run(self) -> None:
        """Write the notes keyword and report success or failure."""
        try:
            write_photo_notes(self.raw_path.with_suffix(".xmp"), self.notes)
            error = ""
        except Exception as exception:
            error = str(exception)
        self.signals.label_saved.emit(str(self.raw_path), self.notes, error)


class PhotoRatingSaveTask(QRunnable):
    """Write one star-rating update to a sidecar without touching crop fields."""

    def __init__(self, raw_path: Path, rating: int) -> None:
        """Initialize a rating write for one RAW photo's XMP sidecar."""
        super().__init__()
        self.raw_path = raw_path
        self.rating = rating
        self.signals = WorkerSignals()

    def run(self) -> None:
        """Write the star rating and report success or failure."""
        xmp_path = self.raw_path.with_suffix(".xmp")
        try:
            write_photo_rating(xmp_path, self.rating)
            error = ""
        except Exception as exception:
            error = str(exception)
        self.signals.rating_saved.emit(str(self.raw_path), self.rating, error)


RATING_SCAN_BATCH_SIZE = 50


class RatingScanTask(QRunnable):
    """Read sidecar star ratings and color labels for one folder in a worker."""

    def __init__(self, generation: int, raw_paths: list[Path]) -> None:
        """Initialize a scan for a snapshot of the current folder's photo list."""
        super().__init__()
        self.generation = generation
        self.raw_paths = raw_paths
        self.signals = WorkerSignals()

    def run(self) -> None:
        """Read ratings and emit them without blocking the UI thread."""
        try:
            ratings = {}
            noted: set[Path] = set()
            total = len(self.raw_paths)
            for start in range(0, total, RATING_SCAN_BATCH_SIZE):
                batch = self.raw_paths[start : start + RATING_SCAN_BATCH_SIZE]
                ratings.update(read_photo_ratings(batch))
                noted |= read_photos_with_notes(batch)
                self.signals.rating_progress.emit(
                    self.generation, min(start + RATING_SCAN_BATCH_SIZE, total), total
                )
            error = ""
        except Exception as exception:
            ratings = {}
            noted = set()
            error = str(exception)
        self.signals.notes_scanned.emit(self.generation, noted)
        self.signals.ratings.emit(self.generation, ratings, error)


class CropWindow(QMainWindow):
    """Folder-based crop editor with asynchronous preview and XMP I/O."""

    def __init__(
        self,
        initial_folder: Path | None = None,
        *,
        restore_last_session: bool = False,
        settings: QSettings | None = None,
        debug: bool = False,
        camera_root: Path | None = None,
    ) -> None:
        """Create the window, controls, and background worker pools."""
        super().__init__()
        self.setWindowTitle("Photo Workflow Editor")
        self.resize(1280, 820)
        self._settings = settings
        self._camera_root = camera_root
        self._live_settings = load_live_settings(settings)
        self._live_mode = settings is not None and settings.value("live_mode", False, type=bool)
        self._live: LiveController | None = None
        self._live_view_signatures: dict[Path, tuple[Path, int]] = {}
        self._debug = debug
        self._preferences = load_preferences(settings)
        self._ratios = self._preferences.ratios()
        self._snap_tolerance = self._preferences.snap_tolerance
        self._grow_on_ratio_change = self._preferences.grow_on_ratio_change
        self._lightroom_catalog = self._preferences.catalog_path()
        self._preview_replaces_view = self._preferences.preview_replaces_view
        self._ratio_shortcuts: list[QShortcut] = []
        self._alt_shortcuts: list[QShortcut] = []
        self._mouse_bindings: dict[Qt.MouseButton, Callable[[], object]] = {}
        self._photos: list[Path] = []
        self._all_photos: list[Path] = []
        self._photo_ratings: dict[Path, tuple[int, str | None]] = {}
        self._ratings_loaded = False
        self._rating_scan_generation = 0
        self._rating_scan_error = ""
        self._star_filter: int | None = None
        self._color_filter: str | None = None
        self._pending_filter_refresh = False
        self._current_index = -1
        self._navigation_direction = 1
        self._current_metadata: PhotoMetadata | None = None
        self._current_crop: CropRect | None = None
        self._previous_photo_crop: CropRect | None = None
        self._ratio_base_crop: CropRect | None = None
        self._current_rotation = 0.0
        self._crop_touched = False
        self._starting_crop: CropRect | None = None
        self._starting_rotation: float | None = None
        self._horizon_candidates: tuple[HorizonCandidate, ...] = ()
        self._selected_horizon_candidate = -1
        self._locked_ratio: AspectRatio | None = None
        self._current_path: Path | None = None
        self._dirty = False
        self._version = 0
        self._saved_version = 0
        self._save_busy = False
        self._saving_version = 0
        self._pending_navigation = 0
        self._pending_folder: Path | None = None
        self._pending_photo: Path | None = None
        self._close_requested = False
        self._load_pool = QThreadPool(self)
        self._load_pool.setMaxThreadCount(3)
        self._rating_pool = QThreadPool(self)
        self._rating_pool.setMaxThreadCount(1)
        self._label_pool = QThreadPool(self)
        self._label_pool.setMaxThreadCount(1)
        self._active_label_tasks: dict[Path, PhotoLabelSaveTask] = {}
        self._notes_tasks: set[PhotoNotesSaveTask] = set()
        self._active_rating_write_tasks: dict[Path, PhotoRatingSaveTask] = {}
        self._sports_process: QProcess | None = None
        self._sports_process_output = ""
        self._review_mode = (
            settings is not None and settings.value("review_mode", False, type=bool)
        )
        self._review_shortcuts: list[QShortcut] = []
        self._flag_color = DEFAULT_FLAG_COLOR
        if self._settings is not None:
            stored_flag_color = self._settings.value("flag_color", DEFAULT_FLAG_COLOR, type=str)
            if stored_flag_color in COLOR_LABELS:
                self._flag_color = stored_flag_color
        self._ball_sensitivity = DEFAULT_SENSITIVITY
        self._ball_ring_color = DEFAULT_BALL_RING_COLOR
        if self._settings is not None:
            stored_sensitivity = self._settings.value(
                "ball_sensitivity_value", DEFAULT_SENSITIVITY, type=int
            )
            if SENSITIVITY_LOW <= stored_sensitivity <= SENSITIVITY_HIGH:
                self._ball_sensitivity = stored_sensitivity
            stored_ring = self._settings.value("ball_ring_color", DEFAULT_BALL_RING_COLOR, type=str)
            if QColor(stored_ring).isValid():
                self._ball_ring_color = stored_ring
        self._load_failures: set[Path] = set()
        self._save_pool = QThreadPool(self)
        self._save_pool.setMaxThreadCount(1)
        self._active_load_tasks: dict[Path, PhotoLoadTask] = {}
        self._active_rating_tasks: dict[int, RatingScanTask] = {}
        self._active_horizon_tasks: dict[Path, HorizonAnalysisTask] = {}
        self._active_ball_tasks: dict[Path, tuple[int, int, BallType]] = {}
        self._ball_cache: dict[tuple[Path, int, int, BallType], tuple[BallCandidate, ...]] = {}
        self._active_save_tasks: dict[int, PhotoSaveTask] = {}
        self._loading: set[Path] = set()
        self._queued_loads: set[Path] = set()
        self._metadata_cache: dict[Path, PhotoMetadata] = {}
        self._preview_cache: OrderedDict[Path, QImage] = OrderedDict()
        self._preview_sources: dict[Path, str] = {}
        self._adjusted_cache: dict[Path, QImage] = {}
        self._lighting_adjustments: dict[Path, LightingAdjustment] = {}
        self._wb_override: float | None = None
        self._as_shot_kelvin: dict[Path, float] = {}
        self._xmp_dirty: dict[Path, bool] = {}
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.timeout.connect(self._start_save)
        self._build_ui()
        self._build_shortcuts()
        self._wheel_delta = 0
        QApplication.instance().installEventFilter(self)
        if self._live_mode:
            self._open_live()
        elif initial_folder is not None:
            resolved = resolve_drop_path(initial_folder)
            if resolved is not None:
                self.open_folder(resolved[0], resolved[1])
            else:
                self.open_folder(initial_folder)
        elif restore_last_session:
            self._restore_last_session()

    def _restore_last_session(self) -> None:
        """Restore the last viewed folder and photo from settings if accessible."""
        if self._settings is None:
            return
        last_folder_val = self._settings.value("last_folder", type=str)
        if not last_folder_val:
            return
        folder = Path(last_folder_val)
        if not folder.is_dir():
            return
        last_photo_val = self._settings.value("last_photo", type=str)
        photo = Path(last_photo_val) if last_photo_val else None
        if photo is not None and (
            not photo.is_file() or photo.parent.resolve() != folder.resolve()
        ):
            photo = None
        self.open_folder(folder, photo)

    def _record_session_state(self, folder: Path, photo: Path | None = None) -> None:
        """Persist the current folder and photo to settings if enabled."""
        if self._settings is None:
            return
        self._settings.setValue("last_folder", str(folder.resolve()))
        if photo is not None:
            self._settings.setValue("last_photo", str(photo.resolve()))
        else:
            self._settings.remove("last_photo")

    @staticmethod
    def _divider() -> QFrame:
        """
        Create a 1 px vertical toolbar divider.

        Returns:
            The divider widget.
        """
        divider = QFrame()
        divider.setProperty("role", "divider")
        divider.setFixedSize(1, 20)
        return divider

    @staticmethod
    def _value_field(text: str, widest: str) -> QLineEdit:
        """
        Create an inset, right-aligned, directly editable value field.

        Returns:
            A line edit sized to fit `widest`.
        """
        field = QLineEdit(text)
        field.setProperty("role", "value")
        field.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        field.setFixedWidth(field.fontMetrics().horizontalAdvance(widest) + 24)
        # Display only: a click opens a prompt (`_edit_value_field`); focus stays on the photo.
        field.setReadOnly(True)
        field.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        field.setCursor(Qt.CursorShape.PointingHandCursor)
        return field

    def _toolbar_group(
        self, label: str, widgets: list[QWidget], *, divider: bool = True
    ) -> QWidget:
        """
        Build a labeled toolbar group, optionally preceded by a divider.

        Returns:
            One widget holding the divider, the label and the controls, so a mode can hide it.
        """
        group = QWidget()
        layout = QHBoxLayout(group)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        if divider:
            layout.addSpacing(2)
            layout.addWidget(self._divider())
            layout.addSpacing(2)
        if label:
            caption = QLabel(label)
            caption.setProperty("role", "group")
            layout.addWidget(caption)
        for widget in widgets:
            layout.addWidget(widget)
        return group

    def _build_ui(self) -> None:
        """Construct the compact navigation bar and crop canvas."""
        container = CropDropArea()
        layout = QVBoxLayout(container)
        self.toolbar_widget = QWidget()
        self.toolbar_widget.setObjectName("toolbarRoot")
        self.toolbar_widget.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.toolbar_widget.setStyleSheet(toolbar_icons.TOOLBAR_STYLE)
        toolbar_rows = QVBoxLayout(self.toolbar_widget)
        toolbar_rows.setContentsMargins(8, 6, 8, 6)
        toolbar_rows.setSpacing(6)
        self.toolbar_row1 = QHBoxLayout()
        self.toolbar_row1.setSpacing(6)
        self.toolbar_row2 = QHBoxLayout()
        self.toolbar_row2.setSpacing(6)
        toolbar_rows.addLayout(self.toolbar_row1)
        toolbar_rows.addLayout(self.toolbar_row2)
        self.open_button = QToolButton()
        self.open_button.setText("Open")
        self.open_button.setIcon(qta.icon("fa5s.folder-open"))
        self.open_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.open_button.setToolTip(f"Open a photo folder ({shortcut_modifier()}O)")
        self.open_button.setAccessibleName("Open photo folder")
        self.open_button.setFixedSize(74, 28)
        self.sports_tag_button = QToolButton()
        self.sports_tag_button.setText("Sports")
        self.sports_tag_button.setIcon(qta.icon("fa5s.tags"))
        self.sports_tag_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.sports_tag_button.setToolTip("Analyze and tag the current minimum-star filter")
        self.sports_tag_button.setAccessibleName("Analyze and tag sports photos")
        self.sports_tag_button.setFixedSize(86, 28)
        self.sports_tag_button.setEnabled(False)
        self.previous_button = QToolButton()
        self.previous_button.setIcon(qta.icon("fa5s.chevron-left", color="#d8d8dc"))
        self.previous_button.setToolTip("Previous photo (←)")
        self.previous_button.setAccessibleName("Previous photo")
        self.next_button = QToolButton()
        self.next_button.setIcon(qta.icon("fa5s.chevron-right", color="#d8d8dc"))
        self.next_button.setToolTip("Next photo (→)")
        self.next_button.setAccessibleName("Next photo")
        self.position_label = ClickableLabel("")
        self.position_label.setProperty("role", "filename")
        self.position_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.position_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.position_label.setToolTip("Reveal the current photo in the file manager")
        self.position_label.setCursor(Qt.CursorShape.PointingHandCursor)
        self.label_indicator = QLabel()
        self.label_indicator.setFixedSize(10, 10)
        self.label_indicator.setVisible(False)
        self.notes_indicator = ClickableLabel()
        self.notes_indicator.setPixmap(qta.icon("fa5s.sticky-note", color="#4a4f55").pixmap(14, 14))
        self.notes_indicator.setFixedSize(16, 16)
        self.notes_indicator.setToolTip(f"Add notes ({key_hint(NOTES_KEY)})")
        self.notes_indicator.setCursor(Qt.CursorShape.PointingHandCursor)
        self.notes_indicator.setVisible(False)
        self.notes_indicator.clicked.connect(self._edit_notes)
        self._noted_paths: set[Path] = set()
        self.position_count_label = ClickableLabel("No folder open")
        self.position_count_label.setProperty("role", "counter")
        self.position_count_label.clicked.connect(self._open_live_folder)
        self.position_count_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        navigation_panel = QWidget()
        navigation_layout = QHBoxLayout(navigation_panel)
        navigation_layout.setContentsMargins(0, 0, 0, 0)
        navigation_layout.setSpacing(4)
        navigation_layout.addWidget(self.previous_button)
        navigation_layout.addWidget(self.position_count_label)
        navigation_layout.addWidget(self.next_button)
        self.star_filter_button = QToolButton()
        self.star_filter_button.setIcon(qta.icon("fa5s.star", color="#e5bd48"))
        self.star_filter_button.setText("*")
        self.star_filter_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.star_filter_button.setFixedSize(46, 28)
        self.star_filter_button.setToolTip("Filter by minimum star rating")
        self.star_filter_button.setAccessibleName("Filter by star rating")
        self.star_filter_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.star_filter_button.setEnabled(False)
        star_menu = QMenu(self.star_filter_button)
        star_group = QActionGroup(star_menu)
        star_group.setExclusive(True)
        self._star_filter_actions: dict[int | None, QAction] = {}
        star_options = [
            (None, "Any stars"),
            *((value, f"{value} stars or more") for value in range(1, 6)),
        ]
        for stars, label in star_options:
            action = QAction(label, star_group)
            action.setCheckable(True)
            action.setChecked(stars is None)
            action.triggered.connect(
                lambda checked=False, selected=stars: self._set_star_filter(selected)
            )
            star_menu.addAction(action)
            self._star_filter_actions[stars] = action
        self.star_filter_button.setMenu(star_menu)
        self.color_filter_button = QToolButton()
        self.color_filter_button.setIcon(self._color_filter_icon(None))
        self.color_filter_button.setFixedSize(46, 28)
        self.color_filter_button.setToolTip("Filter by Lightroom color label")
        self.color_filter_button.setAccessibleName("Filter by color label")
        self.color_filter_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.color_filter_button.setEnabled(False)
        color_menu = QMenu(self.color_filter_button)
        color_group = QActionGroup(color_menu)
        color_group.setExclusive(True)
        self._color_filter_actions: dict[str | None, QAction] = {}
        color_options = [
            (None, "Any color"),
            ("", "Unlabeled"),
            ("Red", "Red"),
            ("Yellow", "Yellow"),
            ("Green", "Green"),
            ("Blue", "Blue"),
            ("Purple", "Purple"),
        ]
        for label_value, label in color_options:
            action = QAction(label, color_group)
            action.setCheckable(True)
            action.setChecked(label_value is None)
            action.triggered.connect(
                lambda checked=False, selected=label_value: self._set_color_filter(selected)
            )
            color_menu.addAction(action)
            self._color_filter_actions[label_value] = action
        self.color_filter_button.setMenu(color_menu)
        self.flag_button = QToolButton()
        self.flag_button.setFixedSize(28, 28)
        self.flag_button.setAccessibleName("Flag current photo with color label")
        self.flag_button.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.flag_button.clicked.connect(self._apply_flag_color)
        self.flag_button.customContextMenuRequested.connect(self._show_flag_color_menu)
        self.flag_button.setEnabled(False)
        self._update_flag_button()
        self.rating_filter_panel = RatingFilterPanel()
        rating_filter_layout = QHBoxLayout(self.rating_filter_panel)
        rating_filter_layout.setContentsMargins(0, 0, 0, 0)
        rating_filter_layout.setSpacing(2)
        rating_filter_layout.addWidget(self.star_filter_button)
        rating_filter_layout.addWidget(self.color_filter_button)
        rating_filter_layout.addWidget(self.flag_button)
        self.ratio_combo = QComboBox()
        self.ratio_combo.setFixedWidth(104)
        self.ratio_combo.setToolTip(
            "Current crop ratio; exact value shown for Free crops (1–8 to choose)"
        )
        self.rotation_slider = QSlider(Qt.Orientation.Horizontal)
        self.rotation_slider.setRange(-450, 450)
        self.rotation_slider.setSingleStep(1)
        self.rotation_slider.setPageStep(10)
        self.rotation_slider.setFixedWidth(110)
        self.rotation_slider.setToolTip("Rotate the photo beneath the crop frame")
        self.rotation_slider.setEnabled(False)
        self.rotation_value = self._value_field("0.0°", "-45.0°")
        self.rotation_value.setToolTip("Type an angle in degrees, then press Enter")
        self.rotation_value.setAccessibleName("Rotation angle")
        self.rotation_value.setEnabled(False)
        self.rotation_reset = QToolButton()
        self.rotation_reset.setIcon(toolbar_icons.angle_reset_icon())
        self.rotation_reset.setToolTip("Reset rotation")
        self.rotation_reset.setAccessibleName("Reset rotation")
        self.rotation_reset.setEnabled(False)
        self.rotation_reset.setFixedSize(28, 28)
        self.rotation_reset.setIconSize(QSize(20, 20))
        self.auto_level_button = QToolButton()
        self.auto_level_button.setIcon(toolbar_icons.auto_level_icon())
        self.auto_level_button.setToolTip(
            f"Auto-level to the strongest detected line ({key_hint(AUTO_LEVEL_KEY)})"
        )
        self.auto_level_button.setAccessibleName("Auto level")
        self.auto_level_button.setFixedSize(28, 28)
        self.auto_level_button.setEnabled(False)
        self.show_horizon_button = QToolButton()
        self.show_horizon_button.setIcon(toolbar_icons.guides_icon())
        self.show_horizon_button.setToolTip(
            "Show detected horizon candidates without changing the angle "
            f"({key_hint(SHOW_HORIZON_KEY)})"
        )
        self.show_horizon_button.setAccessibleName("Show horizon candidates")
        self.show_horizon_button.setCheckable(True)
        self.show_horizon_button.setFixedSize(28, 28)
        self.show_horizon_button.setEnabled(False)
        self.angle_group = self._toolbar_group(
            "ANGLE",
            [
                self.rotation_slider,
                self.rotation_value,
                self.rotation_reset,
                self.auto_level_button,
                self.show_horizon_button,
            ],
            divider=False,
        )
        self.ball_button = QToolButton()
        self.ball_button.setIcon(toolbar_icons.ball_icon())
        self.ball_button.setToolTip(
            f"Detect ball ({key_hint(BALL_DETECTION_KEY)}); "
            f"{self._live_settings.ball_type.value}; "
            "right-click for ball type, ring color and sensitivity"
        )
        self.ball_button.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.ball_button.setAccessibleName("Detect ball")
        self.ball_button.setCheckable(True)
        self.ball_button.setFixedSize(28, 28)
        self.auto_light_button = QToolButton()
        self.auto_light_button.setIcon(toolbar_icons.wand_icon())
        self.auto_light_button.setToolTip(f"Show original ({key_hint(AUTO_LIGHT_KEY)})")
        self.auto_light_button.setAccessibleName("Auto-adjust lighting")
        self.auto_light_button.setCheckable(True)
        self.auto_light_button.setChecked(True)
        self.auto_light_button.setFixedSize(28, 28)
        self.wand_group = self._toolbar_group("", [self.auto_light_button])
        self.wb_slider = QSlider(Qt.Orientation.Horizontal)
        self.wb_slider.setRange(WB_SLIDER_MIN_KELVIN, WB_SLIDER_MAX_KELVIN)
        self.wb_slider.setSingleStep(100)
        self.wb_slider.setPageStep(500)
        self.wb_slider.setValue(round(REFERENCE_KELVIN))
        self.wb_slider.setFixedWidth(110)
        self.wb_slider.setToolTip(
            "White balance in Kelvin (lower = cooler, higher = warmer). Shows the automatic value; "
            "moving it fixes the value for all photos"
        )
        self.wb_value = self._value_field(f"{round(REFERENCE_KELVIN)}K", "12000K")
        self.wb_value.setToolTip("Type a color temperature in Kelvin, then press Enter")
        self.wb_value.setAccessibleName("Color temperature")
        self.wb_fixed_button = QToolButton()
        self.wb_fixed_button.setIcon(toolbar_icons.thermometer_icon())
        self.wb_fixed_button.setToolTip("Use this white-balance value for all photos")
        self.wb_fixed_button.setAccessibleName("Fix white balance for all photos")
        self.wb_fixed_button.setCheckable(True)
        self.wb_fixed_button.setFixedSize(28, 28)
        self._wb_timer = QTimer(self)
        self._wb_timer.setSingleShot(True)
        self._wb_timer.setInterval(120)
        self._wb_timer.timeout.connect(self._apply_wb_override)
        self.wb_group = self._toolbar_group(
            "WB", [self.wb_slider, self.wb_value, self.wb_fixed_button]
        )
        self.ball_group = self._toolbar_group("BALL", [self.ball_button])
        self.side_by_side_button = QToolButton()
        self.side_by_side_button.setIcon(toolbar_icons.preview_icon())
        self.side_by_side_button.setToolTip(
            f"Show Live Preview ({key_hint(TOGGLE_LIVE_PREVIEW_KEY)})"
        )
        self.side_by_side_button.setAccessibleName("Toggle Live Preview")
        self.side_by_side_button.setCheckable(True)
        self.side_by_side_button.setFixedSize(28, 28)
        self.revert_button = QToolButton()
        self.revert_button.setIcon(toolbar_icons.refresh_icon())
        self.revert_button.setToolTip("Revert crop and angle to when this photo was opened")
        self.revert_button.setAccessibleName("Revert this photo's crop and angle")
        self.revert_button.setFixedSize(28, 28)
        self.revert_button.setEnabled(False)
        self.lock_checkbox = QToolButton()
        self.lock_checkbox.setCheckable(True)
        self.lock_checkbox.setToolTip("Lock crop ratio (L)")
        self.lock_checkbox.setAccessibleName("Lock crop ratio")
        self.lock_checkbox.setIcon(toolbar_icons.lock_icon(False))
        self.snap_checkbox = QToolButton()
        self.snap_checkbox.setCheckable(True)
        self.snap_checkbox.setChecked(True)
        self.snap_checkbox.setToolTip("Aspect-ratio snapping enabled (S)")
        self.snap_checkbox.setAccessibleName("Toggle aspect-ratio snapping")
        self._update_snap_icon(True)
        for button in (self.lock_checkbox, self.snap_checkbox):
            button.setFixedSize(28, 28)
            button.setIconSize(QSize(20, 20))
        self.aspect_group = self._toolbar_group(
            "ASPECT", [self.ratio_combo, self.lock_checkbox, self.snap_checkbox]
        )
        self.save_label = QLabel(" ")
        self.save_label.setToolTip(f"Save current crop ({shortcut_modifier()}S)")
        status_width = self.save_label.fontMetrics().horizontalAdvance("Saving...") + 8
        self.save_label.setFixedWidth(status_width)
        self.save_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.mode_button = QToolButton()
        self.mode_button.setFixedSize(28, 28)
        self.mode_button.setAccessibleName("Toggle Crop/Review mode")
        self.live_button = QToolButton()
        self.live_button.setFixedSize(28, 28)
        self.live_button.setCheckable(True)
        self.live_button.setIcon(qta.icon("fa5s.broadcast-tower", color="#f4f2ec"))
        self.live_button.setToolTip("Live mode: work on photos arriving in the Live folder")
        self.live_button.setAccessibleName("Toggle Live mode")
        self.review_group = QWidget()
        review_layout = QHBoxLayout(self.review_group)
        review_layout.setContentsMargins(0, 0, 0, 0)
        review_layout.setSpacing(2)
        self.star_buttons: list[QToolButton] = []
        for value in range(1, 6):
            button = QToolButton()
            button.setFixedSize(28, 28)
            button.setAccessibleName(f"Set {value} star rating")
            button.clicked.connect(lambda checked=False, stars=value: self._set_rating(stars))
            review_layout.addWidget(button)
            self.star_buttons.append(button)
        self.clear_rating_button = QToolButton()
        self.clear_rating_button.setFixedSize(28, 28)
        self.clear_rating_button.setIcon(qta.icon("fa5s.ban", color="#8c9299"))
        self.clear_rating_button.setToolTip("Clear star rating (0)")
        self.clear_rating_button.setAccessibleName("Clear star rating")
        self.clear_rating_button.clicked.connect(lambda: self._set_rating(0))
        review_layout.addWidget(self.clear_rating_button)
        self.color_buttons: dict[str, QToolButton] = {}
        key_for_color = {color: key for key, color in REVIEW_COLOR_KEYS.items()}
        for color in COLOR_LABELS:
            button = QToolButton()
            button.setFixedSize(28, 28)
            button.setAccessibleName(f"Toggle {color} color label")
            hint = f" ({key_for_color[color]})" if color in key_for_color else ""
            button.setToolTip(f"Toggle {color} label{hint}")
            button.clicked.connect(lambda checked=False, value=color: self._toggle_color(value))
            review_layout.addWidget(button)
            self.color_buttons[color] = button
        self.review_group.setVisible(False)
        for widget in (
            self.mode_button,
            self.live_button,
            self.open_button,
            self.sports_tag_button,
            self._divider(),
            navigation_panel,
            self._divider(),
            self.rating_filter_panel,
            self.label_indicator,
            self.notes_indicator,
            self.save_label,
        ):
            self.toolbar_row1.addWidget(widget)
        self.toolbar_row1.addWidget(self.position_label, 1)
        self.toolbar_row2.addWidget(self.review_group)
        for widget in (
            self.angle_group,
            self.wand_group,
            self.wb_group,
            self.ball_group,
            self.aspect_group,
        ):
            self.toolbar_row2.addWidget(widget)
        self.toolbar_row2.addStretch(1)
        self.toolbar_row2.addWidget(self.side_by_side_button)
        self.toolbar_row2.addWidget(self.revert_button)
        for button in self.toolbar_widget.findChildren(QToolButton):
            button.setIconSize(QSize(toolbar_icons.ICON_SIZE, toolbar_icons.ICON_SIZE))
        self.view = CropView()
        self.cropped_preview = CroppedPreview()
        result_panel = QWidget()
        result_layout = QVBoxLayout(result_panel)
        result_layout.setContentsMargins(0, 0, 0, 0)
        result_layout.addWidget(QLabel("Live Preview"))
        result_layout.addWidget(self.cropped_preview, 1)
        self.preview_container = QWidget()
        preview_layout = QHBoxLayout(self.preview_container)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.setSpacing(8)
        preview_layout.addWidget(self.view, 1)
        preview_layout.addWidget(result_panel, 1)
        result_panel.setVisible(False)
        self.live_dock = LiveDock()
        self.live_dock.setVisible(False)
        preview_layout.addWidget(self.live_dock)
        layout.addWidget(self.toolbar_widget)
        layout.addWidget(self.preview_container, 1)
        self.setCentralWidget(container)
        self._build_menu()
        container.path_dropped.connect(self._open_dropped_path)
        self._populate_ratios()
        self._build_status_bar()
        self.open_button.clicked.connect(self._choose_folder)
        self.sports_tag_button.clicked.connect(self._tag_current_sports_filter)
        self.previous_button.clicked.connect(lambda: self.navigate(-1))
        self.next_button.clicked.connect(lambda: self.navigate(1))
        self.ratio_combo.currentIndexChanged.connect(self._ratio_selected)
        self.rotation_slider.valueChanged.connect(self._rotation_slider_changed)
        self.rotation_reset.clicked.connect(lambda: self.rotation_slider.setValue(0))
        self.auto_level_button.clicked.connect(self._auto_level_clicked)
        self.show_horizon_button.clicked.connect(self._toggle_horizon_visibility)
        self.auto_light_button.toggled.connect(self._auto_light_toggled)
        self.wb_slider.valueChanged.connect(self._wb_slider_changed)
        self.wb_fixed_button.toggled.connect(self._wb_fixed_toggled)
        self.ball_button.toggled.connect(self._ball_toggled)
        self.ball_button.customContextMenuRequested.connect(self._show_ball_menu)
        self.view.set_ball_ring_color(QColor(self._ball_ring_color))
        self.side_by_side_button.toggled.connect(self._set_side_by_side_visible)
        self.revert_button.clicked.connect(self._revert_current_photo)
        self.view.horizon_candidate_selected.connect(self._horizon_guide_selected)
        self.cropped_preview.crop_changed.connect(self._crop_edited)
        self.lock_checkbox.toggled.connect(self._update_crop_mode)
        self.snap_checkbox.toggled.connect(self._update_crop_mode)
        self.lock_checkbox.toggled.connect(self._update_lock_icon)
        self.snap_checkbox.toggled.connect(self._update_snap_icon)
        self.position_label.clicked.connect(self._reveal_current_photo)
        self._update_filter_button_labels()
        self.view.crop_changed.connect(self._crop_edited)
        self._update_lock_icon(self.lock_checkbox.isChecked())
        self._update_crop_mode()
        self.mode_button.clicked.connect(self._toggle_review_mode)
        self.live_button.clicked.connect(self._toggle_live_mode)
        self.live_dock.panel.stage_toggled.connect(self._live_stage_toggled)
        self.live_dock.panel.idle_toggled.connect(self._live_idle_toggled)
        self.live_dock.panel.follow_toggled.connect(self._live_follow_toggled)
        self.live_dock.panel.warning_selected.connect(self._live_warning_selected)
        self.live_dock.panel.warnings_cleared.connect(self._live_warnings_cleared)
        self.live_dock.panel.clean_requested.connect(self._live_clean_requested)
        self.live_dock.panel.bypass_folder_requested.connect(self._open_bypass_folder)
        self._apply_review_mode()

    def _set_star_filter(self, minimum_stars: int | None) -> None:
        self._star_filter = minimum_stars
        self._update_filter_button_labels()
        self._refresh_rating_filter()

    def _set_color_filter(self, color_label: str | None) -> None:
        self._color_filter = color_label
        self._update_filter_button_labels()
        self._refresh_rating_filter()

    def _show_flag_color_menu(self, position: object) -> None:
        """Show a menu to pick which color the flag hotkey/button applies."""
        menu = QMenu(self.flag_button)
        group = QActionGroup(menu)
        group.setExclusive(True)
        for color in COLOR_LABELS:
            action = QAction(color, group)
            action.setCheckable(True)
            action.setChecked(color == self._flag_color)
            action.triggered.connect(
                lambda checked=False, selected=color: self._set_flag_color(selected)
            )
            menu.addAction(action)
        menu.exec(self.flag_button.mapToGlobal(position))

    def _set_flag_color(self, color: str) -> None:
        """Change which color the flag hotkey/button applies without touching photos."""
        self._flag_color = color
        if self._settings is not None:
            self._settings.setValue("flag_color", color)
        self._update_flag_button()

    def _update_flag_button(self) -> None:
        """Refresh the flag button's icon and tooltip for the active flag color."""
        self.flag_button.setIcon(
            qta.icon("fa5s.flag", options=[{"color": COLOR_LABEL_HEX[self._flag_color]}])
        )
        self.flag_button.setToolTip(
            f"Flag with {self._flag_color} ({key_hint(FLAG_COLOR_KEY)}); "
            "right-click to choose a different color"
        )

    def _apply_flag_color(self) -> None:
        """Toggle the active flag color on the current photo's color label."""
        if self._current_path is None or self._sports_tagging_running():
            return
        _, current_label = self._photo_ratings.get(self._current_path, (0, None))
        new_label = None if current_label == self._flag_color else self._flag_color
        task = PhotoLabelSaveTask(self._current_path, new_label)
        task.signals.label_saved.connect(self._label_save_finished)
        self._active_label_tasks[self._current_path] = task
        self._label_pool.start(task)

    def _edit_notes(self) -> None:
        """Prompt for a note and save it as a "Notes: ..." keyword."""
        if self._current_path is None or self._sports_tagging_running():
            return
        raw_path = self._current_path
        try:
            existing = read_photo_notes(raw_path.with_suffix(".xmp"))
        except Exception as exception:
            self.save_label.setText(f"Notes failed: {exception}")
            return
        dialog = NotesDialog(self, existing)
        if not dialog.exec():
            return
        task = PhotoNotesSaveTask(raw_path, dialog.text())
        task.signals.label_saved.connect(self._notes_save_finished)
        self._notes_tasks.add(task)
        self._label_pool.start(task)

    def _notes_save_finished(self, path_text: str, notes: str, error: str) -> None:
        self._notes_tasks = {t for t in self._notes_tasks if t.raw_path != Path(path_text)}
        if not error:
            if notes.strip():
                self._noted_paths.add(Path(path_text))
            else:
                self._noted_paths.discard(Path(path_text))
            self._update_label_indicator()
        self.save_label.setText(f"Notes failed: {error}" if error else "Notes saved")

    def _label_save_finished(self, path_text: str, label: str | None, error: str) -> None:
        """Update cached ratings and filters once a color-label write completes."""
        raw_path = Path(path_text)
        self._active_label_tasks.pop(raw_path, None)
        if error:
            self.save_label.setText(f"Flag failed: {error}")
            return
        stars, _ = self._photo_ratings.get(raw_path, (0, None))
        self._photo_ratings[raw_path] = (stars, label)
        if raw_path == self._current_path:
            self._update_position_label()
        self._refresh_rating_filter()

    def _update_filter_button_labels(self) -> None:
        self.star_filter_button.setText(
            f"{self._star_filter}+" if self._star_filter is not None else "*"
        )
        self.color_filter_button.setText("")
        self.color_filter_button.setIcon(self._color_filter_icon(self._color_filter))
        self.star_filter_button.setToolTip(
            f"Star filter: {self._star_filter}+ stars"
            if self._star_filter is not None
            else "Filter by minimum star rating"
        )
        self.color_filter_button.setToolTip(
            f"Color filter: {'Unlabeled' if self._color_filter == '' else self._color_filter}"
            if self._color_filter is not None
            else "Filter by Lightroom color label"
        )

    @staticmethod
    def _color_filter_icon(color_label: str | None) -> QIcon:
        if color_label == "":
            color = "#8c9299"
        elif color_label is not None:
            color = COLOR_LABEL_HEX.get(color_label, "#8c9299")
        else:
            pixmap = QPixmap(24, 18)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pixmap)
            gradient = QLinearGradient(2, 2, 22, 2)
            for position, rainbow_color in enumerate(COLOR_LABEL_HEX.values()):
                gradient.setColorAt(position / (len(COLOR_LABEL_HEX) - 1), QColor(rainbow_color))
            painter.setBrush(gradient)
            painter.setPen(QColor("#f4f2ec"))
            painter.drawRoundedRect(QRectF(2, 2, 20, 14), 2, 2)
            painter.end()
            return QIcon(pixmap)
        return qta.icon("fa5s.square", options=[{"color": color}])

    def _start_rating_scan(self, raw_paths: list[Path]) -> None:
        self._rating_scan_generation += 1
        self._ratings_loaded = False
        self._rating_scan_error = ""
        self.star_filter_button.setEnabled(False)
        self.color_filter_button.setEnabled(False)
        self.flag_button.setEnabled(False)
        self.sports_tag_button.setEnabled(False)
        self.rating_filter_panel.set_scanning(True)
        self.rating_filter_panel.set_progress(0, len(raw_paths))
        self.previous_button.setEnabled(False)
        self.next_button.setEnabled(False)
        self._update_position_label()
        self._update_status_bar()
        task = RatingScanTask(self._rating_scan_generation, raw_paths)
        task.signals.ratings.connect(self._rating_scan_finished)
        task.signals.notes_scanned.connect(self._notes_scan_finished)
        task.signals.rating_progress.connect(self._rating_scan_progress)
        self._active_rating_tasks[self._rating_scan_generation] = task
        self._rating_pool.start(task)

    def _notes_scan_finished(self, generation: int, noted: set[Path]) -> None:
        if generation == self._rating_scan_generation:
            self._noted_paths = set(noted)
            self._update_label_indicator()

    def _rating_scan_progress(self, generation: int, done: int, total: int) -> None:
        if generation == self._rating_scan_generation:
            self.rating_filter_panel.set_progress(done, total)

    def _rating_scan_finished(
        self,
        generation: int,
        ratings: dict[Path, tuple[int, str | None]],
        error: str,
    ) -> None:
        self._active_rating_tasks.pop(generation, None)
        if generation != self._rating_scan_generation:
            return
        self._rating_scan_error = error
        self._ratings_loaded = not error
        if error:
            self._star_filter = None
            self._color_filter = None
            self._update_filter_button_labels()
            self._photos = list(self._all_photos)
            self.previous_button.setEnabled(self._current_index > 0)
            self.next_button.setEnabled(0 <= self._current_index < len(self._photos) - 1)
            self._update_position_label()
            self.star_filter_button.setToolTip(f"Rating filters unavailable: {error}")
            self.color_filter_button.setToolTip(f"Rating filters unavailable: {error}")
            self.rating_filter_panel.set_scanning(True, "Ratings unavailable")
            return
        self._photo_ratings = ratings
        self.rating_filter_panel.set_scanning(False)
        self.star_filter_button.setEnabled(True)
        self.color_filter_button.setEnabled(True)
        self.flag_button.setEnabled(True)
        self.sports_tag_button.setEnabled(True)
        self._update_status_bar()
        self._refresh_rating_filter()

    def _refresh_rating_filter(self) -> None:
        if not self._ratings_loaded:
            return
        filtered_photos = [
            path for path in self._all_photos if self._photo_matches_rating_filters(path)
        ]
        if filtered_photos == self._photos:
            self.previous_button.setEnabled(self._current_index > 0)
            self.next_button.setEnabled(0 <= self._current_index < len(self._photos) - 1)
            self._update_position_label()
            return
        if self._dirty or self._save_busy:
            self._pending_filter_refresh = True
            self._start_save()
            return

        previous_index = max(self._current_index, 0)
        current_path = self._current_path
        self._photos = filtered_photos
        if current_path in filtered_photos:
            self._current_index = filtered_photos.index(current_path)
            self.previous_button.setEnabled(self._current_index > 0)
            self.next_button.setEnabled(self._current_index < len(filtered_photos) - 1)
            self._update_position_label()
            self._schedule_prefetch(self._current_index)
        elif filtered_photos:
            self._show_photo(min(previous_index, len(filtered_photos) - 1))
        else:
            self._clear_current_photo_for_empty_filter()

    def _photo_matches_rating_filters(self, raw_path: Path) -> bool:
        stars, color = self._photo_ratings.get(raw_path, (0, None))
        if self._star_filter is not None and stars < self._star_filter:
            return False
        if (
            self._color_filter is not None
            and (color or "").casefold() != self._color_filter.casefold()
        ):
            return False
        return True

    def _clear_current_photo_for_empty_filter(self) -> None:
        self._current_index = -1
        self._current_path = None
        self._current_metadata = None
        self._current_crop = None
        self._ratio_base_crop = None
        self._starting_crop = None
        self._starting_rotation = None
        self.revert_button.setEnabled(False)
        self.rotation_slider.setEnabled(False)
        self.rotation_value.setEnabled(False)
        self.rotation_reset.setEnabled(False)
        self.auto_level_button.setEnabled(False)
        self.show_horizon_button.setEnabled(False)
        self._set_preview_loading(False)
        self._set_preview_image(QImage(), 1, 1)
        self._set_preview_crop(None)
        self.view.set_horizon_candidates(())
        self.position_count_label.setText("0 / 0 [Filtered]")
        self.position_label.setText("No photos match filters")
        self.label_indicator.setVisible(False)
        self.notes_indicator.setVisible(False)

    def _update_position_label(self) -> None:
        if self._current_path is None or self._current_index < 0:
            self.label_indicator.setVisible(False)
            self.notes_indicator.setVisible(False)
            return
        filtered_note = (
            " [Filtered]"
            if self._ratings_loaded and self._rating_filters_active()
            else " [Ratings unavailable]"
            if self._rating_scan_error
            else " [Scanning ratings]"
            if not self._ratings_loaded and self._all_photos
            else ""
        )
        self.position_count_label.setText(
            f"{self._current_index + 1} / {len(self._photos)}{filtered_note}"
        )
        self.position_label.setText(self._current_path.name)
        self._update_label_indicator()
        self._update_review_buttons()

    def _update_label_indicator(self) -> None:
        """Show small indicators for the current photo's color label and notes."""
        has_notes = self._current_path in self._noted_paths
        self.notes_indicator.setPixmap(
            qta.icon("fa5s.sticky-note", color="#e5bd48" if has_notes else "#4a4f55").pixmap(14, 14)
        )
        self.notes_indicator.setToolTip(
            f"{'Edit' if has_notes else 'Add'} notes ({key_hint(NOTES_KEY)})"
        )
        self.notes_indicator.setVisible(True)
        _, label = self._photo_ratings.get(self._current_path, (0, None))
        if not label:
            self.label_indicator.setVisible(False)
            return
        color = COLOR_LABEL_HEX.get(label, "#8c9299")
        self.label_indicator.setStyleSheet(f"background-color: {color}; border-radius: 5px;")
        self.label_indicator.setToolTip(f"Color label: {label}")
        self.label_indicator.setVisible(True)

    def _rating_filters_active(self) -> bool:
        return self._star_filter is not None or self._color_filter is not None

    def _build_status_bar(self) -> None:
        """Create the bottom status bar with diagnostic metrics."""
        self.statusBar().setSizeGripEnabled(False)
        self._status_label = QLabel("Ready")
        self._status_label.setStyleSheet("color: #8c9299; padding: 2px 4px;")
        self.statusBar().addWidget(self._status_label, 1)
        self.statusBar().setVisible(self._debug)
        self._update_status_bar()

    def _update_status_bar(self) -> None:
        """Update bottom status bar with cache and worker diagnostics."""
        cache_count = len(self._preview_cache)
        in_flight = len(self._loading)
        queued = len(self._queued_loads)
        ratings_status = (
            "Scanning..."
            if not self._ratings_loaded and self._all_photos
            else f"Ready ({len(self._photo_ratings)} photos)"
            if self._ratings_loaded
            else "Idle"
        )
        metrics = (
            f"DEBUG | Cache: {cache_count}/{PREVIEW_CACHE_SIZE} | "
            f"In-flight: {in_flight} | Queued: {queued} | "
            f"Ratings: {ratings_status} | "
            f"Source: {self._preview_sources.get(self._current_path, '-')} | "
            f"Auto-light: {self._auto_light_status()}"
        )
        self._status_label.setText(metrics)

    def _auto_light_status(self) -> str:
        """
        Describe whether auto lighting is applied to the viewed photo.

        Returns:
            Debug-bar text with the on/off state and the chosen adjustments.
        """
        adjustment = self._lighting_adjustments.get(self._current_path)
        if adjustment is None:
            return "n/a (not computed)"
        note = adjustment.describe()
        if self._wb_override is not None:
            note += " [WB fixed]"
        if not self.auto_light_button.isChecked():
            return f"OFF (available: {note})"
        return f"ON ({note})"

    def _set_side_by_side_visible(self, visible: bool) -> None:
        """Show or hide the read-only crop result pane."""
        result_panel = self.cropped_preview.parentWidget()
        result_panel.setVisible(visible)
        self.view.setVisible(not (visible and self._preview_replaces_view))
        description = "Hide" if visible else "Show"
        self.side_by_side_button.setToolTip(
            f"{description} Live Preview ({key_hint(TOGGLE_LIVE_PREVIEW_KEY)})"
        )

    def _set_preview_image(
        self,
        image: QImage,
        image_width: int,
        image_height: int,
    ) -> None:
        """Update the editing and cropped-result panes with one source preview."""
        self.view.set_image(image, image_width, image_height)
        self.cropped_preview.set_image(image)

    def _set_preview_crop(self, crop: CropRect | None) -> CropRect | None:
        """
        Update crop geometry in both panes and return its bounded value.

        Returns:
            The bounded crop, or `None` when no crop is active.
        """
        crop = self.view.set_crop(crop)
        self.cropped_preview.set_crop(crop)
        return crop

    def _set_loaded_crop(self, path: Path, metadata: PhotoMetadata) -> PhotoMetadata:
        """
        Constrain loaded crop metadata and queue a save if bounds needed correction.

        Returns:
            Metadata containing the crop shown in the image panes.
        """
        if self._starting_crop is not None and self._current_crop is not None:
            self._set_preview_crop(self._current_crop)
            return self._current_metadata or metadata
        crop = self._set_preview_crop(metadata.crop)
        if crop is None or crop == metadata.crop:
            self._current_crop = crop
            self._capture_starting_state(crop)
            return metadata
        corrected_metadata = replace(metadata, crop=crop)
        self._metadata_cache[path] = corrected_metadata
        if path == self._current_path:
            self._current_crop = crop
            self._current_metadata = corrected_metadata
            self._capture_starting_state(crop)
            self._mark_dirty()
        return corrected_metadata

    def _capture_starting_state(self, crop: CropRect | None) -> None:
        """Cache the first displayable crop and angle for the current photo visit."""
        if self._starting_crop is not None or crop is None:
            return
        self._starting_crop = crop
        self._crop_touched = not (
            crop.left == 0 and crop.top == 0 and crop.right == 1 and crop.bottom == 1
        )
        self._starting_rotation = round(self._current_rotation, 1)
        self._update_revert_button()

    def _set_preview_rotation(self, angle: float) -> None:
        """Update rotation in both image panes."""
        self.view.set_rotation(angle)
        self.cropped_preview.set_rotation(angle)

    def _set_preview_loading(self, loading: bool) -> None:
        """Set the loading state in both image panes."""
        self.view.set_loading(loading)
        self.cropped_preview.set_loading(loading)

    def _populate_ratios(self) -> None:
        """Fill the aspect-ratio selector from settings."""
        self.ratio_combo.addItem("Free", None)
        for ratio in self._ratios:
            self.ratio_combo.addItem(ratio.label, ratio)

    def _build_menu(self) -> None:
        """Add the menu bar entry for preferences."""
        preferences_action = QAction("Preferences…", self)
        preferences_action.setMenuRole(QAction.MenuRole.PreferencesRole)
        preferences_action.setShortcut(QKeySequence.StandardKey.Preferences)
        preferences_action.triggered.connect(self._show_preferences)
        self.menuBar().addMenu("Tools").addAction(preferences_action)

    def _build_shortcuts(self) -> None:
        """Install navigation, crop-mode, snap, open, and save shortcuts."""
        self._add_shortcut(Qt.Key.Key_Left, lambda: self.navigate(-1))
        self._add_shortcut(Qt.Key.Key_Right, lambda: self.navigate(1))
        self._add_shortcut(AUTO_LEVEL_KEY, self._auto_level_clicked)
        self._add_shortcut(Qt.Key.Key_L, self._toggle_lock)
        self._add_shortcut(Qt.Key.Key_S, self._toggle_snap)
        self._add_shortcut(TOGGLE_LIVE_PREVIEW_KEY, self.side_by_side_button.click)
        self._add_shortcut(SHOW_HORIZON_KEY, self._show_horizon_clicked)
        self._add_shortcut(BALL_DETECTION_KEY, self.ball_button.click)
        self._add_shortcut(AUTO_LIGHT_KEY, self.auto_light_button.click)
        self._add_shortcut(FLAG_COLOR_KEY, self._apply_flag_color)
        self._add_shortcut(COPY_PREVIOUS_CROP_KEY, self._copy_previous_crop)
        self._add_shortcut(NOTES_KEY, self._edit_notes)
        self._add_shortcut(FULL_SCREEN_KEY, self._toggle_full_screen)
        self._add_shortcut(Qt.Key.Key_Escape, self._exit_full_screen)
        self._add_shortcut(TOGGLE_TOOLBARS_KEY, self._toggle_toolbars)
        self._add_shortcut(QKeySequence.StandardKey.Open, self._choose_folder)
        self._add_shortcut(QKeySequence.StandardKey.Save, self._start_save)
        self._build_ratio_shortcuts()
        self._build_review_shortcuts()
        self._build_alternate_hotkeys()

    def _toggle_full_screen(self) -> None:
        """Enter full screen, or leave it when already full screen."""
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _exit_full_screen(self) -> None:
        if self.isFullScreen():
            self.showNormal()

    def _toggle_toolbars(self) -> None:
        """Show or hide the toolbar and status bar."""
        visible = not self.toolbar_widget.isVisible()
        self.toolbar_widget.setVisible(visible)
        self.statusBar().setVisible(visible and self._debug)

    def _build_review_shortcuts(self) -> None:
        """Install 0-5 (stars; ` also clears) and 6-9 (color label) hotkeys for Review mode."""
        for digit in range(10):
            shortcut = QShortcut(QKeySequence(Qt.Key(int(Qt.Key.Key_0) + digit)), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(lambda value=digit: self._review_key(value))
            self._review_shortcuts.append(shortcut)
        grave = QShortcut(QKeySequence(Qt.Key.Key_QuoteLeft), self)
        grave.setContext(Qt.ShortcutContext.WindowShortcut)
        grave.activated.connect(lambda: self._review_key(0))
        self._review_shortcuts.append(grave)
        self._apply_review_mode()

    def _review_key(self, digit: int) -> None:
        if digit <= 5:
            self._set_rating(digit)
        else:
            self._toggle_color(REVIEW_COLOR_KEYS.get(digit))

    def _toggle_review_mode(self) -> None:
        self._review_mode = not self._review_mode
        if self._settings is not None:
            self._settings.setValue("review_mode", self._review_mode)
        self._apply_review_mode()

    def _apply_review_mode(self) -> None:
        """Switch the toolbar, number keys, and mode icon between Crop and Review."""
        review = self._review_mode
        mode_name = f"{'Review' if review else 'Crop'} Mode"
        prefix = "Live " if self._live_mode else ""
        self.setWindowTitle(f"Photo Workflow Editor — {prefix}{mode_name}")
        self.live_button.setChecked(self._live_mode)
        for shortcut in self._review_shortcuts:
            shortcut.setEnabled(review)
        for shortcut in self._ratio_shortcuts:
            shortcut.setEnabled(not review)
        for widget in (
            self.angle_group,
            self.side_by_side_button,
            self.revert_button,
            self.aspect_group,
            self.flag_button,
        ):
            widget.setVisible(not review)
        self.review_group.setVisible(review)
        self.view.set_grid_visible(not review)
        if review:
            self.mode_button.setIcon(qta.icon("fa5s.star", color="#e5bd48"))
            self.mode_button.setToolTip(
                "Review Mode: 0-5 set stars, 6-9 set colors (click for Crop Mode)"
            )
        else:
            self.mode_button.setIcon(qta.icon("fa5s.crop-alt", color="#f4f2ec"))
            self.mode_button.setToolTip(
                "Crop Mode: number keys pick aspect ratios (click for Review Mode)"
            )
        self._update_review_buttons()

    def _update_review_buttons(self) -> None:
        """Reflect the current photo's rating and label on the Review toolbar."""
        stars, label = self._photo_ratings.get(self._current_path, (0, None))
        enabled = self._current_path is not None and self._ratings_loaded
        for index, button in enumerate(self.star_buttons, start=1):
            button.setIcon(
                qta.icon("fa5s.star", color="#e5bd48" if index <= stars else "#4a4f55")
            )
            button.setToolTip(f"{index} star{'s' if index > 1 else ''} ({index})")
            button.setEnabled(enabled)
        self.clear_rating_button.setEnabled(enabled)
        for color, button in self.color_buttons.items():
            active = label == color
            button.setIcon(
                qta.icon(
                    "fa5s.square" if active else "fa5.square",
                    options=[{"color": COLOR_LABEL_HEX[color]}],
                )
            )
            button.setEnabled(enabled)

    def _set_rating(self, stars: int) -> None:
        """Write a star rating to the current photo."""
        if (
            self._sports_tagging_running()
            or self._current_path is None
            or not self._ratings_loaded
        ):
            return
        task = PhotoRatingSaveTask(self._current_path, stars)
        task.signals.rating_saved.connect(self._rating_save_finished)
        self._active_rating_write_tasks[self._current_path] = task
        self._label_pool.start(task)

    def _rating_save_finished(self, path_text: str, stars: int, error: str) -> None:
        raw_path = Path(path_text)
        self._active_rating_write_tasks.pop(raw_path, None)
        if error:
            self.save_label.setText(f"Rating failed: {error}")
            return
        _, label = self._photo_ratings.get(raw_path, (0, None))
        self._photo_ratings[raw_path] = (stars, label)
        if self._live is not None:
            self._live.pipeline.invalidate(StageId.CLOUD_SYNC, raw_path, include_self=True)
        if raw_path == self._current_path:
            self._update_review_buttons()
        self._refresh_rating_filter()

    def _toggle_color(self, color: str | None) -> None:
        """Toggle a specific color label on the current photo."""
        if (
            self._sports_tagging_running()
            or color is None
            or self._current_path is None
            or not self._ratings_loaded
        ):
            return
        _, current_label = self._photo_ratings.get(self._current_path, (0, None))
        new_label = None if current_label == color else color
        task = PhotoLabelSaveTask(self._current_path, new_label)
        task.signals.label_saved.connect(self._label_save_finished)
        self._active_label_tasks[self._current_path] = task
        self._label_pool.start(task)

    def _hotkey_callbacks(self) -> dict[str, Callable[[], object]]:
        """
        Return the actions that accept user-defined alternate hotkeys.

        Returns:
            Callbacks keyed by hotkey action id.
        """
        return {
            "previous_image": lambda: self.navigate(-1),
            "next_image": lambda: self.navigate(1),
            "auto_level": self._auto_level_clicked,
            "toggle_lock": self._toggle_lock,
            "toggle_snap": self._toggle_snap,
            "live_preview": self.side_by_side_button.click,
            "show_horizon": self._show_horizon_clicked,
            "ball_detection": self.ball_button.click,
            "auto_light": self.auto_light_button.click,
            "flag": self._apply_flag_color,
            "copy_previous_crop": self._copy_previous_crop,
        }

    def _build_alternate_hotkeys(self) -> None:
        """Install the user-defined keyboard and mouse bindings."""
        for shortcut in self._alt_shortcuts:
            shortcut.setEnabled(False)
            shortcut.deleteLater()
        self._alt_shortcuts.clear()
        self._mouse_bindings.clear()
        callbacks = self._hotkey_callbacks()
        for action, binding in self._preferences.hotkeys.items():
            callback = callbacks.get(action)
            if callback is None:
                continue
            if is_mouse_binding(binding):
                button = mouse_button_for_binding(binding)
                if button is not None:
                    self._mouse_bindings[button] = callback
                continue
            shortcut = QShortcut(QKeySequence(binding), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(callback)
            self._alt_shortcuts.append(shortcut)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        """
        Trigger mouse-button bindings while this window is active.

        Returns:
            Whether the event was consumed.
        """
        if (
            watched in (self.wb_value, self.rotation_value)
            and event.type() == QEvent.Type.MouseButtonPress
            and watched.isEnabled()
        ):
            self._edit_value_field(watched)
            return True
        if (
            event.type() == QEvent.Type.MouseButtonPress
            and self._mouse_bindings
            and self.isActiveWindow()
            and QApplication.activeModalWidget() is None
        ):
            callback = self._mouse_bindings.get(event.button())
            if callback is not None:
                callback()
                return True
        if (
            event.type() == QEvent.Type.Wheel
            and self.isActiveWindow()
            and QApplication.activeModalWidget() is None
        ):
            # 120 units is one physical wheel click; accumulate for smooth/trackpad devices.
            self._wheel_delta += event.angleDelta().y()
            steps = int(self._wheel_delta / 120)
            if steps:
                self._wheel_delta -= steps * 120
                self.navigate(-steps)
            return True
        return super().eventFilter(watched, event)

    def _build_ratio_shortcuts(self) -> None:
        """Install the numeric hotkeys for the current ratio presets."""
        for shortcut in self._ratio_shortcuts:
            shortcut.setEnabled(False)
            shortcut.deleteLater()
        self._ratio_shortcuts.clear()
        for index in range(min(9, len(self._ratios))):
            shortcut = QShortcut(QKeySequence(Qt.Key(int(Qt.Key.Key_1) + index)), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(
                lambda selected_index=index + 1: self._apply_ratio_index(selected_index)
            )
            self._ratio_shortcuts.append(shortcut)

    def _show_preferences(self) -> None:
        """Open the preferences dialog and apply accepted changes."""
        dialog = PreferencesDialog(
            self._preferences,
            self,
            live=self._live_settings,
            default_live_folder=str(self._live_settings.folder_path(self._resolve_camera_root())),
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._apply_preferences(dialog.preferences())
        live = dialog.live_settings()
        if live is not None:
            self._apply_live_settings(live)

    def _apply_preferences(self, preferences: CropPreferences) -> None:
        """Persist and apply new preferences without restarting."""
        ratios_changed = preferences.aspect_ratios != self._preferences.aspect_ratios
        self._preferences = preferences
        if self._settings is not None:
            save_preferences(self._settings, preferences)
        self._snap_tolerance = preferences.snap_tolerance
        self._grow_on_ratio_change = preferences.grow_on_ratio_change
        self._preview_replaces_view = preferences.preview_replaces_view
        self._lightroom_catalog = preferences.catalog_path()
        self._set_side_by_side_visible(self.side_by_side_button.isChecked())
        if ratios_changed:
            self._ratios = preferences.ratios()
            self.ratio_combo.blockSignals(True)
            self.ratio_combo.clear()
            self._populate_ratios()
            self.ratio_combo.blockSignals(False)
            self._ratio_selected(0)
            self._build_ratio_shortcuts()
            for shortcut in self._ratio_shortcuts:
                shortcut.setEnabled(not self._review_mode)
        self._build_alternate_hotkeys()

    def _apply_ratio_index(self, index: int) -> None:
        """Apply a ratio preset by index from a numeric shortcut."""
        if self.ratio_combo.currentIndex() == index:
            self._ratio_selected(index)
        else:
            self.ratio_combo.setCurrentIndex(index)

    def _add_shortcut(self, key: QKeySequence | Qt.Key, callback: object) -> None:
        """Create a window-scoped keyboard shortcut."""
        shortcut = QShortcut(QKeySequence(key), self)
        shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        shortcut.activated.connect(callback)

    def _resolve_camera_root(self) -> Path:
        """Return the camera folder the Live folder sits next to."""
        return self._camera_root or load_workflow_config().camera_root

    def _toggle_live_mode(self) -> None:
        """Switch between Live mode and the normal folder mode."""
        self._live_mode = not self._live_mode
        if self._settings is not None:
            self._settings.setValue("live_mode", self._live_mode)
        if self._live_mode:
            self._open_live()
        else:
            self._leave_live()

    def _open_live(self) -> None:
        """Show Live photos, starting the pipeline on first use."""
        self._live_mode = True
        controller = self._ensure_live_controller()
        self.live_dock.setVisible(True)
        self.live_dock.panel.set_enabled_stages(self._live_settings)
        self._apply_review_mode()
        self._live_view_signatures.clear()
        self._metadata_cache.clear()
        self._preview_cache.clear()
        self._adjusted_cache.clear()
        self._update_live_panel()
        self.open_folder(controller.pipeline.layout.root)

    def _leave_live(self) -> None:
        """Return to the last normal folder; the pipeline keeps running in the background."""
        self.live_dock.setVisible(False)
        self.view.set_failed(None)
        self.view.set_badge(None)
        self._apply_review_mode()
        self._metadata_cache.clear()
        self._preview_cache.clear()
        self._adjusted_cache.clear()
        last_folder = (
            self._settings.value("last_folder", type=str) if self._settings is not None else ""
        )
        if last_folder and Path(last_folder).is_dir():
            self.open_folder(Path(last_folder))
        else:
            self.open_folder(self._resolve_camera_root())

    def _ensure_live_controller(self) -> LiveController:
        """
        Create and start the Live controller if it does not exist yet.

        Returns:
            The running controller.
        """
        if self._live is None:
            layout = self._live_settings.layout(self._resolve_camera_root())
            self._live = LiveController(layout, self._live_settings, self)
            self._live.changed.connect(self._live_changed)
            self._live.cleaned.connect(self._live_cleaned)
            self._live.start()
        return self._live

    def _apply_live_settings(self, live: LiveSettings, *, persist: bool = True) -> None:
        """Persist new Live settings; a changed folder restarts the pipeline."""
        folder_changed = live.folder != self._live_settings.folder
        self._live_settings = live
        if persist and self._settings is not None:
            save_live_settings(self._settings, live)
        self.live_dock.panel.set_enabled_stages(live)
        if self._live is None:
            return
        if folder_changed:
            self._live.stop()
            self._live.deleteLater()
            self._live = None
            if self._live_mode:
                self._open_live()
            return
        self._live.set_settings(live)

    def _live_stage_toggled(self, stage: StageId, enabled: bool) -> None:
        """Turn one Live feature on or off and remember the choice."""
        self._live_settings = self._live_settings.with_enabled(stage, enabled)
        if self._settings is not None:
            save_live_settings(self._settings, self._live_settings)
        if self._live is not None:
            self._live.pipeline.toggle(stage, enabled)

    def _live_idle_toggled(self, checked: bool) -> None:
        """Switch Idle Processing from the status panel button and remember the choice."""
        self._apply_live_settings(replace(self._live_settings, idle_processing=checked))

    def _live_follow_toggled(self, checked: bool) -> None:
        """Remember the Follow latest photo choice from the status panel."""
        self._apply_live_settings(replace(self._live_settings, follow_latest=checked))

    def _live_warning_selected(self, warning_id: int, photo_text: str) -> None:
        """Jump to a warning's photo and dismiss the warning."""
        if self._live is None:
            return
        self._live.pipeline.clear_warnings(warning_id)
        photo = Path(photo_text) if photo_text else None
        if photo is not None and photo in self._photos:
            self.navigate(self._photos.index(photo) - self._current_index)

    def _open_bypass_folder(self, which: str) -> None:
        """Open `bypass-input` or `bypass-output` in the file manager, creating it if needed."""
        if self._live is None:
            return
        layout = self._live.pipeline.layout
        folder = layout.bypass_input if which == "input" else layout.bypass_output
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _live_warnings_cleared(self) -> None:
        if self._live is not None:
            self._live.pipeline.clear_warnings()

    def _live_clean_requested(self) -> None:
        """Wipe the Live folder after the panel's confirmation."""
        if self._live is None:
            return
        self._dirty = False
        self.live_dock.panel.clean_button.setEnabled(False)
        self._live.clean()

    def _live_cleaned(self, error: str) -> None:
        self.live_dock.panel.clean_button.setEnabled(True)
        if self._live is not None:
            self._live.resume_polling()
        if error:
            self.statusBar().showMessage(f"Live clean failed: {error}", 8000)
        self._live_view_signatures.clear()
        self._metadata_cache.clear()
        self._preview_cache.clear()
        self._adjusted_cache.clear()
        if self._live_mode and self._live is not None:
            self.open_folder(self._live.pipeline.layout.root)

    def _live_preview_source(self, raw_path: Path) -> tuple[Path | None, bool]:
        """
        Pick the best pipeline output to show for a Live photo.

        Returns:
            The output image (or `None` for the embedded RAW preview) and whether the
            editor's own auto lighting should still be applied to it.
        """
        if not self._live_mode or self._live is None:
            return None, True
        source = self._live.pipeline.view_source(raw_path)
        if source.stage is None:
            return None, True
        return source.path, source.stage not in {StageId.LIGHTING, StageId.LIGHTING_FULL}

    def _update_live_panel(self) -> None:
        if self._live is not None:
            self.live_dock.panel.update_status(
                self._live.pipeline.snapshot(),
                warning_rows(self._live),
                blink_on=self._live.blink_on,
                info=self._live.pipeline.stage_info(),
            )

    def _live_changed(self) -> None:
        """Refresh the panel, newly arrived photos, regenerated previews, and failure overlay."""
        if self._live is None:
            return
        self._update_live_panel()
        if not self._live_mode:
            return
        self._live_add_arrivals(self._live.pipeline.photos())
        self._live_reload_regenerated()
        self._refresh_live_failure()

    def _live_add_arrivals(self, photos: list[Path]) -> None:
        """Add newly arrived photos to the list without disturbing the current one."""
        if photos == self._all_photos:
            return
        known = set(self._all_photos)
        for photo in photos:
            self._photo_ratings.setdefault(photo, (0, None))
        added = [photo for photo in photos if photo not in known]
        self._all_photos = photos
        if not self._all_photos or self._current_index < 0:
            if added:
                self.open_folder(self._live.pipeline.layout.root)
            return
        self._refresh_rating_filter()
        if added and self._live_settings.follow_latest and not self._dirty:
            self._show_latest_photo(added[-1])

    def _show_latest_photo(self, photo: Path) -> None:
        """Navigate to a newly arrived photo when it passes the current filters."""
        if photo in self._photos and photo != self._current_path:
            self.navigate(self._photos.index(photo) - self._current_index)

    def _live_reload_regenerated(self) -> None:
        """Reload the current preview when its pipeline output appeared or was rewritten."""
        path = self._current_path
        if path is None or self._dirty or path in self._loading:
            return
        source = self._live.pipeline.view_source(path)
        try:
            signature = (source.path, source.path.stat().st_mtime_ns)
        except OSError:
            return
        previous = self._live_view_signatures.get(path)
        self._live_view_signatures[path] = signature
        if previous is None or previous == signature:
            return
        self._preview_cache.pop(path, None)
        self._adjusted_cache.pop(path, None)
        self._start_photo_load(path)

    def _refresh_live_failure(self) -> None:
        """Gray out the current image with a large warning when a stage failed on it."""
        self._refresh_crop_source()
        if self._current_path is None or self._live is None:
            self.view.set_failed(None)
            self.view.set_badge(None)
            return
        message = self._live.pipeline.failure(self._current_path)
        self.view.set_failed(f"⚠ PROCESSING FAILED\n{message}" if message else None)
        fraction = self._live.pipeline.progress_fraction(self._current_path)
        self.view.set_badge(self._live_mask_badge(self._current_path), fraction)

    def _refresh_crop_source(self) -> None:
        """In Live mode, color and label the crop frame as automatic or a manual override."""
        metadata = self._current_metadata
        if not self._live_mode or self._current_path is None or metadata is None:
            self.view.set_crop_source(None)
            return
        self.view.set_crop_source("auto" if metadata.auto_crop else "manual")

    def _live_mask_badge(self, photo: Path) -> str | None:
        """Return a small note on a photo's live progress, or when Mask found no subject."""
        pipeline = self._live.pipeline if self._live is not None else None
        if pipeline is None:
            return None
        progress = pipeline.progress(photo)
        if progress:
            fraction = pipeline.progress_fraction(photo)
            return progress if fraction is None else f"{progress} {round(fraction * 100)}%"
        if not pipeline.settings.is_enabled(StageId.MASK):
            return None
        if pipeline.skip_message(photo, StageId.MASK) != NO_SUBJECT_MESSAGE:
            return None
        return "Mask not applied: no subject detected"

    def open_folder(self, folder: Path, selected_photo: Path | None = None) -> None:
        """Load supported RAW files and optionally start on one selected photo."""
        if self._dirty or self._save_busy:
            self._pending_folder = folder
            self._pending_photo = selected_photo
            self._pending_navigation = 0
            self._start_save()
            return
        if self._live_mode and self._live is not None:
            self._all_photos = self._live.pipeline.photos()
        else:
            self._all_photos = (
                sorted(
                    path
                    for path in folder.iterdir()
                    if path.is_file() and path.suffix.lower() in RAW_SUFFIXES
                )
                if folder.is_dir()
                else []
            )
        self._photos = list(self._all_photos)
        self._set_idle_link(self._live_mode)
        self._photo_ratings = {path: (0, None) for path in self._all_photos}
        self._load_failures.clear()
        self._queued_loads.clear()
        self._navigation_direction = 1
        self._current_index = -1
        self._current_path = None
        if not self._all_photos:
            self._rating_scan_generation += 1
            self._ratings_loaded = False
            self._photo_ratings = {}
            if folder.is_dir() and not self._live_mode:
                self._record_session_state(folder, None)
            self.position_count_label.setText(
                "Waiting for Live photos" if self._live_mode else "No CR2 or CR3 files in folder"
            )
            self.position_label.setText("")
            self._set_preview_loading(False)
            self._set_preview_image(QImage(), 1, 1)
            self._set_preview_crop(None)
            self.star_filter_button.setEnabled(False)
            self.color_filter_button.setEnabled(False)
            self.flag_button.setEnabled(False)
            self.sports_tag_button.setEnabled(False)
            self.previous_button.setEnabled(False)
            self.next_button.setEnabled(False)
            return
        self._start_rating_scan(self._all_photos)
        self._show_photo(find_photo_index(self._photos, selected_photo))

    def navigate(self, offset: int) -> None:
        """Move to the adjacent photo after pending edits are safely written."""
        if not self._photos or self._current_index < 0:
            return
        target_index = min(max(self._current_index + offset, 0), len(self._photos) - 1)
        if target_index == self._current_index:
            return
        self._navigation_direction = 1 if target_index > self._current_index else -1
        if self._dirty or self._save_busy:
            self._pending_navigation = target_index - self._current_index
            self._start_save()
            return
        self._show_photo(target_index)

    def _show_photo(self, index: int) -> None:
        """Select a photo, restore cached state, and queue nearby previews."""
        self._current_index = index
        self._current_path = self._photos[index]
        if self._live is not None and self._live_mode:
            self._live.pipeline.prioritize(self._current_path)
        self._refresh_xmp_warning()
        self._refresh_live_failure()
        self._recheck_xmp_status()
        self._update_status_bar()
        if not self._live_mode:
            self._record_session_state(self._current_path.parent, self._current_path)
        self.previous_button.setEnabled(self._ratings_loaded and self._current_index > 0)
        self.next_button.setEnabled(
            self._ratings_loaded and self._current_index < len(self._photos) - 1
        )
        if self._current_crop is not None:
            self._previous_photo_crop = self._current_crop
        self._current_crop = None
        self._ratio_base_crop = None
        self._current_metadata = self._metadata_cache.get(self._current_path)
        self._current_rotation = 0.0
        self._crop_touched = False
        self._starting_crop = None
        self._starting_rotation = None
        self.revert_button.setEnabled(False)
        self._set_preview_rotation(0)
        self.rotation_slider.blockSignals(True)
        self.rotation_slider.setValue(0)
        self.rotation_value.setText("0.0°")
        self.rotation_slider.setEnabled(False)
        self.rotation_value.setEnabled(False)
        self.rotation_reset.setEnabled(False)
        self.rotation_slider.blockSignals(False)
        self._clear_horizon_candidates()
        self._version = 0
        self._saved_version = 0
        self._dirty = False
        self.save_label.setText(" ")
        self._update_position_label()
        cached_image = self._preview_cache.get(self._current_path)
        if cached_image is not None:
            self._preview_cache.move_to_end(self._current_path)
        if cached_image is not None and self._current_metadata is not None:
            self._set_preview_loading(False)
            self._show_image(cached_image)
            self._apply_metadata(self._current_path, self._current_metadata)
            self.auto_level_button.setEnabled(True)
            self.show_horizon_button.setEnabled(True)
        else:
            self._set_preview_loading(True)
            self._set_preview_crop(None)
            if cached_image is not None:
                self._show_image(cached_image)
                self.auto_level_button.setEnabled(True)
                self.show_horizon_button.setEnabled(True)
            if self._current_metadata is not None:
                self._apply_metadata(self._current_path, self._current_metadata)
        self._update_status_bar()
        self._schedule_prefetch(index)

    def _schedule_prefetch(self, index: int) -> None:
        """Rebuild pending work in current-photo and travel-direction priority order."""
        ordered_paths = [
            self._photos[photo_index]
            for photo_index in prefetch_indices(
                len(self._photos),
                index,
                self._navigation_direction,
            )
        ]
        self._queued_loads = set(ordered_paths)
        self._pump_loads(ordered_paths)

    def _pump_loads(self, ordered_paths: list[Path] | None = None) -> None:
        """Start queued jobs in priority order without exceeding worker capacity."""
        if ordered_paths is None and self._current_index >= 0:
            ordered_paths = [
                self._photos[photo_index]
                for photo_index in prefetch_indices(
                    len(self._photos),
                    self._current_index,
                    self._navigation_direction,
                )
            ]
        if ordered_paths is None:
            return

        available_slots = MAX_IN_FLIGHT_PREVIEWS - len(self._loading)
        for raw_path in ordered_paths:
            if available_slots <= 0:
                break
            if raw_path not in self._queued_loads:
                continue
            self._queued_loads.discard(raw_path)
            if raw_path in self._loading or raw_path in self._load_failures:
                continue
            if raw_path in self._metadata_cache and raw_path in self._preview_cache:
                continue
            self._start_photo_load(raw_path)
            available_slots -= 1

    def _start_photo_load(self, raw_path: Path) -> None:
        """Submit one selected load task to the bounded thread pool."""
        live_source, adjust_light = self._live_preview_source(raw_path)
        task = PhotoLoadTask(
            raw_path,
            self._lightroom_catalog,
            self._wb_override,
            live_source=live_source,
            adjust_light=adjust_light,
        )
        task.signals.metadata.connect(self._metadata_loaded)
        task.signals.preview.connect(self._preview_loaded)
        task.signals.preview_source.connect(self._preview_source_loaded)
        task.signals.preview_adjusted.connect(self._preview_adjusted_loaded)
        task.signals.as_shot_kelvin.connect(self._as_shot_kelvin_loaded)
        task.signals.xmp_dirty.connect(self._xmp_dirty_loaded)
        task.signals.error.connect(self._load_error)
        task.signals.finished.connect(self._load_finished)
        self._active_load_tasks[raw_path] = task
        self._loading.add(raw_path)
        self._update_status_bar()
        self._load_pool.start(task)

    def _metadata_loaded(self, path_text: str, metadata: PhotoMetadata) -> None:
        """Cache metadata and apply it if its photo is currently selected."""
        path = Path(path_text)
        self._metadata_cache[path] = metadata
        if path == self._current_path:
            self._apply_metadata(path, metadata)

    def _apply_metadata(self, path: Path, metadata: PhotoMetadata) -> None:
        """Set current crop bounds and source dimensions for the selected photo."""
        if path != self._current_path:
            return
        self._current_metadata = metadata
        self._current_crop = metadata.crop
        self._current_rotation = -metadata.crop_angle
        self.rotation_slider.blockSignals(True)
        self.rotation_slider.setValue(round(self._current_rotation * 10))
        self.rotation_value.setText(f"{self._current_rotation:.1f}°")
        self.rotation_slider.setEnabled(True)
        self.rotation_value.setEnabled(True)
        self.rotation_reset.setEnabled(True)
        self.rotation_slider.blockSignals(False)
        self._set_preview_rotation(self._current_rotation)
        display_width, display_height = displayed_image_size(metadata, self._current_rotation)
        image = self._preview_cache.get(path)
        if image is not None:
            self._set_preview_image(self._display_image(image), display_width, display_height)
            metadata = self._set_loaded_crop(path, metadata)
            self._set_preview_loading(False)
            self.auto_level_button.setEnabled(True)
            self.show_horizon_button.setEnabled(True)
        elif path == self._current_path and not self.view.is_loading:
            pass
        else:
            self._set_preview_crop(None)
            self._set_preview_loading(True)
        self._select_crop_ratio(metadata.crop)
        self._update_crop_mode()
        self._refresh_crop_source()

    def _xmp_dirty_loaded(self, path_text: str, dirty: bool) -> None:
        """Record Lightroom's unsaved-metadata flag and refresh the warning."""
        self._xmp_dirty[Path(path_text)] = dirty
        self._refresh_xmp_warning()

    def _recheck_xmp_status(self) -> None:
        """Query the catalog again for the current photo."""
        if self._lightroom_catalog is None or self._current_path is None:
            return
        task = XmpStatusTask(self._current_path, self._lightroom_catalog)
        task.signals.xmp_dirty.connect(self._xmp_dirty_loaded)
        self._load_pool.start(task)

    def changeEvent(self, event: QEvent) -> None:
        """Re-check unsaved Lightroom edits when returning to this window."""
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
            self._recheck_xmp_status()

    def _refresh_xmp_warning(self) -> None:
        """Show the watermark only when the current photo has unsaved Lightroom edits."""
        dirty = self._current_path is not None and self._xmp_dirty.get(self._current_path, False)
        self.view.set_warning(XMP_DIRTY_WARNING if dirty else None)

    def _preview_source_loaded(self, path_text: str, source: str) -> None:
        """Remember which source supplied a photo's preview for the debug bar."""
        self._preview_sources[Path(path_text)] = source
        self._update_status_bar()

    def _preview_adjusted_loaded(
        self,
        path_text: str,
        image: QImage,
        adjustment: LightingAdjustment,
        temperature: float | None,
    ) -> None:
        """Cache an auto-lit preview and show it if it belongs to the selected photo."""
        path = Path(path_text)
        if path not in self._preview_cache or temperature != self._wb_override:
            return
        self._adjusted_cache[path] = image
        self._lighting_adjustments[path] = adjustment
        self._update_status_bar()
        if path == self._current_path and self.auto_light_button.isChecked():
            self._show_image(self._preview_cache[path])

    def _as_shot_kelvin_loaded(self, path_text: str, kelvin: float) -> None:
        """Remember a photo's camera white balance, the neutral point for its auto lighting."""
        self._as_shot_kelvin[Path(path_text)] = kelvin

    def _ensure_adjusted(self, path: Path, original: QImage) -> None:
        """Compute a missing auto-lit copy now, once the photo's background load is done."""
        if path in self._adjusted_cache or path in self._loading:
            return
        image, adjustment = auto_light_image(
            original, self._wb_override, self._as_shot_kelvin.get(path, REFERENCE_KELVIN)
        )
        self._adjusted_cache[path] = image
        self._lighting_adjustments[path] = adjustment

    def _sync_wb_controls(self) -> None:
        """Show the viewed photo's automatic color temperature unless a fixed one is set."""
        adjustment = self._lighting_adjustments.get(self._current_path)
        if self._wb_override is not None or adjustment is None:
            return
        self._set_wb_slider(adjustment.temperature)

    def _set_wb_slider(self, value: float) -> None:
        """Move the color-temperature slider without treating it as a user override."""
        self.wb_slider.blockSignals(True)
        self.wb_slider.setValue(round(value))
        self.wb_slider.blockSignals(False)
        self.wb_value.setText(f"{round(value)}K")

    def _wb_slider_changed(self, value: int) -> None:
        """Fix the color temperature for all photos as soon as the user moves the slider."""
        self.wb_value.setText(f"{value}K")
        if not self.wb_fixed_button.isChecked():
            self.wb_fixed_button.blockSignals(True)
            self.wb_fixed_button.setChecked(True)
            self.wb_fixed_button.blockSignals(False)
        self._wb_override = float(value)
        self._enable_auto_light()
        self._wb_timer.start()

    def _edit_value_field(self, field: QLineEdit) -> None:
        """Prompt for a new value (preselected); Enter applies it and Escape keeps the old one."""
        is_wb = field is self.wb_value
        current = field.text().removesuffix("K" if is_wb else "°")
        text, accepted = QInputDialog.getText(
            self,
            "Color temperature" if is_wb else "Angle",
            "Kelvin:" if is_wb else "Degrees:",
            text=current,
        )
        if not accepted:
            return
        field.setText(text)
        if is_wb:
            self._finish_wb_edit()
        else:
            self._finish_rotation_edit()
        self.view.setFocus()

    def _finish_wb_edit(self) -> None:
        """Apply a typed Kelvin value (Enter) to all photos."""
        text = self.wb_value.text().strip().lower().removesuffix("k").strip()
        try:
            kelvin = round(float(text))
        except ValueError:
            self._restore_wb_text()
            return
        kelvin = min(max(kelvin, round(MIN_KELVIN)), round(MAX_KELVIN))
        self.wb_slider.blockSignals(True)
        self.wb_slider.setValue(kelvin)
        self.wb_slider.blockSignals(False)
        self._wb_slider_changed(kelvin)

    def _restore_wb_text(self) -> None:
        """Show the slider's Kelvin value again after an uncommitted or invalid edit."""
        self.wb_value.setText(f"{self.wb_slider.value()}K")

    def _finish_rotation_edit(self) -> None:
        """Apply a typed angle (Enter) through the rotation slider."""
        text = self.rotation_value.text().strip().removesuffix("°").strip()
        try:
            angle = float(text)
        except ValueError:
            self._restore_rotation_text()
            return
        slider = self.rotation_slider
        slider.setValue(min(max(round(angle * 10), slider.minimum()), slider.maximum()))
        self._restore_rotation_text()

    def _restore_rotation_text(self) -> None:
        """Show the slider's angle again after an uncommitted or invalid edit."""
        self.rotation_value.setText(f"{self.rotation_slider.value() / 10:.1f}°")

    def _wb_fixed_toggled(self, checked: bool) -> None:
        """Pin the current color temperature for every photo, or return to automatic."""
        self._wb_override = float(self.wb_value.text().removesuffix("K")) if checked else None
        if checked:
            self._enable_auto_light()
        self._apply_wb_override()

    def _enable_auto_light(self) -> None:
        """Turn auto lighting on so a color-temperature change is visible, not hidden."""
        if not self.auto_light_button.isChecked():
            self.auto_light_button.setChecked(True)

    def _apply_wb_override(self) -> None:
        """Recompute auto lighting everywhere after the color-temperature override changed."""
        self._adjusted_cache.clear()
        self._lighting_adjustments.clear()
        image = self._preview_cache.get(self._current_path)
        if image is not None:
            self._show_image(image)
        self._update_status_bar()
        if self._live is not None and self._live_settings.color_temperature != self._wb_override:
            # The Live Lighting stage reads this setting, so changing it reprocesses every photo.
            self._apply_live_settings(
                replace(self._live_settings, color_temperature=self._wb_override)
            )

    def _auto_light_toggled(self, checked: bool) -> None:
        """Switch the displayed preview between original and auto-lit versions."""
        self.auto_light_button.setToolTip(
            f"{'Show original' if checked else 'Auto-adjust lighting'} "
            f"({key_hint(AUTO_LIGHT_KEY)})"
        )
        image = self._preview_cache.get(self._current_path)
        if image is not None:
            self._show_image(image)
        self._update_status_bar()

    def _preview_loaded(self, path_text: str, image: QImage, high_quality: bool) -> None:
        """Cache previews and display progressive updates for the selected photo."""
        path = Path(path_text)
        if high_quality or path not in self._preview_cache:
            self._preview_cache[path] = image
            self._preview_cache.move_to_end(path)
            self._evict_excess_previews()
        self._update_status_bar()
        if path == self._current_path:
            if self._dirty:
                self._show_image(image)
                self._set_preview_loading(False)
                return
            self._show_image(image)
            self.auto_level_button.setEnabled(True)
            self.show_horizon_button.setEnabled(True)
            if self._current_metadata is not None:
                self._current_metadata = self._set_loaded_crop(path, self._current_metadata)
                self._set_preview_loading(False)

    def _evict_excess_previews(self) -> None:
        """Evict oldest cached previews while preserving the currently viewed photo."""
        while len(self._preview_cache) > PREVIEW_CACHE_SIZE:
            oldest_key = next(iter(self._preview_cache))
            if oldest_key == self._current_path and len(self._preview_cache) > 1:
                self._preview_cache.move_to_end(oldest_key)
                oldest_key = next(iter(self._preview_cache))
            self._preview_cache.pop(oldest_key, None)
            self._adjusted_cache.pop(oldest_key, None)
            self._lighting_adjustments.pop(oldest_key, None)

    def _display_image(self, image: QImage) -> QImage:
        """Return the auto-lit copy of the current photo when enabled, else the original."""
        self._ensure_adjusted(self._current_path, image)
        if self.auto_light_button.isChecked():
            return self._adjusted_cache.get(self._current_path, image)
        return image

    def _show_image(self, image: QImage) -> None:
        """Set the visible preview using current source dimensions when known."""
        if self._current_metadata:
            width, height = displayed_image_size(self._current_metadata, self._current_rotation)
        else:
            width, height = image.width(), image.height()
        self._set_preview_image(self._display_image(image), width, height)
        self._sync_wb_controls()
        self._refresh_ball_detection(image)

    def _refresh_ball_detection(self, image: QImage | None = None) -> None:
        """Show cached ball circles for the current photo, or detect them if toggled on."""
        path = self._current_path
        if path is None or not self.ball_button.isChecked():
            self.view.set_ball_candidates(())
            return
        image = image if image is not None else self._preview_cache.get(path)
        if image is None or image.isNull():
            self.view.set_ball_candidates(())
            return
        key = (path, image.width(), self._ball_sensitivity, self._live_settings.ball_type)
        cached = self._ball_cache.get(key)
        if cached is not None:
            self.view.set_ball_candidates(cached)
            return
        self.view.set_ball_candidates(())
        if self._active_ball_tasks.get(path) == key[1:]:
            return
        task = BallDetectionTask(
            path, image, self._ball_sensitivity, self._live_settings.ball_type
        )
        task.signals.ball.connect(self._ball_detection_finished)
        self._active_ball_tasks[path] = key[1:]
        self._load_pool.start(task)

    def _ball_detection_finished(
        self, path_text: str, candidates: list[BallCandidate], width: int, sensitivity: int,
        ball_type_text: str,
    ) -> None:
        """Cache results and display them if still relevant."""
        path = Path(path_text)
        ball_type = BallType(ball_type_text)
        if ball_type != self._live_settings.ball_type:
            return
        if self._active_ball_tasks.get(path) == (width, sensitivity, ball_type):
            self._active_ball_tasks.pop(path, None)
        self._ball_cache[(path, width, sensitivity, ball_type)] = tuple(candidates)
        if len(self._ball_cache) > PREVIEW_CACHE_SIZE * 2:
            self._ball_cache.pop(next(iter(self._ball_cache)))
        if path == self._current_path:
            self._refresh_ball_detection()

    def _ball_toggled(self, checked: bool) -> None:
        """Run or hide ball detection for the current and subsequent photos."""
        self.ball_button.setToolTip(
            f"{'Hide' if checked else 'Detect'} ball ({key_hint(BALL_DETECTION_KEY)}); "
            f"{self._live_settings.ball_type.value}; "
            "right-click for ball type, ring color and sensitivity"
        )
        self._refresh_ball_detection()

    def _show_ball_menu(self, position: QPoint) -> None:
        """Offer ball type, ring color, and sensitivity."""
        menu = QMenu(self)
        menu.addSection("Ball type")
        group = QActionGroup(menu)
        group.setExclusive(True)
        for ball_type in BallType:
            action = menu.addAction(ball_type.value.title())
            action.setCheckable(True)
            action.setChecked(ball_type == self._live_settings.ball_type)
            group.addAction(action)
            action.triggered.connect(
                lambda _checked=False, value=ball_type: self._set_ball_type(value)
            )
        menu.addSeparator()
        menu.addAction("Ring color…", self._choose_ball_ring_color)
        menu.addSeparator()
        menu.addSection("Sensitivity")
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(SENSITIVITY_LOW, SENSITIVITY_HIGH)
        slider.setSingleStep(5)
        slider.setPageStep(10)
        slider.setTracking(False)
        slider.setValue(self._ball_sensitivity)
        slider.setToolTip("Left: fewer false circles. Right: finds more balls.")
        slider.valueChanged.connect(self._set_ball_sensitivity)
        slider_action = QWidgetAction(menu)
        slider_action.setDefaultWidget(slider)
        menu.addAction(slider_action)
        presets = (
            ("Low (fewer false circles)", SENSITIVITY_LOW),
            ("Medium", SENSITIVITY_MEDIUM),
            ("High (finds more)", SENSITIVITY_HIGH),
        )
        for label, level in presets:
            action = menu.addAction(label)
            action.triggered.connect(lambda _checked=False, v=level: slider.setValue(v))
        menu.exec(self.ball_button.mapToGlobal(position))

    def _set_ball_type(self, ball_type: BallType) -> None:
        """Persist the profile and discard results from the previous ball mode."""
        if ball_type == self._live_settings.ball_type:
            return
        self._ball_cache.clear()
        self._active_ball_tasks.clear()
        if self._settings is not None:
            self._settings.setValue("ball_type", ball_type.value)
        self._apply_live_settings(replace(self._live_settings, ball_type=ball_type), persist=False)
        self._ball_toggled(self.ball_button.isChecked())

    def _set_ball_sensitivity(self, level: int) -> None:
        """Apply and persist the sensitivity, then redo detection for this photo."""
        if level == self._ball_sensitivity:
            return
        self._ball_sensitivity = level
        if self._settings is not None:
            self._settings.setValue("ball_sensitivity_value", level)
        self._refresh_ball_detection()

    def _choose_ball_ring_color(self) -> None:
        """Let the user pick and persist the ball ring color."""
        color = QColorDialog.getColor(QColor(self._ball_ring_color), self, "Ball ring color")
        if color.isValid():
            self._set_ball_ring_color(color.name())

    def _set_ball_ring_color(self, color: str) -> None:
        """Apply and persist the ball ring color."""
        self._ball_ring_color = color
        self.view.set_ball_ring_color(QColor(color))
        if self._settings is not None:
            self._settings.setValue("ball_ring_color", color)

    def _load_error(self, path_text: str, message: str) -> None:
        """Show a load failure for the active photo without blocking navigation."""
        path = Path(path_text)
        self._load_failures.add(path)
        if path == self._current_path:
            self._set_preview_loading(False)
            self.save_label.setText(f"Load error: {message}")

    def _load_finished(self, path_text: str) -> None:
        """Release the in-flight marker for a completed photo load."""
        path = Path(path_text)
        self._active_load_tasks.pop(path, None)
        self._loading.discard(path)
        self._update_status_bar()
        original = self._preview_cache.get(path)
        if (
            path == self._current_path
            and original is not None
            and self.auto_light_button.isChecked()
            and path not in self._adjusted_cache
        ):
            self._show_image(original)
        if self._current_index >= 0:
            self._schedule_prefetch(self._current_index)

    def _crop_edited(self, crop: CropRect) -> None:
        """Mark the current photo dirty and debounce its XMP write."""
        if self._current_path is None or self._current_metadata is None:
            return
        constrained_crop = self._set_preview_crop(crop)
        if constrained_crop is None:
            return
        self._crop_touched = True
        self._current_crop = constrained_crop
        self._ratio_base_crop = None
        self._mark_dirty()
        self._select_crop_ratio(constrained_crop)

    def _copy_previous_crop(self) -> None:
        """Apply the crop of the photo last navigated away from to this photo."""
        if self._previous_photo_crop is not None:
            self._crop_edited(self._previous_photo_crop)

    def _revert_current_photo(self) -> None:
        """Restore this photo's starting crop and angle and queue them for saving."""
        if (
            self._starting_crop is None
            or self._starting_rotation is None
            or self._current_path is None
            or self._current_metadata is None
        ):
            return
        self._save_timer.stop()
        self.rotation_slider.setValue(round(self._starting_rotation * 10))
        self.rotation_value.setText(f"{self._starting_rotation:.1f}°")
        self._current_rotation = self._starting_rotation
        self._set_preview_rotation(self._starting_rotation)
        crop = self._set_preview_crop(self._starting_crop)
        if crop is None:
            return
        self._current_crop = crop
        self._ratio_base_crop = None
        self._select_crop_ratio(crop)
        self._mark_dirty()

    def _rotation_slider_changed(self, slider_value: int) -> None:
        """Convert the slider's tenths-degree value into a rotation edit."""
        angle = slider_value / 10
        self.rotation_value.setText(f"{angle:.1f}°")
        self._rotation_changed(angle)

    def _auto_level_clicked(self) -> None:
        """Analyze the current preview and apply its strongest angle candidate."""
        self._analyze_horizon(apply_best=True)

    def _show_horizon_clicked(self) -> None:
        """Activate the Show control so shortcut and button state remain synchronized."""
        self.show_horizon_button.click()

    def _toggle_horizon_visibility(self) -> None:
        """Toggle candidate guides, analyzing only when no cached candidates exist."""
        if self.show_horizon_button.isChecked():
            if self._horizon_candidates:
                self.view.set_horizon_candidates(
                    self._horizon_candidates,
                    self._selected_horizon_candidate,
                )
                self._update_horizon_visibility_icon(True)
            else:
                self._analyze_horizon(apply_best=False)
        else:
            self.view.set_horizon_candidates(())
            self._update_horizon_visibility_icon(False)

    def _update_horizon_visibility_icon(self, visible: bool) -> None:
        """Reflect candidate visibility with an open- or closed-eye icon."""
        icon_name = "fa5s.eye" if visible else "fa5s.eye-slash"
        self.show_horizon_button.setIcon(qta.icon(icon_name, color="#f4f2ec"))
        action = "Hide" if visible else "Show"
        self.show_horizon_button.setToolTip(
            f"{action} detected horizon candidates without changing the angle "
            f"({key_hint(SHOW_HORIZON_KEY)})"
        )

    def _analyze_horizon(self, *, apply_best: bool) -> None:
        """Start asynchronous horizon analysis in apply or reveal-only mode."""
        if self._current_path is None:
            return
        image = self._preview_cache.get(self._current_path)
        if image is None:
            return
        task = HorizonAnalysisTask(self._current_path, image, apply_best)
        task.signals.horizon.connect(self._horizon_analysis_finished)
        self._active_horizon_tasks[self._current_path] = task
        self.auto_level_button.setEnabled(False)
        self.show_horizon_button.setEnabled(False)
        self.auto_level_button.setToolTip(
            f"Analyzing horizon candidates... ({key_hint(AUTO_LEVEL_KEY)})"
        )
        self.show_horizon_button.setToolTip(
            f"Analyzing horizon candidates... ({key_hint(SHOW_HORIZON_KEY)})"
        )
        self._load_pool.start(task)

    def _horizon_analysis_finished(
        self,
        path_text: str,
        candidates: list[HorizonCandidate],
        error: str,
        apply_best: bool,
    ) -> None:
        """Show current-photo candidates and optionally apply the strongest."""
        path = Path(path_text)
        self._active_horizon_tasks.pop(path, None)
        if path != self._current_path:
            return
        self.auto_level_button.setEnabled(path in self._preview_cache)
        self.show_horizon_button.setEnabled(path in self._preview_cache)
        auto_message = error or "Auto level to the strongest candidate"
        self.auto_level_button.setToolTip(f"{auto_message} ({key_hint(AUTO_LEVEL_KEY)})")
        self.show_horizon_button.setToolTip(
            f"{error or 'Show detected candidates without changing the angle'} "
            f"({key_hint(SHOW_HORIZON_KEY)})"
        )
        self._horizon_candidates = tuple(candidates)
        selected_index = 0 if candidates and apply_best else -1
        self._selected_horizon_candidate = selected_index
        self.view.set_horizon_candidates(tuple(candidates), selected_index)
        self.show_horizon_button.setChecked(bool(candidates))
        self._update_horizon_visibility_icon(bool(candidates))
        if candidates and apply_best:
            self.rotation_slider.setValue(round(candidates[0].angle_degrees * 10))
        elif not candidates:
            self.auto_level_button.setToolTip(
                f"{error or 'No level candidates found in this preview'} "
                f"({key_hint(AUTO_LEVEL_KEY)})"
            )

    def _horizon_guide_selected(self, index: int) -> None:
        """Apply an image-line selection through the existing angle slider."""
        if not 0 <= index < len(self._horizon_candidates):
            return
        candidate = self._horizon_candidates[index]
        self._selected_horizon_candidate = index
        self.rotation_slider.setValue(round(candidate.angle_degrees * 10))
        self.view.set_horizon_candidates(self._horizon_candidates, index)

    def _clear_horizon_candidates(self) -> None:
        """Clear suggestions when switching to another photo."""
        self._horizon_candidates = ()
        self._selected_horizon_candidate = -1
        self.view.set_horizon_candidates(())
        self.view.set_ball_candidates(())
        self.show_horizon_button.setChecked(False)
        self._update_horizon_visibility_icon(False)
        self.auto_level_button.setToolTip(
            f"Auto-level to the strongest detected line ({key_hint(AUTO_LEVEL_KEY)})"
        )
        self.auto_level_button.setEnabled(False)
        self.show_horizon_button.setToolTip(
            "Show detected horizon candidates without changing the angle "
            f"({key_hint(SHOW_HORIZON_KEY)})"
        )
        self.show_horizon_button.setEnabled(False)

    def _rotation_changed(self, angle: float) -> None:
        """Update the displayed rotation and persist it as a crop edit."""
        if self._current_path is None or self._current_metadata is None:
            return
        old_angle = self._current_rotation
        self._current_rotation = angle
        self._ratio_base_crop = None
        if self._current_crop is not None:
            self._current_crop = transform_crop_for_rotation(
                self._current_crop,
                self._current_metadata.image_width,
                self._current_metadata.image_height,
                old_angle,
                angle,
            )
        self._set_preview_rotation(angle)
        if self._current_metadata is not None:
            image = self._preview_cache.get(self._current_path)
            if image is not None:
                width, height = displayed_image_size(self._current_metadata, angle)
                self._set_preview_image(self._display_image(image), width, height)
        if self._current_crop is not None:
            self._set_preview_crop(self._current_crop)
            self.view.set_crop_passive(not self._crop_touched)
            self._select_crop_ratio(self._current_crop)
        self._mark_dirty()

    def _mark_dirty(self) -> None:
        """Mark the current photo changed and debounce its XMP write."""
        self._version += 1
        self._dirty = True
        self._mark_crop_manual()
        self._update_revert_button()
        self.save_label.setText("Unsaved")
        self._save_timer.start(SAVE_DELAY_MS)

    def _mark_crop_manual(self) -> None:
        """Saved edits are written as manual, so an auto crop becomes a manual override."""
        path, metadata = self._current_path, self._current_metadata
        if path is None or metadata is None or not metadata.auto_crop:
            return
        manual = replace(metadata, auto_crop=False)
        self._current_metadata = manual
        self._metadata_cache[path] = manual
        self._refresh_crop_source()

    def _update_revert_button(self) -> None:
        """Enable Revert only when crop or angle differs from its starting state."""
        changed = (
            self._starting_crop is not None
            and self._starting_rotation is not None
            and (
                self._current_crop != self._starting_crop
                or round(self._current_rotation, 1) != self._starting_rotation
            )
        )
        self.revert_button.setEnabled(changed)

    def _start_save(self) -> None:
        """Start writing the latest crop snapshot if the current photo is dirty."""
        if (
            self._sports_tagging_running()
            or not self._dirty
            or self._save_busy
            or self._current_path is None
        ):
            return
        if self._current_crop is None:
            return
        self._save_timer.stop()
        crop_angle = -self._current_rotation
        task = PhotoSaveTask(
            self._current_path,
            self._current_crop,
            crop_angle,
            self._version,
        )
        task.signals.saved.connect(self._save_finished)
        self._active_save_tasks[self._version] = task
        self._save_busy = True
        self._saving_version = self._version
        self.save_label.setText("Saving...")
        self._save_pool.start(task)

    def _save_finished(
        self,
        path_text: str,
        version: int,
        saved_crop: CropRect,
        saved_crop_angle: float,
        error: str,
    ) -> None:
        """Update save state and continue any deferred navigation or close."""
        self._active_save_tasks.pop(version, None)
        self._save_busy = False
        if error:
            self._dirty = True
            self.save_label.setText(f"Save failed: {error}")
            return
        if Path(path_text) == self._current_path:
            self._saved_version = max(self._saved_version, version)
            self._dirty = self._saved_version < self._version
            self.save_label.setText("Unsaved" if self._dirty else "Saved")
        saved_path = Path(path_text)
        saved_metadata = update_saved_crop_cache(
            self._metadata_cache,
            saved_path,
            saved_crop,
            crop_angle=saved_crop_angle,
        )
        if saved_path == self._current_path and saved_metadata is not None:
            self._current_metadata = saved_metadata
        if self._live is not None and self._live_mode:
            self._live.pipeline.invalidate(StageId.AUTOCROP, saved_path)
        if self._dirty:
            self._start_save()
        elif self._pending_filter_refresh:
            self._pending_filter_refresh = False
            self._refresh_rating_filter()
        elif self._pending_folder is not None:
            folder = self._pending_folder
            selected_photo = self._pending_photo
            self._pending_folder = None
            self._pending_photo = None
            self.open_folder(folder, selected_photo)
        elif self._pending_navigation:
            target = self._current_index + self._pending_navigation
            self._pending_navigation = 0
            self._show_photo(min(max(target, 0), len(self._photos) - 1))
        elif self._close_requested:
            self.close()

    def _update_crop_mode(self, *args: object) -> None:
        """Apply the selected lock ratio and snap state to the crop view."""
        del args
        if self.lock_checkbox.isChecked() and self._current_crop and self._current_metadata:
            image_width, image_height = displayed_image_size(
                self._current_metadata,
                self._current_rotation,
            )
            self._locked_ratio = aspect_ratio_for_crop(
                self._current_crop,
                image_width,
                image_height,
            )
        else:
            self._locked_ratio = None
        has_snap = self.snap_checkbox.isChecked() or self._locked_ratio is not None
        snap_ratios = self._ratios if has_snap else ()
        self.view.set_crop_mode(
            locked_ratio=self._locked_ratio,
            snap_ratios=snap_ratios,
            snap_tolerance=self._snap_tolerance,
        )

    def _ratio_selected(self, index: int) -> None:
        """Apply a chosen preset immediately or switch to freeform geometry."""
        ratio = self.ratio_combo.itemData(index)
        if ratio is not None and self._current_crop is not None and self._current_metadata:
            self._fit_and_apply_ratio(ratio)
        else:
            self._ratio_base_crop = None
        self._update_crop_mode()

    def _fit_and_apply_ratio(self, ratio: AspectRatio) -> None:
        """Fit the base crop to a ratio preset and apply it."""
        if self._current_metadata is None or self._current_crop is None:
            return
        if self._ratio_base_crop is None:
            self._ratio_base_crop = self._current_crop
        width, height = displayed_image_size(self._current_metadata, self._current_rotation)
        crop = fit_crop_to_ratio(
            self._ratio_base_crop,
            width,
            height,
            ratio,
            grow=self._grow_on_ratio_change,
        )
        constrained_crop = self._set_preview_crop(crop)
        if constrained_crop is not None:
            self._current_crop = constrained_crop
            self._mark_dirty()
            self._select_crop_ratio(constrained_crop)

    def _select_crop_ratio(self, crop: CropRect) -> None:
        """Show the closest preset only when the current crop actually matches it."""
        if self._current_metadata is None:
            return
        image_width, image_height = displayed_image_size(
            self._current_metadata,
            self._current_rotation,
        )
        ratio = closest_aspect_ratio(
            crop.width,
            crop.height,
            image_width,
            image_height,
            self._ratios,
            tolerance=RATIO_MATCH_TOLERANCE,
        )
        selected_index = 0
        if ratio is not None:
            selected_index = self.ratio_combo.findData(ratio)
            self.ratio_combo.setItemText(0, "Free")
            self.ratio_combo.setItemData(
                0,
                "Current crop ratio is a configured preset",
                Qt.ItemDataRole.ToolTipRole,
            )
        else:
            current_ratio = crop_aspect_ratio(
                crop,
                image_width,
                image_height,
            )
            self.ratio_combo.setItemText(0, f"Free {current_ratio:.2f}")
            self.ratio_combo.setItemData(
                0,
                f"Freeform crop ratio: {current_ratio:.6f}:1",
                Qt.ItemDataRole.ToolTipRole,
            )
        if selected_index < 0:
            selected_index = 0
        if self.ratio_combo.currentIndex() != selected_index:
            self.ratio_combo.blockSignals(True)
            self.ratio_combo.setCurrentIndex(selected_index)
            self.ratio_combo.blockSignals(False)

    def _toggle_lock(self) -> None:
        """Toggle fixed-aspect crop resizing."""
        self.lock_checkbox.toggle()

    def _toggle_snap(self) -> None:
        """Toggle freeform aspect-ratio snapping."""
        self.snap_checkbox.toggle()

    def _update_lock_icon(self, locked: bool) -> None:
        """Reflect ratio-lock state in the lock control's icon and tooltip."""
        self.lock_checkbox.setIcon(toolbar_icons.lock_icon(locked))
        self.lock_checkbox.setToolTip(f"Crop ratio {'locked' if locked else 'unlocked'} (L)")

    def _update_snap_icon(self, enabled: bool) -> None:
        """Reflect snapping state with the corner-bracket icon, slashed in red when disabled."""
        snap_icon = toolbar_icons.snap_icon(enabled)
        self.snap_checkbox.setIcon(snap_icon)
        self.snap_checkbox.setToolTip(
            f"Aspect-ratio snapping {'enabled' if enabled else 'disabled'} (S)"
        )

    def _set_idle_link(self, active: bool) -> None:
        """Style the position label as a link while Live mode is active."""
        label = self.position_count_label
        font = label.font()
        font.setUnderline(active)
        label.setFont(font)
        label.setToolTip("Open the Live folder in the file manager" if active else "")
        if active:
            label.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            label.unsetCursor()

    def _open_live_folder(self) -> None:
        """Open the Live watch folder in the file manager, creating it first if needed."""
        if not self._live_mode or self._live is None:
            return
        folder = self._live.pipeline.layout.root
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _reveal_current_photo(self) -> None:
        """Reveal the current RAW photo in the platform's file manager."""
        if self._current_path is None:
            return
        path = str(self._current_path.resolve())
        if sys.platform == "darwin":
            QProcess.startDetached("open", ["-R", path])
        elif sys.platform == "win32":
            QProcess.startDetached("explorer", [f"/select,{path}"])
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).parent)))

    def _choose_folder(self) -> None:
        """Prompt for a folder and open its supported RAW files."""
        folder_text = QFileDialog.getExistingDirectory(self, "Open photo folder")
        if folder_text:
            self.open_folder(Path(folder_text))

    def _tag_current_sports_filter(self) -> None:
        """Run V2 sports tagging for the current folder and minimum-star filter."""
        if self._current_path is None:
            return
        if self._live_mode:
            QMessageBox.warning(
                self,
                "Leave Live mode",
                "Sports tagging currently processes a completed normal folder only.",
            )
            return
        if self._dirty or self._save_busy:
            QMessageBox.warning(
                self,
                "Save crop first",
                "Save or finish the current crop write before updating sports tags.",
            )
            return
        if (
            self._active_label_tasks
            or self._active_rating_write_tasks
            or self._notes_tasks
        ):
            QMessageBox.warning(
                self,
                "Wait for XMP writes",
                "Finish the current rating, label, or notes write before sports tagging.",
            )
            return
        if (
            self._sports_process is not None
            and self._sports_process.state() != QProcess.ProcessState.NotRunning
        ):
            QMessageBox.information(
                self,
                "Sports tagging active",
                "The current sports-tagging batch is still running.",
            )
            return
        sport, accepted = QInputDialog.getItem(
            self,
            "Sports tagging",
            "Sport (this replaces the Sport keyword):",
            ["volleyball"],
            0,
            False,
        )
        if not accepted:
            return
        minimum_stars = self._star_filter or 0
        selected_count = sum(
            self._photo_ratings.get(path, (0, None))[0] >= minimum_stars
            for path in self._all_photos
        )
        answer = QMessageBox.question(
            self,
            "Run sports tagging",
            f"Analyze and update {selected_count} photo(s) with {minimum_stars}+ stars "
            f"as {sport}? Any processing or write failure will stop the batch.",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        process = QProcess(self)
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        process.setProgram(sys.executable)
        process.setArguments(
            [
                "-m",
                "photo_workflow.sports_tagging.workflow",
                str(self._current_path.parent),
                "--sport",
                sport,
                "--min-stars",
                str(minimum_stars),
            ]
        )
        process.readyReadStandardOutput.connect(self._read_sports_output)
        process.finished.connect(self._sports_tagging_finished)
        process.errorOccurred.connect(self._sports_tagging_error)
        self._sports_process = process
        self._sports_process_output = ""
        self.sports_tag_button.setEnabled(False)
        self._set_sports_tagging_busy(True)
        self.save_label.setText("Tagging...")
        process.start()

    def _read_sports_output(self) -> None:
        """Keep the latest command output visible in the editor status."""
        if self._sports_process is None:
            return
        text = bytes(self._sports_process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        self._sports_process_output += text
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if lines:
            self.save_label.setText(lines[-1][-24:])

    def _sports_tagging_finished(self, exit_code: int, exit_status: object) -> None:
        """Report a completed or failed sports-tagging batch."""
        self._set_sports_tagging_busy(False)
        self.sports_tag_button.setEnabled(bool(self._all_photos and self._ratings_loaded))
        if exit_code == 0 and exit_status == QProcess.ExitStatus.NormalExit:
            self.save_label.setText("Sports tags updated")
            QMessageBox.information(
                self,
                "Sports tagging complete",
                "V2 sports tags were written successfully.",
            )
            return
        self.save_label.setText("Sports tagging failed")
        details = self._sports_process_output.strip()
        QMessageBox.critical(
            self,
            "Sports tagging stopped",
            details[-4000:] or "The sports-tagging process exited without output.",
        )

    def _sports_tagging_error(self, process_error: object) -> None:
        """Report a process startup or execution failure."""
        self._set_sports_tagging_busy(False)
        self.sports_tag_button.setEnabled(bool(self._all_photos and self._ratings_loaded))
        self.save_label.setText("Sports tagging failed")
        QMessageBox.critical(
            self,
            "Sports tagging stopped",
            f"Could not run the sports-tagging process: {process_error}",
        )

    def _set_sports_tagging_busy(self, busy: bool) -> None:
        """Prevent concurrent UI-triggered ExifTool writes during a batch."""
        self.toolbar_widget.setEnabled(not busy)
        self.view.setEnabled(not busy)
        self.cropped_preview.setEnabled(not busy)
        self.sports_tag_button.setEnabled(not busy)

    def _sports_tagging_running(self) -> bool:
        """Return whether the V2 subprocess currently owns sidecar writes."""
        return (
            self._sports_process is not None
            and self._sports_process.state() != QProcess.ProcessState.NotRunning
        )

    def _open_dropped_path(self, resolved_path: DropTarget) -> None:
        """Open a dropped folder or its selected RAW photo."""
        folder, selected_photo = resolved_path
        if (
            selected_photo is not None
            and self._current_index >= 0
            and self._pending_folder is None
            and selected_photo in self._photos
        ):
            target_index = self._photos.index(selected_photo)
            if target_index == self._current_index:
                return
            self.navigate(target_index - self._current_index)
            return
        self.open_folder(folder, selected_photo)

    def showEvent(self, event: object) -> None:  # noqa: N802
        """Start with focus in the photo area rather than a value field."""
        super().showEvent(event)
        self.view.setFocus()

    def closeEvent(self, event: object) -> None:
        """Wait for dirty crop data to be written before closing the window."""
        if (
            self._sports_process is not None
            and self._sports_process.state() != QProcess.ProcessState.NotRunning
        ):
            QMessageBox.information(
                self,
                "Sports tagging active",
                "Wait for the current sports-tagging batch to finish before closing.",
            )
            event.ignore()
            return
        if self._dirty or self._save_busy:
            self._close_requested = True
            self._start_save()
            event.ignore()
            return
        if self._live is not None:
            self._live.stop()
        self._queued_loads.clear()
        self._load_pool.clear()
        self._load_pool.waitForDone()
        self._rating_pool.clear()
        self._rating_pool.waitForDone()
        self._label_pool.clear()
        self._label_pool.waitForDone()
        self._active_load_tasks.clear()
        self._active_rating_tasks.clear()
        self._active_horizon_tasks.clear()
        self._active_save_tasks.clear()
        self._active_label_tasks.clear()
        self._active_rating_write_tasks.clear()
        if self._settings is not None:
            self._settings.sync()
        event.accept()


def is_cropped(metadata: PhotoMetadata) -> bool:
    """Return whether a photo already has a crop or straighten angle applied."""
    crop = metadata.crop
    full = (crop.left, crop.top, crop.right, crop.bottom) == (0, 0, 1, 1)
    return not full or metadata.crop_angle != 0


def matches_aspect(image: QImage, metadata: PhotoMetadata, tolerance: float = 0.01) -> bool:
    """Return whether a preview has the uncropped photo's aspect ratio."""
    if not image.height() or not metadata.image_height:
        return False
    actual = image.width() / image.height()
    expected = metadata.image_width / metadata.image_height
    return abs(actual - expected) / expected <= tolerance


def decode_preview(image_bytes: bytes, *, fallback_orientation: int = 1) -> QImage:
    """
    Decode an embedded JPEG and fall back to the RAW orientation when needed.

    Returns:
        A Qt image, null if the bytes are not a supported image.
    """
    buffer = QBuffer()
    buffer.setData(QByteArray(image_bytes))
    buffer.open(QIODevice.OpenModeFlag.ReadOnly)
    reader = QImageReader(buffer)
    reader.setAutoTransform(True)
    embedded_orientation = reader.transformation()
    source_size = reader.size()
    if max(source_size.width(), source_size.height()) > PREVIEW_MAX_DIMENSION:
        reader.setScaledSize(
            source_size.scaled(
                QSize(PREVIEW_MAX_DIMENSION, PREVIEW_MAX_DIMENSION),
                Qt.AspectRatioMode.KeepAspectRatio,
            )
        )
    image = reader.read()
    # The TIFF handler touches the device when the reader is destroyed, so the reader
    # must go before the buffer or the process crashes.
    del reader
    buffer.close()
    if (
        not image.isNull()
        and embedded_orientation == QImageIOHandler.Transformation.TransformationNone
    ):
        image = apply_exif_orientation(image, fallback_orientation)
    return image


def apply_exif_orientation(image: QImage, orientation: int) -> QImage:
    """
    Apply an EXIF orientation when an embedded preview lacks its own tag.

    Returns:
        The image transformed to match the RAW file's display orientation.
    """
    if orientation == 2:
        return image.mirrored(True, False)
    if orientation == 3:
        return image.transformed(QTransform().rotate(180))
    if orientation == 4:
        return image.mirrored(False, True)
    if orientation == 5:
        return image.transformed(QTransform(0, 1, 1, 0, 0, 0))
    if orientation == 6:
        return image.transformed(QTransform().rotate(90))
    if orientation == 7:
        return image.transformed(QTransform(0, 1, 1, 0, 0, 0)).mirrored(True, True)
    if orientation == 8:
        return image.transformed(QTransform().rotate(-90))
    return image


def update_saved_crop_cache(
    metadata_cache: dict[Path, PhotoMetadata],
    raw_path: Path,
    crop: CropRect,
    *,
    crop_angle: float | None = None,
) -> PhotoMetadata | None:
    """
    Update cached metadata to match the crop snapshot successfully written.

    Returns:
        The updated metadata, or `None` if the photo has not been cached.
    """
    metadata = metadata_cache.get(raw_path)
    if metadata is None:
        return None
    updated_metadata = replace(
        metadata,
        crop=crop,
        crop_angle=metadata.crop_angle if crop_angle is None else crop_angle,
    )
    metadata_cache[raw_path] = updated_metadata
    return updated_metadata


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Parse the optional initial photo folder.

    Returns:
        The parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(prog="photo-workflow-editor")
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show the diagnostic debug bar at the bottom of the window",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """
    Start the crop editor application.

    Returns:
        The Qt application exit code.
    """
    args = parse_args(argv)
    app = QApplication.instance() or QApplication([])
    settings = QSettings("photo-workflow", "crop-tool")
    configure_live_logging()
    window = CropWindow(
        args.folder,
        restore_last_session=args.folder is None,
        settings=settings,
        debug=args.debug,
    )
    window.show()
    code = app.exec()
    live = getattr(window, "_live", None)
    if live is not None and live.pipeline.has_running_work():
        # Worker threads cannot be interrupted and Python joins them at exit; every write
        # is atomic, so abandoning a long job (such as auto lighting) is safe.
        terminate_active()
        if settings is not None:
            settings.sync()
        logging.shutdown()
        os._exit(code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
