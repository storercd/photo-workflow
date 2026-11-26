"""PySide6 review UI for the volleyball POC."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QEvent, QObject, QRect, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QKeySequence,
    QPainter,
    QPixmap,
    QShortcut,
    QTransform,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from photo_workflow.volleyball_portal.data import ACTION_VALUES, CandidateResult, PortalData, Sample

FILTERS = (
    ("All samples", "all"),
    ("Disagreement", "disagreement"),
    ("Low confidence", "low-confidence"),
    ("Unreviewed", "unreviewed"),
)
BOX_COLORS = (
    QColor("#df3f46"),
    QColor("#2c7be5"),
    QColor("#00a88f"),
    QColor("#d98c00"),
    QColor("#8d59c1"),
    QColor("#dd4e9c"),
)
BADGE_CORNERS = ("top-left", "top-right", "bottom-left", "bottom-right")


@dataclass(frozen=True)
class OverlayBox:
    """One action or player region rendered on the image."""

    label: str
    box: list[float]
    color: QColor
    jersey_number: str | None = None
    badge_corner: str = "top-left"


class ImageCanvas(QWidget):
    """Display a scaled image with normalized candidate bounding boxes."""

    def __init__(self) -> None:
        """Initialize an empty image canvas."""
        super().__init__()
        self.pixmap = QPixmap()
        self.message = "No preview available"
        self.boxes: list[OverlayBox] = []
        self.quick_summary = QLabel(self)
        self.quick_summary.setWordWrap(True)
        self.quick_summary.setTextFormat(Qt.TextFormat.RichText)
        self.quick_summary.setMargin(8)
        self.quick_summary.setStyleSheet(
            "QLabel { background: rgba(25, 29, 34, 220); border-radius: 6px; }"
        )
        self.quick_summary.hide()
        self.setMinimumSize(520, 420)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_image(
        self,
        path: Path,
        boxes: Iterable[OverlayBox],
        orientation: int = 1,
    ) -> None:
        """Load an image and overlay normalized boxes."""
        self.boxes = list(boxes)
        image = QImage(str(path)) if path.is_file() else QImage()
        self.pixmap = QPixmap.fromImage(_apply_exif_orientation(image, orientation))
        self.message = "No preview available" if self.pixmap.isNull() else ""
        self.update()

    def set_quick_summary(self, lines: list[tuple[str, QColor | None]]) -> None:
        """Show a compact color-coded model guess summary in the image corner."""
        if not lines:
            self.quick_summary.hide()
            return
        html = "<br>".join(
            f'<span style="color:{color.name() if color else "#f2f4f7"}">'
            f"<b>{title}</b> {value}</span>"
            for title, value, color in lines
        )
        self.quick_summary.setText(html)
        self.quick_summary.resize(self.quick_summary.sizeHint())
        self.quick_summary.move(10, 10)
        self.quick_summary.show()
        self.quick_summary.raise_()

    def paintEvent(self, event) -> None:
        """Draw the image and model-provided normalized boxes."""
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#20252b"))
        if self.pixmap.isNull():
            painter.setPen(QColor("#d8dee6"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.message)
            return
        scaled = self.pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        x = (self.width() - scaled.width()) // 2
        y = (self.height() - scaled.height()) // 2
        painter.drawPixmap(x, y, scaled)
        self._draw_boxes(painter, x, y, scaled.width(), scaled.height())

    def _draw_boxes(self, painter: QPainter, x: int, y: int, width: int, height: int) -> None:
        """Draw valid four-coordinate boxes and their model labels."""
        for overlay in self.boxes:
            if len(overlay.box) != 4 or not all(
                0.0 <= coordinate <= 1.0 for coordinate in overlay.box
            ):
                continue
            left, top, right, bottom = overlay.box
            rectangle = QRect(
                x + round(left * width),
                y + round(top * height),
                round((right - left) * width),
                round((bottom - top) * height),
            )
            if rectangle.width() <= 0 or rectangle.height() <= 0:
                continue
            painter.setPen(overlay.color)
            painter.drawRect(rectangle)
            if overlay.jersey_number:
                self._draw_badge(painter, rectangle, overlay)

    @staticmethod
    def _draw_badge(painter: QPainter, rectangle: QRect, overlay: OverlayBox) -> None:
        """Draw a high-visibility player number in the model's assigned corner."""
        painter.save()
        font = QFont("sans-serif")
        font.setBold(True)
        font.setPointSize(max(16, min(24, rectangle.height() // 5)))
        painter.setFont(font)
        text_rectangle = painter.boundingRect(rectangle, 0, overlay.jersey_number or "")
        text_rectangle.adjust(-8, -5, 16, 10)
        if overlay.badge_corner.endswith("right"):
            text_rectangle.moveRight(rectangle.right())
        else:
            text_rectangle.moveLeft(rectangle.left())
        if overlay.badge_corner.startswith("bottom"):
            text_rectangle.moveBottom(rectangle.bottom())
        else:
            text_rectangle.moveTop(rectangle.top())
        painter.fillRect(text_rectangle, QColor(25, 29, 34, 230))
        painter.setPen(overlay.color)
        painter.drawText(
            text_rectangle,
            Qt.AlignmentFlag.AlignCenter,
            overlay.jersey_number or "",
        )
        painter.restore()


class CandidateCard(QGroupBox):
    """Compact side-by-side presentation of one candidate result."""

    def __init__(
        self,
        model_id: str,
        result: CandidateResult | None,
        color: QColor | None = None,
    ) -> None:
        """Build a card for an available or missing result."""
        super().__init__(model_id)
        self.setMinimumWidth(260)
        layout = QVBoxLayout(self)
        text = QLabel(_format_result(result) if result else "No output for this sample")
        text.setWordWrap(True)
        text.setTextFormat(Qt.TextFormat.PlainText)
        text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        if color is not None:
            hex_color = color.name()
            self.setStyleSheet(
                f"QGroupBox {{ border: 2px solid {hex_color}; border-radius: 4px; "
                f"margin-top: 8px; }} QGroupBox::title {{ color: {hex_color}; "
                f"subcontrol-origin: margin; left: 8px; padding: 0 3px; }}"
                f"QLabel {{ color: {hex_color}; }}"
            )
        layout.addWidget(text)
        layout.addStretch()


class SummaryDialog(QDialog):
    """Human-only agreement/confusion summary."""

    def __init__(self, summary: dict[str, Any], parent: QWidget | None = None) -> None:
        """Build a scrollable summary using the current review state."""
        super().__init__(parent)
        self.setWindowTitle("Human review summary")
        self.resize(760, 620)
        layout = QVBoxLayout(self)
        note = QLabel(
            "Agreement and confusion counts compare candidates with human reviews only. "
            "Luna is shown separately as a comparison baseline, never ground truth."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        view = QPlainTextEdit()
        view.setReadOnly(True)
        view.setPlainText(json.dumps(summary, indent=2, sort_keys=True))
        layout.addWidget(view)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        layout.addWidget(close)


class VolleyballPortalWindow(QMainWindow):
    """Main local-only review workflow."""

    def __init__(self, data: PortalData) -> None:
        """Create the portal from loaded POC data."""
        super().__init__()
        self.data = data
        self.visible_samples = data.samples
        self.current_index = 0
        self._wheel_delta = 0
        self.setWindowTitle("Volleyball action comparison")
        self.resize(1500, 900)
        self._build_ui()
        self._build_shortcuts()
        QApplication.instance().installEventFilter(self)
        self._show_current()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.addLayout(self._build_navigation())

        splitter = QSplitter()
        left = QWidget()
        left_layout = QVBoxLayout(left)
        self.canvas = ImageCanvas()
        left_layout.addWidget(self.canvas, stretch=3)
        self.cards_area = QScrollArea()
        self.cards_area.setWidgetResizable(True)
        self.cards_area.setMinimumHeight(210)
        self.cards_container = QWidget()
        self.cards_layout = QHBoxLayout(self.cards_container)
        self.cards_layout.addStretch()
        self.cards_area.setWidget(self.cards_container)
        left_layout.addWidget(self.cards_area, stretch=1)
        splitter.addWidget(left)
        splitter.addWidget(self._build_review_panel())
        splitter.setSizes([1050, 400])
        root.addWidget(splitter, stretch=1)

        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

    def _build_navigation(self) -> QHBoxLayout:
        layout = QHBoxLayout()
        self.previous_button = QPushButton("Previous")
        self.previous_button.clicked.connect(lambda: self._move(-1))
        self.next_button = QPushButton("Next")
        self.next_button.clicked.connect(lambda: self._move(1))
        self.filter_combo = QComboBox()
        for label, mode in FILTERS:
            self.filter_combo.addItem(label, mode)
        self.filter_combo.currentIndexChanged.connect(self._apply_filter)
        self.position_label = QLabel()
        self.position_label.setFont(QFont("sans-serif", weight=QFont.Weight.Bold))
        refresh = QPushButton("Reload files")
        refresh.clicked.connect(self.reload_files)
        summary = QPushButton("Summary")
        summary.clicked.connect(self.show_summary)
        layout.addWidget(self.filter_combo)
        layout.addWidget(self.previous_button)
        layout.addWidget(self.next_button)
        layout.addWidget(self.position_label)
        self.show_action_overlays = QCheckBox("Actions")
        self.show_action_overlays.setChecked(True)
        self.show_action_overlays.toggled.connect(lambda _checked: self._show_current())
        self.show_player_overlays = QCheckBox("Players")
        self.show_player_overlays.setChecked(True)
        self.show_player_overlays.toggled.connect(lambda _checked: self._show_current())
        layout.addWidget(self.show_action_overlays)
        layout.addWidget(self.show_player_overlays)
        self.show_details = QCheckBox("Details")
        self.show_details.setChecked(False)
        self.show_details.setToolTip("Show bounding boxes and full model result cards")
        self.show_details.toggled.connect(lambda _checked: self._show_current())
        layout.addWidget(self.show_details)
        layout.addStretch()
        layout.addWidget(refresh)
        layout.addWidget(summary)
        return layout

    def _build_shortcuts(self) -> None:
        """Install the same image navigation shortcuts used by the editor."""
        self.previous_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Left), self)
        self.previous_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self.previous_shortcut.activated.connect(lambda: self._move(-1))
        self.next_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Right), self)
        self.next_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self.next_shortcut.activated.connect(lambda: self._move(1))

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        """
        Handle arrow and accumulated wheel navigation while the portal is active.

        Returns:
            Whether the navigation event was consumed.
        """
        if (
            event.type() == QEvent.Type.KeyPress
            and event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right)
            and self.isActiveWindow()
            and QApplication.activeModalWidget() is None
        ):
            self._move(-1 if event.key() == Qt.Key.Key_Left else 1)
            return True
        if (
            event.type() == QEvent.Type.Wheel
            and self.isActiveWindow()
            and QApplication.activeModalWidget() is None
        ):
            self._wheel_delta += event.angleDelta().y()
            steps = int(self._wheel_delta / 120)
            if steps:
                self._wheel_delta -= steps * 120
                self._move(-steps)
            return True
        return super().eventFilter(watched, event)

    def _build_review_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(340)
        layout = QVBoxLayout(panel)
        layout.addWidget(QLabel("Human review (separate from Luna and candidate outputs)"))
        group = QGroupBox("Selections")
        form = QFormLayout(group)
        self.action_input = QComboBox()
        self.action_input.addItem("")
        self.action_input.addItems(ACTION_VALUES)
        self.action_notes_input = QLineEdit()
        self.primary_player_input = QLineEdit()
        self.involved_players_input = QLineEdit()
        self.observed_players_input = QLineEdit()
        self.ball_input = QComboBox()
        self.ball_input.addItem("Unknown", None)
        self.ball_input.addItem("Yes", True)
        self.ball_input.addItem("No", False)
        self.team_input = QLineEdit()
        self.role_input = QLineEdit()
        self.role_input.setPlaceholderText("player, libero, captain, ...")
        self.identity_input = QLineEdit()
        form.addRow("Action", self.action_input)
        form.addRow("Action notes", self.action_notes_input)
        form.addRow("Primary player", self.primary_player_input)
        form.addRow("Involved players", self.involved_players_input)
        form.addRow("Observed players", self.observed_players_input)
        form.addRow("Ball in frame", self.ball_input)
        form.addRow("Team", self.team_input)
        form.addRow("Libero / role", self.role_input)
        form.addRow("Identity", self.identity_input)
        layout.addWidget(group)
        notes_label = QLabel("Free-form notes")
        layout.addWidget(notes_label)
        self.notes_input = QPlainTextEdit()
        self.notes_input.setMaximumHeight(130)
        layout.addWidget(self.notes_input)
        save = QPushButton("Save review")
        save.clicked.connect(self.save_review)
        save_next = QPushButton("Save & next")
        save_next.clicked.connect(self.save_review_and_advance)
        self.apply_v2_reviews_button = QPushButton("Apply reviews to XMP")
        self.apply_v2_reviews_button.clicked.connect(self.apply_v2_reviews)
        self.apply_v2_reviews_button.setVisible(self.data.v2_run_manifest is not None)
        button_row = QHBoxLayout()
        button_row.addWidget(save)
        button_row.addWidget(save_next)
        layout.addLayout(button_row)
        layout.addWidget(self.apply_v2_reviews_button)
        layout.addStretch()
        return panel

    @property
    def current_sample(self) -> Sample | None:
        """Currently visible sample."""
        if not self.visible_samples:
            return None
        return self.visible_samples[min(self.current_index, len(self.visible_samples) - 1)]

    def _show_current(self) -> None:
        sample = self.current_sample
        self.previous_button.setEnabled(sample is not None and self.current_index > 0)
        self.next_button.setEnabled(
            sample is not None and self.current_index < len(self.visible_samples) - 1
        )
        if sample is None:
            self.position_label.setText("No samples match this filter")
            self.canvas.set_image(Path(), ())
            self.canvas.set_quick_summary([])
            self._replace_cards(())
            return
        self.position_label.setText(
            f"{sample.sample_id} · {self.current_index + 1}/{len(self.visible_samples)}"
        )
        results = self.data.results.get(sample.sample_id, {})
        boxes = (
            _result_boxes(
                results,
                show_actions=self.show_action_overlays.isChecked(),
                show_players=self.show_player_overlays.isChecked(),
                orientation=sample.orientation,
            )
            if self.show_details.isChecked()
            else []
        )
        self.canvas.set_image(sample.preview_path, boxes, sample.orientation)
        self.canvas.set_quick_summary(
            _quick_summary(
                sample,
                self.data,
                show_actions=self.show_action_overlays.isChecked(),
                show_players=self.show_player_overlays.isChecked(),
            )
        )
        cards: list[QWidget] = []
        if self.show_details.isChecked():
            cards.append(CandidateCard("Luna · comparison baseline (not ground truth)", None))
            luna_text = cards[0].findChild(QLabel)
            if luna_text is not None:
                luna_text.setText(_format_luna(sample.luna))
            for result_id in self.data.model_ids:
                result = self.data.sample_result(sample.sample_id, result_id)
                if result is None:
                    continue
                if result.track == "action" and not self.show_action_overlays.isChecked():
                    continue
                if result.track == "player" and not self.show_player_overlays.isChecked():
                    continue
                cards.append(
                    CandidateCard(result_id, result, _model_color(result.model_id, self.data))
                )
        self._replace_cards(cards)
        self.cards_area.setVisible(self.show_details.isChecked())
        self._populate_review(sample.sample_id)
        self._update_status()

    def _replace_cards(self, cards: Iterable[QWidget]) -> None:
        while self.cards_layout.count():
            item = self.cards_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        for card in cards:
            self.cards_layout.addWidget(card)
        self.cards_layout.addStretch()

    def _populate_review(self, sample_id: str) -> None:
        review = self.data.reviews.get(sample_id)
        if sample_id in self.data.v2_records:
            record = self.data.v2_records[sample_id]
            defaults = {
                "action": record.get("action"),
                "action_notes": record.get("action_notes"),
                "primary_player": (
                    record.get("observed_players", [None])[0]
                    if record.get("observed_players")
                    else None
                ),
                "involved_players": [],
                "observed_players": record.get("observed_players", []),
                "ball_in_frame": record.get("ball_in_frame"),
                "notes": "",
                "team": "",
                "role": "",
                "identity": "",
            }
            review = {**defaults, **(review or {})}
        review = review or {}
        _set_combo_text(self.action_input, review.get("action"))
        self.action_notes_input.setText(str(review.get("action_notes") or ""))
        self.primary_player_input.setText(str(review.get("primary_player") or ""))
        self.involved_players_input.setText(_join_values(review.get("involved_players")))
        self.observed_players_input.setText(_join_values(review.get("observed_players")))
        self.team_input.setText(str(review.get("team") or ""))
        self.role_input.setText(str(review.get("role") or ""))
        self.identity_input.setText(str(review.get("identity") or ""))
        self.notes_input.setPlainText(str(review.get("notes") or ""))
        ball = review.get("ball_in_frame")
        self.ball_input.setCurrentIndex(1 if ball is True else 2 if ball is False else 0)

    def _review_selections(self) -> dict[str, Any]:
        return {
            "action": self.action_input.currentText() or None,
            "action_notes": self.action_notes_input.text().strip(),
            "primary_player": self.primary_player_input.text().strip() or None,
            "involved_players": _split_values(self.involved_players_input.text()),
            "observed_players": _split_values(self.observed_players_input.text()),
            "ball_in_frame": self.ball_input.currentData(),
            "team": self.team_input.text().strip(),
            "role": self.role_input.text().strip(),
            "identity": self.identity_input.text().strip(),
            "notes": self.notes_input.toPlainText().strip(),
        }

    def save_review(self) -> None:
        """Append the current form as a review event."""
        sample = self.current_sample
        if sample is None:
            return
        self.data.append_review(sample.sample_id, self._review_selections())
        self._update_status(saved=True)

    def save_review_and_advance(self) -> None:
        """Save the current review and move to the next sample."""
        self.save_review()
        self._apply_filter()
        if self.visible_samples and self.current_index < len(self.visible_samples) - 1:
            self.current_index += 1
        self._show_current()

    def apply_v2_reviews(self) -> None:
        """Apply saved human overrides for a production V2 run."""
        if self.data.v2_run_manifest is None:
            return
        answer = QMessageBox.question(
            self,
            "Apply reviewed tags",
            f"Write {len(self.data.reviews)} reviewed V2 result(s) to XMP?",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            applied = self.data.apply_v2_reviews()
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            QMessageBox.critical(self, "V2 review write failed", str(error))
            return
        QMessageBox.information(
            self,
            "V2 reviews applied",
            f"Updated {applied} sidecar(s).",
        )

    def _move(self, offset: int) -> None:
        if not self.visible_samples:
            return
        self.current_index = max(0, min(self.current_index + offset, len(self.visible_samples) - 1))
        self._show_current()

    def _apply_filter(self) -> None:
        sample_id = self.current_sample.sample_id if self.current_sample else None
        mode = self.filter_combo.currentData()
        self.visible_samples = self.data.filtered_samples(mode)
        self.current_index = 0
        if sample_id:
            matching = next(
                (
                    index
                    for index, sample in enumerate(self.visible_samples)
                    if sample.sample_id == sample_id
                ),
                0,
            )
            self.current_index = matching
        self._show_current()

    def reload_files(self) -> None:
        """Reload the manifest, candidate JSONL, and human review append log."""
        try:
            self.data = PortalData.load(self.data.root, self.data.asset_root)
        except (OSError, ValueError) as error:
            QMessageBox.critical(self, "Reload failed", str(error))
            return
        self._apply_filter()

    def show_summary(self) -> None:
        """Show current human-only agreement and confusion counts."""
        SummaryDialog(self.data.summary(), self).exec()

    def _update_status(self, *, saved: bool = False) -> None:
        issue_count = len(self.data.issues)
        review_count = len(self.data.reviews)
        prefix = "Review saved. " if saved else ""
        preview = self.current_sample.preview_path if self.current_sample else None
        preview_note = " Preview missing." if preview is not None and not preview.is_file() else ""
        model_orientation_note = ""
        if self.current_sample is not None and not self.current_sample.model_input_oriented:
            model_orientation_note = (
                " Preview rotated for review; existing model results used the unrotated input."
            )
        self.status_label.setText(
            f"{prefix}{review_count} reviewed. {issue_count} input issue(s).{preview_note}"
            f"{model_orientation_note} "
            f"Review log: {self.data.reviews_path}"
        )


def _format_luna(luna: dict[str, Any]) -> str:
    fields = (
        ("Action", luna.get("action")),
        ("Action confidence", _format_score(luna.get("confidence_action"))),
        ("Primary player", luna.get("primary_player")),
        ("Player confidence", _format_score(luna.get("confidence_primary_player"))),
        ("Involved", _join_values(luna.get("involved_players"))),
        ("Observed", _join_values(luna.get("observed_players"))),
        ("Ball in frame", luna.get("ball_in_frame")),
    )
    return "\n".join(f"{label}: {_display(value)}" for label, value in fields)


def _format_result(result: CandidateResult) -> str:
    lines = [f"Track: {result.track}", f"Status: {result.status}"]
    if result.error:
        lines.append(f"Error: {result.error}")
    if result.predictions:
        lines.append("Action predictions:")
        lines.extend(
            f"  {prediction.get('label', '?')} · {_format_score(prediction.get('score'))}"
            for prediction in result.predictions
        )
    if result.players:
        lines.append(f"Players ({len(result.players)}):")
        for index, player in enumerate(result.players, start=1):
            jersey = _jersey_display(player)
            team = _candidate_display(player.get("team_candidates"), "team")
            identity = player.get("identity_id")
            identity_score = _format_score(player.get("identity_score"))
            lines.append(
                f"  {index}. jersey={jersey}; team={team}; role={_display(player.get('role'))}; "
                f"identity={_display(identity)} ({identity_score})"
            )
    if not result.predictions and not result.players:
        lines.append("No predictions returned")
    lines.append(f"Source: {result.source}")
    if result.extras:
        lines.append(f"Extras: {json.dumps(result.extras, ensure_ascii=True, sort_keys=True)}")
    return "\n".join(lines)


def _candidate_display(values: Any, key: str) -> str:
    if not isinstance(values, list):
        return "—"
    items = [
        f"{item.get(key, '?')} ({_format_score(item.get('score'))})"
        for item in values
        if isinstance(item, dict)
    ]
    return ", ".join(items) or "—"


def _jersey_display(player: dict[str, Any]) -> str:
    return _candidate_display(player.get("jersey_candidates"), "text")


def _result_boxes(
    results: dict[str, CandidateResult],
    *,
    show_actions: bool = True,
    show_players: bool = True,
    orientation: int = 1,
) -> list[OverlayBox]:
    """
    Build visible overlays, assigning stable player-number corner slots.

    Returns:
        Visible action and player overlays.
    """
    boxes: list[OverlayBox] = []
    player_models = sorted(
        {result.model_id for result in results.values() if result.track == "player"}
    )
    corners = {
        model_id: BADGE_CORNERS[index % len(BADGE_CORNERS)]
        for index, model_id in enumerate(player_models)
    }
    all_models = sorted({result.model_id for result in results.values()})
    colors = {
        model_id: BOX_COLORS[index % len(BOX_COLORS)]
        for index, model_id in enumerate(all_models)
    }
    for result_id, result in sorted(results.items()):
        color = colors[result.model_id]
        if result.track == "action" and not show_actions:
            continue
        if result.track == "player" and not show_players:
            continue
        for prediction in result.predictions:
            box = _valid_box(prediction.get("bbox_norm"))
            if box:
                box = _transform_box(box, orientation)
                boxes.append(
                    OverlayBox(
                        f"{result_id}: {prediction.get('label', 'action')}",
                        box,
                        color,
                    )
                )
        for player in result.players:
            box = _valid_box(player.get("bbox_norm"))
            if box:
                box = _transform_box(box, orientation)
                boxes.append(
                    OverlayBox(
                        f"{result_id}: player",
                        box,
                        color,
                        _top_jersey_number(player),
                        corners[result.model_id],
                    )
                )
    return boxes


def _apply_exif_orientation(image: QImage, orientation: int) -> QImage:
    """
    Apply RAW EXIF orientation to a display preview.

    Returns:
        The transformed image.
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


def _transform_box(box: list[float], orientation: int) -> list[float]:
    """
    Transform normalized model boxes into the displayed orientation.

    Returns:
        A box normalized to the transformed image.
    """
    left, top, right, bottom = box
    transforms = {
        2: [1 - right, top, 1 - left, bottom],
        3: [1 - right, 1 - bottom, 1 - left, 1 - top],
        4: [left, 1 - bottom, right, 1 - top],
        5: [top, left, bottom, right],
        6: [1 - bottom, left, 1 - top, right],
        7: [1 - bottom, 1 - right, 1 - top, 1 - left],
        8: [top, 1 - right, bottom, 1 - left],
    }
    return transforms.get(orientation, box)


def _model_color(model_id: str, data: PortalData) -> QColor:
    """Return the stable palette color used by overlays and result cards."""
    model_ids = sorted(
        {
            result.model_id
            for sample_results in data.results.values()
            for result in sample_results.values()
        }
    )
    return BOX_COLORS[model_ids.index(model_id) % len(BOX_COLORS)]


def _quick_summary(
    sample: Sample,
    data: PortalData,
    *,
    show_actions: bool,
    show_players: bool,
) -> list[tuple[str, str, QColor | None]]:
    """
    Format the at-a-glance model guesses for the current sample.

    Returns:
        Heading/model lines with their stable display colors.
    """
    lines: list[tuple[str, str, QColor | None]] = []
    if show_players:
        lines.append(("PLAYERS", "", None))
        luna_numbers = sample.luna.get("observed_players") or []
        lines.append(("Luna:", _display_list(luna_numbers), None))
        for result_id in data.model_ids:
            result = data.sample_result(sample.sample_id, result_id)
            if result is not None and result.track == "player":
                numbers = sorted(
                    {
                        number
                        for player in result.players
                        if (number := _top_jersey_number(player)) is not None
                    },
                    key=_numeric_number,
                )
                lines.append(
                    (
                        f"{_short_model_name(result.model_id)}:",
                        _display_list(numbers),
                        _model_color(result.model_id, data),
                    )
                )
        review = data.reviews.get(sample.sample_id, {})
        lines.append(("Human:", _display_list(review.get("observed_players")), None))
    if show_actions:
        lines.append(("ACTIONS", "", None))
        lines.append(("Luna:", _display_list([sample.luna.get("action")]), None))
        for result_id in data.model_ids:
            result = data.sample_result(sample.sample_id, result_id)
            if result is not None and result.track == "action":
                action = result.top_action
                lines.append(
                    (
                        f"{_short_model_name(result.model_id)}:",
                        str(action.get("label")) if action else "None",
                        _model_color(result.model_id, data),
                    )
                )
        review = data.reviews.get(sample.sample_id, {})
        lines.append(("Human:", _display_list([review.get("action")]), None))
    return lines


def _short_model_name(model_id: str) -> str:
    """Return a compact display name for common POC model identifiers."""
    lowered = model_id.casefold()
    if "siglip" in lowered:
        return "SigLIP"
    if "qwen" in lowered or "qwen2.5" in lowered:
        return "Qwen"
    if "parseq" in lowered:
        return "PARSeq"
    if "paddleocr" in lowered:
        return "PaddleOCR"
    if "yolo" in lowered or "volleytrack" in lowered:
        return "YOLO"
    return model_id.rsplit("/", 1)[-1]


def _display_list(values: Any) -> str:
    """
    Format a compact comma-separated guess list.

    Returns:
        The display value, or ``None`` for an empty guess list.
    """
    if not isinstance(values, (list, tuple)):
        return "None"
    display = [str(value) for value in values if value not in (None, "")]
    return ", ".join(display) if display else "None"


def _numeric_number(value: str) -> tuple[int, str]:
    """
    Return a numeric sort key for a jersey guess.

    Returns:
        A numeric key followed by the original value as a tie-breaker.
    """
    return (int(value), value) if value.isdigit() else (10_000, value)


def _top_jersey_number(player: dict[str, Any]) -> str | None:
    """Return the highest-confidence jersey candidate, when present."""
    candidates = player.get("jersey_candidates")
    if not isinstance(candidates, list):
        return None
    readable = [
        candidate
        for candidate in candidates
        if isinstance(candidate, dict) and str(candidate.get("text") or "").strip()
    ]
    if not readable:
        return None
    candidate = max(readable, key=lambda item: _numeric_score(item.get("score")))
    return str(candidate["text"]).strip()


def _numeric_score(value: Any) -> float:
    """
    Normalize an optional score for model comparisons.

    Returns:
        A numeric score, or zero when unavailable.
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _valid_box(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    try:
        box = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    if not all(0.0 <= item <= 1.0 for item in box):
        return None
    return box


def _format_score(value: Any) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "—"


def _display(value: Any) -> str:
    if value is None or value == "":
        return "—"
    return str(value)


def _join_values(value: Any) -> str:
    if not isinstance(value, (list, tuple)):
        return str(value) if value not in (None, "") else ""
    return ", ".join(str(item) for item in value)


def _split_values(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _set_combo_text(combo: QComboBox, value: Any) -> None:
    index = combo.findText(str(value)) if value else -1
    combo.setCurrentIndex(max(index, 0))


def build_parser() -> argparse.ArgumentParser:
    """
    Build the command-line parser for the portal.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(description="Review volleyball POC model outputs locally.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("poc/volleyball"),
        help="Directory containing dataset/manifest.json and results/*.jsonl",
    )
    parser.add_argument(
        "--asset-root",
        type=Path,
        help=(
            "Optional POC root supplying ignored dataset/previews; relative preview paths "
            "are resolved beneath it. Defaults to PHOTO_WORKFLOW_VOLLEYBALL_ASSET_ROOT."
        ),
    )
    parser.add_argument(
        "--v2-run",
        type=Path,
        help="Open an official photo-action-tagging-v2-run/1.0 manifest for review",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """
    Launch the local volleyball portal.

    Returns:
        Process exit code.
    """
    arguments = build_parser().parse_args(argv)
    asset_root = arguments.asset_root
    if asset_root is None and os.environ.get("PHOTO_WORKFLOW_VOLLEYBALL_ASSET_ROOT"):
        asset_root = Path(os.environ["PHOTO_WORKFLOW_VOLLEYBALL_ASSET_ROOT"])
    try:
        data = (
            PortalData.load_v2_run(arguments.v2_run)
            if arguments.v2_run
            else PortalData.load(arguments.root, asset_root)
        )
    except (OSError, ValueError) as error:
        print(f"Unable to load portal: {error}", file=sys.stderr)
        return 2
    app = QApplication.instance() or QApplication([])
    window = VolleyballPortalWindow(data)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
