"""Qt behavior tests for the volleyball portal."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QImage, QKeySequence
from PySide6.QtWidgets import QApplication

from photo_workflow.volleyball_portal.app import (
    BADGE_CORNERS,
    VolleyballPortalWindow,
    _apply_exif_orientation,
    _model_color,
    _transform_box,
)
from photo_workflow.volleyball_portal.data import PortalData


def test_window_shows_all_models_and_saves_review(portal_root: Path) -> None:
    """Expose discovered models and persist the review form."""
    app = QApplication.instance() or QApplication([])
    window = VolleyballPortalWindow(PortalData.load(portal_root))

    assert window.position_label.text().startswith("vb-001")
    assert not window.show_details.isChecked()
    assert "PLAYERS" in window.canvas.quick_summary.text()
    assert "Luna:" in window.canvas.quick_summary.text()
    assert "ACTIONS" in window.canvas.quick_summary.text()
    assert "Human:</b> None" in window.canvas.quick_summary.text()
    window.show_details.setChecked(True)
    assert window.cards_layout.count() >= 5
    window.action_input.setCurrentText("block")
    window.primary_player_input.setText("12")
    window.save_review()

    assert window.data.reviews["vb-001"]["action"] == "block"
    assert window.data.reviews["vb-001"]["primary_player"] == "12"
    window.close()
    del app


def test_unreviewed_filter_removes_saved_sample(portal_root: Path) -> None:
    """Keep unreviewed navigation accurate after saving and filtering."""
    app = QApplication.instance() or QApplication([])
    window = VolleyballPortalWindow(PortalData.load(portal_root))
    window.filter_combo.setCurrentIndex(3)
    window.save_review()
    window._apply_filter()

    assert [sample.sample_id for sample in window.visible_samples] == ["vb-002"]
    assert window.current_sample.sample_id == "vb-002"
    window.close()
    del app


def test_action_and_player_toggles_filter_overlays_and_cards(portal_root: Path) -> None:
    """Hide one track at a time without changing the other overlays."""
    app = QApplication.instance() or QApplication([])
    window = VolleyballPortalWindow(PortalData.load(portal_root))
    window.show_details.setChecked(True)

    window.show_action_overlays.setChecked(False)
    assert all("action_" not in box.label for box in window.canvas.boxes)
    assert any("player" in box.label for box in window.canvas.boxes)

    window.show_player_overlays.setChecked(False)
    assert not window.canvas.boxes
    window.close()
    del app


def test_player_numbers_and_model_card_colors_are_exposed(portal_root: Path) -> None:
    """Show the selected number and use the same model color below the image."""
    app = QApplication.instance() or QApplication([])
    window = VolleyballPortalWindow(PortalData.load(portal_root))
    window.show_details.setChecked(True)

    parseq_box = next(box for box in window.canvas.boxes if "player_parseq" in box.label)
    assert parseq_box.jersey_number == "7"
    assert parseq_box.badge_corner in BADGE_CORNERS
    result = next(
        result
        for sample_results in window.data.results.values()
        for result in sample_results.values()
        if result.model_id == "player_parseq"
    )
    assert _model_color(result.model_id, window.data) == parseq_box.color
    window.close()
    del app


def test_simple_mode_defaults_to_guesses_without_boxes(portal_root: Path) -> None:
    """Keep the default view focused on player/action guesses."""
    app = QApplication.instance() or QApplication([])
    window = VolleyballPortalWindow(PortalData.load(portal_root))

    assert not window.show_details.isChecked()
    assert not window.canvas.boxes
    assert not window.cards_area.isVisible()
    assert "PARSeq:</b> 7" in window.canvas.quick_summary.text()
    assert "PaddleOCR" not in window.canvas.quick_summary.text()
    window.close()
    del app


def test_left_right_shortcuts_and_wheel_cycle_samples(portal_root: Path) -> None:
    """Match the editor's arrow-key and accumulated wheel navigation."""
    app = QApplication.instance() or QApplication([])
    window = VolleyballPortalWindow(PortalData.load(portal_root))

    assert window.previous_shortcut.key() == QKeySequence(Qt.Key.Key_Left)
    assert window.next_shortcut.key() == QKeySequence(Qt.Key.Key_Right)
    moves: list[int] = []
    window._move = moves.append  # type: ignore[method-assign]
    window.isActiveWindow = lambda: True  # type: ignore[method-assign]
    wheel = SimpleNamespace(type=lambda: QEvent.Type.Wheel, angleDelta=lambda: QPoint(0, 60))
    right = SimpleNamespace(
        type=lambda: QEvent.Type.KeyPress,
        key=lambda: Qt.Key.Key_Right,
    )
    left = SimpleNamespace(
        type=lambda: QEvent.Type.KeyPress,
        key=lambda: Qt.Key.Key_Left,
    )

    assert window.eventFilter(window, right)
    assert moves == [1]
    assert window.eventFilter(window, left)
    assert moves == [1, -1]

    assert window.eventFilter(window, wheel)
    assert moves == [1, -1]
    assert window.eventFilter(window, wheel)
    assert moves == [1, -1, -1]
    assert window._wheel_delta == 0
    window.close()
    del app


def test_orientation_rotates_preview_and_existing_model_box(portal_root: Path) -> None:
    """Apply legacy RAW orientation to both the image and normalized boxes."""
    data = PortalData.load(portal_root)
    sample = data.samples[0]
    image = QImage(str(sample.preview_path))

    oriented = _apply_exif_orientation(image, 8)
    box = _transform_box([0.1, 0.2, 0.3, 0.4], 8)

    assert (oriented.width(), oriented.height()) == (image.height(), image.width())
    assert box == [0.2, 0.7, 0.4, 0.9]
