"""Qt behavior tests for the volleyball portal."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QApplication

from photo_workflow.volleyball_portal.app import VolleyballPortalWindow
from photo_workflow.volleyball_portal.data import PortalData


def test_window_shows_all_models_and_saves_review(portal_root: Path) -> None:
    """Expose discovered models and persist the review form."""
    app = QApplication.instance() or QApplication([])
    window = VolleyballPortalWindow(PortalData.load(portal_root))

    assert window.position_label.text().startswith("vb-001")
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
