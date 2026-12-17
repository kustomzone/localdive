"""Render deterministic 2x light and dark overlay states for review."""

import os
from pathlib import Path

from PySide6.QtCore import QRect
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QWidget

from localdive.overlay import theme
from localdive.overlay.pill import Pill
from localdive.overlay.pointer import PointerLayer


class FakeScreen:
    def __init__(self, width: int = 1440, height: int = 900) -> None:
        self._geometry = QRect(0, 0, width, height)

    def name(self) -> str:
        return "screen"

    def geometry(self) -> QRect:
        return self._geometry

    def availableGeometry(self) -> QRect:
        return self._geometry

    def devicePixelRatio(self) -> float:
        return 1.0


def render_2x(widget, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = QImage(widget.width() * 2, widget.height() * 2, QImage.Format.Format_ARGB32)
    image.setDevicePixelRatio(2.0)
    image.fill(0)
    widget.render(image)
    assert image.save(str(path), "PNG")


def apply_state(pill: Pill, pointer: PointerLayer, state: str) -> None:
    pointer.clear()
    pill.reply.reset()
    pill._field.clear()
    pill.set_transcript("", final=True)
    pill.set_state("idle")
    if state == "listening":
        pill.set_session_state(
            listening=True, speaking=False, acting=False, mic_muted=False, reply_voice=True
        )
        pill.set_audio_level(0.64)
        pill.set_transcript("open the calculator and work out", final=False)
    elif state == "acting":
        pill.set_transcript("click the Send button", final=True)
        pill.begin_response("r1", "act")
        pill.append_response_text("I found Send and will click it now.")
        pill.set_actions([{"id": "c1", "kind": "click", "label": "Click Send"}])
        pointer.show_point(1085, 312, "Send")
    elif state == "answering":
        pill.set_transcript("what is on my screen?", final=True)
        pill.begin_response("r2", "answer")
        pill.append_response_text(
            "A draft message is open. The blue Send button is in the lower-right corner."
        )
        pill.set_state("speaking")
    elif state == "typed":
        pill._field.setText("open the text editor and write hello")
        pill._field.setFocus()
    elif state == "confirm":
        pill.set_transcript("send the message", final=True)
        pill.begin_response("r3", "act")
        pill.append_response_text("This action needs your approval.")
        pill.show_confirm("r3", "Send this message?", ["Allow", "Deny"])


def test_overlay_states_render_at_two_times_scale(qapp, desktop_scene, tmp_path: Path) -> None:
    theme.set_reduced_motion(True)
    output = Path(os.environ.get("LOCALDIVE_SHOTS_DIR", tmp_path))
    docs = os.environ.get("LOCALDIVE_DOCS_SHOTS_DIR")
    pointer = PointerLayer(FakeScreen(), parent=desktop_scene)

    for mode in ("light", "dark"):
        pill = Pill(desktop_scene, palette=theme.Palette.for_mode(mode))
        pill.place(FakeScreen())
        pill.show()
        for state in ("listening", "acting", "answering", "typed", "confirm"):
            apply_state(pill, pointer, state)
            qapp.processEvents()
            if state == "confirm":
                assert pill.reply.height() == pill.reply.heightForWidth(pill.reply.width())
            path = output / f"overlay-{mode}-{state}@2x.png"
            render_2x(desktop_scene, path)
            assert path.stat().st_size > 10_000
            if docs and (mode, state) in {("dark", "acting"), ("light", "listening")}:
                render_2x(desktop_scene, Path(docs) / path.name)
        pill.hide()
        pill.deleteLater()
        qapp.processEvents()

    orb_pill = Pill(desktop_scene, palette=theme.Palette.for_mode("dark"))
    orb_pill.place(FakeScreen())
    orb_pill.show()
    orb_pill.collapse_to_orb()
    qapp.processEvents()
    orb_path = output / "overlay-dark-idle-orb@2x.png"
    render_2x(desktop_scene, orb_path)
    assert orb_path.stat().st_size > 10_000
    if docs:
        render_2x(desktop_scene, Path(docs) / orb_path.name)
    orb_pill.hide()
    orb_pill.deleteLater()
    qapp.processEvents()

    compact = QWidget()
    compact.setFixedSize(390, 844)
    compact.setStyleSheet("background: #DCE4EF")
    compact_pill = Pill(compact, palette=theme.Palette.for_mode("dark"))
    compact_pill.place(FakeScreen(390, 844))
    apply_state(compact_pill, pointer, "listening")
    compact_pill.show()
    compact.show()
    qapp.processEvents()
    compact_path = output / "overlay-compact-dark@2x.png"
    render_2x(compact, compact_path)
    assert compact_path.stat().st_size > 5_000

    theme.set_reduced_motion(None)
