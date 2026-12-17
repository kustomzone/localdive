from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QCursor
from PySide6.QtTest import QTest

from localdive.events import EventBus as ApplicationEventBus
from localdive.overlay import strings, theme
from localdive.overlay.app import FakeSession, OverlayApp
from localdive.overlay.pill import ActionState, Pill
from localdive.overlay.pointer import PointerOverlay


class FakeScreen:
    def name(self) -> str:
        return "screen"

    def geometry(self) -> QRect:
        return QRect(0, 0, 800, 500)

    def devicePixelRatio(self) -> float:
        return 1.0


class FakeAutostart:
    def __init__(self) -> None:
        self.enabled = False
        self.calls: list[str] = []

    def status(self) -> bool:
        return self.enabled

    def enable(self) -> None:
        self.enabled = True
        self.calls.append("enable")

    def disable(self) -> None:
        self.enabled = False
        self.calls.append("disable")


REPLACED = "ctrl+alt+l is not free on this computer, so localdive uses ctrl+shift+space"


class FakeHotkeys:
    def __init__(self, toggle, cancel) -> None:
        self.toggle = toggle
        self.cancel = cancel
        self.started = False
        self.stopped = False
        self.active = {
            "push_to_talk": "ctrl+alt+shift+space",
            "text_box": "ctrl+shift+space",
            "stop": "escape",
        }

    def start(self) -> list[str]:
        self.started = True
        return [REPLACED]

    def stop(self) -> None:
        self.stopped = True


def make_app(backdrop) -> tuple[OverlayApp, FakeSession]:
    session = FakeSession()
    pill = Pill(palette=theme.Palette.for_mode("dark"))
    pointer = PointerOverlay(screens=[FakeScreen()], parent=backdrop)
    app = OverlayApp(session, pill=pill, pointer=pointer, hotkeys_factory=FakeHotkeys)
    app.start()
    return app, session


def test_scripted_events_drive_every_overlay_surface(qapp, backdrop, pump) -> None:
    theme.set_reduced_motion(True)
    app, session = make_app(backdrop)

    session.emit(
        "session.state",
        listening=True,
        speaking=False,
        acting=False,
        mic_muted=False,
        reply_voice=True,
    )
    session.emit("input_audio.level", rms=0.42)
    session.emit("transcript.partial", item_id="i1", text="click the")
    session.emit("transcript.final", item_id="i1", text="click the Send button")
    session.emit("response.created", response_id="r1", item_id="i1", route="act")
    session.emit("response.text.delta", response_id="r1", delta="Finding Send. ")
    session.emit(
        "computer.commands",
        response_id="r1",
        commands=[{"id": "c1", "kind": "click", "label": "Click Send"}],
    )
    session.emit("pointer.show", x=690, y=80, label="Send")
    session.emit(
        "computer.command.results", response_id="r1", results=[{"id": "c1", "ok": True}]
    )
    session.emit("response.text.done", response_id="r1", text="Clicked Send.")
    session.emit("response.done", response_id="r1", status="completed")
    pump(0.1)

    assert app.pill.state == "listening"
    assert app.pill._mic.level == 0.42
    assert app.pill._transcript.text() == "click the Send button"
    assert app.pill.reply.current_text == "Clicked Send."
    assert app.pill.reply.action_chips["c1"].state is ActionState.DONE
    assert app.pointer.layers[0]._ring is not None

    session.emit("pointer.hide")
    for _ in range(100):
        if app.pointer.layers[0]._ring is None:
            break
        pump(0.01)
    assert app.pointer.layers[0]._ring is None
    app.close()
    theme.set_reduced_motion(None)


def test_controls_call_the_duplex_session(qapp, backdrop, pump) -> None:
    app, session = make_app(backdrop)

    app.pill._field.setText("open settings")
    app.pill._field.returnPressed.emit()
    app.pill._mic.click()
    app.pill._voice.click()
    app.pill.cancel_requested.emit()
    session.emit(
        "confirm.request",
        response_id="r2",
        prompt="Send this message?",
        options=["Allow", "Deny"],
    )
    for _ in range(100):
        if app.pill.reply.confirm is not None:
            break
        pump(0.01)
    assert app.pill.reply.confirm is not None
    app.pill.reply.confirm.buttons[0].click()

    assert session.submitted_text == ["open settings"]
    assert session.mic_muted == [True]
    assert session.reply_voice == [False]
    assert session.cancel_count == 1
    assert session.confirm_answers == [("r2", "Allow")]

    app.close()
    assert session.stop_count == 1


def test_fake_session_replays_a_script_in_order(qapp, backdrop, pump) -> None:
    session = FakeSession(
        [
            (0, "transcript.partial", {"item_id": "i1", "text": "hello"}),
            (10, "transcript.final", {"item_id": "i1", "text": "hello world"}),
        ]
    )
    pill = Pill()
    app = OverlayApp(
        session,
        pill=pill,
        pointer=PointerOverlay(screens=[FakeScreen()], parent=backdrop),
        hotkeys_factory=FakeHotkeys,
    )
    app.start()
    pump(0.08)

    assert pill._transcript.text() == "hello world"
    assert pill._transcript.property("partial") is False
    app.close()


def test_tray_controls_resident_session_lifecycle(qapp, backdrop, pump) -> None:
    session = FakeSession()
    autostart = FakeAutostart()
    hotkeys: list[FakeHotkeys] = []

    def make_hotkeys(toggle, cancel):
        instance = FakeHotkeys(toggle, cancel)
        hotkeys.append(instance)
        return instance

    pill = Pill()
    app = OverlayApp(
        session,
        pill=pill,
        pointer=PointerOverlay(screens=[FakeScreen()], parent=backdrop),
        autostart=autostart,
        hotkeys_factory=make_hotkeys,
    )
    app.start()
    pump(0.05)

    assert hotkeys[0].started is True
    assert app.tray.show_action.text() == strings.text(app.locale, "show_bar")
    assert app.tray.mute_action.isCheckable()
    assert app.tray.voice_action.isChecked()
    for _ in range(100):
        if session.shortcuts:
            break
        pump(0.01)
    assert session.shortcuts == [(hotkeys[0].active, [REPLACED])]
    session.emit("shortcuts", text_box="ctrl+shift+space")
    pump(0.01)
    shortcut_tip = f'{strings.text(app.locale, "show_localdive")} (Ctrl+Shift+Space)'
    assert pill._orb.toolTip() == shortcut_tip
    assert app.tray.show_action.toolTip() == shortcut_tip
    if app.tray.icon is not None:
        assert app.tray.icon.toolTip() == shortcut_tip

    app.tray.mute_action.trigger()
    app.tray.voice_action.trigger()
    app.tray.autostart_action.trigger()
    assert session.mic_muted == [True]
    assert session.reply_voice == [False]
    assert autostart.calls == ["enable"]

    pill._close.click()
    assert not pill.isVisible()
    assert session.stop_count == 0

    app.tray.show_action.trigger()
    assert pill.isVisible()

    hotkeys[0].toggle()
    pump(0.05)
    assert not pill.isVisible()
    hotkeys[0].toggle()
    pump(0.05)
    assert pill.isVisible()

    app.tray.quit_action.trigger()
    assert session.stop_count == 1
    assert hotkeys[0].stopped is True


def test_the_key_of_the_bar_opens_a_folded_bar_at_once(qapp, backdrop, pump) -> None:
    """A folded bar is shown, so the key used to hide it first (#84)."""
    app, _session = idle_app(backdrop)
    pump(0.1)
    assert app.pill.isVisible() and app.pill.is_collapsed

    app._toggle_requested.emit()
    pump(0.05)
    assert app.pill.isVisible() and not app.pill.is_collapsed

    app._toggle_requested.emit()
    pump(0.05)
    assert not app.pill.isVisible()
    app.close()


def test_arabic_startup_applies_rtl_to_every_overlay_surface(
    qapp, backdrop, monkeypatch
) -> None:
    monkeypatch.setattr(strings, "system_locale", lambda: "ar")
    app, _session = make_app(backdrop)

    assert app.pill.layoutDirection() is Qt.LayoutDirection.RightToLeft
    assert app.tray.menu.layoutDirection() is Qt.LayoutDirection.RightToLeft
    assert all(
        layer.layoutDirection() is Qt.LayoutDirection.RightToLeft
        for layer in app.pointer.layers
    )

    app.close()


def test_idle_session_collapses_then_speech_expands(qapp, backdrop, pump) -> None:
    app, session = make_app(backdrop)
    app._idle_timer.setInterval(10)

    session.emit(
        "session.state",
        listening=True,
        speaking=False,
        acting=False,
        mic_muted=False,
        reply_voice=True,
    )
    for _ in range(100):
        if app.pill.is_collapsed:
            break
        pump(0.01)
    assert app.pill.is_collapsed is True

    session.emit("input_audio.speech_started", item_id="i1")
    for _ in range(100):
        if not app.pill.is_collapsed:
            break
        pump(0.01)
    assert app.pill.is_collapsed is False
    app.close()


def idle_app(backdrop) -> tuple[OverlayApp, FakeSession]:
    """An app whose bar folds 10 ms after the session goes idle."""
    app, session = make_app(backdrop)
    app._idle_timer.setInterval(10)
    session.emit(
        "session.state",
        listening=False,
        speaking=False,
        acting=False,
        mic_muted=False,
        reply_voice=False,
    )
    return app, session


def test_typing_past_the_idle_limit_still_submits_the_request(qapp, backdrop, pump) -> None:
    app, session = idle_app(backdrop)
    app.show_bar()

    for character in "open the settings":
        QTest.keyClicks(app.pill._field, character)
        pump(0.02)
        assert app.pill.is_collapsed is False
    QTest.keyClick(app.pill._field, Qt.Key.Key_Return)

    assert session.submitted_text == ["open the settings"]
    app.close()


def test_unsent_text_keeps_the_bar_open_after_the_focus_left(qapp, backdrop, pump) -> None:
    app, _session = idle_app(backdrop)
    app.pill._field.setText("open the")
    app.pill._field.clearFocus()
    pump(0.1)
    assert app.pill.is_collapsed is False

    app.pill._field.clear()
    pump(0.1)
    assert app.pill.is_collapsed is True
    app.close()


def test_the_bar_stays_open_under_the_mouse(qapp, backdrop, pump) -> None:
    app, _session = make_app(backdrop)
    pump(0.05)
    QCursor.setPos(app.pill._bar.mapToGlobal(app.pill._bar.rect().center()))
    pump(0.05)
    app._idle_timer.setInterval(10)
    pump(0.1)
    assert app.pill.is_collapsed is False

    QCursor.setPos(0, 239)
    pump(0.1)
    assert app.pill.is_collapsed is True
    app.close()


def test_an_open_question_keeps_the_bar_open(qapp, backdrop, pump) -> None:
    app, session = idle_app(backdrop)
    session.emit(
        "confirm.request", response_id="r1", prompt="Send it?", options=["Allow", "Deny"]
    )
    session.emit("input_audio.speech_stopped", item_id="i1")
    pump(0.1)

    assert app.pill.is_collapsed is False
    assert app.pill.reply.confirm is not None
    app.close()


def test_an_answer_stays_until_its_own_time_is_over(qapp, backdrop, pump) -> None:
    app, session = idle_app(backdrop)
    session.emit("response.created", response_id="r1", item_id="i1", route="answer")
    session.emit("response.text.done", response_id="r1", text="Four.")
    session.emit("response.done", response_id="r1", status="completed")
    pump(0.1)
    assert app.pill.reply.isVisible()

    app.pill.reply.retention_timer.setInterval(1)
    app.pill.reply.retention_timer.start()
    pump(0.6)
    assert app.pill.is_collapsed is True
    app.close()


def test_instance_show_brings_the_pill_forward(qapp, backdrop, pump) -> None:
    bus = ApplicationEventBus()
    session = FakeSession()
    pill = Pill()
    app = OverlayApp(
        session,
        pill=pill,
        pointer=PointerOverlay(screens=[FakeScreen()], parent=backdrop),
        application_bus=bus,
        hotkeys_factory=FakeHotkeys,
    )
    app.start()
    pill.hide()

    bus.emit("instance.show")
    pump(0.05)

    assert pill.isVisible()
    assert pill._field.hasFocus()

    bus.emit("instance.stop")
    pump(0.05)

    assert session.stop_count == 1
