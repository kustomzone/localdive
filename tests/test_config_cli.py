import builtins
import io
import json
import re
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import pytest
from click import unstyle
from PIL import Image
from typer.testing import CliRunner

from localdive import api, cli, report
from localdive.a11y.types import Snapshot
from localdive.agent.result import AgentResult
from localdive.config import (
    available_deciders,
    available_profiles,
    config_path,
    load_config,
    profile_config,
    resolve_decider,
    save_config,
)
from localdive.events import EventBus
from localdive.interfaces import Point, Shot
from localdive.perception.windows import NoWindows, Window
from localdive.session.events import Event
from localdive.session.events import EventBus as SessionEventBus
from localdive.session.instance import InstanceControl


@pytest.fixture(autouse=True)
def own_instance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not meet a localdive that runs for this user, another test run or the login start."""
    monkeypatch.setattr(cli, "_instance_control", lambda: InstanceControl(tmp_path / "run"))
    monkeypatch.setattr(cli, "_autostart_manager", lambda: SimpleNamespace(refresh=lambda: None))


@pytest.fixture(autouse=True)
def run_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "last-run.log"
    monkeypatch.setattr(cli, "log_path", lambda: path)
    monkeypatch.setattr(report, "log_path", lambda: path)
    return path


def test_profiles_are_complete_and_verified() -> None:
    profiles = available_profiles()

    assert set(profiles) == {"tiny", "balanced", "max", "hermes"}
    assert {name: profile["brain"]["model"] for name, profile in profiles.items()} == {
        "tiny": "qwen3.5:2b",
        "balanced": "qwen3.5:4b",
        "max": "qwen3.5:27b",
        "hermes": "hermes3:8b",
    }
    for name, profile in profiles.items():
        for section in ("brain", "eyes", "stt", "tts"):
            assert profile[section]["verified"] is True
        assert profile["brain"]["runtime"] == "ollama"
        assert profile["brain"]["vision"] is (name != "hermes")
        decider = resolve_decider(profile_config(name))
        # hermes3:8b is a poor judge of the next action, so that preset decides with qwen3.5:4b.
        expected = "qwen3.5:4b" if name == "hermes" else profile["brain"]["model"]
        assert decider["model"] == expected
        assert decider["runtime"] == "ollama"
        assert profile["eyes"]["adapter"] == "deixis"
        assert profile["eyes"]["model"].endswith(":q4_k_m")
    assert "one model active" in profiles["tiny"]["description"]


def test_decider_catalog_lookup_and_raw_tag() -> None:
    catalog = available_deciders()

    assert set(catalog) == {
        "deem-4b",
        "karar-4b",
        "wahler-4b",
        "qwen3.5-0.8b",
        "qwen3.5-2b",
        "qwen3.5-4b",
    }
    assert resolve_decider({"decider": "deem-4b"}) == {
        "runtime": "ollama",
        "model": "mertkayacs/deem-4b",
        "calibration": "builtin:deem-4b",
        "prompt": "jev",
    }
    assert resolve_decider({"decider": "custom/decider:7b"}) == {
        "runtime": "ollama",
        "model": "custom/decider:7b",
    }
    assert resolve_decider(profile_config("tiny"))["model"] == "qwen3.5:2b"


def test_config_round_trip_and_deep_merge(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    config = profile_config("tiny")
    config["max_side"] = 640
    config["brain"]["timeout"] = 12
    save_config(config, path)

    loaded = load_config(path)

    assert loaded["profile"] == "tiny"
    assert loaded["max_side"] == 640
    assert loaded["brain"]["timeout"] == 12
    assert loaded["brain"]["model"] == "qwen3.5:2b"
    assert loaded["eyes"]["adapter"] == "deixis"
    assert resolve_decider(loaded)["model"] == "qwen3.5:2b"
    assert loaded["planner"] == "decision"
    assert loaded["act_min_confidence"] == 0.6
    assert loaded["hotkeys"]["text_box"] == "ctrl+alt+l"
    assert loaded["listen"] == {
        "mode": "always",
        "barge_in": "auto",
        "partial_transcripts": True,
        "partial_interval": 0.6,
    }
    assert loaded["reply"]["voice"] is True


def test_voice_doctor_marks_default_microphone(monkeypatch: pytest.MonkeyPatch) -> None:
    from localdive.voice.audio import Device

    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(
        "localdive.voice.audio.list_devices",
        lambda: [
            Device(0, "USB Mic", 1, 0, 48_000, "Core Audio"),
            Device(1, "Built-in Mic", 1, 0, 48_000, "Core Audio", True),
        ],
    )
    measured: list[int] = []
    monkeypatch.setattr(
        "localdive.voice.audio.measure_latency",
        lambda device: measured.append(device) or 4.0,
    )

    checks = list(cli._voice_checks({}))

    microphone = next(check for check in checks if check.name == "Microphone")
    assert "USB Mic (Core Audio)" in microphone.detail
    assert "Built-in Mic (Core Audio) [default]" in microphone.detail
    assert measured == [1]


def test_missing_optional_extras_link_the_source_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)

    fixes = [
        cli._qt_fix("No module named 'PySide6'"),
        cli._overlay_check().fix,
        next(cli._voice_checks({})).detail,
    ]

    assert all("https://github.com/EschatiaLabs/localdive#install" in fix for fix in fixes)
    assert all("\n" not in fix for fix in fixes)


def test_do_passes_mode_and_safety_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def configure(config: dict[str, Any]) -> None:
        captured["config"] = config

    def run_task(goal: str, mode: str, max_steps: int) -> dict[str, Any]:
        captured.update(goal=goal, mode=mode, max_steps=max_steps)
        return {"ok": True, "summary": "Finished"}

    monkeypatch.setattr(api, "configure", configure)
    monkeypatch.setattr(api, "run_task", run_task)
    runtime = SimpleNamespace(bus=EventBus(), overlay=None)
    monkeypatch.setattr(api, "_get_runtime", lambda: runtime)

    result = CliRunner().invoke(
        cli.app,
        [
            "do",
            "Guide me",
            "--show",
            "--dry-run",
            "--yolo",
            "--profile",
            "hermes",
            "--planner",
            "llm",
            "--decider",
            "deem-4b",
        ],
    )

    assert result.exit_code == 0
    assert captured["goal"] == "Guide me"
    assert captured["mode"] == "show"
    assert captured["max_steps"] == 25
    assert captured["config"]["profile"] == "hermes"
    assert captured["config"]["planner"] == "llm"
    assert captured["config"]["decider"] == "deem-4b"
    assert captured["config"]["dry_run"] is True
    assert captured["config"]["yolo"] is True


def test_run_command_uses_auto_mode_and_help_lists_new_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    runtime = SimpleNamespace(bus=EventBus(), overlay=None)

    def configure(config: dict[str, Any]) -> None:
        captured["config"] = config

    monkeypatch.setattr(api, "configure", configure)
    monkeypatch.setattr(api, "_get_runtime", lambda: runtime)
    monkeypatch.setattr(cli, "_attach_temporary_overlay", lambda current: None)

    def run_task(goal: str, mode: str, max_steps: int) -> dict[str, Any]:
        captured.update(goal=goal, mode=mode, max_steps=max_steps)
        return {"ok": True, "summary": "Finished"}

    monkeypatch.setattr(api, "run_task", run_task)
    runner = CliRunner()
    result = runner.invoke(
        cli.app,
        ["run", "What is open?", "--profile", "hermes", "--decider", "custom:7b"],
    )
    do_help = runner.invoke(cli.app, ["do", "--help"], env={"COLUMNS": "200"})
    run_help = runner.invoke(cli.app, ["run", "--help"], env={"COLUMNS": "200"})
    do_help_text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", do_help.stdout)
    run_help_text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", run_help.stdout)

    assert result.exit_code == 0
    assert captured["goal"] == "What is open?"
    assert captured["mode"] == "auto"
    assert captured["max_steps"] == 25
    assert captured["config"]["decider"] == "custom:7b"
    assert "--planner" in do_help_text
    assert "--decider" in do_help_text
    assert "--decider" in run_help_text
    assert "Route a request" in run_help_text


def test_no_command_runs_up(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[bool] = []
    monkeypatch.setattr(cli, "up", lambda: called.append(True))

    result = CliRunner().invoke(cli.app, [])

    assert result.exit_code == 0
    assert called == [True]


class FakeDuplexSession:
    def __init__(self) -> None:
        self.bus = SessionEventBus()
        self.stopped = False

    def start(self) -> None:
        self.bus.publish(Event("session.state", {"listening": True}))
        self.bus.publish(
            Event("response.done", {"response_id": "response-1", "status": "completed"})
        )

    def stop(self) -> None:
        self.stopped = True


def test_headless_session_prints_one_json_object_per_event() -> None:
    session = FakeDuplexSession()
    output = io.StringIO()

    cli.run_headless(
        session,
        stream=output,
        until=lambda event: event.type == "response.done",
    )

    lines = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [line["type"] for line in lines] == ["session.state", "response.done"]
    assert lines[0]["data"] == {"listening": True}
    assert isinstance(lines[0]["ts"], float)
    assert session.stopped is True


def test_up_headless_passes_listen_and_voice_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    session = FakeDuplexSession()
    monkeypatch.setattr(api, "configure", lambda config: captured.update(config=config))

    def create(
        config: dict[str, Any], *, listen_mode: str, reply_voice: bool, can_ask: bool
    ) -> object:
        captured.update(listen_mode=listen_mode, reply_voice=reply_voice, can_ask=can_ask)
        return session

    def refresh() -> None:
        captured.update(refreshed=True)
        raise PermissionError("read-only")

    monkeypatch.setattr(cli, "_autostart_manager", lambda: SimpleNamespace(refresh=refresh))
    monkeypatch.setattr("localdive.session.duplex.create_local_session", create)
    monkeypatch.setattr(
        cli,
        "run_headless",
        lambda current, **kwargs: captured.update(session=current),
    )

    result = CliRunner().invoke(
        cli.app,
        ["up", "--headless", "--listen", "off", "--no-voice"],
    )

    assert result.exit_code == 0
    assert captured["listen_mode"] == "off"
    assert captured["reply_voice"] is False
    assert captured["config"]["listen"]["mode"] == "off"
    assert captured["config"]["reply"]["voice"] is False
    assert captured["session"] is session
    assert captured["can_ask"] is False
    assert captured["refreshed"] is True


@pytest.mark.parametrize(
    ("flags", "listen_mode"),
    [(["--no-voice"], "off"), (["--no-voice", "--listen", "always"], "always"), ([], "always")],
)
def test_no_voice_alone_turns_the_microphone_off(
    monkeypatch: pytest.MonkeyPatch, flags: list[str], listen_mode: str
) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(api, "configure", lambda config: captured.update(config=config))
    monkeypatch.setattr(
        "localdive.session.duplex.create_local_session",
        lambda config, **kwargs: captured.update(kwargs) or FakeDuplexSession(),
    )
    monkeypatch.setattr(cli, "run_headless", lambda session, **kwargs: None)

    result = CliRunner().invoke(cli.app, ["up", "--headless", *flags])

    assert result.exit_code == 0
    assert captured["config"]["listen"]["mode"] == listen_mode
    assert captured["listen_mode"] == listen_mode


class FakeInstanceControl:
    def __init__(self, owned: bool = True) -> None:
        self.owned = owned
        self.closed = False
        self.on_show: Callable[[], None] | None = None
        self.on_stop: Callable[[], None] | None = None

    def start(self, *, on_show: Callable[[], None], on_stop: Callable[[], None]) -> bool:
        self.on_show = on_show
        self.on_stop = on_stop
        return self.owned

    def close(self) -> None:
        self.closed = True


def test_second_up_notifies_the_running_instance_and_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    control = FakeInstanceControl(owned=False)
    monkeypatch.setattr(cli, "_instance_control", lambda: control)
    monkeypatch.setattr(
        cli,
        "load_config",
        lambda: pytest.fail("a secondary instance must exit before loading configuration"),
    )

    result = CliRunner().invoke(cli.app, ["up", "--headless"])

    assert result.exit_code == 0
    assert "already running" in result.output


def test_owned_instance_is_released_after_headless_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    control = FakeInstanceControl()
    monkeypatch.setattr(cli, "_instance_control", lambda: control)
    monkeypatch.setattr(api, "configure", lambda config: None)
    monkeypatch.setattr(
        "localdive.session.duplex.create_local_session",
        lambda *args, **kwargs: FakeDuplexSession(),
    )
    monkeypatch.setattr(cli, "run_headless", lambda *args, **kwargs: None)

    result = CliRunner().invoke(cli.app, ["up", "--headless", "--listen", "off"])

    assert result.exit_code == 0
    assert control.closed is True


def test_stop_notifies_the_running_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "notify_instance", lambda command: command == "stop")

    result = CliRunner().invoke(cli.app, ["stop"])

    assert result.exit_code == 0
    assert "stopping" in result.output.lower()


class FakeAutostartManager:
    def __init__(self) -> None:
        self.enabled = False

    def enable(self) -> Path:
        self.enabled = True
        return Path("/tmp/localdive.desktop")

    def disable(self) -> None:
        self.enabled = False

    def status(self) -> bool:
        return self.enabled


def test_autostart_commands_enable_report_and_disable(monkeypatch: pytest.MonkeyPatch) -> None:
    manager = FakeAutostartManager()
    monkeypatch.setattr(cli, "_autostart_manager", lambda: manager)
    runner = CliRunner()

    enabled = runner.invoke(cli.app, ["autostart", "enable"])
    status = runner.invoke(cli.app, ["autostart", "status"])
    disabled = runner.invoke(cli.app, ["autostart", "disable"])

    assert enabled.exit_code == status.exit_code == disabled.exit_code == 0
    assert "enabled" in enabled.output.lower()
    assert status.output.strip() == "enabled"
    assert "disabled" in disabled.output.lower()
    assert manager.enabled is False


def test_headless_stop_event_ends_the_session() -> None:
    session = FakeDuplexSession()
    stopped = threading.Event()
    stopped.set()

    cli.run_headless(session, stream=io.StringIO(), stop_requested=stopped)

    assert session.stopped is True


def test_up_rejects_unknown_listen_mode() -> None:
    result = CliRunner().invoke(cli.app, ["up", "--headless", "--listen", "sometimes"])

    assert result.exit_code == 2
    output = re.sub(r"[^\w,\s]", " ", unstyle(result.output))
    output = " ".join(output.split())
    assert "always, push_to_talk, or off" in output


def test_do_prints_live_steps_and_asks_in_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = SimpleNamespace(bus=EventBus(), overlay=None)
    approved: list[bool] = []
    monkeypatch.setattr(api, "configure", lambda config: None)
    monkeypatch.setattr(api, "_get_runtime", lambda: runtime)

    def run_task(goal: str, mode: str, max_steps: int) -> dict[str, Any]:
        runtime.bus.emit("step", step=1, max_steps=max_steps)
        runtime.bus.emit("action", status="planned", action="click", step=1)
        confirmer = api._task_confirmer.get()
        assert confirmer is not None
        approved.append(confirmer("Allow click?"))
        return {"ok": True, "summary": "Finished"}

    monkeypatch.setattr(api, "run_task", run_task)
    result = CliRunner().invoke(cli.app, ["do", "Click Send"], input="\n")

    assert result.exit_code == 0
    assert approved == [False]
    assert "Step 1/25" in result.stdout
    assert "click: planned" in result.stdout
    assert "Allow click?" in result.stdout
    assert "[y/N]" in result.stdout


def test_point_supports_safety_flags_and_live_log(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    runtime = SimpleNamespace(bus=EventBus(), overlay=None)
    monkeypatch.setattr(api, "_get_runtime", lambda: runtime)
    monkeypatch.setattr(api, "configure", lambda config: captured.update(config))
    monkeypatch.setattr(cli, "_attach_temporary_overlay", lambda current: None)

    def locate(what: str) -> dict[str, Any]:
        runtime.bus.emit("point", point=Point(4, 5), target=what, note="")
        return {"ok": True, "x": 4, "y": 5}

    monkeypatch.setattr(api, "locate", locate)
    result = CliRunner().invoke(
        cli.app,
        ["point", "Save", "--dry-run", "--yolo", "--profile", "hermes"],
    )

    assert result.exit_code == 0
    assert captured["profile"] == "hermes"
    assert captured["dry_run"] is True
    assert captured["yolo"] is True
    assert "Locating Save" in result.stdout
    assert "Grounded Save at 4,5" in result.stdout
    assert "Pointed at 4,5" in result.stdout


class FakeTemporaryOverlay:
    def __init__(self) -> None:
        self.failed = False
        self.points: list[Point] = []
        self.closed: list[bool] = []

    def show_point(self, point: Point, label: str = "") -> None:
        self.points.append(point)

    def close(self, linger: bool = True) -> None:
        self.closed.append(linger)


def test_point_without_running_overlay_uses_temporary_overlay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = SimpleNamespace(bus=EventBus(), overlay=None)
    overlay = FakeTemporaryOverlay()
    monkeypatch.setattr(api, "configure", lambda config: None)
    monkeypatch.setattr(api, "_get_runtime", lambda: runtime)

    def attach(current: SimpleNamespace) -> FakeTemporaryOverlay:
        current.overlay = overlay
        return overlay

    monkeypatch.setattr(cli, "_attach_temporary_overlay", attach)
    monkeypatch.setattr(
        api,
        "locate",
        lambda what: {
            "ok": True,
            "x": 20,
            "y": 30,
            "box": (10, 20, 30, 40),
            "note": "Save button",
        },
    )

    result = CliRunner().invoke(cli.app, ["point", "Save"])

    assert result.exit_code == 0
    assert [(point.x, point.y, point.box) for point in overlay.points] == [
        (20, 30, (10, 20, 30, 40))
    ]
    assert overlay.closed == [True]
    assert "Run `localdive up`" not in result.stdout


def test_point_headless_prints_coordinates_box_and_up_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = SimpleNamespace(bus=EventBus(), overlay=None)
    monkeypatch.setattr(api, "configure", lambda config: None)
    monkeypatch.setattr(api, "_get_runtime", lambda: runtime)
    monkeypatch.setattr(cli, "_attach_temporary_overlay", lambda current: None)
    monkeypatch.setattr(
        api,
        "locate",
        lambda what: {
            "ok": True,
            "x": 20,
            "y": 30,
            "box": (10, 20, 30, 40),
            "note": "",
        },
    )

    result = CliRunner().invoke(cli.app, ["point", "Save"])

    assert result.exit_code == 0
    assert "Pointed at 20,30" in result.stdout
    assert "Target box: (10, 20, 30, 40)" in result.stdout
    assert "Run `localdive up` to see the pointer on screen." in result.stdout


def test_do_show_without_running_overlay_uses_temporary_overlay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = SimpleNamespace(bus=EventBus(), overlay=None)
    overlay = FakeTemporaryOverlay()
    monkeypatch.setattr(api, "configure", lambda config: None)
    monkeypatch.setattr(api, "_get_runtime", lambda: runtime)

    def attach(current: SimpleNamespace) -> FakeTemporaryOverlay:
        current.overlay = overlay
        return overlay

    def run_task(goal: str, mode: str, max_steps: int) -> dict[str, Any]:
        point = Point(20, 30, box=(10, 20, 30, 40))
        runtime.bus.emit("point", point=point, target="Save", note="")
        runtime.overlay.show_point(point)
        return {"ok": True, "summary": "Finished"}

    monkeypatch.setattr(cli, "_attach_temporary_overlay", attach)
    monkeypatch.setattr(api, "run_task", run_task)

    result = CliRunner().invoke(cli.app, ["do", "Guide me", "--show"])

    assert result.exit_code == 0
    assert len(overlay.points) == 1
    assert overlay.closed == [True]
    assert "Run `localdive up`" not in result.stdout


def test_do_show_headless_prints_box_and_up_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = SimpleNamespace(bus=EventBus(), overlay=None)
    monkeypatch.setattr(api, "configure", lambda config: None)
    monkeypatch.setattr(api, "_get_runtime", lambda: runtime)
    monkeypatch.setattr(cli, "_attach_temporary_overlay", lambda current: None)

    def run_task(goal: str, mode: str, max_steps: int) -> dict[str, Any]:
        runtime.bus.emit(
            "point",
            point=Point(20, 30, box=(10, 20, 30, 40)),
            target="Save",
            note="",
        )
        return {"ok": True, "summary": "Finished"}

    monkeypatch.setattr(api, "run_task", run_task)

    result = CliRunner().invoke(cli.app, ["do", "Guide me", "--show"])

    assert result.exit_code == 0
    assert "Grounded Save at 20,30" in result.stdout
    assert "Target box: (10, 20, 30, 40)" in result.stdout
    assert "Run `localdive up` to see the pointer on screen." in result.stdout


def fake_qt_import_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__
    real_find_spec = cli.importlib.util.find_spec

    def fail_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "PySide6.QtWidgets":
            raise ImportError("libEGL.so.1: cannot open shared object file")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_import)
    monkeypatch.setattr(
        cli.importlib.util,
        "find_spec",
        lambda name: object() if name == "PySide6" else real_find_spec(name),
    )
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")


def test_point_qt_import_failure_is_headless_with_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = SimpleNamespace(bus=EventBus(), overlay=None)
    fake_qt_import_failure(monkeypatch)
    monkeypatch.setattr(api, "configure", lambda config: None)
    monkeypatch.setattr(api, "_get_runtime", lambda: runtime)
    monkeypatch.setattr(
        api,
        "locate",
        lambda what: {
            "ok": True,
            "x": 20,
            "y": 30,
            "box": (10, 20, 30, 40),
            "note": "",
        },
    )

    result = CliRunner().invoke(cli.app, ["point", "Save"])

    assert result.exit_code == 0
    assert result.output.count("Warning: Qt is unavailable:") == 1
    assert "libEGL.so.1" in result.output
    assert "apt install libegl1" in result.output
    assert "Pointed at 20,30" in result.output
    assert "Traceback" not in result.output


def test_do_qt_import_failure_runs_headless_with_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = SimpleNamespace(bus=EventBus(), overlay=None)
    fake_qt_import_failure(monkeypatch)
    monkeypatch.setattr(api, "configure", lambda config: None)
    monkeypatch.setattr(api, "_get_runtime", lambda: runtime)
    monkeypatch.setattr(
        api,
        "run_task",
        lambda task, **kwargs: {"ok": True, "summary": "Finished"},
    )

    result = CliRunner().invoke(cli.app, ["do", "Click Save", "--yolo"])

    assert result.exit_code == 0
    assert result.output.count("Warning: Qt is unavailable:") == 1
    assert "libEGL.so.1" in result.output
    assert "apt install libegl1" in result.output
    assert "Finished" in result.output
    assert "Traceback" not in result.output


def test_up_qt_import_failure_exits_cleanly_with_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_qt_import_failure(monkeypatch)

    result = CliRunner().invoke(cli.app, ["up"])

    assert result.exit_code == 1
    assert result.output.count("Warning: Qt is unavailable:") == 1
    assert "libEGL.so.1" in result.output
    assert "apt install libegl1" in result.output
    assert "Traceback" not in result.output


def test_up_qt_platform_failure_exits_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    def fail_start() -> Any:
        raise RuntimeError('could not load the Qt platform plugin "xcb"')

    monkeypatch.setattr(cli, "_qt_application", fail_start)
    monkeypatch.setitem(
        sys.modules,
        "localdive.overlay.app",
        SimpleNamespace(run_up=lambda config: 0),
    )

    result = CliRunner().invoke(cli.app, ["up"])

    assert result.exit_code == 1
    assert result.output.count("Warning: Qt is unavailable:") == 1
    assert "could not load the Qt platform plugin" in result.output
    assert "Install the Qt system libraries" in result.output
    assert "Traceback" not in result.output


def test_config_path_show_and_version(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli, "config_path", lambda: tmp_path / "settings.toml")
    monkeypatch.setattr(cli, "load_config", lambda: profile_config("tiny"))
    runner = CliRunner()

    path_result = runner.invoke(cli.app, ["config", "path"])
    show_result = runner.invoke(cli.app, ["config", "show"])
    version_result = runner.invoke(cli.app, ["version"])
    flag_result = runner.invoke(cli.app, ["--version"])

    assert str(tmp_path / "settings.toml") in path_result.stdout
    assert 'model = "qwen3.5:2b"' in show_result.stdout
    assert version_result.stdout == "localdive 0.2.0\n"
    assert flag_result.stdout == version_result.stdout


def test_config_edit_opens_only_the_differences_and_says_so(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "config.toml"
    monkeypatch.setattr(cli, "config_path", lambda: path)
    monkeypatch.setattr(cli, "load_config", lambda: profile_config("tiny"))
    monkeypatch.setenv("EDITOR", "true")

    first = CliRunner().invoke(cli.app, ["config", "edit"])
    again = CliRunner().invoke(cli.app, ["config", "edit"])

    assert first.exit_code == 0, first.output
    assert path.read_text() == 'profile = "tiny"\n'
    assert "holds only what differs from the tiny profile" in first.output
    assert "localdive config show" in first.output
    assert again.exit_code == 0, again.output
    assert "holds only" not in again.output


def fake_task(
    monkeypatch: pytest.MonkeyPatch, work: Callable[[EventBus], dict[str, Any]]
) -> SimpleNamespace:
    runtime = SimpleNamespace(bus=EventBus(), overlay=None)
    monkeypatch.setattr(api, "configure", lambda config: None)
    monkeypatch.setattr(api, "_get_runtime", lambda: runtime)
    monkeypatch.setattr(cli, "_attach_temporary_overlay", lambda current: None)

    def run_task(goal: str, mode: str, max_steps: int) -> dict[str, Any]:
        with report.logged_run(runtime.bus, goal, profile_config("tiny")):
            return work(runtime.bus)

    monkeypatch.setattr(api, "run_task", run_task)
    return runtime


def failed_click(bus: EventBus) -> dict[str, Any]:
    arguments = {"target": "Back button at (224, 197)"}
    reason = "Cannot find Back button at (224, 197)"
    bus.emit("step", step=1, max_steps=25)
    bus.emit("action", status="planned", action="click", arguments=arguments, step=1, error="")
    bus.emit("action", status="error", action="click", arguments=arguments, step=1, error=reason)
    bus.emit("error", error=f"click failed: {reason}", step=1)
    bus.emit("error", error="Could not get a valid action: the server timed out", step=2)
    return {"ok": False, "error": "Stopped after three failures", "reason": "timed out"}


def test_a_failed_action_prints_its_reason_once(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_task(monkeypatch, failed_click)

    result = CliRunner().invoke(cli.app, ["do", "Click the Back button"])

    assert result.exit_code == 1
    assert "click: error (Back button at (224, 197))" in result.output
    assert result.output.count("Cannot find Back button") == 1
    assert "Problem: Could not get a valid action: the server timed out" in result.output
    assert "Failed: Stopped after three failures\nReason: timed out\n" in result.output


@pytest.mark.parametrize(
    ("code", "exit_code", "fix"),
    [
        ("not_found", 3, "Bring the window"),
        ("unverified", 4, "Look at the screen"),
        ("needs_user", 5, "in a terminal"),
        ("declined", 6, ""),
        ("model_error", 7, "localdive doctor"),
        ("limit", 8, "max_steps"),
        ("stopped", 130, ""),
        (None, 1, ""),
    ],
)
def test_every_failure_has_a_fixed_exit_code(
    monkeypatch: pytest.MonkeyPatch, code: str | None, exit_code: int, fix: str
) -> None:
    fake_task(monkeypatch, lambda bus: {"ok": False, "error": "It broke", "code": code})

    result = CliRunner().invoke(cli.app, ["do", "Click Save"])

    assert result.exit_code == exit_code
    assert "Failed: It broke" in result.output
    assert fix in result.output
    assert ("Fix:" in result.output) is bool(fix)


def test_a_failure_without_text_is_never_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_task(monkeypatch, lambda bus: {"ok": False, "error": ""})

    result = CliRunner().invoke(cli.app, ["do", "Click Save"])

    assert "Failed: localdive gave no reason. Run 'localdive logs'" in result.output


def test_a_question_without_a_terminal_names_the_option(monkeypatch: pytest.MonkeyPatch) -> None:
    def ask(bus: EventBus) -> dict[str, Any]:
        confirmer = api._task_confirmer.get()
        assert confirmer is not None
        try:
            confirmer("Allow click? This action may send data.")
        except Exception as error:
            return {"ok": False, "error": str(error), "code": "needs_user"}
        pytest.fail("a closed stdin is not an answer")

    fake_task(monkeypatch, ask)
    result = CliRunner().invoke(cli.app, ["do", "Click Send"], input="")

    assert result.exit_code == 5
    assert "No terminal is connected to answer this question: Allow click?" in result.output
    assert "--yolo" in result.output


def test_ctrl_c_stops_with_a_message(monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupt(bus: EventBus) -> dict[str, Any]:
        raise KeyboardInterrupt

    fake_task(monkeypatch, interrupt)
    result = CliRunner().invoke(cli.app, ["do", "Click Save"])

    assert result.exit_code == 130
    assert "Stopped with Ctrl+C." in result.output


def detailed_run(bus: EventBus) -> dict[str, Any]:
    bus.emit("plan", commands=['type "my secret" into Search'])
    bus.emit("model", role="eyes", model="deixis", phase="loading")
    bus.emit("model", role="eyes", model="deixis", phase="ready", seconds=55.04)
    bus.emit("model", role="eyes", model="deixis", phase="call", seconds=0.41)
    options = [
        {"value": "e1", "text": "click Save", "probability": 0.8},
        {"value": "ask", "text": "ask the user", "probability": 0.1},
    ]
    bus.emit("decision", question="action", options=options, chosen="e1", confidence=0.8)
    bus.emit(
        "action",
        status="done",
        action="type_text",
        arguments={"target": "Search", "text": "other words"},
        step=1,
        error="",
        how="accessibility",
        seconds=0.5,
    )
    bus.emit("error", error="The field contains other words", step=1)
    bus.emit("done", ok=True, summary="Finished", steps=1, reason="", code="done")
    return {"ok": True, "summary": "Finished"}


def test_verbose_shows_plan_decisions_and_times(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_task(monkeypatch, detailed_run)

    quiet = CliRunner().invoke(cli.app, ["do", "Save"]).output
    verbose = CliRunner().invoke(cli.app, ["do", "Save", "--verbose"]).output

    assert "Loading deixis" in quiet
    assert "deixis is ready after 55.0 s" in quiet
    assert "Decision" not in quiet
    assert 'Plan 1: type "my secret" into Search' in verbose
    assert "Decision action: click Save (80%)" in verbose
    assert "Other choices: ask the user (10%)" in verbose
    assert "found by name, 0.5 s" in verbose
    assert "eyes deixis answered in 0.4 s" in verbose


def test_logs_prints_the_last_run_without_typed_text(
    monkeypatch: pytest.MonkeyPatch, run_log: Path
) -> None:
    empty = CliRunner().invoke(cli.app, ["logs"])
    fake_task(monkeypatch, detailed_run)
    CliRunner().invoke(cli.app, ["do", 'Type "my secret" into Search'])

    result = CliRunner().invoke(cli.app, ["logs"])

    assert empty.exit_code == 1
    assert "Nothing has been run yet" in empty.output
    assert result.exit_code == 0
    assert 'Request: Type "[text omitted]" into Search' in result.output
    assert "The field contains [text omitted]" in result.output
    assert "my secret" not in run_log.read_text(encoding="utf-8")
    assert "Decision action: click Save (80%)" in result.output


class FakeScreen:
    def capture(self, monitor: int | None = None) -> Shot:
        return Shot(Image.new("RGB", (4, 2), "white"), 1, (0, 0), 1.0)


class FakeGrounder:
    def locate(self, shot: Shot, target: str, window: Window | None = None) -> Point:
        return Point(25, 50)


class FakeElements:
    def snapshot(self, *_: object, **__: object) -> Snapshot:
        return Snapshot("", "", (), "fake")


def test_every_way_to_run_a_request_is_logged_once(
    monkeypatch: pytest.MonkeyPatch, run_log: Path
) -> None:
    from mcp.shared.memory import create_connected_server_and_client_session

    from localdive.mcp_server import create_server

    class Loop:
        def __init__(self, bus: EventBus) -> None:
            self.bus = bus

        def run(self, goal: str, *_: Any) -> AgentResult:
            self.bus.emit("plan", commands=["click Save"])
            return AgentResult(True, "Finished", 1, code="done")

    runtime = api.Runtime(
        profile_config("tiny"),
        screen=FakeScreen(),
        grounder=FakeGrounder(),
        elements=FakeElements(),
        windows=NoWindows("no desktop in tests"),
    )
    monkeypatch.setattr(api, "configure", lambda config: None)
    monkeypatch.setattr(api, "_get_runtime", lambda: runtime)
    monkeypatch.setattr(api, "_loop", lambda runtime, mode: Loop(runtime.bus))
    monkeypatch.setattr(cli, "_attach_temporary_overlay", lambda runtime: None)

    async def over_mcp() -> None:
        async with create_connected_server_and_client_session(create_server()) as session:
            await session.call_tool("run_task", {"goal": "Click Save"})

    ways = {
        "do": lambda: CliRunner().invoke(cli.app, ["do", "Click Save"]),
        "run": lambda: CliRunner().invoke(cli.app, ["run", "Click Save"]),
        "up and Python": lambda: api.run_task("Click Save"),
        "MCP and Hermes": lambda: anyio.run(over_mcp),
    }
    for way, start in ways.items():
        run_log.unlink(missing_ok=True)
        start()
        log = run_log.read_text(encoding="utf-8")
        assert log.count("Request: Click Save") == 1, way
        assert log.count("click Save") == 1, way


def test_an_answer_is_printed_once(monkeypatch: pytest.MonkeyPatch) -> None:
    def answer(bus: EventBus) -> dict[str, Any]:
        bus.emit("say", text="Mousepad is open.")
        return {"ok": True, "summary": "Mousepad is open."}

    fake_task(monkeypatch, answer)

    assert CliRunner().invoke(cli.app, ["run", "What is open?"]).output.count("Mousepad") == 1


def test_models_pull_voice_installs_only_what_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    from localdive.voice import models
    from localdive.voice.setup import VoiceSetup

    pulled: list[str] = []

    def ensure(key: str, progress: Any) -> None:
        pulled.append(key)
        for done in (0, 1_000_000, 2_000_000):
            progress(key, done, 2_000_000)

    missing = [models.get(models.DEFAULT_VAD)]
    monkeypatch.setattr(VoiceSetup, "missing", lambda self, parts: missing)
    monkeypatch.setattr(models, "ensure_model", ensure)
    monkeypatch.setattr(cli, "save_config", lambda config: pytest.fail("the profile stays"))

    result = CliRunner().invoke(cli.app, ["models", "pull", "voice"])

    assert result.exit_code == 0
    assert pulled == [models.DEFAULT_VAD]
    assert result.output.count("Downloading") == 1
    assert "50 %" in result.output and "100 %" in result.output


def test_models_pull_voice_says_why_a_download_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    from localdive.voice import models
    from localdive.voice.setup import VoiceSetup

    def ensure(key: str, progress: Any) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr(VoiceSetup, "missing", lambda self, parts: [models.get(models.DEFAULT_VAD)])
    monkeypatch.setattr(models, "ensure_model", ensure)

    result = CliRunner().invoke(cli.app, ["models", "pull", "voice"])

    assert result.exit_code == 1
    assert "No space left on device" in result.output and "free disk space" in result.output


def test_up_does_not_blame_qt_for_a_voice_problem(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(config: dict[str, Any]) -> int:
        raise RuntimeError("voice models are missing: vad-silero")

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(cli, "_instance_control", FakeInstanceControl)
    monkeypatch.setattr(cli, "_qt_application", lambda: None)
    monkeypatch.setitem(sys.modules, "localdive.overlay.app", SimpleNamespace(run_up=fail))

    result = CliRunner().invoke(cli.app, ["up", "--no-voice"])

    assert result.exit_code == 1
    assert "voice models are missing: vad-silero" in result.output
    assert "Qt" not in result.output
def test_config_path_is_absolute_and_does_not_create_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr("localdive.config.user_config_dir", lambda app: str(tmp_path / app))

    result = CliRunner().invoke(cli.app, ["config", "path"])

    assert result.exit_code == 0
    printed = Path("".join(result.stdout.splitlines()).strip())
    assert printed.is_absolute()
    assert printed.name == "config.toml"
    assert printed == config_path()
    assert printed.is_relative_to(tmp_path)
    assert not printed.exists()
