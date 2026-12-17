from __future__ import annotations

import os
import subprocess
from types import SimpleNamespace

import pytest

import localdive.perception.windows as windows_module
from localdive.perception.windows import DesktopWindows, NoWindows, Window, make_windows
from localdive.perception.x11 import _seen


def window(number: int, pid: int, title: str = "", *, focused: bool = False) -> Window:
    return Window(number, title or f"Window {number}", "App", pid, (0, 0, 100, 100), focused)


class Desk(DesktopWindows):
    """A desktop with a fixed process tree: own process, shell 50, terminal 40, session 1."""

    shells = frozenset({"gnome-shell"})
    programs = {50: "zsh", 40: "wezterm", 30: "gnome-shell", 1: "systemd", 70: "python3.12"}

    def __init__(self, *found: Window | tuple[Window, bool]) -> None:
        self.found = [pair if isinstance(pair, tuple) else (pair, False) for pair in found]

    def read(self) -> list[tuple[Window, bool]]:
        return self.found

    def parent(self, pid: int) -> int:
        return {os.getpid(): 50, 50: 40, 40: 30, 30: 1}.get(pid, 0)

    def program(self, pid: int) -> str:
        return self.programs.get(pid, "app")


@pytest.fixture(autouse=True)
def no_tmux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TMUX", raising=False)


def test_target_is_the_focused_window() -> None:
    desk = Desk(window(1, 100), window(2, 200, focused=True))
    assert desk.target().id == 2


def test_target_is_the_front_window_behind_the_terminal_and_localdive() -> None:
    desk = Desk(
        window(1, os.getpid(), "localdive", focused=True),
        window(2, 40),
        window(3, 100),
        window(4, 200),
    )
    assert [found.own for found in desk.windows()] == [True, False, False, False]
    assert [found.launcher for found in desk.windows()] == [False, True, False, False]
    assert desk.target().id == 3


def test_window_that_stays_on_top_is_the_last_choice() -> None:
    clock = (window(1, 100), True)
    assert Desk(clock, window(2, 200)).target().id == 2
    assert Desk(clock).target().id == 1


def test_focused_window_wins_also_when_it_stays_on_top() -> None:
    assert Desk((window(1, 100, focused=True), True), window(2, 200)).target().id == 1


def test_no_target_when_only_the_terminal_is_open() -> None:
    assert Desk(window(1, 40, focused=True)).target() is None


def test_desktop_shell_is_never_the_launcher() -> None:
    """A start from the desktop menu has the desktop as parent. Its windows stay usable."""
    desk = Desk(window(1, 30), window(2, 100))
    assert not any(found.launcher for found in desk.windows())


def test_only_the_nearest_parent_with_a_window_is_the_launcher() -> None:
    """Terminals started from another app: that app stays a normal target."""

    class Nested(Desk):
        shells = frozenset()

    found = Nested(window(1, 40), window(2, 30)).windows()
    assert [item.launcher for item in found] == [True, False]


def test_overlay_of_another_localdive_process_is_own() -> None:
    desk = Desk(window(1, 70, "localdive"), window(2, 100, "localdive"))
    assert [found.own for found in desk.windows()] == [True, False]


def test_terminal_around_tmux_is_the_launcher(monkeypatch: pytest.MonkeyPatch) -> None:
    """Programs in tmux are children of its server. The terminal belongs to its client."""

    class Tmux(Desk):
        def parent(self, pid: int) -> int:
            return {os.getpid(): 50, 50: 1, 900: 901, 901: 800}.get(pid, 0)

    monkeypatch.setenv("TMUX", "/tmp/tmux-1000/default,1,0")
    monkeypatch.setenv("TMUX_PANE", "%3")
    calls = []

    def run(command: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append(command)
        return SimpleNamespace(stdout="900\n")

    monkeypatch.setattr(subprocess, "run", run)
    desk = Tmux(window(1, 800, focused=True), window(2, 100))
    assert [found.launcher for found in desk.windows()] == [True, False]
    assert desk.target().id == 2
    assert "%3" in calls[0]


def test_make_windows_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> None:
        raise OSError("no display")

    monkeypatch.setattr(windows_module, "_platform_windows", broken)
    source = make_windows()
    assert isinstance(source, NoWindows)
    assert "no display" in source.note
    assert source.windows() == []
    assert source.target() is None
    assert source.activate(window(1, 1)) is False
    assert source.close(window(1, 1)) is False
    assert source.minimize(window(1, 1)) is False


def test_x11_ignores_helper_windows_outside_the_screens() -> None:
    screens = [(0, 0, 1920, 1080), (1920, 0, 1920, 1080)]

    assert not _seen((-100, -100, 1, 1), screens)
    assert not _seen((4000, 0, 100, 100), screens)
    assert _seen((-50, 100, 100, 100), screens)
    assert _seen((3000, 100, 100, 100), screens)


@pytest.mark.skipif(
    os.environ.get("LOCALDIVE_DESKTOP") != "1", reason="lists the real desktop"
)
def test_real_desktop_can_be_listed() -> None:
    source = make_windows()
    assert not isinstance(source, NoWindows), source.note
    assert all(found.box[2] > 0 and found.box[3] > 0 for found in source.windows())
