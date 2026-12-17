import os
from collections.abc import Iterator
from functools import partial
from importlib.util import find_spec
from pathlib import Path

import mss
import pytest

collect_ignore = []

if find_spec("sherpa_onnx") is None or find_spec("sounddevice") is None:
    collect_ignore.append("voice")

if find_spec("PySide6") is None:
    collect_ignore.append("overlay")


@pytest.fixture(autouse=True, scope="session")
def _run_log_outside_the_home_folder(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Every task writes a log of its run. A test must not overwrite the one of the user."""
    path = tmp_path_factory.mktemp("log") / "last-run.log"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("localdive.report.log_path", lambda: path)
        yield


_USER_FOLDERS = (
    ("localdive.api", "user_data_dir", "data", str),
    ("localdive.config", "user_config_dir", "config", str),
    ("localdive.hotkeys", "user_data_dir", "data", str),
    ("localdive.report", "user_data_dir", "data", str),
    ("localdive.session.instance", "user_state_path", "state", Path),
    ("localdive.voice.models", "user_cache_dir", "cache", str),
)


@pytest.fixture(autouse=True)
def _user_folders_of_the_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every folder localdive keeps for the user lies in the folder of the test, on every system.

    The environment does not reach platformdirs on Windows, so this replaces the functions that
    localdive imported from it, each with the kind of result it gives. A test that sets its own
    path replaces one of them once more.
    """
    home = tmp_path / "home"

    def folder(
        kind: str, result: type[str] | type[Path], appname: str, *_: object, **__: object
    ) -> str | Path:
        return result(home / kind / appname)

    for module, name, kind, result in _USER_FOLDERS:
        monkeypatch.setattr(f"{module}.{name}", partial(folder, kind, result))


_REAL_DESKTOP_NOTE = (
    "This test reached the real desktop of this machine. Give it a fake screen and a fake "
    "window source instead. The desktop tests opt in with LOCALDIVE_DESKTOP=1, and the "
    "integration job runs tests/integration against a real X server."
)


class _BlockedWindows:
    """Stands in for the platform window source. Using it fails with the reason."""

    def _blocked(self, *_: object, **__: object) -> None:
        raise RuntimeError(_REAL_DESKTOP_NOTE)

    windows = _blocked
    target = _blocked
    activate = _blocked
    close = _blocked
    minimize = _blocked


def _blocked_screen(*_: object, **__: object) -> None:
    raise RuntimeError(_REAL_DESKTOP_NOTE)


@pytest.fixture(autouse=True)
def _no_real_desktop(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """A test that reaches the real windows or the real screen capture fails at once.

    Only the desktop tests may do that, and they are selected instead: with LOCALDIVE_DESKTOP=1,
    or under tests/integration where the x11 job runs them against a real X server.
    """
    if os.environ.get("LOCALDIVE_DESKTOP") == "1" or "integration" in request.node.path.parts:
        return
    monkeypatch.setattr("localdive.perception.windows._platform_windows", _BlockedWindows)
    monkeypatch.setattr(mss, "mss", _blocked_screen)
    monkeypatch.setattr(mss, "MSS", _blocked_screen)
