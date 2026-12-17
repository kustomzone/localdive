import asyncio
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import (
    CancelledNotification,
    CancelledNotificationParams,
    ClientNotification,
    ElicitResult,
    ImageContent,
    TextContent,
)
from PIL import Image

from fake_desktop import Desktop, Pane
from localdive import api, mcp_server
from localdive.a11y.types import Element, Snapshot
from localdive.decide.types import Decision, FieldResult
from localdive.interfaces import Point, Shot
from localdive.mcp_server import create_server, parse_address
from localdive.perception.windows import NoWindows, Window


def test_status_tool_output_shape_without_models(monkeypatch: Any) -> None:
    runtime = SimpleNamespace(
        config={},
        stop=SimpleNamespace(stopped=False),
        overlay=None,
        has_voice=lambda: False,
    )
    monkeypatch.setattr(api, "_get_runtime", lambda: runtime)
    server = create_server()

    async def scenario() -> dict[str, Any]:
        async with create_connected_server_and_client_session(server) as session:
            await session.initialize()
            return structured(await session.call_tool("status", {}))

    result = asyncio.run(scenario())
    assert set(result) == {"ok", "version", "profile", "stopped", "overlay", "voice"}
    assert isinstance(result["ok"], bool) and result["ok"]
    assert isinstance(result["version"], str)
    assert result["profile"] is None or isinstance(result["profile"], str)
    for field in ("stopped", "overlay", "voice"):
        assert isinstance(result[field], bool)


@pytest.mark.parametrize(
    "address",
    ["0.0.0.0:8765", "192.168.1.5:8765", "127.0.0.1:0", "127.0.0.1:99999"],
)
def test_http_rejects_non_loopback_and_invalid_ports(address: str) -> None:
    with pytest.raises(ValueError):
        mcp_server.main(http=address)


@pytest.mark.parametrize(
    "address,host",
    [("127.0.0.1:8765", "127.0.0.1"), ("localhost:8765", "localhost")],
)
def test_http_accepts_loopback(address: str, host: str, monkeypatch: Any) -> None:
    calls: list[tuple[str, int, str]] = []

    class FakeServer:
        def run(self, transport: str) -> None:
            calls.append((host, 8765, transport))

    def fake_create_server(*, allow_risky: bool, host: str, port: int) -> FakeServer:
        calls.append((host, port, "created"))
        return FakeServer()

    monkeypatch.setattr(mcp_server, "create_server", fake_create_server)
    mcp_server.main(http=address)
    assert calls == [(host, 8765, "created"), (host, 8765, "streamable-http")]


class FakeScreen:
    def capture(self, monitor: int | None = None) -> Shot:
        return Shot(Image.new("RGB", (4, 2), "white"), 1, (0, 0), 1.0)


class FakeGrounder:
    def locate(self, shot: Shot, target: str, window: Window | None = None) -> Point:
        return Point(25, 50)


class FakeActuator:
    def __init__(self) -> None:
        self.clicks: list[tuple[int, int]] = []

    def click(self, x: int, y: int, button: str = "left", double: bool = False) -> None:
        self.clicks.append((x, y))


def letter_runtime(tmp_path: Path, **parts: Any) -> Desktop:
    """The API on a desktop in memory, with one window that has a Send button."""
    letter = Pane(1, "Letter", app="Editor")
    letter.button("Send", lambda: setattr(letter, "typed", letter.typed + "sent "))
    desk = Desktop(letter)
    config = {"action_log": str(tmp_path / "actions.jsonl")}
    runtime = api.Runtime(
        config, screen=desk, actuator=desk, grounder=desk, elements=desk, windows=desk, **parts
    )
    api.use_runtime(runtime)
    return desk


def structured(result: Any) -> dict[str, Any]:
    assert result.structuredContent is not None
    return dict(result.structuredContent)


def test_mcp_tools_screenshot_and_risk_refusal(tmp_path: Path) -> None:
    actuator = FakeActuator()
    api.use_runtime(
        api.Runtime(
            {"action_log": str(tmp_path / "actions.jsonl")},
            screen=FakeScreen(),
            actuator=actuator,
            grounder=FakeGrounder(),
            elements=FakeElements(),
            windows=NoWindows("no desktop in tests"),
        )
    )
    server = create_server()

    async def scenario() -> None:
        async with create_connected_server_and_client_session(server) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = {tool.name for tool in tools.tools}
            assert {
                "screenshot",
                "locate",
                "click",
                "type_text",
                "press_keys",
                "scroll",
                "open",
                "point",
                "say",
                "listen",
                "run_task",
                "status",
            } <= names

            captured = await session.call_tool("screenshot", {"max_side": 1280})
            assert any(isinstance(item, ImageContent) for item in captured.content)
            text = next(item for item in captured.content if isinstance(item, TextContent))
            assert json.loads(text.text)["width"] == 4

            refused = await session.call_tool("click", {"target": "Send"})
            assert not structured(refused)["ok"]
            assert actuator.clicks == []

    asyncio.run(scenario())


def test_mcp_elicitation_allow_and_decline(tmp_path: Path) -> None:
    desk = letter_runtime(tmp_path)
    server = create_server()
    questions: list[str] = []

    responses = iter(
        [
            ElicitResult(action="accept", content={"approved": True}),
            ElicitResult(action="decline"),
        ]
    )

    async def respond(context: Any, params: Any) -> ElicitResult:
        questions.append(params.message)
        return next(responses)

    async def scenario() -> None:
        async with create_connected_server_and_client_session(
            server,
            elicitation_callback=respond,
        ) as session:
            await session.initialize()
            approved = await session.call_tool("click", {"target": "Send"})
            declined = await session.call_tool("click", {"target": "Send"})
            assert structured(approved)["ok"], structured(approved)
            assert not structured(declined)["ok"]
            assert structured(declined)["code"] == "declined"

    asyncio.run(scenario())
    assert desk.presses("Send") == 1
    assert len(questions) == 2 and all('Click "Send" in Letter?' in text for text in questions)


def test_mcp_run_task_accepts_auto(monkeypatch: Any) -> None:
    calls: list[tuple[str, str, int]] = []

    def fake_run_task(goal: str, mode: str, max_steps: int) -> dict[str, Any]:
        calls.append((goal, mode, max_steps))
        return {"ok": True, "summary": "Routed"}

    monkeypatch.setattr(api, "run_task", fake_run_task)
    server = create_server()

    async def scenario() -> None:
        async with create_connected_server_and_client_session(server) as session:
            await session.initialize()
            tools = await session.list_tools()
            run_task = next(tool for tool in tools.tools if tool.name == "run_task")
            assert "auto" in run_task.inputSchema["properties"]["mode"]["enum"]
            result = await session.call_tool(
                "run_task",
                {"goal": "What is open?", "mode": "auto"},
            )
            assert structured(result)["ok"]

    asyncio.run(scenario())
    assert calls == [("What is open?", "auto", 25)]


class LowConfidenceDecider:
    def decide(
        self, state: dict[str, object], questions: dict[str, Any], **options: Any
    ) -> Decision:
        result = FieldResult("e0", {"e0": 0.48, "enter": 0.3, "done": 0.12}, 0.48)
        return Decision({"action": result}, "fake", 0.0, False)


class FakeElements:
    def snapshot(
        self, max_elements: int = 200, timeout_s: float = 1.5, window: Window | None = None
    ) -> Snapshot:
        button = Element(0, "button", "Save", None, (0, 0, 10, 10))
        return Snapshot("TestApp", "Editor", (button,), "fake")


def test_mcp_low_confidence_without_elicitation_lists_options(tmp_path: Path) -> None:
    actuator = FakeActuator()
    api.use_runtime(
        api.Runtime(
            {"action_log": str(tmp_path / "actions.jsonl")},
            screen=FakeScreen(),
            actuator=actuator,
            grounder=FakeGrounder(),
            decider=LowConfidenceDecider(),
            elements=FakeElements(),
            windows=NoWindows("no desktop in tests"),
        )
    )
    server = create_server()

    async def scenario() -> None:
        async with create_connected_server_and_client_session(server) as session:
            await session.initialize()
            result = await session.call_tool("run_task", {"goal": "Get the document ready"})
            payload = structured(result)
            assert not payload["ok"]
            assert 'click button "Save" (48%)' in payload["error"]
            assert "press enter (30%)" in payload["error"]
            assert "the goal is complete" not in payload["error"]

    asyncio.run(scenario())
    assert actuator.clicks == []


def test_every_tool_and_argument_is_described() -> None:
    for tool in asyncio.run(create_server().list_tools()):
        assert tool.description, tool.name
        for name, schema in tool.inputSchema["properties"].items():
            assert schema.get("description"), f"{tool.name}.{name}"


def waiting_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[api.Runtime, Any]:
    """A run_task that reports one step and then works until it is stopped."""
    runtime = api.Runtime(
        {"action_log": str(tmp_path / "actions.jsonl")},
        screen=FakeScreen(),
        windows=NoWindows("no desktop in tests"),
    )
    api.use_runtime(runtime)
    started = threading.Event()

    def run_task(goal: str, mode: str, max_steps: int) -> dict[str, Any]:
        runtime.bus.emit("step", step=1, max_steps=max_steps)
        started.set()
        while goal == "wait" and not runtime.stop.stopped:
            threading.Event().wait(0.01)
        return {"ok": not runtime.stop.stopped, "error": "", "code": "not_found"}

    monkeypatch.setattr(api, "run_task", run_task)
    return runtime, started


def test_a_running_task_reports_progress_and_can_be_cancelled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runtime, started = waiting_runtime(monkeypatch, tmp_path)
    progress: list[str | None] = []

    async def on_progress(value: float, total: float | None, message: str | None) -> None:
        progress.append(message)

    async def scenario() -> None:
        async with create_connected_server_and_client_session(create_server()) as session:
            request_id = session._request_id
            call = asyncio.create_task(
                session.call_tool("run_task", {"goal": "wait"}, progress_callback=on_progress)
            )
            assert await asyncio.to_thread(started.wait, 5)
            # The server answers while the task is running.
            assert structured(await session.call_tool("status", {}))["ok"]
            params = CancelledNotificationParams(requestId=request_id)
            notification = CancelledNotification(method="notifications/cancelled", params=params)
            await session.send_notification(ClientNotification(notification))
            with pytest.raises(Exception, match="cancelled"):
                await call
            # The stop belongs to the cancelled call only.
            assert structured(await session.call_tool("run_task", {"goal": "short"}))["ok"]
            assert runtime.stop.stopped is False

    asyncio.run(scenario())
    assert progress == ["Step 1/25"]


def test_a_failure_always_has_a_reason_and_a_fix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    api.use_runtime(api.Runtime({}, screen=FakeScreen(), windows=NoWindows("no desktop in tests")))
    failed = {"ok": False, "error": "", "code": "not_found"}
    monkeypatch.setattr(api, "run_task", lambda goal, mode, max_steps: dict(failed))

    async def scenario() -> None:
        async with create_connected_server_and_client_session(create_server()) as session:
            payload = structured(await session.call_tool("run_task", {"goal": "Click Save"}))
            assert "gave no reason" in payload["error"]
            assert "Bring the window" in payload["fix"]

    asyncio.run(scenario())


def test_a_client_that_cannot_ask_gets_the_option(tmp_path: Path) -> None:
    desk = letter_runtime(tmp_path)

    async def scenario(allow_risky: bool) -> dict[str, Any]:
        server = create_server(allow_risky=allow_risky)
        async with create_connected_server_and_client_session(server) as session:
            return structured(await session.call_tool("click", {"target": "Send"}))

    refused = asyncio.run(scenario(False))
    assert refused["code"] == "needs_user"
    assert "cannot ask questions" in refused["reason"]
    assert "--allow-risky" in refused["fix"]
    assert desk.input() == []
    assert asyncio.run(scenario(True))["ok"]
    assert desk.input() == [("left", "Send")]


def test_stdout_carries_only_the_protocol() -> None:
    noisy = """
import os
from localdive import api, mcp_server
def status():
    print("noise from a library")
    os.write(1, b"noise from a child process\\n")
    return {"ok": True, "version": "test"}
api.status = status
mcp_server.main()
"""

    async def scenario() -> None:
        server = StdioServerParameters(command=sys.executable, args=["-c", noisy])
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()
            assert structured(await session.call_tool("status", {}))["version"] == "test"

    asyncio.run(asyncio.wait_for(scenario(), 60))


def test_http_address_is_loopback_only() -> None:
    assert parse_address("127.0.0.1:8765") == ("127.0.0.1", 8765)
    assert parse_address("8765") == ("127.0.0.1", 8765)
    assert parse_address("[::1]:8765") == ("::1", 8765)
    assert parse_address("localhost:8765") == ("localhost", 8765)
    refused = ("0.0.0.0:8765", "192.168.1.5:8765", "example.com:8765", ":8765", "127.0.0.2:8765")
    for address in refused:
        with pytest.raises(ValueError, match="only accepts connections from it"):
            parse_address(address)
    for address in ("127.0.0.1", "127.0.0.1:0", "127.0.0.1:99999"):
        with pytest.raises(ValueError, match="no valid port"):
            parse_address(address)
