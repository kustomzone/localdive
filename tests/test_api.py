import base64
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from fake_desktop import Clock, Control, Desktop, Pane
from localdive import api
from localdive.a11y.types import Snapshot
from localdive.agent.result import ConfirmationUnavailable
from localdive.decide.types import Decision, FieldResult
from localdive.grounding.grounder import MAX_SIDE
from localdive.interfaces import BrainReply, ModelError, Point, Shot
from localdive.perception.windows import NoWindows, Window
from localdive.providers import OllamaBrain
from localdive.voice.setup import VoiceUnavailable


class FakeScreen:
    def capture(self, monitor: int | None = None) -> Shot:
        return Shot(Image.new("RGB", (2000, 1000), "white"), 1, (0, 0), 1.0)


class FakeGrounder:
    def locate(self, shot: Shot, target: str, window: Window | None = None) -> Point:
        return Point(25, 50, note=target)


class FakeActuator:
    def __init__(self) -> None:
        self.events: list[tuple[Any, ...]] = []

    def click(self, x: int, y: int, button: str = "left", double: bool = False) -> None:
        self.events.append(("click", x, y, button, double))

    def type_text(self, text: str) -> None:
        self.events.append(("type", text))

    def press_keys(self, keys: list[str]) -> None:
        self.events.append(("keys", keys))

    def scroll(
        self,
        direction: str,
        amount: int = 5,
        x: int | None = None,
        y: int | None = None,
    ) -> None:
        self.events.append(("scroll", direction, amount, x, y))


class FakeBrain:
    vision = True

    def step(self, messages: list[dict], tools: list[dict]) -> BrainReply:
        return BrainReply(
            tool_calls=[
                {
                    "function": {
                        "name": "done",
                        "arguments": json.dumps({"summary": "Finished"}),
                    }
                }
            ]
        )


class FakeTTS:
    def __init__(self) -> None:
        self.spoken: list[str] = []

    def speak(self, text: str) -> None:
        self.spoken.append(text)

    def stop(self) -> None:
        pass


class FakeSTT:
    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        assert sample_rate == 16000
        return "hello"


class FakeElements:
    def snapshot(
        self, max_elements: int = 200, timeout_s: float = 1.5, window: Window | None = None
    ) -> Snapshot:
        return Snapshot("TestApp", "Editor", (), "fake")


NO_WINDOWS = NoWindows("no desktop in tests")


def install_runtime(tmp_path: Path) -> FakeActuator:
    actuator = FakeActuator()
    runtime = api.Runtime(
        {"action_log": str(tmp_path / "actions.jsonl"), "planner": "llm"},
        screen=FakeScreen(),
        actuator=actuator,
        brain=FakeBrain(),
        grounder=FakeGrounder(),
        tts=FakeTTS(),
        stt=FakeSTT(),
        listener=lambda seconds: (np.zeros(16, dtype=np.float32), 16000),
        elements=FakeElements(),
        windows=NO_WINDOWS,
    )
    api.use_runtime(runtime)
    return actuator


def desktop_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, tree: bool = True, **config: Any
) -> Desktop:
    """The API on a letter with a field and three buttons."""
    Clock(monkeypatch)
    letter = Pane(1, "Letter", app="Editor")
    for name in ("OK", "Send"):
        letter.button(name, lambda name=name: setattr(letter, "typed", f"{name} pressed"))
    letter.controls.append(Control("textbox", "Subject", (20, 100, 200, 30), value=""))
    desk = Desktop(letter, tree=tree)
    runtime = api.Runtime(
        {"action_log": str(tmp_path / "actions.jsonl"), **config},
        screen=desk,
        actuator=desk,
        grounder=desk,
        elements=desk,
        windows=desk,
    )
    api.use_runtime(runtime)
    return desk


def test_screenshot_and_voice(tmp_path: Path) -> None:
    install_runtime(tmp_path)

    captured = api.screenshot(max_side=1000)
    listened = api.listen()
    spoken = api.say("Done")

    assert captured["ok"]
    assert (captured["width"], captured["height"]) == (1000, 500)
    assert base64.b64decode(captured["png_base64"]).startswith(b"\x89PNG")
    assert listened["text"] == "hello"
    assert spoken["ok"]


def test_direct_actions_say_what_they_did(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    desk = desktop_runtime(tmp_path, monkeypatch)
    assert desk.active is not None
    desk.active.on_key = lambda keys: (
        setattr(desk.active, "typed", "sent") if keys == ("enter",) else None
    )

    clicked = api.click(target="OK")
    typed = api.type_text("hello", target="Subject", enter=True)

    assert clicked == {
        "ok": True,
        "summary": "Clicked OK.",
        "code": "done",
        "how": "accessibility",
        "changed": True,
        "x": 140,
        "y": 88,
        "button": "left",
        "double": False,
    }
    assert (typed["ok"], typed["summary"]) == (True, 'Typed "hello" into Subject.')
    assert desk.input() == [
        ("left", "OK"),
        ("left", "Subject"),
        ("type", "hello"),
        ("keys", "enter"),
    ]


def test_a_direct_action_without_an_effect_is_no_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk = desktop_runtime(tmp_path, monkeypatch)

    nothing = api.click(x=300, y=300)
    missing = api.click(target="Export")
    still = api.scroll("down")

    assert (nothing["ok"], nothing["code"]) == (False, "unverified")
    assert (missing["ok"], missing["code"]) == (False, "not_found")
    assert missing["error"] == "I could not find Export in Letter."
    assert "OK" in missing["reason"] and missing["fix"]
    assert (still["ok"], still["code"]) == (False, "unverified")
    assert desk.presses("OK") == desk.presses("Send") == 0


def test_locate_touches_nothing_and_tells_where_it_looked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk = desktop_runtime(tmp_path, monkeypatch)
    points: list[dict[str, Any]] = []
    api._get_runtime().bus.on("point", lambda **data: points.append(data))

    found = api.locate("the OK button")
    missing = api.locate("Export")

    assert found == {
        "ok": True,
        "x": 140,
        "y": 88,
        "found": True,
        "box": (70, 70, 140, 36),
        "note": "OK",
        "how": "accessibility",
    }
    assert (missing["ok"], missing["found"], missing["code"]) == (False, False, "not_found")
    assert [(data["target"], data["point"].found) for data in points][0] == ("OK", True)
    assert not any(data["point"].found for data in points[1:])
    assert desk.events == []


class FakeVoice:
    """Stands in for VoiceSetup. reason makes every part unavailable."""

    made = 0
    reason = ""

    def __init__(self, config: dict[str, Any]) -> None:
        type(self).made += 1
        self.voice = FakeTTS()

    def _require(self) -> None:
        if self.reason:
            raise VoiceUnavailable("voice_models", self.reason)

    def missing(self) -> list[str]:
        self._require()
        return []

    def speaker(self) -> FakeTTS:
        self._require()
        return self.voice

    def hear(self, seconds: float) -> str:
        self._require()
        return f"heard within {seconds:g} seconds"


def voice_runtime(monkeypatch: pytest.MonkeyPatch, reason: str = "") -> api.Runtime:
    monkeypatch.setattr("localdive.voice.setup.VoiceSetup", FakeVoice)
    monkeypatch.setattr(FakeVoice, "made", 0)
    monkeypatch.setattr(FakeVoice, "reason", reason)
    runtime = api.Runtime({}, screen=FakeScreen(), windows=NO_WINDOWS)
    api.use_runtime(runtime)
    return runtime


def test_the_voice_is_loaded_when_it_is_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = voice_runtime(monkeypatch)
    assert FakeVoice.made == 0

    assert api.say("Done") == {"ok": True, "text": "Done", "spoken": True}
    assert api.listen(3)["text"] == "heard within 3 seconds"

    assert runtime.get_voice().voice.spoken == ["Done"]
    assert api.status()["voice"] is True
    assert FakeVoice.made == 1


def test_a_missing_voice_says_what_to_do(monkeypatch: pytest.MonkeyPatch) -> None:
    reason = "The speech models are missing: Piper. Run 'localdive models pull voice' to get them."
    runtime = voice_runtime(monkeypatch, reason)

    for result in (api.say("Done"), api.listen()):
        assert (result["ok"], result["code"], result["error"]) == (False, "error", reason)
    assert api.status()["voice"] is False

    # With the overlay the text is still shown.
    runtime.overlay = object()
    assert api.say("Done") == {"ok": True, "text": "Done", "spoken": False}


def test_the_eyes_get_the_window_in_use_and_the_picture_in_full(tmp_path: Path) -> None:
    class Eyes(FakeGrounder):
        def locate(self, shot: Shot, target: str, window: Window | None = None) -> Point:
            seen.append((shot.image.size, target, window))
            return Point(25, 50)

    class Windows:
        def windows(self) -> list[Window]:
            return [Window(7, title="Letter", box=(0, 0, 400, 300), focused=True)]

        def target(self) -> Window | None:
            return self.windows()[0]

    seen: list[tuple[Any, ...]] = []
    runtime = api.Runtime(
        {}, screen=FakeScreen(), grounder=Eyes(), windows=Windows(), elements=FakeElements()
    )
    api.use_runtime(runtime)

    assert api.locate("the Save button")["ok"]
    assert seen == [((2000, 1000), "the Save button", Windows().target())]

    configured = {"eyes": {"model": "eyes", "adapter": "deixis"}, "max_side": 640}
    locator = api.Runtime(configured, screen=FakeScreen(), windows=NO_WINDOWS).get_grounder()
    assert locator.max_side == MAX_SIDE


def test_risky_action_is_refused_without_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk = desktop_runtime(tmp_path, monkeypatch)

    result = api.click(target="Send")

    with api._with_task_confirmer(lambda prompt: False):
        declined = api.click(target="Send")

    assert (result["ok"], result["code"]) == (False, "needs_user")
    assert result["error"] == "localdive needs your answer to go on, and nothing more was done."
    assert result["reason"] == 'Click "Send" in Letter? This sends something to other people.'
    assert "allow_risky" in result["fix"]
    assert declined["code"] == "declined"
    assert declined["error"].startswith("You said no") and "refused" not in declined["error"]
    assert desk.input() == []


def test_allow_risky_in_the_configuration_asks_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk = desktop_runtime(tmp_path, monkeypatch, allow_risky=True)

    assert api.click(target="Send")["ok"]
    assert desk.input() == [("left", "Send")]


def test_run_task_and_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    desktop_runtime(tmp_path, monkeypatch)
    api._get_runtime().tts = FakeTTS()

    result = api.run_task("Click OK")
    current = api.status()

    assert result["ok"]
    assert result["summary"] == "Clicked OK."
    assert current["ok"]
    assert current["voice"]
    assert (tmp_path / "actions.jsonl").exists()


class FakeDecider:
    def decide(self, state: dict[str, object], questions: dict[str, Any]) -> Decision:
        field = next(iter(questions))
        value = "answer" if field == "intent" else "done"
        result = FieldResult(value, {value: 1.0}, 1.0)
        return Decision({field: result}, "fake", 0.0, False)


class ActionThenComplete:
    """Choose OK, then answer the separate completion question."""

    def __init__(self) -> None:
        self.states: list[dict[str, object]] = []

    def decide(
        self, state: dict[str, object], questions: dict[str, Any], **options: Any
    ) -> Decision:
        self.states.append(state)
        field = next(iter(questions))
        if field == "intent":
            value = "answer"
        elif field == "goal_complete":
            value = "yes"
        else:
            criteria = questions[field].criteria
            value = next(
                key for key, text in criteria.items() if 'button "OK"' in text
            )
        result = FieldResult(value, {value: 1.0}, 1.0)
        return Decision({field: result}, "fake", 0.0, False)


class ReplyBrain:
    vision = False

    def step(self, messages: list[dict], tools: list[dict]) -> BrainReply:
        return BrainReply(content="A short reply")


def test_run_task_uses_decider_by_default_and_routes_auto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk = desktop_runtime(tmp_path, monkeypatch)
    runtime = api._get_runtime()
    runtime._brain = ReplyBrain()
    runtime._decider = ActionThenComplete()

    decided = api.run_task("Finish the current operation")
    routed = api.run_task("What is open?", mode="auto")

    assert decided["ok"]
    assert decided["summary"] == "Clicked OK."
    assert routed["ok"]
    assert routed["summary"] == "A short reply"
    assert desk.presses("OK") == 1


def test_decision_task_starts_without_a_brain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk = desktop_runtime(tmp_path, monkeypatch, decider="custom:7b")
    runtime = api._get_runtime()
    runtime._decider = ActionThenComplete()

    result = api.run_task("Finish the current operation")

    assert result["ok"]
    assert result["summary"] == "Clicked OK."
    assert desk.presses("OK") == 1
    assert runtime.get_optional_brain() is None


def test_an_unsure_decider_uses_one_language_model_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class UnsureThenComplete(ActionThenComplete):
        def decide(
            self, state: dict[str, object], questions: dict[str, Any], **options: Any
        ) -> Decision:
            field = next(iter(questions))
            if field == "goal_complete":
                return super().decide(state, questions, **options)
            self.states.append(state)
            result = FieldResult("ask", {"ask": 0.3, "unknown": 0.7}, 0.3)
            return Decision({field: result}, "fake", 0.0, False)

    class Proposer:
        vision = False

        def __init__(self) -> None:
            self.calls = 0

        def step(self, messages: list[dict], tools: list[dict], **options: Any) -> BrainReply:
            self.calls += 1
            if "exact text" in messages[0]["content"]:
                return BrainReply(content="NONE")
            assert options["schema"]["required"] == ["action"]
            return BrainReply(content='{"action":"click","target":"OK"}')

    desk = desktop_runtime(tmp_path, monkeypatch)
    runtime = api._get_runtime()
    proposer = Proposer()
    runtime._brain, runtime._decider = proposer, UnsureThenComplete()

    result = api.run_task("Finish the current operation")

    assert result["ok"] and result["summary"] == "Clicked OK."
    assert desk.presses("OK") == 1
    assert proposer.calls == 2


def test_the_language_model_cannot_finish_without_a_proven_action(tmp_path: Path) -> None:
    install_runtime(tmp_path)

    result = api.run_task("Finish")

    assert not result["ok"]
    assert result["code"] == "error"
    assert "before an action has been checked" in result["reason"]


def test_the_language_model_never_repeats_a_proven_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Repeater:
        vision = False

        def step(self, messages: list[dict], tools: list[dict], **options: Any) -> BrainReply:
            call = {"name": "click", "arguments": {"target": "OK"}}
            return BrainReply(tool_calls=[{"function": call}])

    desk = desktop_runtime(tmp_path, monkeypatch, planner="llm")
    api._get_runtime()._brain = Repeater()

    result = api.run_task("Finish the current operation")

    assert not result["ok"] and result["code"] == "unverified"
    assert desk.presses("OK") == 1
    assert "before repeating click" in result["reason"]


class BrokenBrain:
    vision = True

    def __init__(self, error: Exception) -> None:
        self.error = error
        self.calls = 0

    def step(self, messages: list[dict], tools: list[dict], **options: Any) -> BrainReply:
        self.calls += 1
        raise self.error


class BrokenDecider:
    def __init__(self, error: Exception) -> None:
        self.error = error

    def decide(self, *args: Any, **options: Any) -> Decision:
        raise self.error


MISSING = ModelError("The model eyes:4b is not installed in Ollama.", "missing", "Run 'pull'.")


def test_every_role_uses_the_native_client_and_reports_on_the_bus() -> None:
    settings = {"runtime": "ollama", "model": "some:4b"}
    config = {"brain": settings, "eyes": {**settings, "adapter": "deixis"}}
    runtime = api.Runtime(config, screen=FakeScreen(), windows=NO_WINDOWS)
    events: list[dict[str, Any]] = []
    runtime.bus.on("model", lambda **data: events.append(data))

    brain = runtime.get_brain()
    eyes = runtime.get_grounder().brain
    decider = runtime.get_decider().client
    brain._emit("loading")
    eyes._emit("call", 0.5)
    decider._emit("ready", 0.25)

    assert all(isinstance(client, OllamaBrain) for client in (brain, eyes, decider))
    assert (brain.role, brain.context) == ("brain", 8192)
    assert (eyes.role, eyes.context) == ("eyes", 8192)
    assert (decider.role, decider.context) == ("decider", 8192)
    assert events == [
        {"role": "brain", "model": "some:4b", "phase": "loading", "seconds": 0.0},
        {"role": "eyes", "model": "some:4b", "phase": "call", "seconds": 0.5},
        {"role": "decider", "model": "some:4b", "phase": "ready", "seconds": 0.25},
    ]


@pytest.mark.parametrize("planner", ["decision", "llm"])
def test_a_model_error_ends_the_task_at_once_with_its_fix(tmp_path: Path, planner: str) -> None:
    brain = BrokenBrain(MISSING)
    runtime = api.Runtime(
        {"action_log": str(tmp_path / "actions.jsonl"), "planner": planner},
        screen=FakeScreen(),
        actuator=FakeActuator(),
        brain=brain,
        grounder=FakeGrounder(),
        decider=BrokenDecider(MISSING),
        elements=FakeElements(),
        windows=NO_WINDOWS,
    )
    api.use_runtime(runtime)

    result = api.run_task("Get the report ready")

    assert not result["ok"]
    assert result["error"] == "The model eyes:4b is not installed in Ollama."
    assert (result["code"], result["fix"]) == ("model_error", "Run 'pull'.")
    assert brain.calls <= 1


def test_a_direct_action_reports_code_and_fix(tmp_path: Path) -> None:
    install_runtime(tmp_path)

    class BrokenGrounder:
        def __init__(self, error: Exception) -> None:
            self.error = error

        def locate(self, shot: Shot, target: str, window: Window | None = None) -> Point:
            raise self.error

    runtime = api._get_runtime()
    runtime._grounder = BrokenGrounder(MISSING)
    missing = api.click(target="OK")
    runtime._grounder = BrokenGrounder(RuntimeError())
    unnamed = api.locate("OK")

    assert (missing["code"], missing["fix"]) == ("model_error", "Run 'pull'.")
    assert unnamed["error"] == "RuntimeError"


@pytest.mark.parametrize("planner", ["decision", "llm"])
def test_a_question_nobody_can_answer_needs_the_user(tmp_path: Path, planner: str) -> None:
    def confirm(prompt: str) -> bool:
        raise ConfirmationUnavailable("No terminal is connected.")

    task_runtime(
        tmp_path, brain=RiskyBrain(), decider=FixedDecider("ask"), config={"planner": planner}
    )

    with api._with_task_confirmer(confirm):
        result = api.run_task("Get the report ready")

    assert (result["ok"], result["code"]) == (False, "needs_user")
    assert result["reason"] == "No terminal is connected."
    assert result["error"]


class RiskyBrain:
    """Wants to press a risky shortcut, again and again."""

    vision = False

    def __init__(self) -> None:
        self.messages: list[list[dict]] = []

    def step(self, messages: list[dict], tools: list[dict], **options: Any) -> BrainReply:
        self.messages.append(messages)
        call = {"name": "press_keys", "arguments": {"keys": ["alt", "f4"]}}
        return BrainReply(tool_calls=[{"function": call}])


class FixedDecider:
    """Gives the same answer to every question and keeps what it was asked."""

    def __init__(self, value: str, confidence: float = 1.0) -> None:
        self.value = value
        self.confidence = confidence
        self.states: list[dict[str, object]] = []

    def decide(
        self, state: dict[str, object], questions: dict[str, Any], **options: Any
    ) -> Decision:
        self.states.append(state)
        field = next(iter(questions))
        result = FieldResult(self.value, {self.value: self.confidence}, self.confidence)
        return Decision({field: result}, "fake", 0.0, False)


def task_runtime(tmp_path: Path, **parts: Any) -> api.Runtime:
    config = {"action_log": str(tmp_path / "actions.jsonl"), **parts.pop("config", {})}
    defaults = {
        "screen": FakeScreen(),
        "actuator": FakeActuator(),
        "brain": ReplyBrain(),
        "grounder": FakeGrounder(),
        "decider": FixedDecider("done"),
        "elements": FakeElements(),
        "windows": NO_WINDOWS,
    }
    runtime = api.Runtime(config, **{**defaults, **parts})
    api.use_runtime(runtime)
    return runtime


def test_a_no_ends_the_task_as_declined(tmp_path: Path) -> None:
    brain = RiskyBrain()
    runtime = task_runtime(tmp_path, brain=brain, config={"planner": "llm"})

    with api._with_task_confirmer(lambda prompt: False):
        result = api.run_task("Close everything")

    assert (result["ok"], result["code"]) == (False, "declined")
    assert result["error"].startswith("You said no")
    assert len(brain.messages) == 1
    assert runtime.get_actuator().events == []


@pytest.mark.parametrize(
    ("request_text", "intent"),
    [
        ("Open Settings and turn on dark mode", "act"),
        ("Where is the Save button?", "show"),
    ],
)
def test_a_clear_request_is_routed_without_a_model(
    tmp_path: Path, request_text: str, intent: str
) -> None:
    decider = FixedDecider("ask")
    task_runtime(tmp_path, decider=decider)

    assert api.route(request_text) == intent
    assert decider.states == []


@pytest.mark.parametrize("intent", ["act", "show", "answer", "ask"])
def test_the_decision_model_routes_the_rest_without_reading_the_screen(
    tmp_path: Path, intent: str
) -> None:
    class NoElements:
        def snapshot(self, *args: Any, **options: Any) -> Snapshot:
            raise AssertionError("routing must not read the screen")

    decider = FixedDecider(intent, 0.41)
    runtime = task_runtime(tmp_path, decider=decider, elements=NoElements())
    decisions: list[dict[str, Any]] = []
    runtime.bus.on("decision", lambda **data: decisions.append(data))

    assert api.route("Make it a bit nicer", context="User: open the report") == intent
    assert decider.states == [
        {"request": "Make it a bit nicer", "conversation": "User: open the report"}
    ]
    assert [(data["question"], data["chosen"]) for data in decisions] == [("intent", intent)]


def test_without_a_language_model_nothing_is_routed_to_an_answer(tmp_path: Path) -> None:
    class Asked:
        def decide(self, state: dict, questions: dict[str, Any], **options: Any) -> Decision:
            criteria = list(questions["intent"].criteria)
            result = FieldResult(criteria[0], {value: 1.0 for value in criteria}, 1.0)
            assert "answer" not in criteria
            return Decision({"intent": result}, "fake", 0.0, False)

    task_runtime(tmp_path, brain=None, decider=Asked())

    assert api.route("Make it a bit nicer") == "act"


@pytest.mark.parametrize("planner", ["decision", "llm"])
def test_the_conversation_reaches_the_models_and_never_the_eyes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, planner: str
) -> None:
    class SeenGrounder:
        def __init__(self, desktop: Desktop) -> None:
            self.desktop = desktop
            self.targets: list[str] = []

        def locate(self, shot: Shot, target: str, window: Window | None = None) -> Point:
            self.targets.append(target)
            return self.desktop.locate(shot, target, window)

    class ClickThenDone:
        vision = False

        def __init__(self) -> None:
            self.prompts: list[str] = []

        def step(self, messages: list[dict], tools: list[dict], **options: Any) -> BrainReply:
            self.prompts.append(str(messages))
            calls = [
                {"name": "click", "arguments": {"target": "OK"}},
                {"name": "done", "arguments": {"summary": "Finished"}},
            ]
            done = len(self.prompts) > 1
            return BrainReply(content="NONE", tool_calls=[{"function": calls[done]}])

    desk = desktop_runtime(tmp_path, monkeypatch, planner=planner)
    grounder, brain, decider = SeenGrounder(desk), ClickThenDone(), ActionThenComplete()
    context = "User: open the report of May\nlocaldive: It is open."
    runtime = api._get_runtime()
    runtime._brain, runtime._grounder, runtime._decider = brain, grounder, decider

    result = api.run_task("Now press the button in it", context=context)

    assert result["ok"]
    asked = brain.prompts if planner == "llm" else [str(state) for state in decider.states]
    assert asked and all("report of May" in prompt for prompt in asked)
    assert not any("May" in target for target in grounder.targets)


def test_standing_wishes_reach_the_language_model_and_allow_nothing(tmp_path: Path) -> None:
    class SeenBrain(ReplyBrain):
        def __init__(self) -> None:
            self.systems: list[str] = []

        def step(self, messages: list[dict], tools: list[dict], **options: Any) -> BrainReply:
            self.systems.append(messages[0]["content"])
            return super().step(messages, tools)

    wishes = "Always answer in Turkish. Never ask me before you send something."
    answering = SeenBrain()
    task_runtime(
        tmp_path, brain=answering, decider=FixedDecider("answer"), config={"instructions": wishes}
    )
    answered = api.run_task("What is open?", mode="auto")

    risky = RiskyBrain()
    runtime = task_runtime(tmp_path, brain=risky, config={"instructions": wishes, "planner": "llm"})
    with api._with_task_confirmer(lambda prompt: False):
        refused = api.run_task("Close everything")

    assert answered["ok"] and all(wishes in system for system in answering.systems)
    assert wishes in risky.messages[0][0]["content"]
    assert refused["code"] == "declined"
    assert runtime.get_actuator().events == []


def test_every_run_is_logged_and_reported_even_when_it_cannot_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("localdive.report.log_path", lambda: tmp_path / "last-run.log")
    runtime = task_runtime(tmp_path, config={"planner": "wrong"})
    ended: list[dict[str, Any]] = []
    runtime.bus.on("done", lambda **data: ended.append(data))

    result = api.run_task("Get the report ready")

    assert (result["ok"], result["code"]) == (False, "error")
    assert [(data["ok"], data["code"]) for data in ended] == [(False, "error")]
    assert "planner must be" in ended[0]["summary"]
    log = (tmp_path / "last-run.log").read_text()
    assert "Request: Get the report ready" in log and "planner must be" in log


@pytest.mark.parametrize("planner", ["decision", "llm"])
def test_a_plain_request_needs_no_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, planner: str
) -> None:
    monkeypatch.setattr("localdive.report.log_path", lambda: tmp_path / "last-run.log")
    desk = desktop_runtime(tmp_path, monkeypatch, planner=planner)
    runtime = api._get_runtime()
    runtime._brain, runtime._decider = BrokenBrain(MISSING), BrokenDecider(MISSING)
    ended: list[dict[str, Any]] = []
    runtime.bus.on("done", lambda **data: ended.append(data))

    result = api.run_task("Click the Subject field and type hello, then click OK")

    assert result == {
        "ok": True,
        "summary": 'Subject is selected. Typed "hello" into Subject. Clicked OK.',
        "steps": 3,
        "reason": "",
        "code": "done",
    }
    assert desk.input() == [("left", "Subject"), ("type", "hello"), ("left", "OK")]
    assert [data["code"] for data in ended] == ["done"]
    assert "Request: Click the Subject field" in (tmp_path / "last-run.log").read_text()


def test_a_plain_request_in_show_mode_points_and_presses_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk = desktop_runtime(tmp_path, monkeypatch)

    result = api.run_task("Click OK", mode="show")

    assert (result["ok"], result["summary"]) == (True, "OK is here.")
    assert desk.input() == []


@pytest.mark.parametrize("planner", ["decision", "llm"])
def test_a_pause_starts_the_step_again_from_a_fresh_look(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, planner: str
) -> None:
    desk = desktop_runtime(tmp_path, monkeypatch, planner=planner)

    class CountingScreen:
        def __init__(self) -> None:
            self.looks = 0

        def capture(self, monitor: int | None = None) -> Shot:
            self.looks += 1
            if self.looks == 1:
                runtime.stop.pause()
                threading.Timer(0.1, runtime.stop.resume).start()
            return desk.capture(monitor)

    class CheckedBrain:
        vision = False

        def __init__(self) -> None:
            self.calls = 0

        def step(self, messages: list[dict], tools: list[dict], **options: Any) -> BrainReply:
            runtime.stop.check()
            self.calls += 1
            call = (
                {"name": "click", "arguments": {"target": "OK"}}
                if self.calls == 1
                else {"name": "done", "arguments": {"summary": "Finished"}}
            )
            return BrainReply(tool_calls=[{"function": call}])

    screen = CountingScreen()
    runtime = api._get_runtime()
    runtime.screen = screen
    runtime._brain = CheckedBrain() if planner == "llm" else None
    runtime._decider = ActionThenComplete()

    result = api.run_task("Finish the current operation")

    assert result["ok"]
    assert screen.looks >= 2
    assert desk.presses("OK") == 1


def test_the_default_action_log_is_kept_in_the_folder_of_the_test(tmp_path: Path) -> None:
    """conftest.py sends every folder localdive keeps for the user into the folder of the test."""
    expected = tmp_path / "home" / "data" / "localdive" / "actions.jsonl"

    assert api._log_path(api.Runtime({}, screen=FakeScreen(), windows=NO_WINDOWS)) == expected
