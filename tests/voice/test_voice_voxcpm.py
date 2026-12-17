import sys
import threading
from collections.abc import Callable
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from localdive.voice import tts as tts_module
from localdive.voice.tts import TTSError, make_tts
from localdive.voice.voxcpm import DEFAULT_MODEL, VoxCPMTTS


class FakeModel:
    def __init__(self) -> None:
        self.tts_model = SimpleNamespace(sample_rate=48_000)
        self.calls: list[dict[str, object]] = []

    def generate(self, **kwargs: object) -> np.ndarray:
        self.calls.append(kwargs)
        return np.array([0.0, 0.5, -0.5], dtype=np.float32)


class FakePlayer:
    """Like AudioPlayer: drain() returns only after end() or stop(), so an error of the worker
    thread is set before speak() looks for it."""

    def __init__(self) -> None:
        self.items: list[tuple[np.ndarray, int]] = []
        self.begins = 0
        self.ends = 0
        self.drains = 0
        self.stops = 0
        self.on_drain: Callable[[], None] | None = None
        self._played = threading.Event()

    def begin(self) -> None:
        self.begins += 1
        self._played.clear()

    def enqueue(self, samples: np.ndarray, sample_rate: int) -> None:
        self.items.append((samples, sample_rate))

    def end(self) -> None:
        self.ends += 1
        self._played.set()

    def drain(self) -> None:
        self.drains += 1
        self._played.wait()
        if self.on_drain is not None:
            self.on_drain()

    def stop(self) -> None:
        self.stops += 1
        self._played.set()


@pytest.fixture
def fake_voxcpm(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[FakeModel, list[dict[str, object]]]:
    model = FakeModel()
    load_calls: list[dict[str, object]] = []

    def from_pretrained(model_id: str, **kwargs: object) -> FakeModel:
        load_calls.append({"model": model_id, **kwargs})
        return model

    module = ModuleType("voxcpm")
    module.VoxCPM = SimpleNamespace(from_pretrained=from_pretrained)
    monkeypatch.setitem(sys.modules, "voxcpm", module)
    return model, load_calls


def test_engine_selection_uses_voxcpm_with_the_default_model(
    fake_voxcpm: tuple[FakeModel, list[dict[str, object]]],
) -> None:
    model, load_calls = fake_voxcpm
    player = FakePlayer()

    speaker = make_tts({"engine": "voxcpm"}, player=player)

    assert isinstance(speaker, VoxCPMTTS)
    assert load_calls == []
    speaker.speak("Hello")
    assert load_calls == [
        {"model": DEFAULT_MODEL, "load_denoiser": False, "optimize": True, "device": None}
    ]
    assert model.calls[0]["text"] == "Hello"


def test_sherpa_remains_the_default_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []
    expected = object()

    def fake_load(key: str, **kwargs: object) -> object:
        calls.append({"key": key, **kwargs})
        return expected

    monkeypatch.setattr(tts_module, "load_tts", fake_load)
    player = FakePlayer()

    speaker = make_tts({}, key="tts-kokoro-en", voice="af", player=player, num_threads=3)

    assert speaker is expected
    assert calls == [
        {
            "key": "tts-kokoro-en",
            "voice": "af",
            "player": player,
            "num_threads": 3,
        }
    ]


def test_generation_settings_are_passed_through(
    fake_voxcpm: tuple[FakeModel, list[dict[str, object]]], tmp_path
) -> None:
    model, load_calls = fake_voxcpm
    prompt = tmp_path / "prompt.wav"
    reference = tmp_path / "reference.wav"
    player = FakePlayer()
    speaker = make_tts(
        {
            "engine": "voxcpm",
            "model": "local/VoxCPM2",
            "prompt_wav": str(prompt),
            "prompt_text": "Prompt transcript",
            "reference_wav": str(reference),
            "cfg_value": 1.7,
            "inference_timesteps": 12,
            "min_len": 3,
            "max_len": 1000,
            "normalize": True,
            "denoise": True,
            "retry_badcase": False,
            "retry_badcase_max_times": 4,
            "retry_badcase_ratio_threshold": 5.5,
            "device": "mps",
            "optimize": False,
        },
        player=player,
    )

    assert isinstance(speaker, VoxCPMTTS)
    speaker.speak("  Speak this  ")

    assert load_calls == [
        {
            "model": "local/VoxCPM2",
            "load_denoiser": True,
            "optimize": False,
            "device": "mps",
        }
    ]
    assert model.calls == [
        {
            "text": "Speak this",
            "prompt_wav_path": str(prompt),
            "prompt_text": "Prompt transcript",
            "reference_wav_path": str(reference),
            "cfg_value": 1.7,
            "inference_timesteps": 12,
            "min_len": 3,
            "max_len": 1000,
            "normalize": True,
            "denoise": True,
            "retry_badcase": False,
            "retry_badcase_max_times": 4,
            "retry_badcase_ratio_threshold": 5.5,
        }
    ]
    assert [(samples.dtype, rate) for samples, rate in player.items] == [(np.float32, 48_000)]


def test_missing_package_names_the_install_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "voxcpm", None)

    with pytest.raises(TTSError) as error:
        VoxCPMTTS(player=FakePlayer()).speak("Hello")

    assert "localdive[voxcpm] from source" in str(error.value)
    assert "https://github.com/EschatiaLabs/localdive#install" in str(error.value)
    assert "\n" not in str(error.value)


def test_stop_interrupts_playback(
    fake_voxcpm: tuple[FakeModel, list[dict[str, object]]],
) -> None:
    player = FakePlayer()
    speaker = VoxCPMTTS(player=player)
    player.on_drain = speaker.stop

    speaker.speak("A long sentence")

    assert player.drains == 1
    assert player.stops == 1
