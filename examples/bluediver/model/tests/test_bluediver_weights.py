"""The weights folder: the pilot's repository at a pinned commit, and what ``load()`` reads from it."""

from __future__ import annotations

import io
import json
import logging
import sys
import time
import tomllib
import types
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

import bluediver_backend
import bluediver_diagnostics
from bluediver_assets import DEFAULT_PILOT, PILOT_FILES, BlueDiverConfig, HubFiles, ListenerConfig, check_weights, read_config
from bluediver_model import BlueDiverModel

MODEL_DIR = Path(__file__).resolve().parent.parent
CONFIG = MODEL_DIR / "bluediver.yaml"
SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")


def _weights(tmp_path: Path) -> Path:
    """The pilot's repository by shape: the files serving reads, and its card."""
    root = tmp_path / "weights"
    root.mkdir()
    for name in PILOT_FILES:
        (root / name).write_text("{}")
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": SHARDS[0], "b": SHARDS[1]}}))
    for name in (*SHARDS, "README.md", "LICENSE"):
        (root / name).write_text("x")
    return root


def _files(root: Path) -> set[str]:
    return {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()}


# -- the manifest, the config and the README agree ---------------------------------


def test_manifest_names_the_pinned_repository_with_the_hub_off() -> None:
    manifest = yaml.safe_load((MODEL_DIR / "reactor.yaml").read_text())
    assert manifest["$schema"] == "reactor/v2"
    assert manifest["runtime"]["weights_path"] == DEFAULT_PILOT.reference
    assert manifest["runtime"]["import"] == "bluediver:BlueDiver"
    assert manifest["build"]["runtime_env"]["HF_HUB_OFFLINE"] == "1"
    # The build imports the engine and the listener's connection, and installs the compiled kernels; no step fetches weights.
    steps = manifest["build"]["run"]
    assert "from vllm import LLM, SamplingParams" in steps[0]
    assert steps[1] == "python -m flashinfer download-kernels --cuda-version 13.0 --sm sm100a"
    assert "websockets" in steps[3]
    assert len(steps) == 4
    assert "resources" not in manifest["model"]
    assert "weights/" in (MODEL_DIR / ".dockerignore").read_text().splitlines()


def test_the_image_is_a_gpu_image_whose_dependencies_install_together() -> None:
    build = yaml.safe_load((MODEL_DIR / "reactor.yaml").read_text())["build"]
    # Without a CUDA version Reactor builds a CPU image.
    assert build["cuda_version"].startswith("13.0")
    assert build["build_env"]["UV_INDEX_STRATEGY"] == "unsafe-best-match"
    project = tomllib.loads((MODEL_DIR / build["python_requirements"]).read_text())
    assert "vllm==0.35.0" in project["project"]["dependencies"]
    # vLLM's bound on fastapi excludes every version the Runtime takes.
    assert project["tool"]["uv"]["override-dependencies"] == ["fastapi[standard]>=0.139.0"]


def test_config_file_names_the_default_checkpoint_and_listener() -> None:
    config = read_config(CONFIG)
    assert config == BlueDiverConfig()
    assert config.pilot == DEFAULT_PILOT
    assert config.pilot.reference == "hf://Hcompany/Holo4-35B-A3B-FP8@dbbd4137f404b7eb2be6b61621c6cfa2ab6c26cd"
    assert config.listener == ListenerConfig()


def test_readme_names_the_same_commit_and_commands() -> None:
    readme = (MODEL_DIR / "README.md").read_text()
    assert DEFAULT_PILOT.repo_id in readme
    assert DEFAULT_PILOT.revision in readme
    manifest = yaml.safe_load((MODEL_DIR / "reactor.yaml").read_text())
    assert manifest["runtime"]["weights_path"] == DEFAULT_PILOT.reference
    deploy = (MODEL_DIR.parent / "DEPLOY.md").read_text()
    assert "weights_path:" in deploy and '"$stage/reactor.yaml"' in deploy
    assert 'reactor deploy production -p "$BLUEDIVER_MODEL"' in deploy
    assert '--weights "$weights" --gpu NVIDIA_B200 --desired 0)' in deploy
    assert "--secret OPENAI_API_KEY" in readme
    assert "reactor run" in readme


@pytest.mark.parametrize(
    "text",
    [
        "pilot: {repo_id: a/b, revision: main}",
        "keep_frames: 4\nmax_frames: 3",
        "keep_frames: 0",
        "max_turns: 1",
        "- not a mapping",
    ],
)
def test_a_config_that_cannot_be_served_is_refused(tmp_path: Path, text: str) -> None:
    path = tmp_path / "bluediver.yaml"
    path.write_text(text)
    with pytest.raises(ValueError):
        read_config(path)


# -- load() downloads nothing --------------------------------------------------------


def test_the_weights_folder_is_the_repositorys_tree(tmp_path: Path) -> None:
    root = _weights(tmp_path)
    assert check_weights(BlueDiverConfig(), root) == root


@pytest.mark.parametrize("missing", [SHARDS[1], "chat_template.jinja", "config.json"])
def test_a_missing_checkpoint_is_an_error_not_a_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    root = _weights(tmp_path)
    (root / missing).unlink()
    before = _files(root)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    # The engines are never reached: a load that got that far would import them.
    monkeypatch.setitem(sys.modules, "bluediver_backend", None)

    with pytest.raises(FileNotFoundError) as error:
        BlueDiverModel().load(CONFIG, root)
    assert missing in str(error.value)
    assert f"--weights {DEFAULT_PILOT.reference}" in str(error.value)
    assert _files(root) == before


def test_a_second_checkpoint_names_its_own_weight_set(tmp_path: Path) -> None:
    other = BlueDiverConfig(pilot=HubFiles("Hcompany/Holo4-35B-A3B", "0" * 40))
    with pytest.raises(FileNotFoundError, match="hf://Hcompany/Holo4-35B-A3B@0000"):
        check_weights(other, tmp_path)


CALL = (
    "<tool_call>\n<function=click>\n<parameter=element>\nRed square\n</parameter>\n"
    "<parameter=x>\n285\n</parameter>\n<parameter=y>\n305\n</parameter>\n</function>\n</tool_call>"
)


def _fake_backend(built: list[Any], reply: str | Exception = CALL) -> types.ModuleType:
    class Listener:
        def __init__(self, url: str, model: str, key: str) -> None:
            built.append(("listener", url, model, key))

    class Pilot:
        def __init__(self, model_dir: Path, **settings: Any) -> None:
            built.append(("pilot", model_dir, settings))
            self.steps: list[tuple[list[str], tuple[int, ...], bool]] = []

        def complete(self, messages: list[dict[str, Any]], tools: list[Any], think: bool, max_tokens: int) -> str:
            frame = messages[-1]["content"][1]["image"]
            self.steps.append(([message["role"] for message in messages], frame.shape, think))
            if isinstance(reply, Exception):
                raise reply
            return reply

    class Live:
        lost = 0

        def __init__(self, url: str, model: str, key: str, delay: str, keywords: tuple[str, ...]) -> None:
            built.append(("live", url, model, key, delay, keywords))

        def close(self) -> None:
            built.append(("live closed",))

    backend = types.ModuleType("bluediver_backend")
    backend.ApiListener = Listener  # type: ignore[attr-defined]
    backend.LiveListener = Live  # type: ignore[attr-defined]
    backend.VllmPilot = Pilot  # type: ignore[attr-defined]
    return backend


def test_load_builds_the_pilot_from_the_folder_and_the_listener_from_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _weights(tmp_path)
    built: list[Any] = []
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    monkeypatch.setitem(sys.modules, "bluediver_backend", _fake_backend(built))
    monkeypatch.setenv("OPENAI_API_KEY", " sk-test ")

    BlueDiverModel().load(CONFIG, root)
    assert [entry for entry in built if entry != ("live closed",)] == [
        ("listener", "https://api.openai.com/v1/audio/transcriptions", "gpt-transcribe", "sk-test"),
        (
            "live", "wss://api.openai.com/v1/realtime?intent=transcription", "gpt-live-transcribe", "sk-test", "minimal",
            ("stop", "cancel", "yes", "no"),
        ),
        ("pilot", root, {"gpu_memory_fraction": 0.9, "max_context_tokens": 65_536, "max_frames": 3}),
    ]


def test_the_one_shot_listener_can_be_chosen_in_the_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _weights(tmp_path)
    built: list[Any] = []
    monkeypatch.setitem(sys.modules, "bluediver_backend", _fake_backend(built))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    config = tmp_path / "bluediver.yaml"
    config.write_text(CONFIG.read_text().replace("mode: live", "mode: one_shot"))

    model = BlueDiverModel()
    model.load(config, root)
    assert [entry[0] for entry in built] == ["listener", "pilot"]
    assert model._hearing is None and model._listener is not None


def test_without_a_key_speech_is_off_and_the_pilot_still_loads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _weights(tmp_path)
    built: list[Any] = []
    monkeypatch.setitem(sys.modules, "bluediver_backend", _fake_backend(built))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    model = BlueDiverModel()
    model.load(CONFIG, root)
    assert [entry[0] for entry in built] == ["pilot"]
    assert model._listener is None and model._hearing is None


def test_load_warms_up_the_paths_a_session_takes_and_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setitem(sys.modules, "bluediver_backend", _fake_backend([]))
    caplog.set_level(logging.INFO)
    model = BlueDiverModel()
    model.load(CONFIG, _weights(tmp_path))

    steps = model._pilot.steps  # type: ignore[union-attr]
    assert [think for _, _, think in steps] == [True, False, False]
    assert {shape for _, shape, _ in steps} == {(910, 1456, 3)}
    assert steps[1][0] == ["system", "user", "user", "assistant", "tool", "user"]
    assert (model._task, model._messages) == (0, [])
    # The reply is in the log as written, with the time and the memory.
    assert "warm-up step 0" in caplog.text and "<function=click>" in caplog.text
    assert "warm-up done: gpu " in caplog.text


def test_an_engine_that_fails_in_the_warm_up_fails_the_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "bluediver_backend", _fake_backend([], RuntimeError("CUDA out of memory")))
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        BlueDiverModel().load(CONFIG, _weights(tmp_path))


def test_an_unusable_reply_in_the_warm_up_is_logged_and_the_model_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setitem(sys.modules, "bluediver_backend", _fake_backend([], "I would click it."))
    BlueDiverModel().load(CONFIG, _weights(tmp_path))
    assert caplog.text.count("reply not usable") == 3


def test_a_stuck_step_prints_its_stack_and_a_finished_one_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (tmp_path / "stderr").open("w+") as stderr:
        monkeypatch.setattr(bluediver_diagnostics.sys, "__stderr__", stderr)
        with bluediver_diagnostics.stack_when_stuck(0.05):
            time.sleep(0.2)
        assert "test_a_stuck_step_prints_its_stack" in Path(stderr.name).read_text()
        stderr.truncate(0)
        with bluediver_diagnostics.stack_when_stuck(0.05):
            pass
        time.sleep(0.1)
        assert Path(stderr.name).read_text() == ""


def test_the_memory_line_reads_the_container_and_never_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bluediver_diagnostics, "_CGROUP", tmp_path)
    monkeypatch.setitem(sys.modules, "pynvml", None)
    assert "gpu unknown; host unknown" in bluediver_diagnostics.memory_line()
    (tmp_path / "memory.stat").write_text(f"anon {3 * 2**30}\nfile {40 * 2**30}\nshmem {2**30}\n")
    (tmp_path / "memory.max").write_text(f"{320 * 2**30}\n")
    assert "host 4.0 of 320.0 GiB" in bluediver_diagnostics.memory_line()
    (tmp_path / "memory.max").write_text("max\n")
    assert "host 4.0 of no limit" in bluediver_diagnostics.memory_line()


def test_nothing_the_container_runs_downloads_weights() -> None:
    fetchers = ("snapshot_download", "hf_hub_download", "from_pretrained", "git clone")
    for path in MODEL_DIR.glob("bluediver*.py"):
        source = path.read_text()
        for fetcher in fetchers:
            assert fetcher not in source, f"{path.name} mentions {fetcher}"
    assert not (MODEL_DIR / "prepare_weights.py").exists()


# -- the listener's request ----------------------------------------------------------


def test_the_listener_posts_the_utterance_as_a_wav_and_reads_the_text(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class Response(io.BytesIO):
        def __enter__(self) -> Response:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    def urlopen(request: Any, timeout: float) -> Response:
        seen.update(url=request.full_url, headers=dict(request.header_items()), body=request.data, timeout=timeout)
        return Response(json.dumps({"text": "Open the calculator.", "usage": {}}).encode())

    monkeypatch.setattr(bluediver_backend.urllib.request, "urlopen", urlopen)
    samples = (np.arange(1600) % 100).astype(np.int16)
    listener = bluediver_backend.ApiListener("https://speech.example/v1/audio/transcriptions", "gpt-transcribe", "sk-test")
    assert listener.transcribe(samples) == "Open the calculator."

    assert seen["url"] == "https://speech.example/v1/audio/transcriptions"
    assert seen["headers"]["Authorization"] == "Bearer sk-test"
    boundary = seen["headers"]["Content-type"].split("boundary=")[1].encode()
    model_part, file_part = seen["body"].split(b"--" + boundary)[1:3]
    assert b'name="model"\r\n\r\ngpt-transcribe' in model_part
    assert b'name="file"; filename="utterance.wav"' in file_part
    with wave.open(io.BytesIO(file_part.split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n", 1)[0])) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16_000)
        assert np.array_equal(np.frombuffer(wav.readframes(wav.getnframes()), "<i2"), samples)
