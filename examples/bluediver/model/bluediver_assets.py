"""Configuration and the weights folder for BlueDiver.

The model half reads ``bluediver.yaml`` through :func:`read_config` and checks
the pilot's checkpoint in the weights folder with :func:`check_weights`.
Nothing here downloads: the weight set is the pilot's public Hugging Face
repository at a pinned commit, which Reactor fetches before the model starts.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

_REVISION = re.compile(r"[0-9a-f]{40}")

# What the pilot's folder must hold besides the weight shards its index names.
PILOT_FILES = (
    "config.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
)


@dataclass(frozen=True)
class HubFiles:
    """Describe one Hugging Face repository pinned to an immutable commit.

    Attributes:
        repo_id: The repository id, ``<org>/<name>``.
        revision: The full commit hash of the files.
    """

    repo_id: str
    revision: str

    @property
    def reference(self) -> str:
        """The weight set as ``reactor.yaml`` and ``reactor deploy --weights`` name it."""
        return f"hf://{self.repo_id}@{self.revision}"


DEFAULT_PILOT = HubFiles("Hcompany/Holo4-35B-A3B-FP8", "dbbd4137f404b7eb2be6b61621c6cfa2ab6c26cd")


@dataclass(frozen=True)
class ListenerConfig:
    """Describe the hosted speech-to-text service the listener calls.

    Attributes:
        url: The transcription endpoint, in the shape of OpenAI's
            ``/v1/audio/transcriptions``.
        model: The model the service is asked for.
        key_env: The environment variable that holds the service's API key.
            Speech is off when it is unset.
        mode: ``live`` transcribes while the user speaks, over one connection
            held for the session. ``one_shot`` sends each finished utterance
            in one request, which is also what ``live`` falls back to.
        live_url: The service's realtime endpoint, a WebSocket.
        live_model: The model that transcribes as speech arrives.
        final: With ``live``, whose words are acted on: ``one_shot`` sends
            the utterance to the one-shot model too, which hears better, and
            ``live`` takes the live model's own final text, which is a little
            sooner and saves the second request.
        live_delay: How long that model waits before it writes text; the
            least gives the earliest partial words.
        live_keywords: Words the service is told to expect, separated by
            commas: the short ones that are acted on by themselves.
    """

    url: str = "https://api.openai.com/v1/audio/transcriptions"
    model: str = "gpt-transcribe"
    key_env: str = "OPENAI_API_KEY"
    mode: str = "live"
    final: str = "one_shot"
    live_url: str = "wss://api.openai.com/v1/realtime?intent=transcription"
    live_model: str = "gpt-live-transcribe"
    live_delay: str = "minimal"
    live_keywords: str = "stop, cancel, yes, no"

    def __post_init__(self) -> None:
        if self.mode not in ("live", "one_shot"):
            raise ValueError(f"listener.mode must be live or one_shot, got {self.mode!r}")
        if self.final not in ("live", "one_shot"):
            raise ValueError(f"listener.final must be live or one_shot, got {self.final!r}")


@dataclass(frozen=True)
class BlueDiverConfig:
    """Describe which checkpoint to serve and how the pilot and the listener run.

    Attributes:
        pilot: The vision-language checkpoint that chooses actions. The
            weights folder is this repository's tree.
        listener: The hosted speech-to-text service.
        end_silence_s: Seconds of quiet after speech that end an utterance.
        commit_silence_s: With the live listener, seconds of quiet after
            which the service is asked for the final text of what was said so
            far. Shorter than ``end_silence_s``, so the text is there by the
            time the utterance is taken to have ended.
        stop_silence_s: With the live listener, seconds of quiet after which
            a word that needs no more words, such as "stop", is acted on.
        speech_threshold: RMS level, of full scale, above which audio is speech.
        max_frames: Most screenshots the pilot's conversation holds.
        keep_frames: Screenshots kept when the conversation is rolled.
        max_turns: Most messages the conversation holds besides the system
            prompt and the task.
        max_reply_tokens: Most tokens in a reply that acts directly; it bounds
            the text one step can type.
        max_think_tokens: Most extra tokens in a reply that reasons first.
        max_context_tokens: The pilot's context length.
        gpu_memory_fraction: Share of the GPU's memory the pilot's engine reserves.
    """

    pilot: HubFiles = DEFAULT_PILOT
    listener: ListenerConfig = ListenerConfig()
    end_silence_s: float = 0.6
    commit_silence_s: float = 0.2
    stop_silence_s: float = 0.15
    speech_threshold: float = 0.01
    max_frames: int = 3
    keep_frames: int = 1
    max_turns: int = 120
    max_reply_tokens: int = 600
    max_think_tokens: int = 1024
    max_context_tokens: int = 65_536
    gpu_memory_fraction: float = 0.9

    def __post_init__(self) -> None:
        if not _REVISION.fullmatch(self.pilot.revision):
            raise ValueError(f"pilot.revision must be a full 40-character commit, got {self.pilot.revision!r}")
        if not 1 <= self.keep_frames <= self.max_frames:
            raise ValueError("keep_frames must be at least 1 and at most max_frames")
        if self.max_turns < 8:
            raise ValueError("max_turns must be at least 8")
        if not 0 < self.stop_silence_s <= self.commit_silence_s <= self.end_silence_s:
            raise ValueError("stop_silence_s, commit_silence_s and end_silence_s must rise in that order")


def read_config(config_path: Path | None) -> BlueDiverConfig:
    """Read ``bluediver.yaml``; a missing path or key keeps the default."""
    if config_path is None:
        return BlueDiverConfig()
    raw = yaml.safe_load(Path(config_path).read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{config_path} must hold a mapping")
    values: dict[str, object] = {}
    if "pilot" in raw:
        values["pilot"] = HubFiles(repo_id=str(raw["pilot"]["repo_id"]), revision=str(raw["pilot"]["revision"]))
    if "listener" in raw:
        values["listener"] = ListenerConfig(**{key: str(value) for key, value in raw["listener"].items()})
    for name in ("max_frames", "keep_frames", "max_turns", "max_reply_tokens", "max_think_tokens", "max_context_tokens"):
        if name in raw:
            values[name] = int(raw[name])
    for name in ("end_silence_s", "commit_silence_s", "stop_silence_s", "speech_threshold", "gpu_memory_fraction"):
        if name in raw:
            values[name] = float(raw[name])
    return BlueDiverConfig(**values)  # type: ignore[arg-type]


def check_weights(config: BlueDiverConfig, weights_root: Path) -> Path:
    """Check the pilot's checkpoint in the weights folder, or name what is missing.

    Returns:
        The folder the pilot loads from: the weights folder itself.

    Raises:
        FileNotFoundError: A file ``load()`` reads is absent. The message names
            the path and the weight set that supplies it.
    """
    root = Path(weights_root)
    for name in PILOT_FILES:
        _require(root / name, config)
    index = json.loads((root / "model.safetensors.index.json").read_text())
    for shard in sorted(set(index["weight_map"].values())):
        _require(root / shard, config)
    return root


def _require(path: Path, config: BlueDiverConfig) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing weights file {path}. Run or deploy with `--weights {config.pilot.reference}`."
        )
