from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from reactor_runtime import ApplicationError, StepOutcome

from pi05_libero import Pi05Libero
from pi05_libero_model import Pi05LiberoInput, Pi05LiberoResult
from pi05_libero_types import Pi05LiberoState
from upstream_backend import INFERENCE_TIMEOUT_SECONDS, Pi05LiberoBackend


class Camera:
    def __init__(self, image):
        self.frames = [SimpleNamespace(data=image)] if image is not None else []

    def try_read(self, _count):
        frames, self.frames = self.frames, []
        return frames


def make_app(*, prompt="pick up the block", proprioception=None, wrist=True):
    app = Pi05Libero()
    app.state = Pi05LiberoState(
        prompt=prompt,
        proprioception=[0.0] * 8 if proprioception is None else proprioception,
    )
    image = np.zeros((224, 224, 3), dtype=np.uint8)
    app.media = SimpleNamespace(
        agentview=Camera(image), wrist=Camera(image if wrist else None)
    )
    return app


@pytest.mark.asyncio
async def test_step_returns_only_the_current_observation_and_action():
    app = make_app()
    actions = np.arange(70, dtype=np.float32).reshape((10, 7))
    model_inputs = []

    def generate(input):
        model_inputs.append(input)
        return Pi05LiberoResult(actions)

    app._engine = SimpleNamespace(generate=generate)
    app.send = AsyncMock()
    input = await app.process_input()
    result = app.generate(input)
    await app.process_output(StepOutcome(result=result))
    assert model_inputs[0] is input
    assert input.prompt == "pick up the block"
    assert input.proprioception.shape == (8,)
    assert input.proprioception.dtype == np.float32
    assert input.agentview.shape == input.wrist.shape == (224, 224, 3)
    assert app.send.await_args.args[0].action == actions.tolist()
    with pytest.raises(ApplicationError, match="non-empty prompt"):
        await app.process_input()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"prompt": " "}, "non-empty prompt"),
        ({"proprioception": [np.inf] * 8}, "finite proprioception"),
        ({"wrist": False}, "wrist frame"),
    ],
)
async def test_incomplete_observation_is_refused_without_stale_inputs(options, message):
    app = make_app(**options)
    with pytest.raises(ApplicationError, match=message):
        await app.process_input()
    app.state.prompt = "pick up the block"
    app.state.proprioception = [0.0] * 8
    with pytest.raises(ApplicationError, match="agentview frame"):
        await app.process_input()


@pytest.mark.asyncio
async def test_model_error_sends_no_action():
    app = make_app()
    app.send = AsyncMock()
    with pytest.raises(RuntimeError, match="model failed"):
        await app.process_output(StepOutcome(error=RuntimeError("model failed")))
    app.send.assert_not_awaited()


def test_backend_preserves_observation_and_checks_response(monkeypatch):
    backend = Pi05LiberoBackend.__new__(Pi05LiberoBackend)
    timeouts = []
    backend._channel = SimpleNamespace(settimeout=timeouts.append)
    actions = np.zeros((10, 7), dtype=np.float32)

    def check_sent(_channel, payload):
        with np.load(BytesIO(payload), allow_pickle=False) as obs:
            assert obs["prompt"].item() == "pick up the block"
            assert obs["proprioception"].shape == (8,)
            assert obs["agentview"].mean() == 1
            assert obs["wrist"].mean() == 2

    def encode_actions(_channel):
        buffer = BytesIO()
        np.save(buffer, actions, allow_pickle=False)
        return buffer.getvalue()

    monkeypatch.setattr("upstream_backend.send", check_sent)
    monkeypatch.setattr("upstream_backend.receive", encode_actions)
    closed = []
    monkeypatch.setattr(backend, "close", lambda: closed.append(True))
    image = np.ones((224, 224, 3), dtype=np.uint8)
    input = Pi05LiberoInput("pick up the block", np.zeros(8), image, 2 * image)
    np.testing.assert_array_equal(backend.generate(input), actions)
    assert timeouts == [INFERENCE_TIMEOUT_SECONDS]
    actions[0, 0] = np.nan
    with pytest.raises(ValueError, match="invalid LIBERO action chunk"):
        backend.generate(input)
    assert closed == [True]
