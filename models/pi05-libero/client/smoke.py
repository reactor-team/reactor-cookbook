# /// script
# requires-python = ">=3.10,<3.15"
# dependencies = ["numpy>=1.26,<3", "reactor-sdk==1.14.0"]
# ///
"""Request one Pi0.5 LIBERO action chunk using synthetic observations."""

from __future__ import annotations

import argparse
import asyncio
import os

import numpy as np
from reactor_sdk import Reactor

CAMERAS = ("agentview", "wrist")
ACTION_SHAPE = (10, 7)


async def predict(
    reactor: Reactor,
    agentview: np.ndarray,
    wrist: np.ndarray,
    proprioception: list[float],
    prompt: str,
    timeout: float,
) -> np.ndarray:
    """Open a session and return the single action chunk produced by one step."""
    loop = asyncio.get_running_loop()
    prediction: asyncio.Future = loop.create_future()

    def receive(data: dict) -> None:
        if not prediction.done():
            prediction.set_result(data)

    @reactor.on_message
    def on_message(message: dict) -> None:
        if message.get("type") == "action_prediction":
            loop.call_soon_threadsafe(receive, message["data"])

    async with reactor:
        await asyncio.wait_for(reactor.connect(), timeout=timeout)
        for name in CAMERAS:
            await reactor.publish_track(name)

        result = await reactor.step(
            state={"prompt": prompt, "proprioception": proprioception},
            media={"agentview": [agentview], "wrist": [wrist]},
        )
        if result.error is not None:
            raise RuntimeError(f"Pi0.5 inference failed: {result.error}")

        data = await asyncio.wait_for(prediction, timeout=timeout)
        actions = np.asarray(data["action"], dtype=np.float32)
        if actions.shape != ACTION_SHAPE or not np.isfinite(actions).all():
            raise RuntimeError(
                f"Expected a finite action array of shape {ACTION_SHAPE}, got {actions.shape}"
            )
        return actions


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", help="Hosted model in owner/name form; omit for local serving"
    )
    parser.add_argument(
        "--url", help="Override the local runtime URL or the hosted API URL"
    )
    parser.add_argument("--timeout", type=float, default=180, help="Timeout in seconds")
    args = parser.parse_args()

    local = args.model is None
    api_key = None
    if not local:
        owner, separator, name = args.model.partition("/")
        if not separator or not owner or not name or "/" in name:
            parser.error("--model must use owner/name")
        api_key = os.environ.get("REACTOR_API_KEY")
        if not api_key:
            parser.error("set REACTOR_API_KEY for a hosted model")
    if not np.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a finite positive number")

    default_url = "http://localhost:8080" if local else "https://api.reactor.inc"
    reactor = Reactor(
        args.model or "pi05-libero",
        local=local,
        api_key=api_key,
        api_url=args.url or default_url,
        generation="stepped",
        step_timeout=args.timeout,
    )

    # Two 192×192 RGB frames fit in one 256 KiB data-channel message.
    rng = np.random.default_rng(7)
    agentview, wrist = rng.integers(0, 256, size=(2, 192, 192, 3), dtype=np.uint8)
    actions = await predict(
        reactor,
        agentview,
        wrist,
        [0.0] * 8,
        "put the black bowl on the plate",
        args.timeout,
    )
    print(f"action_prediction: {actions.shape}")
    print(f"first row: {actions[0].tolist()}")


if __name__ == "__main__":
    asyncio.run(main())
