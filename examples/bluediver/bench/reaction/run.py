"""Measure BlueDiver end to end: how long from a change on the screen to the click that answers it?

Runs the real loop (client, session, model) on the synthetic desktop, whose red
square jumps each time it is clicked. The time from one jump to the next hit is
a whole closed-loop step: the frame reaching the model, the settle wait, the
pilot's reply, the action coming back, and the click.

    export REACTOR_API_KEY=... BLUEDIVER_MODEL=your-org/bluediver-flashcua
    python bench/reaction/run.py --hits 30
    python bench/reaction/run.py --local --hits 30     # against `reactor run`
"""

from __future__ import annotations

import argparse
import asyncio
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "clients" / "python"))

from computers import SyntheticComputer  # noqa: E402
from bluediver_client import BlueDiverClient  # noqa: E402

INSTRUCTION = "Click the red square. Every time you click it, it moves: keep clicking it until told to stop."


async def run(args: argparse.Namespace) -> None:
    computer = SyntheticComputer()

    def show(kind: str, data: dict[str, Any]) -> None:
        if kind == "task_status":
            print(f"task {data.get('state')}: {data.get('detail')}")

    async with BlueDiverClient(computer, model=args.model, local=args.local, show=show, fps=args.fps) as client:
        started = time.monotonic()
        task = asyncio.create_task(client.run(INSTRUCTION, timeout_s=args.timeout))
        while len(computer.hits) < args.hits and not task.done():
            await asyncio.sleep(0.05)
        if not task.done():
            try:
                await client.reactor.send_command("stop", {})
            except Exception:  # noqa: BLE001 - it ended by itself between the check and the command
                pass
        await task
    reactions = [(hit - shown) * 1000 for shown, hit in computer.hits[1:]]
    if len(computer.hits) < args.hits:
        raise SystemExit(f"only {len(computer.hits)} of {args.hits} hits")
    reactions.sort()
    print(f"hits: {len(computer.hits)} in {len(client.handled)} chunks")
    print(f"instruction to first hit: {(computer.hits[0][1] - started) * 1000:.0f} ms")
    print(
        f"change to click: median {statistics.median(reactions):.0f} ms, "
        f"p90 {reactions[math.ceil(len(reactions) * 0.9) - 1]:.0f} ms, worst {reactions[-1]:.0f} ms"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="The deployment as owner/name, or a short name from $BLUEDIVER_MODELS.")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--hits", type=int, default=30)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()
    if args.hits < 2:
        parser.error("--hits must be at least 2: the first hit includes reading the instruction")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
