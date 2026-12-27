"""Measure BlueDiver in a real browser: how long from a target appearing to the click on it?

Two pages from ``pages.html``, timed by the page itself, in a browser window of
its own that needs no desktop permission:

- ``grid``: one square of a grid is lit; clicking it lights another. The score
  is the hits in 20 seconds, counted from the first.
- ``aim``: 30 targets, one after the other.

The time covers the whole loop: drawing the target, encoding and sending the
screen, the pilot, the action coming back, and the click::

    export REACTOR_API_KEY=... BLUEDIVER_MODEL=your-org/bluediver-flashcua
    uv run --extra browser --project clients/python python bench/browser/run.py --page grid --repeat 3
    ... run.py --page aim --record frames --channel chrome
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "clients" / "python"))

from browser import BrowserComputer  # noqa: E402
from bluediver_client import BlueDiverClient  # noqa: E402

ASK = {
    "grid": "Click the lit blue square. Each time you click it another one lights up: keep clicking, without a word about it, until the title says Time.",
    "aim": "Click the red and white target. Each time you hit it a new one appears: keep going, without a word about it, until the title says Finished.",
}


def summarize(result: dict[str, Any]) -> dict[str, Any]:
    """The numbers of one run. The first hit is left out: it includes reading the instruction."""
    waits = sorted(hit["at"] - hit["shown"] for hit in result["hits"][1:])
    if not waits:
        return {"hits": len(result["hits"]), "misses": result["misses"]}
    return {
        "hits": len(result["hits"]), "misses": result["misses"],
        "median_ms": round(statistics.median(waits)), "mean_ms": round(statistics.mean(waits)),
        "p90_ms": round(waits[math.ceil(len(waits) * 0.9) - 1]), "worst_ms": round(waits[-1]),
    }


async def trial(args: argparse.Namespace, number: int) -> dict[str, Any]:
    url = (ROOT / "bench/browser/pages.html").as_uri() + f"?page={args.page}&seed={number + 1}"
    record = args.record / f"{args.page}-{number + 1}" if args.record else None
    computer = await asyncio.to_thread(
        BrowserComputer, url, headless=args.headless, record=record, channel=args.channel)
    said: list[tuple[float, str, Any]] = []
    try:
        async with BlueDiverClient(
            computer, model=args.model, local=args.local, fps=args.fps,
            show=lambda kind, data: said.append((time.monotonic(), kind, data)),
        ) as client:
            began = time.monotonic()
            task = asyncio.create_task(client.run(ASK[args.page], timeout_s=args.timeout))
            while not task.done() and not await asyncio.to_thread(computer.evaluate, "window.result.ended"):
                await asyncio.sleep(0.1)
            if not task.done():
                try:
                    await client.reactor.send_command("stop", {})
                except Exception:  # noqa: BLE001 - it ended by itself between the check and the command
                    pass
            await task
        result = await asyncio.to_thread(computer.evaluate, "window.result")
        summary = {"page": args.page, "seed": number + 1, **summarize(result), "chunks": len(client.handled)}
        if record is not None:
            (record / "run.json").write_text(json.dumps(
                {"summary": summary, "began": began, "result": result, "actions": computer.actions, "said": said}, default=str))
        return summary
    finally:
        await asyncio.to_thread(computer.close)


async def run(args: argparse.Namespace) -> None:
    for number in range(args.repeat):
        print(json.dumps(await trial(args, number)), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="The deployment as owner/name, or a short name from $BLUEDIVER_MODELS.")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--page", choices=tuple(ASK), default="grid")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--record", type=Path, help="Keep every picture of the page in this folder.")
    parser.add_argument("--channel", help="An installed browser to use, such as chrome.")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
