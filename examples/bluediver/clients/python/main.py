"""Run one BlueDiver task from the command line.

    python main.py "Click the red square"                      # synthetic desktop, hosted model
    python main.py --local "Click the red square"              # a runtime from `reactor run`
    python main.py --computer browser --url https://example.com "Open the link"
    python main.py --computer desktop "Open the calculator"    # this machine's own desktop
    python main.py --computer desktop --voice                  # speak the instruction

The synthetic desktop needs no permissions and touches nothing, so it checks
the loop, not the model's skill at real applications.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import secrets
import select
import sys
from typing import Any

from bluediver_client import MODEL_ENV, MODELS_ENV, BlueDiverClient, deny


async def ask(chunk: dict[str, Any]) -> bool:
    """Ask on the terminal whether a chunk may run."""
    if not sys.stdin.isatty():
        return False
    # Leave no blocking input thread behind when speech or Stop wins.
    # A late response to a cancelled question cannot approve a later one.
    code = secrets.token_hex(3)
    print(f"Run {chunk['actions']}? Type {code} to allow, or Enter to deny: ", end="", flush=True)
    if sys.platform == "win32":
        import msvcrt

        answer = ""
        while True:
            while not msvcrt.kbhit():
                await asyncio.sleep(0.05)
            key = msvcrt.getwche()
            if key in ("\r", "\n"):
                print()
                break
            answer = answer[:-1] if key == "\b" else answer + key
    else:
        while not select.select([sys.stdin], [], [], 0)[0]:
            await asyncio.sleep(0.05)
        answer = sys.stdin.readline()
    return answer.strip() == code


async def allow(chunk: dict[str, Any]) -> bool:
    """Run every chunk without asking. For a machine with nothing to lose."""
    return True


async def run(args: argparse.Namespace) -> None:
    if args.computer == "desktop":
        from computers import LocalComputer

        computer: Any = LocalComputer()
    elif args.computer == "browser":
        from browser import BrowserComputer

        # Starting a browser takes a second or two, and it has a loop of its own.
        computer = await asyncio.to_thread(BrowserComputer, args.url, channel=args.channel)
    else:
        from computers import SyntheticComputer

        computer = SyntheticComputer()
    microphone = None
    if args.voice:
        from computers import SoundDeviceMicrophone

        microphone = SoundDeviceMicrophone()
    confirm = {"ask": ask, "yes": allow, "no": deny}[args.confirm]
    async with BlueDiverClient(
        computer, model=args.model, local=args.local, microphone=microphone, confirm=confirm, fps=args.fps
    ) as client:
        status = await client.run(args.instruction, timeout_s=args.timeout)
    print(f"task {status.get('task')} {status.get('state')}: {status.get('detail')}")
    print(f"{len(client.handled)} chunks: {[outcome for _, outcome in client.handled]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("instruction", nargs="?", help="What to do. Omit with --voice to speak it.")
    parser.add_argument("--computer", choices=("synthetic", "browser", "desktop"), default="synthetic")
    parser.add_argument("--url", default="about:blank", help="The page to start from, with --computer browser.")
    parser.add_argument("--channel", help="An installed browser to use for --computer browser, such as chrome.")
    parser.add_argument("--model", help=f"The deployment as owner/name, or a short name from ${MODELS_ENV}. Defaults to its first, or ${MODEL_ENV}.")
    parser.add_argument("--local", action="store_true", help="Connect to `reactor run` on this machine.")
    parser.add_argument("--voice", action="store_true", help="Publish the microphone.")
    parser.add_argument("--confirm", choices=("ask", "yes", "no"), default="ask")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()
    if args.instruction is None and not args.voice:
        parser.error("give an instruction, or --voice to speak one")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
