"""Measure a pilot checkpoint before building on it: how fast is one step, and does it click true?

Point it at an OpenAI-compatible server that serves the checkpoint, such as
``vllm serve <checkpoint>``, on a GPU::

    python bench/pilot/measure.py --url http://localhost:8000/v1 --model holo4-35b-a3b

A hosted endpoint works for a rough first look. It tells you whether the
clicks land and how long the replies are; its timings include the network and
other people's load, so they are an upper bound, not the step time of your own
GPU. With the key in ``HAI_API_KEY``, and ``--pause`` to stay under a limit of
10 requests a minute::

    python bench/pilot/measure.py --url https://api.hcompany.ai/v1 --model holo4-35b-a3b \\
        --key-env HAI_API_KEY --steps 10

``--think`` lets the pilot reason before every step, to compare accuracy and
time against answering directly.

It plays the synthetic desktop (one red square on a plain background) through
the same system prompt, tools, and conversation policy the Reactor model
uses, so the numbers are the production prompt's. The server parses the tool
call here; in the Reactor model the same text is parsed by ``parse_call``. For each frame width
it reports, over ``--steps`` steps of one growing conversation:

- the time to the first token, which is the cost of reading the new frame once
  the prefix cache holds the rest;
- the time for the whole reply, and its length in tokens;
- how many clicks landed on the square.

A step is fast enough for BlueDiver at about 350 ms or less.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "model"), str(ROOT / "clients" / "python")]

from computers import SyntheticComputer, to_pixels  # noqa: E402
from bluediver_model import (  # noqa: E402
    SYSTEM_PROMPT,
    TOOLS,
    BlueDiverInput,
    PilotReplyError,
    observation,
    roll,
    to_actions,
)

INSTRUCTION = "Click the red square. After each click it moves; click it again."


def _wire(message: dict[str, Any]) -> dict[str, Any]:
    """A conversation turn as the server takes it: frames as PNG data URLs."""
    if isinstance(message["content"], str):
        return message
    content = []
    for part in message["content"]:
        if part["type"] != "image":
            content.append(part)
            continue
        png = io.BytesIO()
        Image.fromarray(part["image"]).save(png, "PNG")
        url = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
        content.append({"type": "image_url", "image_url": {"url": url}})
    return {"role": message["role"], "content": content}


def complete(
    url: str, model: str, messages: list[dict[str, Any]], max_tokens: int, key: str = "", think: bool = False
) -> tuple[str, dict[str, Any], float, float, int]:
    """Stream one reply; return the tool called, its arguments, seconds to the
    first token, seconds in all, and tokens."""
    body = {
        "model": model,
        "messages": [_wire(message) for message in messages],
        "max_tokens": max_tokens,
        "temperature": 0.8 if think else 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "tools": TOOLS,
        "tool_choice": "required",
        "chat_template_kwargs": {"enable_thinking": think},
    }
    request = urllib.request.Request(
        f"{url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})},
    )
    started = time.perf_counter()
    first = 0.0
    name, arguments, tokens = "", "", 0
    with urllib.request.urlopen(request, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            if event.get("usage"):
                tokens = event["usage"]["completion_tokens"]
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                if not first and (delta.get("content") or delta.get("reasoning") or delta.get("tool_calls")):
                    first = time.perf_counter() - started
                # A step is one action: only the first call is read.
                for call in delta.get("tool_calls") or []:
                    if call.get("index", 0) == 0:
                        name += call.get("function", {}).get("name") or ""
                        arguments += call.get("function", {}).get("arguments") or ""
    try:
        parsed = json.loads(arguments) if arguments else {}
    except ValueError:
        parsed = {}
    return name, parsed, first, time.perf_counter() - started, tokens


def measure(
    url: str,
    model: str,
    width: int,
    steps: int,
    max_frames: int,
    keep_frames: int,
    key: str = "",
    pause: float = 0.0,
    think: bool = False,
) -> dict[str, Any]:
    computer = SyntheticComputer(width=width, height=round(width * 0.625), target=max(48, width // 14))
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": INSTRUCTION},
    ]
    first_ms, total_ms, tokens, hits, rejected = [], [], [], 0, 0
    for step in range(steps):
        if step and pause:
            time.sleep(pause)
        if messages[-1]["role"] == "assistant":
            call = messages[-1]["tool_calls"][0]
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": "Done."})
        messages = roll([*messages, observation(BlueDiverInput(frame=computer.grab()))], max_frames, keep_frames)
        name, arguments, first, total, count = complete(url, model, messages, 1624 if think else 600, key, think)
        first_ms.append(first * 1000)
        total_ms.append(total * 1000)
        tokens.append(count)
        try:
            actions, _ = to_actions(name, arguments)
        except PilotReplyError as error:
            print(f"  step {step}: rejected: {error}", file=sys.stderr)
            rejected += 1
            messages.pop()
            continue
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": f"call_{step}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
                ],
            }
        )
        before = len(computer.hits)
        for action in actions:
            if action["kind"] == "click":
                computer.act(action)
        hits += len(computer.hits) > before
        if len(computer.hits) == before:
            click = next((a for a in actions if a["kind"] == "click"), None)
            where = (to_pixels(click["x"], computer.width), to_pixels(click["y"], computer.height)) if click else name
            print(f"  step {step}: missed; clicked {where}, square at ({computer.left}, {computer.top})", file=sys.stderr)
    # The first step reads the system prompt too; the steady state is the rest.
    steady = slice(1, None) if steps > 1 else slice(None)
    return {
        "width": width,
        "think": think,
        "first_token_ms": round(statistics.median(first_ms[steady])),
        "step_ms": round(statistics.median(total_ms[steady])),
        "step_ms_worst": round(max(total_ms[steady])),
        "reply_tokens": round(statistics.median(tokens)),
        "hits": f"{hits}/{steps}",
        "rejected": rejected,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:8000/v1")
    parser.add_argument("--model", required=True, help="The name the server serves the checkpoint under.")
    parser.add_argument("--widths", type=int, nargs="+", default=[1024, 1280, 1456])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--max-frames", type=int, default=3)
    parser.add_argument("--keep-frames", type=int, default=1)
    parser.add_argument("--key-env", help="The environment variable that holds the server's API key, if it needs one.")
    parser.add_argument("--pause", type=float, default=0.0, help="Seconds to wait between steps, for a rate limit.")
    parser.add_argument("--think", action="store_true", help="Let the pilot reason before every step.")
    args = parser.parse_args()
    key = os.environ.get(args.key_env, "") if args.key_env else ""
    if args.key_env and not key:
        parser.error(f"${args.key_env} is not set")
    for width in args.widths:
        print(
            json.dumps(
                measure(
                    args.url, args.model, width, args.steps, args.max_frames, args.keep_frames, key, args.pause, args.think
                )
            )
        )


if __name__ == "__main__":
    main()
