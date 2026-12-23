import asyncio
import json

import numpy as np
from reactor_sdk import time_micros

from reactor_robotics.session import ReactorSession

TRACKS = ("head", "left_wrist", "right_wrist")
FPS = 25


def state_json(rows, times):
    rows = np.asarray(rows, dtype=np.float64)
    return json.dumps(
        {
            "left": {"ee_pose": rows[:, 0:7].tolist(), "grip": rows[:, 7].tolist()},
            "right": {"ee_pose": rows[:, 8:15].tolist(), "grip": rows[:, 15].tolist()},
            "time_us": times,
        }
    )


def chunk(reply):
    rows = np.concatenate(
        [
            np.asarray(reply["left_poses"], dtype=np.float64),
            np.asarray(reply["left_grips"], dtype=np.float64)[:, None],
            np.asarray(reply["right_poses"], dtype=np.float64),
            np.asarray(reply["right_grips"], dtype=np.float64)[:, None],
        ],
        axis=1,
    )
    assert rows.shape == (32, 16) and np.isfinite(rows).all()
    assert int(reply["execute_rows"]) == 16 and len(reply["timestamps"]) == 32
    return rows


async def observe(session, row, rows, times):
    # One observation: three frames and one state row, stamped with one clock reading.
    now = time_micros()
    shade = 20 * (len(times) % 5)
    session.set_frames(
        {
            name: np.full((240, 320, 3), 40 + 60 * i + shade, dtype=np.uint8)
            for i, name in enumerate(TRACKS)
        },
        capture_time_us=now,
    )
    rows.append(row)
    times.append(now)
    await asyncio.sleep(1 / FPS)  # one observation per control tick


async def next_chunk(session, timeout_s=90):
    # Wait for a chunk. A failed prediction raises with its code and reason; a timeout
    # raises with what the session still needs, such as a camera whose frame was lost.
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while loop.time() < deadline:
        for failed in session.drain("prediction_failed"):
            raise RuntimeError(
                f"prediction_failed {failed['code']}: {failed['reason']}"
            )
        chunks = session.drain("action_prediction")
        if chunks:
            return chunks[0]
        await asyncio.sleep(0.05)
    status = await session.send("get_status")
    waiting = ((status or {}).get("data") or {}).get("waiting_for")
    raise TimeoutError(
        f"no action_prediction in {timeout_s} s, waiting_for: {waiting!r}"
    )


async def main():
    # BR1 pairs every state row with its own frames, so send each observation once.
    session = ReactorSession(
        "reactor/bagel-robotics-1", fps=FPS, frame_size=(240, 320), repeat_frames=False
    )
    try:
        await session.connect(
            TRACKS, subscribe=("action_prediction", "prediction_failed")
        )
        await session.send("set_task", {"task": "Stack the bowls"})
        await session.send("set_seed", {"seed": 1})

        anchor = [0.4, 0.2, 0.3, 1, 0, 0, 0, 0.2, 0.4, -0.2, 0.3, 1, 0, 0, 0, 0.2]
        rows, times = [], []
        await observe(session, anchor, rows, times)
        await session.send(
            "set_robot_state_json", {"robot_state_json": state_json(rows, times)}
        )
        first = await next_chunk(session)
        assert first["step"] == 0
        targets = chunk(first)

        # Synthetic stand-in for execution: report each executed target as measured.
        rows, times = [], []
        for row in targets[: int(first["execute_rows"])]:
            await observe(session, row.tolist(), rows, times)
        await session.send(
            "set_robot_state_json", {"robot_state_json": state_json(rows, times)}
        )
        await session.send("set_executed_step", {"executed_step": int(first["step"])})
        second = await next_chunk(session)
        assert second["step"] == 1
        chunk(second)
        print(
            "steps:", int(first["step"]), int(second["step"]), "rows: 32, execute: 16"
        )
    finally:
        await session.close()


asyncio.run(main())
