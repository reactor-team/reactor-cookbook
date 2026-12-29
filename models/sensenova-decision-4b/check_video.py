"""Run the video path on the real weights, with a recorded clip in place of a camera.

This measures the model step on this machine. The clip has exact timestamps and there is no
Reactor session, so it says nothing about a live stream's delay or its approximate clock.
"""

import argparse
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["SENSENOVA_DECISION_MAX_CTX"] = "2048"

from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from sensenova_decision_4b_images import CLIP_FRAMES, VideoWindow
from sensenova_decision_4b_model import (
    DecisionModel,
    VideoClip,
    VideoEvent,
    VideoInput,
    VideoQuestion,
    video_request,
)

# The limit `set_video_question` and `set_video_event` put on their text.
VIDEO_TEXT_BYTES = 480

ORDER = VideoQuestion(
    "In what order do the parcels enter the picture?",
    (
        ("blue_red_yellow", "Blue, then red, then yellow"),
        ("yellow_red_blue", "Yellow, then red, then blue"),
        ("red_blue_yellow", "Red, then blue, then yellow"),
        ("unclear", "The order can't be seen"),
    ),
)
DIRECTION = VideoQuestion(
    "Which way do the parcels move across the picture?",
    (
        ("left_to_right", "They move from left to right"),
        ("right_to_left", "They move from right to left"),
        ("still", "They don't move"),
    ),
)
RED = VideoEvent("From the moment the red parcel enters on the left until it leaves on the right")
YELLOW = VideoEvent("The yellow parcel enters on the left")
ABSENT = VideoEvent("A person picks a parcel up off the belt")


def read_video(path: Path) -> list[SimpleNamespace]:
    import av

    with av.open(str(path)) as container:
        return [
            SimpleNamespace(data=frame.to_ndarray(format="rgb24"), capture_time_us=round(frame.time * 1_000_000))
            for frame in container.decode(video=0)
        ]


def clips(frames: list, seconds: float) -> list[VideoClip]:
    """Push the frames through a rolling window and return every clip the model would get."""
    window = VideoWindow(seconds, 0)
    found = []
    for count, frame in enumerate(frames, 1):
        window.extend([(frame, "file")], count, frame.capture_time_us / 1_000_000)
        clip = window.take()
        if clip is not None:
            found.append(clip)
    return found


def ask(model: DecisionModel, label: str, clip: VideoClip, query: VideoQuestion | VideoEvent) -> None:
    started = perf_counter()
    result = model.generate(VideoInput(clip=clip, query=query, query_revision=1))
    elapsed = (perf_counter() - started) * 1000
    answer = result.answer
    if isinstance(answer, dict):
        choice = max(answer, key=answer.get)
        text = f"{choice} ({answer[choice]:.3f})"
    else:
        text = (
            f"present {answer.present:.3f}, {answer.start:.2f} to {answer.end:.2f} s, "
            f"predicted IoU {answer.predicted_iou:.2f}"
        )
    print(f"{label:32} {result.frames:2} frames, {result.duration:.2f} s: {text} [{elapsed:.0f} ms]", flush=True)


def most_tokens(model: DecisionModel) -> int:
    """Count tokens for the most text a command accepts, at several camera shapes."""
    # Letters of four bytes each, which the tokenizer splits the most.
    dense = "".join(chr(0x1D400 + index * 7 % 52) for index in range(VIDEO_TEXT_BYTES // 4))
    question = VideoQuestion(
        dense[:40], tuple((dense[at : at + 5], dense[at + 5 : at + 10]) for at in range(40, 120, 10))
    )
    most = 0
    for width, height in ((1280, 720), (640, 480), (480, 640), (512, 512), (1024, 512)):
        frame = np.random.default_rng(0).integers(0, 255, (height, width, 3), dtype=np.uint8)
        frames = [
            SimpleNamespace(data=frame, capture_time_us=index * 30_000_000 // CLIP_FRAMES)
            for index in range(CLIP_FRAMES)
        ]
        clip = clips(frames, 30.0)[-1]
        for query in (question, VideoEvent(dense)):
            for name, encoded in model._predictor.processor.encode(video_request(clip, query)):
                tokens = encoded.inputs["input_ids"].numel()
                print(f"{width}x{height} {name}: {tokens} tokens", flush=True)
                most = max(most, tokens)
    return most


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Folder with the pinned checkpoint.")
    parser.add_argument("--source", type=Path, required=True, help="SenseNova Decision source at the pinned commit.")
    parser.add_argument("--device", default="cuda", choices=("cuda", "mps", "cpu"))
    args = parser.parse_args()

    model = DecisionModel()
    started = perf_counter()
    model.load(args.weights, source_dir=args.source, device=args.device)
    print(f"Loaded in {perf_counter() - started:.1f} s", flush=True)
    print(f"Longest request: {most_tokens(model)} of {os.environ['SENSENOVA_DECISION_MAX_CTX']} tokens", flush=True)

    forward = read_video(args.source / "examples" / "assets" / "conveyor.mp4")
    reverse = [
        SimpleNamespace(data=picture.data, capture_time_us=frame.capture_time_us)
        for frame, picture in zip(forward, reversed(forward))
    ]
    for label, frames, query in (
        ("order", forward, ORDER),
        ("order, clip reversed", reverse, ORDER),
        ("direction", forward, DIRECTION),
        ("direction, clip reversed", reverse, DIRECTION),
        ("red parcel crosses", forward, RED),
        ("person picks up a parcel", forward, ABSENT),
    ):
        ask(model, label, clips(frames, 8.0)[-1], query)
    for clip in clips(forward, 4.0)[::3]:
        ask(model, f"yellow enters, 4 s up to {clip.end_us / 1_000_000:.2f} s", clip, YELLOW)


if __name__ == "__main__":
    main()
