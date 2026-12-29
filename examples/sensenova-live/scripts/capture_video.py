"""Ask the model the page's four video questions again, on the same two clips.

It runs offline on the real weights, through the model package's own rolling window, and writes
one JSON line per question in the format of public/video/results.jsonl. Times are for this
machine only. Compare the new file with the old one before you replace it.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

APP = Path(__file__).resolve().parents[1]
VIDEO = APP / "public" / "video"
# From SHA256SUMS in sensenova/SenseNova-Decision-4B@66d5fc1631f7adc3f51c59b71c2ad3a494bfcf77.
SHA256 = {
    "model.safetensors": "b51c62081f01ef4877d39c31ca60aa1b8573e80d4609220255e264263dd42b73",
    "native/tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
}
FORWARD, REVERSE = "robot-right-alert.mp4", "robot-reversed-alert.mp4"
DIRECTION = (
    "Which direction does the blue robot move across the picture?",
    (
        ("left_to_right", "The robot moves from left to right"),
        ("right_to_left", "The robot moves from right to left"),
        ("still", "The robot stays still"),
        ("unclear", "The motion is unclear"),
    ),
)


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Folder with the pinned checkpoint.")
    parser.add_argument("--source", type=Path, required=True, help="SenseNova Decision source at commit 6320962.")
    parser.add_argument("--package", type=Path, default=APP.parents[1] / "models" / "sensenova-decision-4b",
                        help="The model package. The default is its place in a cookbook checkout.")
    parser.add_argument("--device", default="mps", choices=("cuda", "mps", "cpu"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists. Choose a new file.")
    if not (args.package / "check_video.py").is_file():
        parser.error(f"No model package in {args.package}. Set --package to models/sensenova-decision-4b in a cookbook checkout.")
    for name, expected in SHA256.items():
        if not (args.weights / name).is_file():
            parser.error(f"Missing {args.weights / name}")
        if digest(args.weights / name) != expected:
            parser.error(f"{name} isn't the pinned file")

    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    sys.path.insert(0, str(args.package))
    # check_video turns the Hugging Face hub off and sets the package's context limit on import.
    from check_video import clips, read_video
    from sensenova_decision_4b_model import DecisionModel, VideoEvent, VideoInput, VideoQuestion

    model = DecisionModel()
    model.load(args.weights, source_dir=args.source, device=args.device)
    question = VideoQuestion(*DIRECTION)
    with args.out.open("x") as out:
        for name, file, query in (
            ("forward_direction", FORWARD, question),
            ("reverse_direction", REVERSE, question),
            ("red_light", FORWARD, VideoEvent("The small circular status light in the upper right is red")),
            ("absent_person", FORWARD, VideoEvent("A person enters the scene")),
        ):
            clip = clips(read_video(VIDEO / file), 8.0)[-1]
            started = perf_counter()
            result = model.generate(VideoInput(clip=clip, query=query, query_revision=1))
            elapsed = round((perf_counter() - started) * 1000)
            line = json.dumps({
                "name": name, "clip_sha256": digest(VIDEO / file), "question": asdict(query),
                "result": asdict(result), "elapsed_ms": elapsed,
            }, ensure_ascii=False)
            out.write(line + "\n")
            print(line, flush=True)


if __name__ == "__main__":
    main()
