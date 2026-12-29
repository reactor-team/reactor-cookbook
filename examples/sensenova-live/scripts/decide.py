"""Answer pictures from standard input with the pinned weights, offline, one at a time.

`model-probe.mjs` starts this. Python needs the packages in the model package's `requirements.txt`.
Each request is a line of JSON with `task`, `width` and `height`, then that many RGB bytes. Each answer is a line of JSON. The first line out
says that the weights are loaded. It uses the model package's own prompts and picture sizes, but
there is no Reactor session, so the times are for this machine only.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

APP = Path(__file__).resolve().parents[1]
# From SHA256SUMS in sensenova/SenseNova-Decision-4B@66d5fc1631f7adc3f51c59b71c2ad3a494bfcf77.
SHA256 = "b51c62081f01ef4877d39c31ca60aa1b8573e80d4609220255e264263dd42b73"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Folder with the pinned checkpoint.")
    parser.add_argument("--source", type=Path, required=True, help="SenseNova Decision source at commit 6320962.")
    parser.add_argument("--package", type=Path, default=APP.parents[1] / "models" / "sensenova-decision-4b")
    parser.add_argument("--device", default="mps", choices=("cuda", "mps", "cpu"))
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    os.environ["SENSENOVA_DECISION_MAX_CTX"] = "2048"
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.package))
    from sensenova_decision_4b_model import DecisionInput, DecisionModel

    with (args.weights / "model.safetensors").open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != SHA256:
            parser.error("model.safetensors isn't the pinned file")
    answers = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)  # Anything a library prints must not land among the answers.
    model = DecisionModel()
    model.load(args.weights, source_dir=args.source, device=args.device)
    print(json.dumps({"ready": True, "device": args.device}), file=answers, flush=True)

    while line := sys.stdin.buffer.readline():
        request = json.loads(line)
        width, height = request["width"], request["height"]
        frame = np.frombuffer(sys.stdin.buffer.read(width * height * 3), np.uint8).reshape(height, width, 3)
        started = perf_counter()
        result = model.generate(DecisionInput(frame=frame, task=request["task"]))
        print(json.dumps({"choice": result.choice, "probability": result.probability,
                          "elapsed_ms": round((perf_counter() - started) * 1000)}), file=answers, flush=True)


if __name__ == "__main__":
    main()
