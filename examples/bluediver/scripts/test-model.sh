#!/bin/bash
# Check the runtime contract and model logic without installing the GPU stack.
set -euo pipefail
cd "$(dirname "$0")/../model"
tmp="$(mktemp -d)"
trap 'rm -f "$tmp/schema.json" "$tmp/flashcua.json"; rmdir "$tmp"' EXIT
uv run --no-project --isolated --python 3.12 \
  --with reactor-runtime==3.14.1 --with numpy --with pyyaml --with pillow --with pytest \
  bash -ec '
    python -m reactor_runtime.schema --path . --out "$1"
    python -m reactor_runtime.schema --path "$(../scripts/stage-flashcua.sh)" --out "$2"
    python -m pytest -q tests' _ "$tmp/schema.json" "$tmp/flashcua.json"
