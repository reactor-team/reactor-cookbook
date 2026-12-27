#!/bin/bash
# Put together a workspace that serves BlueDiver with Holo4, and print its
# path. Nothing is built, uploaded or deployed.
set -euo pipefail
cd "$(dirname "$0")/../model"
project=${1:-bluediver-holo4}
segment='[a-z]([._-]?[a-z0-9]+)*'
if [[ ! "$project" =~ ^($segment/)?$segment$ ]]; then
  echo "Use a Reactor project name or owner/name." >&2
  exit 2
fi
stage=$(mktemp -d)
cp .dockerignore bluediver.py bluediver_assets.py bluediver_backend.py bluediver_diagnostics.py \
  bluediver_model.py bluediver_types.py bluediver.yaml pyproject.toml "$stage/"
awk -v project="$project" '/^  name: / { $0 = "  name: " project } { print }' reactor.yaml > "$stage/reactor.yaml"
printf '%s\n' "$stage"
