#!/usr/bin/env bash
# Serve this folder on one machine as one instance does: a model server, and a
# session runtime for each session, each its own process. `reactor run` starts
# one container and no model server, so it cannot run this folder.
#
#   ./serve_local.sh [weights folder]      (default ./weights)
#
# Run it in a Python environment with requirements.txt and the Reactor Runtime
# release reactor.yaml pins. Session runtime i listens on port 8080+i, and
# serves slot i, row i of the batch. Ctrl-C stops every process.
set -euo pipefail
cd "$(dirname "$0")"
WEIGHTS=$(realpath "${1:-weights}")
SESSIONS=$(python -c 'import yaml; print(yaml.safe_load(open("reactor.yaml"))["runtime"]["model_server"]["max_batch"])')
BASE_PORT=${BASE_PORT:-8080}
RUN=$(mktemp -d /dev/shm/waypoint-batched.XXXXXX)

export REACTOR_WEIGHTS_PATH=$WEIGHTS
export REACTOR_MODEL_SERVER_SOCKET=$RUN/model-server.sock

pids=()
stop() {
  kill "${pids[@]}" 2>/dev/null || true
  wait 2>/dev/null || true
  rm -rf "$RUN"
}
trap stop EXIT INT TERM

for ((i = 0; i < SESSIONS; i++)); do mkdir -p "$RUN/$i"; done
REACTOR_MAX_SESSIONS=$SESSIONS REACTOR_SHM_SLOT_DIR="$RUN/{slot}" python -m reactor_runtime.model_server &
pids+=($!)
for ((i = 0; i < SESSIONS; i++)); do
  PORT=$((BASE_PORT + i)) REACTOR_SESSION_SLOT=$i REACTOR_SHM_DIR="$RUN/$i" python -m reactor_runtime.serve &
  pids+=($!)
  echo "session $i: port $((BASE_PORT + i))"
done

wait -n "${pids[@]}"
echo "a process exited; stopping the others"
