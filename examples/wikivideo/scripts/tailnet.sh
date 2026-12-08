#!/bin/sh
# Serve the production build to your own devices over Tailscale (tailnet only,
# not the public internet): https://<machine>.<tailnet>.ts.net:8450
# Usage: npm run tailnet   |   npm run tailnet:stop
set -e
TS=$(command -v tailscale || echo /Applications/Tailscale.app/Contents/MacOS/Tailscale)
APP_PORT=${WIKIVIDEO_PORT:-4317}
TS_PORT=${WIKIVIDEO_TAILNET_PORT:-8450}

pkill -f "vite preview --port $APP_PORT" 2>/dev/null || true
if [ "$1" = "stop" ]; then
  "$TS" serve --https="$TS_PORT" off || true
  exit 0
fi

mkdir -p .wrangler
nohup npx vite preview --port "$APP_PORT" --strictPort --host 127.0.0.1 > .wrangler/tailnet.log 2>&1 &
for _ in $(seq 1 30); do curl -s -o /dev/null "http://127.0.0.1:$APP_PORT/" && break; sleep 1; done
"$TS" serve --bg --https="$TS_PORT" "http://127.0.0.1:$APP_PORT"
HOST=$("$TS" status --json | sed -n 's/.*"DNSName": *"\([^"]*\)\.".*/\1/p' | head -1)
echo "Wikivideo on your tailnet: https://$HOST:$TS_PORT"
