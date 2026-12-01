#!/usr/bin/env bash
# Wait for the engine, then exercise the three request shapes from PLAN.md A5.
set -euo pipefail

: "${BASE_URL:=http://127.0.0.1:8000}"
: "${SERVED_NAME:=qwen2.5-1.5b-instruct}"
: "${READY_TIMEOUT:=600}"

json() { python3 -m json.tool; }

echo "== waiting for $BASE_URL/v1/models (up to ${READY_TIMEOUT}s) =="
deadline=$((SECONDS + READY_TIMEOUT))
until curl -sf "$BASE_URL/v1/models" >/dev/null 2>&1; do
  if (( SECONDS > deadline )); then
    echo "engine not ready after ${READY_TIMEOUT}s — check the serve.sh terminal" >&2
    exit 1
  fi
  sleep 2
done

echo
echo "== /v1/models =="
curl -s "$BASE_URL/v1/models" | json

echo
echo "== non-streamed chat =="
curl -s "$BASE_URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$SERVED_NAME\",
       \"messages\":[{\"role\":\"user\",\"content\":\"Say hi in five words.\"}],
       \"max_tokens\":32,\"temperature\":0}" | json

echo
echo "== streamed chat (note the final usage chunk, empty choices) =="
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
# -N matters: without it curl buffers and you measure curl.
curl -N -s "$BASE_URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$SERVED_NAME\",
       \"messages\":[{\"role\":\"user\",\"content\":\"Count to ten.\"}],
       \"max_tokens\":64,\"stream\":true,
       \"stream_options\":{\"include_usage\":true}}" >"$tmp"

echo "-- first events --"
grep '^data: ' "$tmp" | head -3
echo "-- last events --"
grep '^data: ' "$tmp" | tail -3
echo "-- $(( $(grep -c '^data: ' "$tmp") )) SSE events, $(wc -c <"$tmp") bytes --"

echo
echo "== usage from the stream (token counts live here, not in chunk counts) =="
grep '^data: ' "$tmp" | tail -2 | head -1 | sed 's/^data: //' | json 2>/dev/null || true

echo
echo "OK — engine answers. Next: scripts/metrics.sh, then scripts/bench-sweep.sh"
