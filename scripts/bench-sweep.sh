#!/usr/bin/env bash
# E1/E2/E3: closed-loop concurrency sweep against the raw engine (PLAN.md Part C).
#
#   ./scripts/bench-sweep.sh                                    # E1: 1/8/32/64, 512 in, 128 out
#   INPUT_LEN=32    TAG=e2-short ./scripts/bench-sweep.sh       # E2, cheap side
#   INPUT_LEN=4096  TAG=e2-long  ./scripts/bench-sweep.sh       # E2, prefill side
#   CONCURRENCIES=64 TAG=e3-cap8 ./scripts/bench-sweep.sh       # after restarting serve.sh with MAX_NUM_SEQS=8
#
# E4/E5 need a *different server* (--disable-prefix-caching / --disable-chunked-prefill),
# so restart scripts/serve.sh with EXTRA=... and reuse this script for the client side.
#
# E6 goodput: this version of vllm bench may expose --goodput; check
#   vllm bench serve --help | grep -i goodput
# and pass it through EXTRA=... if it exists, otherwise compute from the JSONs.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VENV=${VENV:-$HOME/.venvs/vllm}
export PATH="$VENV/bin:$PATH"

: "${BASE_URL:=http://127.0.0.1:8000}"
: "${MODEL_ID:=Qwen/Qwen2.5-1.5B-Instruct}"
: "${SERVED_NAME:=qwen2.5-1.5b-instruct}"
: "${CONCURRENCIES:=1 8 32 64}"
: "${INPUT_LEN:=512}"
: "${OUTPUT_LEN:=128}"
: "${NUM_PROMPTS:=200}"
: "${DATASET:=random}"
: "${TAG:=e1}"
: "${EXTRA:=}"

STAMP=$(date +%Y%m%d-%H%M%S)
RESULT_DIR="$REPO/results/$STAMP-$TAG"
mkdir -p "$RESULT_DIR"

curl -sf "$BASE_URL/v1/models" >/dev/null || {
  echo "engine not up at $BASE_URL — start scripts/serve.sh first" >&2
  exit 1
}

echo "results -> $RESULT_DIR"
echo "model=$MODEL_ID served_as=$SERVED_NAME dataset=$DATASET input_len=$INPUT_LEN output_len=$OUTPUT_LEN prompts=$NUM_PROMPTS concurrency=[$CONCURRENCIES]"

for C in $CONCURRENCIES; do
  echo
  echo "== concurrency $C =="
  # --model is the tokenizer/model-config source; --served-model-name is what the API
  # request sends. Passing the HF id alone makes the bench try to download it again.
  "$VENV/bin/vllm" bench serve --backend openai-chat \
    --model "$MODEL_ID" --served-model-name "$SERVED_NAME" \
    --endpoint /v1/chat/completions --temperature=0 \
    --base-url "$BASE_URL" \
    --dataset-name "$DATASET" --input-len "$INPUT_LEN" --output-len "$OUTPUT_LEN" \
    --num-prompts "$NUM_PROMPTS" --max-concurrency "$C" --ignore-eos \
    --num-warmups 8 \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
    --save-result --result-dir "$RESULT_DIR" --result-filename "c$C.json" \
    ${EXTRA}
done

echo
echo "done. The c<N>.json files are the source of truth for p99 (Prometheus buckets are coarse)."
echo "Now fill RESULTS.md — including the footer fields — before running anything else."
