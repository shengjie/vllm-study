#!/usr/bin/env bash
# Workhorse launch for the 6 GB plan (PLAN.md A5). Foreground: Ctrl-C stops the engine.
#
# Knobs are env-overridable, e.g.:
#   MAX_NUM_SEQS=8 ./scripts/serve.sh                                   # E3
#   EXTRA="--disable-prefix-caching" ./scripts/serve.sh                  # E4 baseline (0.34 flag name)
#   EXTRA="--disable-chunked-prefill --max-num-batched-tokens 8192" ./scripts/serve.sh  # E5 (may OOM — the point)
#   KV_BYTES= ./scripts/serve.sh                                        # classic gpu-memory-utilization path
#
# Why KV_BYTES is the default on this machine (measured 2026-11-29): vLLM 0.34's
# extensible KV cache could not place a single block at util 0.85 or 0.75 — weights
# 3.06 GiB + activations + CUDA graphs (~0.8 GiB), plus the desktop sharing this GPU
# (the 2060 also drives the display), leave too little for its planner. An explicit
# --kv-cache-memory-bytes is deterministic: 768M = 0.75 GiB of KV = ~27k tokens.
# Close the VRAM-heavy desktop apps first and KV_BYTES=1600M approximates the original plan.
#
# Flag names drift between releases (the plan's version note): on vLLM 0.34 the cache
# switches are --enable/--disable-prefix-caching and --enable/--disable-chunked-prefill,
# NOT --no-enable-... . Verify with: vllm serve --help=all | grep -iE 'prefix-caching|chunked-prefill'
#
# PLAN.md's Docker equivalent, for when a container runtime exists:
#   docker run --gpus all -p 8000:8000 vllm/vllm-openai:latest \
#     --model Qwen/Qwen2.5-1.5B-Instruct --max-model-len 4096
set -euo pipefail

VENV=${VENV:-$HOME/.venvs/vllm}
export PATH="$VENV/bin:$PATH"

: "${MODEL:=Qwen/Qwen2.5-1.5B-Instruct}"
: "${SERVED_NAME:=qwen2.5-1.5b-instruct}"
: "${DTYPE:=float16}"              # sm_75 has no bf16
: "${MAX_MODEL_LEN:=4096}"         # memory knob, not a quality knob
: "${MAX_NUM_SEQS:=32}"
: "${PORT:=8000}"
: "${KV_BYTES:=768M}"              # explicit KV budget; empty => size from GPU_MEM alone
: "${GPU_MEM:=0.75}"               # startup free-VRAM check even when KV_BYTES is set

COMMON_ARGS=(--served-model-name "$SERVED_NAME" --dtype "$DTYPE" --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" --port "$PORT" --gpu-memory-utilization "$GPU_MEM")
if [[ -n "$KV_BYTES" ]]; then
  MEM_ARGS=(--kv-cache-memory-bytes "$KV_BYTES")
  MEMORY_LABEL="kv=$KV_BYTES, util-check=$GPU_MEM"
else
  MEM_ARGS=()
  MEMORY_LABEL="util=$GPU_MEM"
fi

echo "vllm $("$VENV/bin/python" -c 'import vllm; print(vllm.__version__)')  |  $MODEL ($DTYPE, ctx=$MAX_MODEL_LEN, $MEMORY_LABEL, seqs=$MAX_NUM_SEQS)"
echo "metrics: http://127.0.0.1:$PORT/metrics   docs: http://127.0.0.1:$PORT/docs"
echo

exec "$VENV/bin/vllm" serve "$MODEL" "${COMMON_ARGS[@]}" "${MEM_ARGS[@]}" ${EXTRA:-}
