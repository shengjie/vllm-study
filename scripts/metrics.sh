#!/usr/bin/env bash
# The /metrics lines from PLAN.md A6, plus the TTFT bucket boundaries.
set -euo pipefail

: "${BASE_URL:=http://127.0.0.1:8000}"

echo "== vllm metric families (types first) =="
curl -s "$BASE_URL/metrics" | grep -E '^# (HELP|TYPE) vllm:' | head -60

echo
echo "== live gauges and counters =="
curl -s "$BASE_URL/metrics" | grep -E '^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|gpu_cache_usage_perc|prefix_cache_queries|prefix_cache_hits|prompt_tokens_total|generation_tokens_total)' || true

echo
echo "== success by finished_reason =="
curl -s "$BASE_URL/metrics" | grep -E '^vllm:request_success_total' || true

echo
echo "== TTFT histogram buckets (percentiles are interpolated from these) =="
curl -s "$BASE_URL/metrics" | grep 'vllm:time_to_first_token_seconds_bucket' || true
