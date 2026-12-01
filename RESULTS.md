# RESULTS — engine baseline

The gateway-overhead numbers, measured against the **raw engine first** (no gateway). Weekend 2 points the same client at the gateway and the difference is the gateway's overhead.

> A results table without the footer is a rumour (the plan, measurement trap #7). Fill the footer before filling any cell.

## Fixed coefficients

| Field | Value |
|---|---|
| Model (HF id) | `Qwen/Qwen2.5-1.5B-Instruct` |
| Served name | `qwen2.5-1.5b-instruct` |
| vLLM version | **0.34.0** (torch 2.14.0+cu130) — see [notes/environment.md](notes/environment.md) |
| GPU / driver | RTX 2060 6 GB (sm_75, Turing) / 581.80 |
| Engine host | WSL2 Ubuntu 24.04 on i5-10400F, 16 GB RAM |
| dtype | `float16` (sm_75 has no bf16) |
| `--max-model-len` | 4096 |
| `--max-num-seqs` | 32 unless the row says otherwise |
| `--max-num-batched-tokens` | not set → **2048** (engine default, `vllm/config/scheduler.py:40`) |
| KV budget | **768 MiB explicit** (`--kv-cache-memory-bytes`) → 28,032 tokens, 6.84x at 4k ctx |
| Prefix caching | V1 default **on** (`enable_prefix_caching=True` in the startup log); state the flag per experiment |
| Chunked prefill | V1 default **on** (`enable_chunked_prefill=True` in the startup log); state the flag per experiment |
| Prompt distribution | `random`, input 512 / output 128 unless the experiment says otherwise |
| Sampling | `temperature=0`, `--ignore-eos` on the client |
| Streaming client | yes (`openai-chat` backend) |
| Warmups | 8 |
| Measurement tool | `vllm bench serve` (client-side percentiles; Prometheus buckets are coarse) |
| Run dates | ____ |

## Table 1 — concurrency sweep (E1)

| Concurrency | TTFT p50 | TTFT p95 | TTFT p99 | Tokens/s out | Goodput (req/s @ p99<2s) | Errors | `running` | `waiting` | KV usage |
|---|---|---|---|---|---|---|---|---|---|
| 1 | | | | | | | | | |
| 8 | | | | | | | | | |
| 32 | | | | | | | | | |
| 64 | | | | | | | | | |

Where the knee was, in one sentence:

## Table 2 — engine tuning comparison (E3/E4)

| Config | `max-num-seqs` | Prefix cache | TTFT p95 | Throughput | Note |
|---|---|---|---|---|---|
| baseline | default | off | | | |
| batched | 64 | off | | | |
| cached | 64 | on | | | |

## E2 — prefill vs decode (the phase split)

| input-len | concurrency | TTFT p50 | TTFT p99 | TPOT p99 | `request_prefill_time` | `request_decode_time` |
|---|---|---|---|---|---|---|
| 32 | | | | | | |
| 4096 | | | | | | |

Hypothesis written before the run:

Result:

## E4 — prefix caching on/off

Shared ~1,500-token system prefix, 200 prompts:

| Setting | TTFT p50 | TTFT p95 | `prefix_cache_queries` | `prefix_cache_hits` | Hit rate |
|---|---|---|---|---|---|
| `--disable-prefix-caching` | | | | | |
| default (on) | | | | | |

Unique prompts, cache on — the negative result:

| Setting | TTFT p50 | TTFT p95 | `prefix_cache_queries` | `prefix_cache_hits` | Hit rate |
|---|---|---|---|---|---|
| unique prompts | | | | | |

## E5 — chunked prefill on/off (the interference demo)

One 8k prompt against steady short background decodes. Measure the **background** requests' ITL:

| Setting | background ITL p50 | background ITL p99 | long prompt TTFT | Note |
|---|---|---|---|---|
| chunked prefill on (default) | | | | |
| `--disable-chunked-prefill` | | | | |

If the no-chunking run OOMed, say so and quote the startup error — the failure is the result.

## E6 — goodput

Objective: p99 TTFT < 2 s.

| Concurrency | Raw req/s | Goodput (req/s meeting objective) |
|---|---|---|
| 1 | | |
| 8 | | |
| 32 | | |
| 64 | | |

The sentence: *"raw throughput kept rising to ___, but goodput at p99 < 2 s peaked at ___ and dropped after — the extra load was being paid for in latency."*

## Surprises and negative results

- Negative result (something that did not help), explained:
- "The number that surprised me was ___ because ___." ← must be mine, from these tables.

## Provenance

- Raw bench JSON: `results/<stamp>-<tag>/c<N>.json` (commit these; `results/logs/` is ignored).
- Engine startup log line with KV capacity: `GPU KV cache size: 28,032 tokens, Maximum concurrency for 4,096 tokens per request: 6.84x` ([notes/evidence/serve-startup-ok-768m.log](notes/evidence/serve-startup-ok-768m.log), 2026-11-29).
- Anything changed between runs (restarts, flags, model): ____
