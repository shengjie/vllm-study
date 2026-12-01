# Environment — verified 2026-11-29

Everything here was observed on this machine, with the command that produced it. Nothing is copied from the plan's ([PLAN.md](PLAN.md)) assumptions; where its numbers differ from reality, the difference is noted (and explained in [kv-arithmetic.md](kv-arithmetic.md)).

## Host and GPU

| | |
|---|---|
| OS | Windows 11 Famille, 16 GB RAM, i5-10400F (no iGPU, so the RTX 2060 drives the display) |
| GPU | NVIDIA GeForce RTX 2060, 6144 MiB, **sm_75 (Turing)** |
| Driver | 581.80, `nvidia-smi` reports CUDA 13.0 |
| Desktop VRAM | **1.0–2.0 GiB in use at idle**, fluctuating with Chrome/Steam/Epic/WhatsApp — the single most important fact for the launch flags |

## Engine host: WSL2 (no Docker)

| | |
|---|---|
| Distro | Ubuntu 24.04.4 LTS, kernel 5.15.167.4-microsoft-standard-WSL2, 6 vCPU, 7 GiB RAM allocated |
| GPU passthrough | `nvidia-smi` inside WSL sees the same RTX 2060 → CUDA works (the plan's "don't fight native Windows" applies; the WSL yak is already milked) |
| Docker | **not installed**, neither Windows nor WSL → this repo uses the plan's `pip` launch path |

## Python and vLLM

| | |
|---|---|
| Python | 3.12.3 (Ubuntu system), venv at `~/.venvs/vllm` (WSL-native, outside the repo) |
| pip | 26.3 |
| vLLM | **0.34.0** (`vllm --version`) |
| torch | 2.14.0+cu130 (CUDA 13 wheels installed by the vLLM resolver) |
| Triton | 3.8.0 |
| Capability check | `torch.cuda.is_available() == True`, `get_device_capability(0) == (7, 5)` |

Backend selection as logged at startup:

- `Cannot use FA version 2 ... FA2 is only supported on devices with compute capability >= 8` → **Triton attention path**, exactly the plan's Turing fact #2. Not an error, and not a blocker.
- `FlashInfer kernels are disabled: flashinfer-cubin is not installed and nvcc ... missing` → harmless here; Triton is the path anyway.
- CUDA graphs captured in `PIECEWISE` and `FULL` modes, capture sizes `[1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]` (from the startup log).

## Model

| | |
|---|---|
| HF id | `Qwen/Qwen2.5-1.5B-Instruct` |
| Snapshot | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Weights | `model.safetensors`, 3,087,467,144 bytes (~2.87 GiB) |
| Cache | `~/.cache/huggingface/hub` in WSL |
| `config.json` | `num_hidden_layers: 28`, `num_key_value_heads: 2`, `hidden_size: 1536`, `num_attention_heads: 12` → head_dim 128, `torch_dtype: bfloat16`, `max_position_embeddings: 32768` |

The checkpoint is bf16; `--dtype float16` casts it, because sm_75 has no bf16 (the plan's Turing fact #1).

## The memory plan that actually starts (the interesting part)

What failed, with the real log lines (preserved in [evidence/serve-startup-fail-085.log](evidence/serve-startup-fail-085.log)):

- `--gpu-memory-utilization 0.85` → `ValueError: No available memory for the cache blocks`. The engine's own accounting: **3.06 GiB consumed (weights + non-torch) + 0.43 GiB peak activation + 0.72 GiB CUDAGraph** = 4.21 GiB inside a 5.1 GiB budget. The extensible KV-cache planner still placed **0 blocks**.
- `--gpu-memory-utilization 0.75` → same error (4.5 GiB budget, 3.97 GiB used).
- `--kv-cache-memory-bytes` alone → util defaults to 0.92 and the startup free-VRAM check fails: `Free memory on device (4.94/6.0 GiB) ... less than desired GPU memory utilization (0.92, 5.52 GiB)`.

Why the plan's 0.85 is optimistic here: it assumed ~1.4 GiB of KV at 0.85 and ~0.7 GB of runtime overhead. Measured reality is ~1.15 GiB of activations + CUDA graphs, and the desktop holds 1–2 GiB that vLLM's fraction-of-total does not subtract.

What works — the default in [scripts/serve.sh](../scripts/serve.sh):

```
--gpu-memory-utilization 0.75 --kv-cache-memory-bytes 768M
```

Startup evidence (full log: [evidence/serve-startup-ok-768m.log](evidence/serve-startup-ok-768m.log)):

```
Initial free memory 4.94 GiB, reserved 0.75 GiB memory for KV Cache as specified by
kv_cache_memory_bytes config and skipped memory profiling.
GPU KV cache size: 28,032 tokens, Maximum concurrency for 4,096 tokens per request: 6.84x
```

0.75 GiB / 28 KiB per token = ~28,087 tokens by arithmetic; the engine reports **28,032** after KV block granularity and bookkeeping (0.2% less) — the A2 arithmetic and the engine agree to within block rounding. That is 6.84 concurrent 4,096-token requests, or ~54 concurrent 512-token sequences if the KV pool were the only limit (the `--max-num-seqs 32` cap binds first). Physical footprint: vLLM ~4.5 GiB + desktop 1.1–1.8 GiB ≈ 5.6–6.0 GiB of 6.0 GiB. It fits, but it is tight; close GPU-heavy apps before a measurement run, and `KV_BYTES= ./scripts/serve.sh` re-opens the classic utilisation path once more VRAM is free.

## Engine defaults confirmed on 0.34.0

From the startup config line and the installed source:

- `enable_prefix_caching=True`, `enable_chunked_prefill=True` (V1 defaults, as the plan says).
- `max_num_batched_tokens` default **2048** (`vllm/config/scheduler.py:40`).
- `max_num_seqs` default **128** (`vllm/config/scheduler.py:41`); `serve.sh` caps it at 32 so the KV budget covers the decode batch.
- `block_size` is not logged; the engine computes it (`vllm/config/cache.py` leaves it `None` and derives it).

## Smoke evidence (2026-11-29, this box)

| Check | Result |
|---|---|
| `GET /v1/models` | `id: qwen2.5-1.5b-instruct`, `max_model_len: 4096`, `root: Qwen/Qwen2.5-1.5B-Instruct` |
| non-streamed chat | `usage: prompt 35 / completion 4`, `finish_reason: stop` |
| streamed chat (`-N`, `include_usage`) | 44 SSE events, final chunk with `usage: prompt 33 / completion 41` and `choices: []`, then `data: [DONE]` — 1.0 tokens per SSE event here |
| bench C=1, 128 in / 32 out, 8 prompts | TTFT p50 57.6 ms, p99 68.7 ms; TPOT p50 11.9 ms (≈84 tok/s/stream); 442 tok/s aggregate |
| bench C=4, 256 in / 32 out, 16 prompts | TTFT p50 150.6 ms, p99 218.9 ms; TPOT p50 13.2 ms; **goodput 6.75 req/s** with `--goodput ttft:2000` |
| `bench/ttft_client.py --n 8` | TTFT p50 0.97 s, 280 tok/s aggregate — **cold first batch**, not a baseline (no warmup, all 8 sent at t=0) |
| `/metrics` names observed | `vllm:kv_cache_usage_perc`, `vllm:num_requests_{running,waiting}`, `vllm:num_requests_waiting_by_reason{reason}`, `vllm:prefix_cache_queries_total` / `_hits_total` (token-based), `vllm:request_success_total{finished_reason}` — the plan's names with `_total` suffixes and a `model_name` label on 0.34 |

The C=1/C=4 numbers are a **path check, not results**: no fixed coefficient footer, no hypothesis, 8–16 prompts. They exist to prove every script runs. The C=4 bench JSON is archived at [evidence/bench-smoke-c4.json](evidence/bench-smoke-c4.json); its `queue_times` (0.55 s / 1.1 s / 1.7 s in four waves of four) are already the Little's-law effect E1 exists to measure.

## Re-verify in two minutes

```bash
wsl -d Ubuntu -- bash -lc 'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv'
wsl -d Ubuntu -- bash -lc '~/.venvs/vllm/bin/vllm --version'
wsl -d Ubuntu -- bash -lc 'cd /mnt/d/github/vllm-study && bash scripts/preflight.sh'
wsl -d Ubuntu -- bash -lc 'cd /mnt/d/github/vllm-study && ./scripts/serve.sh'
```
