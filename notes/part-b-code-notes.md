# B6 — reading log

PLAN.md says read these in order, and read `scheduler.py` twice: once top-down for control flow, once for the preemption and chunking branches. Paths move between releases — search the symbol, not the path. The venv's copy is the release you are actually running, so read it there:

```
~/.venvs/vllm/lib/python3.12/site-packages/vllm/...
```

Goal: be able to describe the engine loop on a whiteboard in 90 s:

```
step(): schedule -> execute -> update
```

| # | File (PLAN.md) | What I verified, with line/symbol refs | Unclear / follow-up |
|---|---|---|---|
| 1 | `vllm/entrypoints/openai/serving_chat.py`, `serving_engine.py` | HTTP → engine: template, tokenise, sampling params, SSE generator, usage | |
| 2 | `vllm/v1/engine/async_llm.py`, `core.py` | the async boundary and the engine core loop (`step()`) | |
| 3 | `vllm/v1/core/sched/scheduler.py` | `schedule()`: budget, decode-first, chunking, preemption, prefix-cache lookup. **The file that matters** | |
| 4 | `vllm/v1/core/kv_cache_manager.py`, `block_pool.py`, `kv_cache_utils.py` | block allocation, free queue, hashing, LRU eviction | |
| 5 | `vllm/v1/worker/gpu_model_runner.py` | batch assembly, input prep, CUDA-graph capture/replay, `execute_model` | |
| 6 | `vllm/v1/attention/backends/*` | block table → attention metadata; the paged path (Triton here, sm_75 has no FA2) | |
| 7 | `vllm/config/scheduler.py`, `cache.py` | the defaults I keep asking about, with their docstrings | |

## First read — top-down control flow

Date: ____  ·  version read: ____

Notes:

## Second read — preemption and chunking branches

Date: ____

Notes:

## Whiteboard attempt (90 s, no notes)

Date: ____  ·  Recorded?  ·  What I stumbled on:
