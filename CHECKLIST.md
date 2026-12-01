# Definition of done (PLAN.md)

Tick these only when the evidence exists. Each line is one of the plan's closing requirements.

## Setup

- [x] vLLM pinned and launched; version, GPU and model recorded.
  - Done 2026-11-29: vLLM 0.34.0 on the RTX 2060, Qwen2.5-1.5B fp16, smoke-tested end to end — see [notes/environment.md](notes/environment.md).
- [x] Keep the version pin in [requirements.txt](requirements.txt) up to date after any upgrade.
  - Pinned `vllm==0.34.0`; re-pin when you upgrade.

## Part A

- [ ] The KV arithmetic done **by hand** for this GPU **before** launching, and the predicted concurrency written down.
  - Prediction table: [notes/kv-arithmetic.md](notes/kv-arithmetic.md).
- [ ] Part A self-check ≥ 9/10, closed book.
  - [notes/part-a-selfcheck.md](notes/part-a-selfcheck.md).

## Part C — experiments

- [ ] E1 — concurrency sweep run; TTFT p50/p95/p99, TPOT/ITL p99, output tok/s, request throughput, errors, `running`/`waiting`/KV usage recorded.
- [ ] E2 — prefill vs decode (input-len 32 vs 4096) run, with `request_prefill_time_seconds` vs `_decode_time_seconds` cross-check.
- [ ] E3 — `--max-num-seqs` 8 vs 64 run; the cap-is-a-latency-knob result recorded.
- [ ] E4 — prefix caching on/off on a shared prefix; and the unique-prompt negative result.
- [ ] E5 — chunked prefill on/off against background decodes; ITL p99 for the background recorded (or the failure diagnosed).
- [ ] E6 — goodput at p99 TTFT < 2 s computed.
- [ ] the three results tables filled, with the fixed-coefficients footer (model, version, GPU, context, concurrency cap, cache setting, streaming).

## Part B

- [ ] At least one **negative** result (something that did not help) explained.
- [ ] `scheduler.py` read twice; the engine loop describable on a whiteboard in 90 s.
- [ ] [notes/part-b-code-notes.md](notes/part-b-code-notes.md) filled for all seven files.
- [ ] The 12 drill answers said out loud, once, without notes — [notes/drill-answers.md](notes/drill-answers.md).
- [ ] One sentence I can say that is mine and not from a blog: "the number that surprised me was ___ because ___".
  - Written in [RESULTS.md](RESULTS.md#surprises-and-negative-results).

## Weekend 2 handoff

- [ ] `bench/ttft_client.py` pointed at the gateway, raw-engine TTFT held constant, overhead computed against the < 10 ms p99 gateway-overhead target.
