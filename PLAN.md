# The vLLM study step: essential first, then deep dive

## The map

| Part | Time | You come out able to | Evidence you produced |
|---|---|---|---|
| **A — Essential** | 3–4 h | launch vLLM, read `/metrics`, explain TTFT/TBT/throughput shapes with the right vocabulary | a running server + one honest baseline |
| **C — Experiments** | 2–3 h | fill the three results tables, with hypotheses written before the numbers | `RESULTS.md` draft |
| **B — Deep dive** | 4–5 h | answer "why", read the scheduler, talk about V1, TP, disagg, prefix caching without bluffing | code notes + 12 one-line answers |

## Version note (read once, then stop worrying)

vLLM's defaults move between releases — `max_num_seqs` was 1024 in early V1 builds and 128 in recent ones; `max_num_batched_tokens` was 8192 and is now 2048; the KV-usage metric was renamed from `vllm:gpu_cache_usage_perc` to `vllm:kv_cache_usage_perc`. None of that changes the mechanisms below. Do this instead of memorising defaults:

```bash
vllm --version                 # pin it in RESULTS.md
vllm serve --help | grep -E "max-num-seqs|max-num-batched-tokens|prefix-caching|chunked-prefill|gpu-memory-utilization"
curl -s localhost:8000/metrics | grep -E "^# (HELP|TYPE) vllm:" | head -50
```

Write the version down. "I measured on 0.x" is a stronger sentence than a number without provenance.

---

# Part A — Essential (3–4 h)

Everything here is required. Nothing here is optional reading; all of it is load-bearing for the experiments.

## A1. The one picture

```
client ──HTTP/SSE──> FastAPI (openai entrypoint)
                        │  chat template, tokenize
                        ▼
                   Scheduler  ── waiting ──> running ──> finished
                        │            (token budget per iteration)
                        ▼
                   ModelRunner:  batch of sequences → one forward pass
                        │            reads/writes KV cache blocks
                        ▼
                   Sampler → Detokenizer → SSE chunk(s) → client
                        │
                   KV cache block pool  (the memory that decides concurrency)
```

Two facts about this picture are worth more than the rest of the file:

1. **A "batch" in LLM serving is not a batch of requests.** It is a set of sequences advanced **one token each** per iteration. Requests join and leave between iterations. That is continuous batching.
2. **There are two phases with opposite bottlenecks.** Everything else — batching, chunking, caching, admission control — is an attempt to keep both phases fed without letting one starve the other.

| | Prefill | Decode |
|---|---|---|
| What happens | process the whole prompt, build the KV cache | produce one token per sequence |
| Parallelism | across prompt tokens (big GEMM) | across sequences in the batch |
| Bound by | **compute (FLOPs)** | **memory bandwidth** (weights + KV read every step) |
| Cost model | ~O(prompt tokens × params) | ~O(params + context) per token, per batch step |
| Latency it sets | **TTFT** | **TBT / ITL** (time between tokens) |
| Knob that helps | bigger prefill batch, chunked prefill | bigger decode batch, more KV memory |

Interview-grade sentence: *"Prefill is compute-bound and sets TTFT; decode is bandwidth-bound and sets inter-token latency. One GPU is both a compute machine and a memory machine, and the scheduler's job is to hide the switch."*

**Why this matters for your gateway:** your 10 ms overhead budget is measured against TTFT, which is dominated by queueing + prefill. At high concurrency you will be adding 10 ms to a 2 s TTFT — the gateway is not the latency, but it is the thing that decides *whose* latency. That is why the gateway project is about admission control, not fast JSON.

## A2. The arithmetic that decides everything

KV cache size per token, per sequence:

```
KV bytes/token = 2 (K and V) × n_layers × n_kv_heads × head_dim × bytes_per_element
```

Worked example — **Mistral-7B-Instruct-v0.3** (the model in the gateway project's milestone 1), from its HF `config.json`: 32 layers, 8 KV heads (GQA), `hidden_size` 4096 / 32 heads = head_dim 128, bf16 = 2 bytes.

```
2 × 32 × 8 × 128 × 2 = 131,072 bytes = 128 KiB per token, per sequence
```

| Context used per sequence | KV for that sequence | What it means on a 24 GB GPU |
|---|---|---|
| 512 tokens | 64 MiB | ~88 concurrent sequences fit |
| 2,048 tokens | 256 MiB | ~22 concurrent sequences |
| 8,192 tokens | 1 GiB | ~5 concurrent sequences |
| 32,768 tokens (model max) | 4 GiB | ~1 sequence, if it fits at all |

And the weights: 7.25 B params × 2 bytes ≈ **14.5 GB**, before any KV.

**The table that makes you sound like an engineer, not a user** (0.9 utilisation, ~1.5 GB runtime overhead, weights in bf16):

| GPU | Weights | KV budget | KV tokens | Concurrency @ 2k ctx | @ 8k ctx |
|---|---|---|---|---|---|
| T4 16 GB | 14.5 GB | ~0 | — | OOM — use 4-bit (~4.5 GB) or a 3B model | OOM |
| L4 / A10G / 4090 24 GB | 14.5 GB | ~5.5 GiB | ~44 k | ~22 | ~5 |
| A100 40 GB | 14.5 GB | ~20 GiB | ~160 k | ~80 | ~20 |
| H100 / A100 80 GB | 14.5 GB | ~56 GiB | ~450 k | ~220 | ~56 |

Three conclusions, all of which you will say out loud in the interview:

1. **Concurrency is not a config value, it is a memory ratio.** `--max-num-seqs` is a cap; the KV pool is the real limit. A 32k-context request and a 512-token request cost 64× different amounts of the same resource.
2. **`--max-model-len` is a memory knob, not a quality knob.** Setting 32768 "because the model supports it" costs you 4 GiB per sequence and silently cuts concurrency. This is the #1 startup surprise.
3. **This is why the gateway must bound requests**, not just rate-limit them: the engine's scarce resource is KV blocks, and an unbounded stream of long-context requests turns into preemption, then into thrashing, then into a p99 cliff.

**Do this exercise once, on paper, for your own GPU before you launch anything.** It takes four minutes and it is the difference between reporting numbers and understanding them.

## A3. PagedAttention in five minutes

**The problem.** Before PagedAttention, serving systems reserved KV memory **contiguously** per request, sized to `max_model_len`. A request that might need 32k tokens reserved 32k tokens' worth of memory up front, and most used a fraction of it. The PagedAttention paper measured **60–80 % of KV memory wasted** — mostly reservation, some fragmentation.

**The idea.** Stop allocating per request. Allocate **fixed-size blocks** (16 tokens each in the classic design). Keep a per-sequence **block table** mapping logical block → physical block, exactly like an OS page table. Fill blocks as tokens arrive.

- Waste drops to **under 4 %** (the paper's number), because only the *last* block of a sequence is partially filled — at most 15 tokens.
- Blocks are physical and non-contiguous, so sequences can grow without moving anything.
- The attention kernel reads through the block table (that is what the "paged" kernel in `csrc/attention/` exists for).

**The free bonus: sharing.** Because blocks are referenced by table, two sequences with the same prompt can *point at the same physical blocks*. Refcount + copy-on-write when one diverges. That is prefix caching, and it falls out of the design almost for free.

Interview sentence (memorise the shape, not the words): *"PagedAttention treats the KV cache like virtual memory: fixed blocks, a block table per sequence, no reservation. It cuts KV waste from 60–80 % to a few percent, and because blocks can be shared by reference, the same mechanism gives you prefix sharing."*

## A4. Continuous batching in five minutes

**Static batching** (the naive version): collect N requests, run them together, wait for the **longest** one to finish, then take the next N. Short requests sit in a finished-but-waiting slot, the GPU idles on padding, and a 4000-token generation blocks everyone behind it.

**Continuous batching** (Orca, 2022): the scheduling unit is the **iteration**, not the request. Every forward pass, the scheduler evicts finished sequences and admits new ones into the freed slots. A sequence joins mid-flight (its prefill happens then) and leaves the moment it emits EOS.

```
iteration:   1    2    3    4    5    6    7
static:     [A A  A  A  A  .  .]        <- B, C wait for A
            [B B  B  .  .  .  .]
continuous: [A A  A  A  A  A  A]
            [B B  B  B  .  .  .]        <- C joins at iter 4
            [. .  .  C  C  C  C]
```

**The win is not "a bigger batch".** It is that no slot is ever idle while work is queued. That is why throughput scales up to the point where compute or KV memory saturates — and why *latency* gets worse with concurrency even though batching is what makes the whole thing affordable.

**The subtlety most candidates miss:** batching does not inherently hurt per-token latency much; it is **queueing** that does. A request that waits 1.8 s for a slot has a 1.8 s TTFT before the GPU does anything for it. Little's law does the rest. Say that sentence in the design round and you sound like you have run something.

## A5. Run it

### Pick a launch path

```bash
# Docker (matches the pip path above). Needs NVIDIA container toolkit.
docker run --gpus all -p 8000:8000 \
  -e HF_TOKEN=$HF_TOKEN \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:latest \
  --model mistralai/Mistral-7B-Instruct-v0.3 \
  --max-model-len 8192

# or pip, which makes the source and the CLI easier to poke at
python -m venv .venv && source .venv/bin/activate
pip install vllm            # then pin it: `vllm --version` → put that in RESULTS.md
vllm serve mistralai/Mistral-7B-Instruct-v0.3 --max-model-len 8192
```

`Mistral-7B-Instruct-v0.3` is gated on Hugging Face: accept the licence, export `HF_TOKEN`, and mount the HF cache or you will re-download 14 GB every restart. If gating annoys you, `Qwen/Qwen2.5-7B-Instruct` is ungated, Apache-2.0, same size class — fine for every experiment here. **Write down which one you used**; the numbers are not comparable across models.

### Your hardware: the 6 GB plan

| Machine | Can it run vLLM? | Role |
|---|---|---|
| i5-10400F, 16 GB RAM, **RTX 2060 6 GB** (sm_75, Turing) | yes — fp16, Triton attention | **the engine** |
| Mac M1, 16 GB (work) | no — vLLM has no Metal/Apple-Silicon GPU path | editor, gateway code, tests, writing |

Don't fight this. vLLM's supported accelerators are NVIDIA, AMD, Intel GPU, TPU and CPU; the M1 is not one of them, and an experimental CPU build would be slower than the 2060 while teaching you nothing. It is also a work machine — don't install a CUDA stack on it.

**Four Turing facts that shape every command below** (verified in `vllm/platforms/cuda.py` and the attention backends):

1. **No bfloat16.** `supported_dtypes` on sm_75 is `[float16, float32]`. Use `--dtype float16`; bf16 weights/KV are rejected or downgraded.
2. **No FlashAttention.** That backend requires compute capability ≥ 8.0, so vLLM falls back to the **Triton** attention backend. Correct, just slower — expect no FA warning to be a blocker.
3. **No FP8 KV cache.** Native FP8 needs SM89+. So the only knob that shrinks KV is a smaller model or shorter context — the arithmetic matters *more* here, not less.
4. **The mechanics are identical.** Same scheduler, same chunking, same preemption, same metrics. A 1.5B model on a 2060 exercises exactly the same code path as a 70B on an H100 — you just get the knee at concurrency ~8–32 instead of ~200.

**What fits in 6 GB** (0.85 utilisation ≈ 5.1 GB because the desktop also needs VRAM on the 2060 — the i5-10400F has no iGPU to drive the display; ~0.7 GB overhead):

| Model | Weights fp16 | KV/token | Verdict on 6 GB |
|---|---|---|---|
| **Qwen2.5-1.5B-Instruct** *(28 L, 2 KV heads, head_dim 128)* | 3.1 GB | **28 KiB** | **fits** — ~1.4 GB KV ≈ 50 k tokens ≈ 25 seqs @ 2k |
| Qwen2.5-3B-Instruct | 6.2 GB | 36 KiB | no in fp16; 4-bit (~1.9 GB) fits with ~2.5 GB KV |
| Mistral-7B-Instruct (the project's model) | 14.5 GB | 128 KiB | no; even 4-bit AWQ (~4.2 GB) leaves ~0.4 GB KV ≈ 3 k tokens → 1–2 seqs, likely OOM |

The 2060 (336 GB/s, ~52 TFLOPS fp16 tensor) will give you roughly 40–70 tok/s per stream on a 1.5B model and a few-hundred-ms TTFT on a 512-token prompt. Do not quote these; measure them. What matters is that the **shapes** of E1–E6 are all reproducible.

```bash
# the workhorse: everything in Part C runs on this
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --dtype float16 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.85 \
  --max-num-seqs 32

# optional, once, for the lesson: what "7B doesn't fit" actually looks like
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ \
  --dtype float16 --max-model-len 2048 --gpu-memory-utilization 0.85
```

Qwen models are ungated and Apache-2.0 — no HF token dance, and `Qwen2.5-7B-Instruct-AWQ` is a 4-bit 7B that Turing's int4 dequant kernels can run. If it OOMs on the 2060, you have learned the lesson rather than broken something.

**Three rules for this setup**

1. **Benchmark on the PC, not across the LAN.** Run the load generator and the gateway on the same box as the engine. A Wi-Fi hop adds tens of ms of jitter and you will spend an evening debugging "gateway overhead" that is actually your router.
2. **Code where you like, measure where the GPU is.** Write on the Mac if the keyboard is better; `git` is the handoff, and the test suite belongs next to the engine.
3. **Get the canonical 7B numbers on rented hardware.** The gateway story is about a 7B service. Rent a 24 GB card (L4/A10G/A4000) for one afternoon — a few dollars — or use a Colab T4 (16 GB, Turing, so fp16-only: use 7B-AWQ there) and re-run E1, E3, E5. `RESULTS.md` then has one footer that says *exact* hardware, and the 2060 session is the iteration loop. "I measured on a rented A10G and iterated on my 2060 at home" is a completely credible sentence in an interview — inventing numbers is not.

> If the PC runs Windows: install the NVIDIA driver on Windows, then use **WSL2 + Docker** (the CUDA passthrough works and `nvidia-smi` is visible inside WSL). vLLM has no official native-Windows support — don't spend the weekend on that particular yak.

### First requests

```bash
curl -s localhost:8000/v1/models | jq

curl -s localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistralai/Mistral-7B-Instruct-v0.3",
       "messages":[{"role":"user","content":"Say hi in five words."}],
       "max_tokens":32,"temperature":0}' | jq

# streaming: -N matters, otherwise curl buffers and you measure curl
curl -N -s localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistralai/Mistral-7B-Instruct-v0.3",
       "messages":[{"role":"user","content":"Count to ten."}],
       "max_tokens":64,"stream":true,
       "stream_options":{"include_usage":true}}'
```

Two things to notice in that stream: the `data: [DONE]` sentinel, and the **final chunk with `usage` and empty `choices`** when you pass `stream_options.include_usage`. That last one is how you meter streamed requests without re-tokenising — it belongs in your gateway design, and mentioning it will land in the design round.

### The flag card (the only ones that matter at your stage)

Defaults move per release — treat the "default" column as "check it on your build".

| Flag | Controls | Recent default | Touch it when |
|---|---|---|---|
| `--served-model-name` | the name clients send | = `--model` | always in the project: a stable name the gateway can address |
| `--max-model-len` | max context the engine admits | model config | **memory knob**; lower it to buy concurrency |
| `--gpu-memory-utilization` | fraction of VRAM reserved | ~0.9 | co-tenants on the GPU; or KV-starved and nothing else is running |
| `--max-num-seqs` | cap on sequences per forward pass | 128 (early V1: 1024) | to bound the decode batch / protect latency, not to "add throughput" |
| `--max-num-batched-tokens` | per-iteration token budget = max prefill chunk | 2048 (early V1: 8192) | the **fairness vs efficiency** dial; smaller = shorter stalls |
| `--enable-prefix-caching` / `--no-…` | block sharing across requests | on (V1) | off for a clean baseline; on when prompts share a prefix |
| `--enable-chunked-prefill` / `--no-…` | split long prefills across iterations | on (V1) | turn it off once, to see the TBT stall (E5) |
| `--enforce-eager` | disable CUDA graphs / compile | off | debugging and CPU-overhead measurement; never for perf numbers |
| `--tensor-parallel-size` | shard the model across GPUs | 1 | model doesn't fit, or you need more KV per replica — wants NVLink |
| `--kv-cache-dtype fp8` | halve KV bytes | auto (= model dtype) | context/concurrency starved and a small quality risk is acceptable |
| `--quantization awq` / `gptq` / `fp8` | weight quantisation | none | 7B on a 16 GB card, or 2× concurrency on 24 GB |
| `--max-num-queued-reqs` / `--max-num-queued-tokens` | vLLM's own admission limit | unset | you want the engine to shed load (503) before the gateway does |
| `--swap-space` | CPU swap for KV blocks | — | never: V0 only, gone in V1 |

### Startup failures you will hit, and what they mean

| Error | Real cause | Fix |
|---|---|---|
| `No available memory for the cache blocks` | after loading, there is no VRAM left for KV blocks within `--gpu-memory-utilization` of the device | lower `--max-model-len`, raise `--gpu-memory-utilization`, or quantise |
| `The model's max seq len is larger than max_model_len` | you set `--max-model-len` below model/rope config | raise it, or accept truncation |
| OOM at load | weights alone exceed VRAM | 4-bit AWQ/GPTQ, smaller model, or rent |
| First request takes seconds | torch.compile / CUDA-graph capture / warmup | expected; use `--num-warmups` in the bench, never measure the first request |
| 400 on a chat request | model has no chat template, or wrong message roles | use the instruct variant |

## A6. Read the dashboard

`/metrics` is Prometheus text; every metric below is real and current, names may vary slightly by version.

| Metric | Type | What it tells you | How you use it |
|---|---|---|---|
| `vllm:num_requests_running` | gauge | sequences in the current forward batch | actual batch size; compare to `--max-num-seqs` |
| `vllm:num_requests_waiting` | gauge | admitted but not yet scheduled | **the queue.** Growing = oversubscribed |
| `vllm:kv_cache_usage_perc` | gauge | fraction of KV blocks in use (0–1) | the memory pressure signal (`gpu_cache_usage_perc` on older builds) |
| `vllm:time_to_first_token_seconds` | histogram | TTFT, engine-side | your primary latency SLO input |
| `vllm:request_time_per_output_token_seconds` | histogram | TPOT per request | smoothness of decode |
| `vllm:inter_token_latency_seconds` | histogram | gap between streamed outputs | what the user actually feels |
| `vllm:e2e_request_latency_seconds` | histogram | total | sanity check vs TTFT + tokens×TPOT |
| `vllm:request_prefill_time_seconds` / `_decode_time_seconds` | histogram | split of compute | tells you *which phase* is eating the budget |
| `vllm:prefix_cache_queries` / `_hits` | counter | hit ratio = hits / queries | is caching actually paying off? |
| `vllm:prompt_tokens_total` / `generation_tokens_total` | counter | token volume | throughput, and your metering sanity check |
| `vllm:request_success_total{finished_reason}` | counter | `stop` / `length` / `abort` | `abort` spikes = client disconnects; `length` spikes = max_tokens too low |
| `vllm:admission_rejections_total` *(recent builds)* | counter | vLLM's own queue limit fired | you now have **two** admission layers; say so |

**Percentiles from a histogram** (there is no `_p99` metric; you compute them):

```bash
curl -s localhost:8000/metrics | grep 'vllm:time_to_first_token_seconds_bucket'
# p95:
#   histogram_quantile(0.95, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[1m])))
```

Note the bucket boundaries in the output — coarse buckets (0.1, 0.25, 0.5, 1, 2.5, 5…) mean a reported p99 is an interpolation. For your own `RESULTS.md`, prefer the bench client's percentiles over Prometheus's, and say which you used.

**The diagnostic table — this is the skill, not the metric list:**

| Symptom | Read | Diagnosis | Lever |
|---|---|---|---|
| `waiting > 0`, KV usage ≈ 1.0 | memory-bound | KV pool exhausted, preemption/thrashing | fewer/shorter sequences, bigger GPU, quantise, **admission control** |
| `waiting > 0`, KV usage < 0.7, `running` ≈ max-num-seqs | concurrency cap bound | `--max-num-seqs` is your ceiling | raise it, then watch KV |
| `waiting > 0`, KV low, `running` low | token-budget bound | `max_num_batched_tokens` too small to admit a big prefill | raise budget, or accept it (that is backpressure) |
| TTFT ↑↑, TPOT flat | queueing | you are past the knee | shed load / add replicas |
| TTFT flat, TPOT ↑ | decode batch too big | compute per step too slow | cap batch, smaller model, quantise |
| `prefix_cache_queries` >> `hits` | cache not working | unique prompts, or cache evicted | stop paying for it; don't promise a win |

## A7. Self-check (closed book, 10 minutes)

Answer before reading the key. If you miss more than two, re-read that section — do not go to Part B.

1. Why is decode memory-bandwidth-bound while prefill is compute-bound?
2. Mistral-7B, 24 GB GPU, 2 k tokens per request: roughly how many concurrent requests, and why?
3. What exactly does PagedAttention eliminate, and what does it *not* eliminate?
4. What is the scheduling unit in continuous batching, and what does that buy you?
5. Why does a bigger batch raise throughput but worsen TTFT?
6. Which single metric tells you the queue is growing?
7. KV usage is 0.95 and `waiting` is 40. Name two levers and one thing that will not help.
8. What does `--max-model-len 32768` cost you on a 24 GB card?
9. Why can a 32k-token prompt ruin the p99 of everyone else, and what bounds it?
10. What is `vllm:request_success_total{finished_reason="abort"}` telling you about your client?

<details>
<summary>Answer key</summary>

1. Prefill reuses each weight many times across prompt tokens (high arithmetic intensity → FLOP-bound); decode reads every weight and the whole KV cache to produce **one** token per sequence (low arithmetic intensity → bytes/second bound).
2. ~20. KV per token = 2×32×8×128×2 = 128 KiB; at 2 k tokens each sequence needs 256 MiB; ~5.5 GiB of KV budget / 256 MiB ≈ 22, minus overhead.
3. It removes **reservation and external fragmentation** by block-allocating KV (waste < 4 %). It does not remove the fundamental cost of context: 128 KiB/token still has to live somewhere.
4. The iteration (one forward pass). Finished sequences leave and new ones join every step, so capacity is never idle while work is queued.
5. Throughput: more sequences per weight-read. TTFT: a request waits behind others for scheduler time and compute; the queue, not the batch itself, is the latency.
6. `vllm:num_requests_waiting` (with `kv_cache_usage_perc` to know *why*).
7. Levers: reduce admitted concurrency / shorten outputs / quantise / bigger GPU. Will not help: raising `--max-num-seqs` (you are memory-bound, not cap-bound) and adding gateway retries (that is an outage amplifier).
8. At worst 4 GiB of KV per full-length sequence instead of 1 GiB at 8 k — i.e. roughly 4× fewer concurrent sequences, and possibly a startup OOM.
9. Prefill is one large compute op; unchunked, it blocks decode for the whole prompt, so every active stream stalls (TBT spike → p99 TTFT/TBT). Chunked prefill bounds the longest iteration to `max_num_batched_tokens`.
10. Clients are disconnecting mid-stream — timeouts, impatience, a crashing load generator — and every abort is GPU work you paid for and threw away.

</details>

**Stop line.** After A + the first experiments in Part C you can already fill the results tables and tell the ten-minute story. Part B is what turns "I measured" into "I know why".

---

# Part C — Experiments (2–3 h)

Run these against the raw engine *before* the gateway exists. That ordering is what makes the baseline honest and lets you say "the gateway added X ms" later. For each: write the hypothesis down **first**, then run, then record. A wrong hypothesis you noticed is a better story than a number you can't explain.

Common setup: one model, fixed `--max-model-len`, `temperature=0`, fixed `--ignore-eos` where you need exact token counts, and **warm up** before measuring (compile + CUDA-graph capture).

### E1 — Concurrency sweep (feeds the main results table)

```bash
mkdir -p results
for C in 1 8 32 64; do
  vllm bench serve --backend openai-chat --model mistralai/Mistral-7B-Instruct-v0.3 \
    --base-url http://localhost:8000 \
    --dataset-name random --input-len 512 --output-len 128 \
    --num-prompts 200 --max-concurrency $C --ignore-eos \
    --num-warmups 8 --percentile-metrics ttft,tpot,itl,e2el \
    --metric-percentiles 50,95,99 \
    --save-result --result-dir results/ --result-filename c$C.json
done
```

Record: TTFT p50/p95/p99, TPOT/ITL p99, output tok/s, request throughput, errors, and `running`/`waiting`/KV usage during the run.

Expected **shape** (numbers are ballpark for a 7B on an A10-class card — the shape is the lesson):
- TTFT ≈ flat and small up to the knee (a few hundred ms at most), then a knee and a cliff.
- Throughput rises, then plateaus once compute or KV saturates.
- TPOT per stream gets worse slowly with batch; **aggregate** tokens/s rises.
- `waiting` stays 0 until the knee, then grows monotonically.

If your TTFT is flat all the way to 64 with throughput still rising, you have not found the knee — raise concurrency or output length until you do. **The report is much better with a knee in it.**

### E2 — Prefill vs decode (the phase split)

Run the same sweep at `--input-len 32` and `--input-len 4096`, both `--output-len 128`.
Hypothesis: the short-prompt run is throughput-bound and cheap; the long-prompt run moves the cost into prefill, so TTFT explodes at the same concurrency while TPOT barely moves. Then cross-check `vllm:request_prefill_time_seconds` vs `_decode_time_seconds` in `/metrics`. This experiment is how you learn that "TTFT" and "tokens/s" are not one number.

### E3 — `--max-num-seqs` sweep

Restart with `--max-num-seqs 8`, then `--max-num-seqs 64` (and higher, 256, if KV allows), keeping everything else fixed. At 64 concurrent clients:
- low cap → `waiting` high, `running` pinned at the cap, KV usage moderate. TTFT grows, TPOT stays good.
- high cap → `running` large, KV usage near 1, preemptions appear, TPOT degrades and TTFT can get *worse* (thrashing).
Record KV usage and `waiting` for both. This is the experiment that shows you **the cap is a latency knob, not just a throughput knob** — exactly the insight the gateway formalises.

### E4 — Prefix caching on/off (shared prefix)

```bash
# server A: --no-enable-prefix-caching
# server B: default (on in V1)
# same 200 prompts, all sharing a ~1,500-token system prefix
```
Easiest way to get real overlap: `--dataset-name prefix_repetition` if your version has it, or hand-write a JSONL of identical system messages. Record TTFT p50/p95 and `prefix_cache_queries`/`hits`.

Expect a large win (prefill skipped for the shared prefix) — and expect **zero** win on unique prompts. Then run the same test with unique prompts and watch queries ≫ hits: that negative result is worth more in the write-up than the positive one, because it shows you know when not to use a feature.

### E5 — Chunked prefill on/off (the interference demo)

One long prompt (8k) against a background of steady short decodes. Then restart with `--no-enable-chunked-prefill` (you will also need a bigger `--max-num-batched-tokens`, and it may OOM — that is the point).
Hypothesis: with chunking off, every active stream freezes for the whole prefill (TBT spike of seconds); with chunking on, the stall is bounded to one chunk. Measure `inter_token_latency_seconds` p99 for the background requests. **This is the single best experiment in the file** — it is the mechanism behind the "p99 dominated by queueing, not the model" line, and it is a real engineering trade (chunking raises the long prompt's TTFT to protect everyone else's TBT).

### E6 — Goodput (the number that gets quoted)

Goodput = requests/s that meet a latency objective, not raw throughput. With the goodput objective (p99 TTFT < 2 s):

```bash
vllm bench serve ... --goodput ttft:2000   # check `vllm bench serve --help` on your version
```
Or compute it from the saved JSONs. Then say: *"raw throughput kept rising to 64, but goodput at p99<2 s peaked at ~32 and dropped after — the extra load was being paid for in latency."* That sentence is the whole project in one line.

### The client-side TTFT snippet (gateway-honest measurement)

Engine metrics measure from the engine's perspective. Your gateway measures from the socket. You need both, and you need to know the difference. ~30 lines:

```python
import asyncio, json, time
import httpx

URL = "http://localhost:8000/v1/chat/completions"
BODY = {
    "model": "mistralai/Mistral-7B-Instruct-v0.3",
    "messages": [{"role": "user", "content": "Explain prefill vs decode in two sentences."}],
    "max_tokens": 128, "temperature": 0.0, "stream": True,
    "stream_options": {"include_usage": True},
}

async def one(client, sem):
    async with sem:
        t0 = time.perf_counter()
        ttft, chunks, usage = None, 0, None
        async with client.stream("POST", URL, json=BODY) as r:
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("usage"):
                    usage = ev["usage"]
                ch = ev.get("choices") or []
                if ch and (ch[0].get("delta") or {}).get("content"):
                    ttft = ttft or time.perf_counter() - t0
                    chunks += 1
        total = time.perf_counter() - t0
        out = usage["completion_tokens"] if usage else chunks
        return ttft, total, out, chunks

async def main(n=64):
    sem = asyncio.Semaphore(n)
    async with httpx.AsyncClient(timeout=None) as c:
        rows = await asyncio.gather(*(one(c, sem) for _ in range(n)))
    ttfts = sorted(r[0] for r in rows if r[0])
    print(f"n={n} ttft p50={ttfts[len(ttfts)//2]:.3f}s "
          f"p99={ttfts[int(len(ttfts)*0.99)-1]:.3f}s "
          f"chunks={sum(r[3] for r in rows)}")

asyncio.run(main())
```

Keep this file. In weekend 2 you point it at the gateway, subtract the raw-engine TTFT, and you have the **overhead number** the gateway's non-functional requirements ask for (< 10 ms p99).

### Measurement traps (the honesty section)

1. **The first request is always slow** — compile, graph capture, workspace alloc, cuBLAS autotune. Never include it. Warm up.
2. **Client-side chunk count ≠ tokens.** SSE events can carry several tokens (`--stream-interval`); count tokens from `usage`, not from chunks, or your tok/s is wrong.
3. **Prefix cache contaminates sweeps.** Real traffic in a benchmark reuses the same prompts, so run E1 with unique prompts (or `--no-enable-prefix-caching`) unless you are explicitly testing the cache.
4. **Closed-loop benchmarks are optimistic.** `--max-concurrency` keeps exactly N clients in flight; a system under closed-loop load never over-queues. Real traffic is open-loop: use `--request-rate` (Poisson arrivals) for the honest tail.
5. **The load generator becomes the bottleneck** before the GPU does: Python GIL, TLS, JSON parsing. If TTFT is flat at 200 concurrency and CPU is at 100 %, suspect the client. Watch `top` on both sides.
6. **Prometheus histogram percentiles are interpolated** from coarse buckets. Use the bench JSON for p99, or read the raw bucket counts.
7. **Cross-run comparability is a trap.** Record model, vLLM version, GPU, `max-model-len`, `max_num_seqs`, `max_num_batched_tokens`, prefix-cache setting, prompt distribution, and whether streaming. A results table without those is a rumour.

---

# Part B — Deep dive (4–5 h)

Only after A + C. This is the layer that survives a hostile follow-up.

## B1. The scheduler

One iteration, in order:

1. **Budget check.** `max_num_batched_tokens` is the token budget for this forward pass.
2. **Running first.** Every running sequence that is decoding gets 1 token; sequences still in prefill get their next chunk. Those tokens come out of the budget first — **decode is prioritised over prefill**. This is deliberate: it protects TBT for the requests users are already reading.
3. **Then prefill from waiting.** Remaining budget goes to new requests, in order (FCFS by default; vLLM also has priority support). A long prompt that does not fit gets **chunked**: scheduled for as much as fits, rescheduled next iteration.
4. **Memory check.** Admitting a chunk requires KV blocks. None free → **preempt**.
5. **Preemption.** V1 preempts by **recompute**: the victim is pushed back to waiting and its KV blocks are freed; later it re-prefills. (V0 could also **swap** blocks to CPU; V1 dropped swap — swap moved the blocks over PCIe and pinned host memory, and recompute was usually cheaper for short-ish contexts. Know that the trade exists and why: recompute is `O(context)` compute, swap is `O(context)` PCIe; at current PCIe/NVLink ratios recompute wins.) **Preemption thrashing is the p99 cliff** you see in E3 when concurrency exceeds KV.
6. **Update.** Sample, append, count; finished sequences free their blocks.

Consequences worth stating:
- **A single very long prompt slows everyone a little** (one chunk of the shared budget) and one request a lot (its TTFT). Chunked prefill converts one huge stall into many small ones.
- **`max_num_batched_tokens` is the interference knob**, not just a memory knob: smaller budget = shorter stalls = worse prefill throughput. That is a dial labelled "fairness vs efficiency".
- **The scheduler is the real admission controller.** Everything your gateway does upstream of it is policy; the queue you see in `num_requests_waiting` is *after* vLLM already admitted the request.
- Recent vLLM builds have started exposing their own queue limits (`max_num_queued_reqs`, `max_num_queued_tokens`, `admission_rejections_total`, 503 on overflow). If you are on such a build, you have two layers of admission and you must decide which one returns the 429 — a genuinely good thing to raise in the interview.

## B2. KV cache manager and prefix caching

**Blocks.** A block pool allocated once at startup (size = whatever fits after weights and overhead, at `--gpu-memory-utilization`), addressed by a `KVCacheManager` and a free-block queue. Sizes are in blocks, not bytes, everywhere in the engine.

**Prefix caching (v1: on by default).** Each **full** block gets a hash over (parent block hash, the block's token ids, plus model-specific extras). On a new request, the scheduler walks the prompt block by block, hashes, and looks up the block pool: a hit means those blocks are already in GPU memory and can be **shared by reference** — the prompt's prefill is skipped for that prefix. Eviction is LRU when the free queue runs dry. Counters: `prefix_cache_queries` (tokens looked up) and `prefix_cache_hits` (tokens served from cache) — both are **token**-based, so hit rate = hits / queries is the share of prompt tokens you did not have to prefill.

When it pays: shared system prompts, multi-turn chat, few-shot templates, RAG with a fixed instruction block, agent loops re-sending the same context. When it does not: unique prompts (hit rate ~0, you pay hashing and block-table overhead), prefixes shorter than a block (nothing to hash at block granularity), or under memory pressure where cached blocks get evicted before reuse (the cache competes with *running* requests for the same pool — a real trade-off, not free).

Two deep facts worth having:
- **Cache-aware routing.** Because the cache lives in one replica's GPU memory, a cache hit only happens if the request lands on the replica that holds those blocks. That is why router/gateway level routing (hash the prefix, sticky routing, cache-aware load balancing) is a real production topic — and it is exactly 05's design drill #4.
- **It is a side channel.** Prefix-cache hits are observable through latency, so two tenants sharing a replica can learn whether a prompt was served before. The known mitigation is per-tenant cache namespaces/salts. If you can say "prefix caching is a timing side channel across tenants", you are operating at a level most candidates do not reach — and it is relevant, since Mistral serves many customers on shared infrastructure.

## B3. Kernels, graphs, and why the first request is slow

- **Attention backends.** vLLM dispatches to FlashAttention, FlashInfer, or a Triton fallback, chosen per GPU/arch/dtype. Two kernels matter: a **dense** one for prefill (all prompt tokens at once) and a **paged** one for decode (gather K/V through the block table, one query token per sequence). Same model, two different performance regimes — and the backend choice is a real throughput difference on the same GPU.
- **CUDA graphs.** Python + kernel-launch overhead per iteration is tens of microseconds to milliseconds; decode is tiny compute, so launch overhead is a large fraction. vLLM captures the whole forward pass into a CUDA graph for a set of batch sizes and replays it. `--enforce-eager` disables that (useful for debugging, slower in production). This is also why **batch sizes are bucketed/padded to captured sizes** — a detail that explains small throughput steps in your sweeps.
- **torch.compile / V1 compilation.** Larger graphs, fused ops, but a slow first compile. Warmup exists precisely for this. First-request latency of many seconds is compilation, not the model.
- **Why this matters to your numbers:** at low concurrency, wall-clock per token is dominated by **CPU-side overhead**, not by GPU maths. This is why small-model serving is often CPU-bound, and why "same tokens/s at concurrency 1 and 8" can be real: the GPU was never the limit.

## B4. The request path, streaming, and the exact meaning of TTFT

- **SSE framing:** `data: {json}\n\n` per event, terminator `data: [DONE]`. The engine emits one event per streamed output step; `--stream-interval N` batches N tokens per event. Your gateway must pass bytes through without re-serialising (that is where 10 ms goes: JSON decode + encode per chunk).
- **Chunk ≠ token** (again, because it is the #1 measurement error).
- **Aborts.** Client disconnect → vLLM stops the sequence and increments `finished_reason="abort"`. GPU time already spent is gone. In the gateway, this is why you must propagate client disconnects to the upstream (not just `finally: close()` on the HTTP client) and why a naive retry on a dropped stream doubles your token bill.
- **TTFT definition depends on who measures it.** Engine-side TTFT starts when the engine receives the request (after HTTP parse, template, tokenise); client-side includes network + gateway. A gap of 20–50 ms between them is normal, and your < 10 ms gateway target is only measurable against the client-side number with the engine held constant.
- **Stop conditions:** `max_tokens`, `stop` strings, EOS, abort. `finished_reason="length"` means you truncated — your metering and your latency percentiles are both affected by which reason dominates. Always report the distribution.
- **`stream_options.include_usage`** gives you exact prompt/completion token counts in the final event — no tokenizer needed in the gateway. Use it; a tokenizer in the hot path is a latency bug and a maintenance liability.
- **Speculative decoding** (bonus vocabulary): a small draft model proposes k tokens, the big model verifies them in one pass. Same output distribution, higher tokens/s when acceptance is high, worse when it is not — a pure throughput-vs-compute trade, and a good example of "the engine is also a scheduler of models".

## B5. V0 → V1, and where the engine is going

V1 (early 2025, now the default) is a rewrite of the core worth ~10 minutes of reading, because it explains half the flags people argue about:
- **Unified scheduler** — one scheduler for prefill and decode, replacing V0's separate scheduler paths. Chunked prefill and prefix caching became defaults.
- **No swap** — recompute-only preemption (see B1).
- **Lower CPU overhead / async scheduling** — the engine loop was reshaped to keep the GPU fed; at high QPS with small models, CPU overhead was the binding constraint.
- **Multiprocessing/DP improvements**, `vllm serve` as the single entrypoint.

Where it is going, in one line each (enough to be credible, no more):
- **Disaggregated prefill/decode** — run prefill on one pool and decode on another, connected by a KV transfer (NIXL/RDMA). Each phase gets hardware shaped for its bottleneck; the cost is the KV transfer and a harder scheduler. This is the current frontier and probably what a team like Mistral's actually runs.
- **KV offloading / KV stores** — spill blocks to CPU/remote storage to stretch effective context or reuse across sessions.
- **Quantised KV cache** (FP8) — halves KV bytes, i.e. doubles concurrency, at some quality cost.
- **Better attention backends and MoE kernels** — per-hardware wins; not your layer, but know the names.

## B6. Read the code (3–4 h, in this order)

Paths move between releases; search the symbol names instead of trusting the paths.

| # | Where | What to look for |
|---|---|---|
| 1 | `vllm/entrypoints/openai/serving_chat.py`, `serving_engine.py` | HTTP → engine: template, tokenise, sampling params, SSE generator, usage |
| 2 | `vllm/v1/engine/async_llm.py`, `core.py` | the async boundary and the **engine core loop** (`step()`): schedule → execute → update |
| 3 | `vllm/v1/core/sched/scheduler.py` | `schedule()`: budget, decode-first, chunking, preemption, prefix-cache lookup. **The file that matters** |
| 4 | `vllm/v1/core/kv_cache_manager.py`, `block_pool.py`, `kv_cache_utils.py` | block allocation, free queue, hashing, LRU eviction |
| 5 | `vllm/v1/worker/gpu_model_runner.py` | batch assembly, input prep, CUDA-graph capture/replay, `execute_model` |
| 6 | `vllm/v1/attention/backends/flash_attn.py` | block table → attention metadata; the paged path |
| 7 | `vllm/config/scheduler.py`, `cache.py` | the defaults you keep asking about, with their docstrings |

Read (3) twice: once top-down for the control flow, once for the preemption and chunking branches. You do not need to understand the kernels; you need to be able to describe the loop on a whiteboard — which is a live possibility in a deep-dive round.

## B7. The paper trail (skim, don't study)

| Paper | One line | Read if |
|---|---|---|
| **Orca** (OSDI'22) | continuous/iteration-level batching | you want the origin of the core idea |
| **PagedAttention / vLLM** (SOSP'23) | KV as paged memory; 60–80 % waste → < 4 %; 2–4× throughput | **yes** — this is the vocabulary of the role |
| **Sarathi-Serve** (OSDI'24) | chunked prefill + stall-free batching; the TTFT-vs-TBT trade | **yes** — it formalises E5 |
| **DistServe** (OSDI'24) / **Splitwise** (ISCA'24) | prefill/decode disaggregation | you want to talk about fleet design |
| **SGLang / RadixAttention** (NeurIPS'24) | radix-tree prefix sharing + cache-aware scheduling | you want the prefix-caching depth |
| **FlashAttention** (NeurIPS'22) | IO-aware exact attention | you want to understand *why* memory bandwidth rules |
| **Speculative decoding** (Leviathan'22 / Chen'23) | draft-verify, same distribution, more tok/s | bonus |
| **AWQ** (MLSys'24) / **GPTQ** (ICLR'23) | 4-bit weight quantisation | you need 7B on 16 GB |
| **Mooncake** (FAST'25) | KVCache-centric disaggregated serving | bonus, fleet-level thinking |

You are not expected to derive any of it. You are expected to know **what problem each one solved**, in one sentence, and to have an opinion about which one your project exercises.

## B8. From one GPU to a fleet

- **Tensor parallel (TP):** shard each layer across N GPUs; every layer needs an all-reduce per step → **needs NVLink**, hates PCIe. TP=8 for a 70B on 8×H100 is standard. TP also *reduces* KV per GPU, which raises concurrency — the reason people say "TP is a memory and latency lever, not just a fit lever".
- **Pipeline parallel (PP):** split layers into stages; cheaper interconnect, worse latency and bubble handling; used when TP cannot fit or the interconnect is weak.
- **Data parallel (DP):** independent replicas; the simplest scaling story and the one your gateway sees. This is where **routing** becomes the product: least-outstanding, KV/cache-aware, model-affinity, tenant-affinity.
- **Heterogeneous fleet:** different GPU generations → different tokens/s per replica → naive round-robin overloads the slow ones. Least-outstanding or latency-aware routing is not optional. (05's drill #4.)
- **Canary:** route a small fraction to the new model version; compare TTFT/goodput/error rate, roll back on regression. In your project this is a weighted split — say what you would *measure* to decide to promote, not just how you split.

---

# Interview drill: the 12 answers you must own

Say each in ≤ 30 s, out loud, without notes. These are the follow-ups that separate "ran a benchmark" from "understands serving".

1. **"Walk me through what happens to one request."** HTTP → template → tokenise → scheduler (waiting) → admitted when KV blocks and token budget allow → prefill chunk(s) → decode one token per iteration → detokenise → SSE; finish on EOS/length/abort; blocks freed.
2. **"Why does TTFT grow with load but TPOT not as much?"** TTFT includes queue wait plus prefill; TPOT is one decode step. Rising load lengthens the queue (TTFT) before it lengthens a step (TPOT) — until the batch gets so big that compute per step grows.
3. **"What happens when the KV cache fills up?"** Admission stops; running sequences get preempted (recompute) and requeued; you enter thrashing — TTFT and TBT both blow up. Levers: cap concurrency, shorten context, quantise KV, more GPUs, or shed upstream. Say "preemption thrashing" and "admission control" in the same breath.
4. **"Why not just set max-num-seqs to 1024?"** Past KV capacity, extra concurrency buys preemption, not throughput. It is a cap, and the memory ratio is the real limit. (Back it with your E3 numbers.)
5. **"Explain PagedAttention."** Fixed blocks, block table, no reservation, < 4 % waste, sharing by reference → prefix caching.
6. **"Why is decode the expensive part?"** Not FLOPs — bytes. Every step reads the weights and the KV of every sequence in the batch to produce one token each. Bandwidth, not compute.
7. **"What does prefix caching actually save?"** Prefill compute for a shared prefix; nothing at all if prompts are unique, and it competes for the same KV pool as running requests.
8. **"Why is a 32k-token prompt dangerous?"** 128 KiB/token → 4 GiB for one sequence on a 24 GB card, plus an unchunked prefill that stalls every decoder. Chunking bounds the stall; admission bounds the memory.
9. **"p99 TTFT doubled overnight, p50 unchanged. Where do you look?"** Queue tail: a new tenant/route sending long prompts or long outputs, a replica out of rotation, a client that stopped disconnecting its aborted streams, prefix-cache hit rate collapse (cache-aware routing broken), a canary with a smaller `max-model-len`. In that order: queue depth by route, prefill vs decode split, per-replica metrics, hit rate.
10. **"Your gateway returns 429. What should the engine return?"** 503 when it has no capacity (queue full) vs 429 when *this client* is over quota — different signals, different retry behaviour, different Retry-After. Two layers of admission must not fight.
11. **"Can you retry a streamed request?"** Only before the first byte reaches the client. After that, retrying duplicates tokens or corrupts the stream; you can only abort and surface the error. This is gateway story point #4 — now you can say *why* it's true.
12. **"What surprised you?"** Have one real answer from your own tables: goodput peaking while throughput kept rising, p99 dominated by queueing, prefix cache winning on a synthetic workload and losing on realistic unique prompts. Never invent it — the follow-up is immediate.

---

# Definition of done

- [ ] vLLM pinned and launched; version, GPU and model recorded.
- [ ] The KV arithmetic done by hand for my GPU **before** launching, and the predicted concurrency written down.
- [ ] Part A self-check ≥ 9/10, closed book.
- [ ] E1–E4 run; E5 run (or attempted and the failure diagnosed); E6 goodput computed.
- [ ] the three results tables filled, with the fixed-coefficients footer (model, version, GPU, context, concurrency cap, cache setting, streaming).
- [ ] At least one **negative** result (something that did not help) explained.
- [ ] `scheduler.py` read twice; the engine loop describable on a whiteboard in 90 s.
- [ ] The 12 drill answers said out loud, once, without notes.
- [ ] One sentence I can say that is mine and not from a blog: "the number that surprised me was ___ because ___."

# Sources

**Primary, in the order to read them**
- [vLLM docs — design: PagedAttention](https://docs.vllm.ai/en/latest/design/paged_attention/)
- [vLLM docs — design: metrics](https://docs.vllm.ai/en/latest/design/metrics/) (the `/metrics` contract used above)
- [vLLM docs — prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)
- [vLLM docs — engine args](https://docs.vllm.ai/en/latest/configuration/engine_args/) · [optimization & tuning](https://docs.vllm.ai/en/latest/configuration/optimization/)
- [vLLM V1 blog post](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html) — why the core was rewritten
- [vLLM GitHub](https://github.com/vllm-project/vllm) — `vllm/v1/core/sched/scheduler.py` is the file to read
- [vLLM benchmarks: `vllm bench serve`](https://docs.vllm.ai/en/latest/api/vllm/benchmarks/serve/) — the flags in Part C

**Papers** — PagedAttention/vLLM (SOSP'23), Orca (OSDI'22), Sarathi-Serve (OSDI'24), DistServe (OSDI'24), SGLang/RadixAttention (NeurIPS'24), FlashAttention (NeurIPS'22). Skim the first three; the rest are for vocabulary.

**Blogs worth 20 minutes each**
- [DistServe blog](https://hao-ai-lab.github.io/blogs/distserve) — where "goodput" comes from; connects E6 to the literature.
- Any "TTFT vs TBT vs throughput" explainer from a serving company (Baseten, Together, Fireworks, Databricks) — pick one, they all make the same point: the latency/throughput/cost triangle is one trade-off seen from three sides.
