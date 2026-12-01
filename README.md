# vllm-study

Working repo for the vLLM study step — [PLAN.md](PLAN.md) — Part A (essential) → Part C (experiments) → Part B (deep dive).

The numbers measured here are the **engine control** for a gateway project (measured separately): weekend 1 says *measure before you write any service code*, so this repo exists first, on its own, with no gateway in front of it. In weekend 2 the gateway is inserted and the delta is the gateway's overhead.

The study plan lives in [PLAN.md](PLAN.md); this repo holds the artifacts and results.

## Status

- **2026-11-29 — environment set up and smoke-tested** on the RTX 2060. Verified versions in [notes/environment.md](notes/environment.md).
- **Experiments E1–E6: not run yet.** [CHECKLIST.md](CHECKLIST.md) tracks the plan's definition of done.
- [RESULTS.md](RESULTS.md) is a skeleton with the fixed-coefficients footer; fill it as the experiments land.

## Environment (verified on this machine)

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 2060, 6144 MiB, Turing **sm_75** |
| Driver | 581.80 (Windows) |
| Engine host | **WSL2 Ubuntu 24.04** — GPU passthrough confirmed (`nvidia-smi` inside WSL) |
| Python (engine) | 3.12.3, `/usr/bin/python3` in WSL |
| venv | `~/.venvs/vllm` — WSL-native, deliberately outside this repo (fast FS, no `/mnt/d` permission surprises) |
| vLLM | **0.34.0** (torch 2.14.0+cu130) — pinned in [requirements.txt](requirements.txt) |
| Model | `Qwen/Qwen2.5-1.5B-Instruct`, fp16, snapshot `989aa798…` |
| KV budget | **768 MiB explicit** (`--kv-cache-memory-bytes`) = 28,032 tokens; 6.84x at 4k ctx |
| Desktop VRAM | 1–2 GiB in use at idle (Chrome/Steam/…), which is why the launch flags differ from the plan |
| Docker | **not installed** — this repo uses the `pip` launch path the plan explicitly allows |

vLLM has no native-Windows support, and the plan's warning about that yak is real: the engine runs in WSL2. There is no Docker/container runtime on this box, so the Docker command in the plan is kept only as a comment in [scripts/serve.sh](scripts/serve.sh).

## Quick start

From Windows PowerShell:

```powershell
# optional: what the GPU can give right now (desktop apps share the 6 GB)
wsl -d Ubuntu -- bash -lc 'cd /mnt/d/github/vllm-study && ./scripts/preflight.sh'

# terminal 1 — the engine (foreground; Ctrl-C stops it; ~1 min cold, ~30 s from the compile cache)
wsl -d Ubuntu -- bash -lc 'cd /mnt/d/github/vllm-study && ./scripts/serve.sh'

# terminal 2 — once it says "Application startup complete"
wsl -d Ubuntu -- bash -lc 'cd /mnt/d/github/vllm-study && ./scripts/smoke.sh'
wsl -d Ubuntu -- bash -lc 'cd /mnt/d/github/vllm-study && ./scripts/metrics.sh'
```

Then E1 (concurrency sweep 1/8/32/64), writing JSON under `results/`:

```powershell
wsl -d Ubuntu -- bash -lc 'cd /mnt/d/github/vllm-study && TAG=e1 ./scripts/bench-sweep.sh'
```

Or work inside WSL (`wsl -d Ubuntu`, then `cd /mnt/d/github/vllm-study`). Every `scripts/*.sh` is path-independent — it locates the repo from its own location.

## Layout

| Path | Purpose |
|---|---|
| [CHECKLIST.md](CHECKLIST.md) | the plan's definition of done, as checkboxes |
| [RESULTS.md](RESULTS.md) | the three results tables plus the fixed-coefficients footer |
| [scripts/setup-wsl.sh](scripts/setup-wsl.sh) | idempotent venv + `pip install` from `requirements.txt` (fresh machine) |
| [scripts/serve.sh](scripts/serve.sh) | workhorse launch: Qwen2.5-1.5B fp16, 4096 ctx, util-check 0.75, explicit 768M KV, 32 seqs; every knob overridable by env var |
| [scripts/preflight.sh](scripts/preflight.sh) | free-VRAM check before launching, plus the largest utilisation that will start right now |
| [scripts/smoke.sh](scripts/smoke.sh) | waits for readiness, then `/v1/models`, non-streamed chat, streamed chat with `usage` |
| [scripts/metrics.sh](scripts/metrics.sh) | the `/metrics` lines that matter (A6) and the TTFT buckets |
| [scripts/bench-sweep.sh](scripts/bench-sweep.sh) | E1/E2/E3 concurrency sweep → `results/<stamp>-<tag>/c<N>.json` |
| [scripts/kv_math.py](scripts/kv_math.py) | A2 arithmetic: KV bytes/token, KV budget, concurrency at 512/2k/8k/32k |
| [bench/ttft_client.py](bench/ttft_client.py) | client-side TTFT — the gateway-honest number, reuse in weekend 2 |
| [notes/environment.md](notes/environment.md) | verified host/engine facts and how each was verified |
| [notes/kv-arithmetic.md](notes/kv-arithmetic.md) | pre-launch prediction, checked against the model's real `config.json` |
| [notes/part-a-selfcheck.md](notes/part-a-selfcheck.md) | closed-book A7 self-check and score |
| [notes/part-b-code-notes.md](notes/part-b-code-notes.md) | B6 reading log for the seven files |
| [notes/drill-answers.md](notes/drill-answers.md) | the 12 drill answers, said out loud in ≤ 30 s each |
| [notes/evidence/](notes/evidence/) | tracked startup logs (the 0.85 failure and the working 768M run) and the smoke bench JSON |
| `results/` | bench JSON (kept) and run logs (`results/logs/`, untracked) |

## Why this model on this GPU

6 GB and sm_75 decide everything (the plan's "Four Turing facts"):

- **No bf16** → `--dtype float16`.
- **No FlashAttention** (needs sm_80+) → Triton attention backend. Same semantics, slower; the "no FA" warning at startup is expected.
- **No FP8 KV** (needs sm_89+) → KV bytes are fixed by context length. The A2 arithmetic is the only real lever.
- **7B fp16 does not fit**: 14.5 GB of weights on a 6 GB card. Even 7B-AWQ leaves ~0.4 GB of KV — one or two sequences, usually OOM.

So the workhorse is `Qwen/Qwen2.5-1.5B-Instruct`, exactly as the plan prescribes for 6 GB. Measured rather than assumed: 3.06 GiB of weights, 28 KiB of KV per token, and — because the desktop owns 1–2 GiB and CUDA graphs/activations cost ~1.15 GiB — an explicit **768 MiB KV pool = 28,032 tokens**. That is ~13 concurrent 2k-context sequences, and ~54 at 512 tokens if KV were the only limit (with `--max-num-seqs 32` the batch cap binds first). Expect the knee in the 16–64 range, not at 200.

Two launch facts the plan does not predict (the version note earns its keep here): `--gpu-memory-utilization 0.85` fails with *no available memory for the cache blocks* on this desktop, and 0.34's extensible KV planner will not size the cache for you when other processes hold VRAM. [scripts/serve.sh](scripts/serve.sh) therefore sets `--kv-cache-memory-bytes 768M` and keeps 0.75 only as the startup free-VRAM check; the full accounting is in [notes/environment.md](notes/environment.md).

The canonical 7B numbers still belong on rented 24 GB hardware for one afternoon, with the plan's footer recorded. "Measured on a rented A10G, iterated on a 2060 at home" is a credible sentence; inventing numbers is not.

## House rules (from PLAN.md)

1. **Benchmark on this PC**, never across the LAN — a Wi-Fi hop is tens of ms of jitter you will misread as gateway overhead.
2. **Warm up** (`--num-warmups`) and never measure the first request.
3. **Count tokens from `usage`**, not from SSE chunks (`--stream-interval` decouples them).
4. **Record the footer fields** in [RESULTS.md](RESULTS.md) or the numbers are a rumour.
5. **Write the hypothesis before the run.** A wrong hypothesis you noticed is a better story than a number you cannot explain.

## Study mapping

| Plan section | Where it lives here |
|---|---|
| A1–A4 (concepts) | no artifact — be able to say them out loud |
| A2 (KV arithmetic) | [notes/kv-arithmetic.md](notes/kv-arithmetic.md), [scripts/kv_math.py](scripts/kv_math.py) |
| A5 (run it) | [scripts/serve.sh](scripts/serve.sh), [scripts/smoke.sh](scripts/smoke.sh) |
| A6 (dashboard) | [scripts/metrics.sh](scripts/metrics.sh) |
| A7 (self-check) | [notes/part-a-selfcheck.md](notes/part-a-selfcheck.md) |
| E1/E2/E3 | [scripts/bench-sweep.sh](scripts/bench-sweep.sh) → `results/` → [RESULTS.md](RESULTS.md) |
| E4/E5 | restart `serve.sh` with `EXTRA="--disable-prefix-caching"` / `EXTRA="--disable-chunked-prefill ..."` (0.34 names; the doc's `--no-enable-…` forms are older) |
| E6 (goodput) | `EXTRA="--goodput ttft:2000"` — verified flag on 0.34 (prints `Request goodput (req/s)`) |
| Client TTFT | [bench/ttft_client.py](bench/ttft_client.py) |
| Part B (code) | [notes/part-b-code-notes.md](notes/part-b-code-notes.md) |
| 12 drills | [notes/drill-answers.md](notes/drill-answers.md) |
