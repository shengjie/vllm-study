# A2 — KV arithmetic for this GPU

The plan's instruction: do this **once, on paper, before you launch anything**. Four minutes, and it is the difference between reporting numbers and understanding them.

```
KV bytes/token = 2 (K and V) x n_layers x n_kv_heads x head_dim x bytes_per_element
```

For `Qwen/Qwen2.5-1.5B-Instruct` from its real `config.json` (28 layers, 2 KV heads, hidden 1536 / 12 heads → head_dim 128, fp16):

```
2 x 28 x 2 x 128 x 2 = 28,672 bytes = 28 KiB per token, per sequence
```

## Prediction — write this before E1

(The setup smoke launch happened first and already proved the arithmetic below. The exercise still matters: commit to the knee **before** measuring it, so E1 can prove you wrong.)

Model: ____ · layers ___ / KV heads ___ / head_dim ___ / KV dtype ___

| Context per sequence | KV/token | KV for the sequence | Predicted concurrent sequences |
|---|---|---|---|
| 512 | | | |
| 2,048 | | | |
| 4,096 | | | |

Predicted `num_requests_waiting` knee at concurrency ≈ ____. Written: ____.

## The arithmetic — script output

`python scripts/kv_math.py` (presets from the plan's table, 6 GB at 0.85 with 0.7 GB overhead — i.e. the *paper plan*):

```
KV budget          : 1.5 GiB  ->  57,354 KV tokens
KV per token       : 28.0 KiB

  context   KV / sequence  concurrency
      512        14.0 MiB        112.0
     2048        56.0 MiB         28.0
     4096       112.0 MiB         14.0
     8192       224.0 MiB          7.0
    32768       896.0 MiB          1.8
```

That plan does **not** survive contact with this desktop (see [environment.md](environment.md)): the engine needs ~3.06 GiB for weights plus ~1.15 GiB of activations and CUDA graphs, and the desktop holds 1–2 GiB. The setup therefore runs an explicit `--kv-cache-memory-bytes 768M`:

```
0.75 GiB / 28 KiB = 28,087 KV tokens by arithmetic
engine reports       28,032 tokens      (block granularity + allocator bookkeeping, 0.2% less)
```

| Context per sequence | KV for the sequence | Sequences the pool allows |
|---|---|---|
| 512 | 14 MiB | ~54 (but `--max-num-seqs 32` caps the batch first) |
| 2,048 | 56 MiB | ~13 |
| 4,096 | 112 MiB | ~6.8 |

## Check against the engine's own numbers

From the startup log of the working configuration ([evidence/serve-startup-ok-768m.log](evidence/serve-startup-ok-768m.log)):

```
Initial free memory 4.94 GiB, reserved 0.75 GiB memory for KV Cache as specified by
kv_cache_memory_bytes config and skipped memory profiling.
GPU KV cache size: 28,032 tokens, Maximum concurrency for 4,096 tokens per request: 6.84x
```

| | Predicted | Engine reported | Delta | Explanation |
|---|---|---|---|---|
| KV tokens | 28,087 (0.75 GiB / 28 KiB) | 28,032 | −55 (−0.2%) | KV is allocated in fixed blocks, plus per-block metadata |
| concurrency @ 4k ctx | 6.86 | 6.84 | −0.02 | same block rounding |

## Where these conclusions show up in the experiments

- `--max-model-len` is a memory knob → E2's long-prompt run: TTFT explodes while the KV pool, not the model, is the binding constraint.
- Concurrency is a memory ratio → E3: `--max-num-seqs` 8 vs 64 moves **latency**, not capacity.
- KV starvation is the thing to admit against → weekend 2's gateway.
