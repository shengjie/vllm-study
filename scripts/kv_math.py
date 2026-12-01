#!/usr/bin/env python3
"""KV-cache arithmetic from PLAN.md A2. Stdlib only — runs on Windows Python or the WSL venv.

    KV bytes/token = 2 (K and V) x n_layers x n_kv_heads x head_dim x bytes_per_element

Do this by hand before launching (the plan says four minutes; it is the difference
between reporting numbers and understanding them), then check it here.

    python scripts/kv_math.py                          # Qwen2.5-1.5B on a 6 GB card
    python scripts/kv_math.py --gpu-gb 24 --util 0.9   # the rented-A10G afternoon
    python scripts/kv_math.py --preset mistral-7b --gpu-gb 24
    python scripts/kv_math.py --layers 32 --kv-heads 8 --head-dim 128 --kv-dtype fp16
"""

from __future__ import annotations

import argparse

# Values transcribed from PLAN.md A2's table; verify against the model's config.json
# (notes/kv-arithmetic.md records the check for the model actually in use).
PRESETS = {
    "qwen2.5-1.5b": {"layers": 28, "kv_heads": 2, "head_dim": 128, "params_b": 1.54},
    "qwen2.5-3b": {"layers": 36, "kv_heads": 2, "head_dim": 128, "params_b": 3.09},
    "mistral-7b": {"layers": 32, "kv_heads": 8, "head_dim": 128, "params_b": 7.25},
}

DTYPES = {"fp32": 4, "fp16": 2, "bf16": 2, "fp8": 1}


def human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} TiB"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS), default="qwen2.5-1.5b")
    ap.add_argument("--layers", type=int)
    ap.add_argument("--kv-heads", type=int)
    ap.add_argument("--head-dim", type=int)
    ap.add_argument("--params-b", type=float, help="billions of parameters (for the weights footprint)")
    ap.add_argument("--kv-dtype", choices=sorted(DTYPES), default="fp16")
    ap.add_argument("--weight-dtype", choices=sorted(DTYPES), default="fp16")
    ap.add_argument("--gpu-gb", type=float, default=6.0)
    ap.add_argument("--util", type=float, default=0.85)
    ap.add_argument("--overhead-gb", type=float, default=0.7, help="CUDA context + runtime, measured ~0.7 GB here")
    args = ap.parse_args()

    p = dict(PRESETS[args.preset])
    if args.layers is not None:
        p["layers"] = args.layers
    if args.kv_heads is not None:
        p["kv_heads"] = args.kv_heads
    if args.head_dim is not None:
        p["head_dim"] = args.head_dim
    if args.params_b is not None:
        p["params_b"] = args.params_b

    kv_bytes = DTYPES[args.kv_dtype]
    weight_bytes = DTYPES[args.weight_dtype]

    kv_per_token = 2 * p["layers"] * p["kv_heads"] * p["head_dim"] * kv_bytes
    weights = p["params_b"] * 1e9 * weight_bytes
    budget_bytes = args.gpu_gb * 1024**3
    kv_budget = budget_bytes * args.util - weights - args.overhead_gb * 1024**3
    kv_tokens = int(kv_budget // kv_per_token) if kv_budget > 0 else 0

    print(f"preset             : {args.preset}  ({p['layers']} layers, {p['kv_heads']} KV heads, head_dim {p['head_dim']})")
    print(f"dtypes             : kv={args.kv_dtype} weights={args.weight_dtype}")
    print(f"GPU / util         : {args.gpu_gb:.0f} GB x {args.util:.2f} = {human(budget_bytes * args.util)}")
    print(f"weights            : {human(weights)}")
    print(f"runtime overhead   : {args.overhead_gb:.1f} GB")
    print(f"KV budget          : {human(max(kv_budget, 0))}  ->  {kv_tokens:,} KV tokens")
    print()
    print("KV per token       :", human(kv_per_token))
    print()
    print(f"{'context':>9}  {'KV / sequence':>14}  {'concurrency':>11}")
    for ctx in (512, 2048, 4096, 8192, 32768):
        seq = ctx * kv_per_token
        conc = kv_budget / seq if kv_budget > 0 else 0
        print(f"{ctx:>9}  {human(seq):>14}  {conc:>11.1f}")

    print()
    print("Read this as: concurrency is a memory ratio, not a config value.")
    print("--max-num-seqs only caps it; the KV pool is the real limit.")


if __name__ == "__main__":
    main()
