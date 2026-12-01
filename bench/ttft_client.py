#!/usr/bin/env python3
"""Client-side TTFT, measured from the socket (PLAN.md Part C, "gateway-honest measurement").

Engine-side TTFT starts once vLLM has parsed the request. This timer starts when
the client sends it, so it includes anything in front of the engine. In weekend 2
you point it at the gateway, hold the engine constant, and the difference is the
overhead the gateway's non-functional requirement bounds at < 10 ms p99.

Run it with the engine venv (needs httpx):
    ~/.venvs/vllm/bin/python bench/ttft_client.py --n 64
    ~/.venvs/vllm/bin/python bench/ttft_client.py --url http://localhost:8001 --n 32
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import httpx


def pct(values: list[float], p: float) -> float:
    """Nearest-rank percentile. Deliberately simple: n is small and this is not a SLO calculator."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((p / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


async def one(client: httpx.AsyncClient, sem: asyncio.Semaphore, url: str, body: dict) -> dict:
    async with sem:
        t0 = time.perf_counter()
        ttft = None
        chunks = 0
        usage = None
        async with client.stream("POST", url, json=body) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("usage"):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if choices and (choices[0].get("delta") or {}).get("content"):
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks += 1
        total = time.perf_counter() - t0
        completion = usage["completion_tokens"] if usage else chunks
        return {"ttft": ttft, "total": total, "completion_tokens": completion, "chunks": chunks}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--model", default="qwen2.5-1.5b-instruct")
    ap.add_argument("--n", type=int, default=64, help="number of concurrent clients")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--prompt", default="Explain prefill vs decode in two sentences.")
    args = ap.parse_args()

    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    sem = asyncio.Semaphore(args.n)
    async with httpx.AsyncClient(timeout=None) as client:
        t0 = time.perf_counter()
        rows = await asyncio.gather(*(one(client, sem, args.url, body) for _ in range(args.n)))
        wall = time.perf_counter() - t0

    ttfts = [r["ttft"] for r in rows if r["ttft"] is not None]
    tokens = sum(r["completion_tokens"] for r in rows)
    chunks = sum(r["chunks"] for r in rows)
    summary = {
        "n": args.n,
        "ok": len(ttfts),
        "ttft_p50_s": round(pct(ttfts, 50), 4),
        "ttft_p95_s": round(pct(ttfts, 95), 4),
        "ttft_p99_s": round(pct(ttfts, 99), 4),
        "wall_s": round(wall, 3),
        "output_tokens": tokens,
        "output_tokens_per_s": round(tokens / wall, 1) if wall else None,
        "sse_events": chunks,
        "tokens_per_sse_event": round(tokens / chunks, 2) if chunks else None,
    }
    print(json.dumps(summary, indent=2))
    print()
    print("Remember: SSE events != tokens. The token count above comes from usage.")


if __name__ == "__main__":
    asyncio.run(main())
