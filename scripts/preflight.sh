#!/usr/bin/env bash
# What the GPU can actually give vLLM right now. Run before serve.sh on this machine:
# the 2060 also drives the display, so 0.75 is a claim about free VRAM, not a constant.
set -euo pipefail

command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found — are you inside WSL with the driver installed?" >&2; exit 1; }

name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
line=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | head -1)
total=$(echo "$line" | cut -d, -f1 | tr -d ' ')
used=$(echo "$line" | cut -d, -f2 | tr -d ' ')
free=$((total - used))

echo "GPU : $name"
echo "VRAM: ${used} MiB used / ${total} MiB total -> ${free} MiB free"
echo

python3 - "$total" "$free" <<'EOF'
import sys
total, free = int(sys.argv[1]), int(sys.argv[2])
need_mib = 0.75 * total                      # serve.sh's startup free-VRAM check
headroom = free / total * 0.93               # largest utilisation that would start now
print(f"serve.sh needs {need_mib/1024:.1f} GiB free at launch (0.75 x {total/1024:.0f} GiB)")
print(f"free now      {free/1024:.1f} GiB -> {'OK' if free >= need_mib else 'NOT ENOUGH — close GPU-heavy apps or lower GPU_MEM'}")
print(f"largest utilisation that would start now: {headroom:.2f}")
print()
print("Weights for Qwen2.5-1.5B fp16 are ~3.1 GiB; the KV pool is the explicit 768M in serve.sh.")
print("Once the desktop frees more VRAM: KV_BYTES=1600M GPU_MEM=0.95 ./scripts/serve.sh")
EOF

echo
if ss -ltn 2>/dev/null | grep -q ':8000 '; then
  echo "port 8000: ALREADY IN USE (an old engine? check: ss -ltnp | grep 8000)"
else
  echo "port 8000: free"
fi
