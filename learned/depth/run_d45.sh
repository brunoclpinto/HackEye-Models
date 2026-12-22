#!/usr/bin/env bash
# HKM26.1.5 resolution fine-tunes of the FastViT pilot, one after the other, resumable (a finished run is skipped, an interrupted one resumes).
#   nohup learned/depth/run_d45.sh [<WxH> ...] > ~/media/hackeye-models/learned/depth/student/d45.log 2>&1 &     default: 640x352 960x544 1280x736
# Each run: --init the pilot best, LR x0.3, 6000 steps, EMA 0.999, eval every 1000, early stop as always, batch 24 kept by accumulation
# (micro-batch 24 / 8 / 6 at 640 / 960 / 1280 wide). Waits for free VRAM (the machine may be gaming). The best EMA is kept as
# student/Depth-HKM26.1.5-fastvit-<WxH>.pt, the run directory keeps log.jsonl / config.json / eval files (last.pt and best.pt are removed after the copy).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HOME/media/hackeye-models/learned/depth/student"
PILOT=/depth/student/Depth-HKM26.1.4-fastvit-640x352.pt
SIZES=("$@")
[ $# -eq 0 ] && SIZES=(640x352 960x544 1280x736)
declare -A MICRO=([640x352]=24 [960x544]=8 [1280x736]=6)
# loader workers x prefetch: the batches sit in shared memory (host 30 GiB): 0.1 / 0.3 / 0.6 GB per batch at 640 / 960 / 1280 wide
declare -A WORKERS=([640x352]=10 [960x544]=6 [1280x736]=6)
declare -A PREFETCH=([640x352]=4 [960x544]=2 [1280x736]=1)
NEED_GIB=${NEED_GIB:-10}
for s in "${SIZES[@]}"; do
  run="fastvit-$s-ft"; log="$OUT/$run.log"
  if [ -f "$log" ] && grep -q "\[train\] done" "$log"; then echo "$(date +%T) $run already done"; continue; fi
  while :; do  # wait for VRAM
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge $((NEED_GIB * 1024)) ] && break
    echo "$(date +%T) only ${free} MiB VRAM free, waiting"; sleep 120
  done
  resume=""; [ -f "$OUT/$run/last.pt" ] && resume="--resume"
  echo "$(date +%T) start $run $resume"
  DEPTH_NAME="d45-$s" "$HERE/run.sh" train_student.py train --cand fastvit --size "$s" --init "$PILOT" --lr-scale 0.3 --steps 6000 --ema 0.999 \
    --eval-every 1000 --micro "${MICRO[$s]}" --workers "${WORKERS[$s]}" --prefetch "${PREFETCH[$s]}" --tag ft $resume >> "$log" 2>&1
  echo "$(date +%T) end $run rc=$?"
  if [ -f "$OUT/$run/best.pt" ]; then cp "$OUT/$run/best.pt" "$OUT/Depth-HKM26.1.5-fastvit-$s.pt"; fi
done
