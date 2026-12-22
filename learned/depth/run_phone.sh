#!/usr/bin/env bash
# HKM26.1.6 rerun "phone": the release run's config / seed / mix / loader, the same 40k cosine schedule, stopped at step 18000 (--stop-at), eval every 2000 to
# 10000 then every 1000, the EMA of every eval from 10000 kept (ev_<step>.pt), selection = lowest 0019 band score, no early stop.
# Best -> student/Depth-HKM26.1.6-fastvit-640x352-phone.pt, the other ev_*.pt are deleted. Resumes from last.pt.
#   nohup learned/depth/run_phone.sh > ~/media/hackeye-models/learned/depth/student/phone.log 2>&1 &
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HOME/media/hackeye-models/learned/depth/student"
run=fastvit-640x352-phone
resume=""; [ -f "$OUT/$run/last.pt" ] && resume="--resume"
DEPTH_NAME="d46-phone" "$HERE/run.sh" train_student.py train --cand fastvit --size 640x352 --ema 0.999 --eval-every 2000 --fine-eval-every 1000 --fine-eval-from 10000 \
  --keep-from 10000 --stop-at 18000 --select-band-only --no-early-stop --micro 24 --workers 10 --prefetch 4 --tag phone $resume >> "$OUT/$run.log" 2>&1
echo "$(date +%T) end rc=$?"
[ -f "$OUT/$run/best.pt" ] && cp "$OUT/$run/best.pt" "$OUT/Depth-HKM26.1.6-fastvit-640x352-phone.pt"
touch "$OUT/$run.done"
