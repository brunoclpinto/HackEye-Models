#!/usr/bin/env bash
# HKM26.1.6 release run: FastViT-S12 640x352 from ImageNet, full 40k schedule, EMA 0.999, eval every 2000, early stop on, selection = mean(0019 band
# score, SANPO real-chest AbsRel). Resumes if student/fastvit-640x352-rel/last.pt exists. Best EMA -> student/Depth-HKM26.1.6-fastvit-640x352.pt.
#   nohup learned/depth/run_release.sh > ~/media/hackeye-models/learned/depth/student/release.log 2>&1 &
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HOME/media/hackeye-models/learned/depth/student"
run=fastvit-640x352-rel
resume=""; [ -f "$OUT/$run/last.pt" ] && resume="--resume"
DEPTH_NAME="d46-release" "$HERE/run.sh" train_student.py train --cand fastvit --size 640x352 --ema 0.999 --eval-every 2000 \
  --micro 24 --workers 10 --prefetch 4 --tag rel $resume >> "$OUT/$run.log" 2>&1
echo "$(date +%T) end rc=$?"
[ -f "$OUT/$run/best.pt" ] && cp "$OUT/$run/best.pt" "$OUT/Depth-HKM26.1.6-fastvit-640x352.pt"
touch "$OUT/$run.done"
