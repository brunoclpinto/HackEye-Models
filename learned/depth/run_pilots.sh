#!/usr/bin/env bash
# HKM26.1 D4 pilots, one after the other, resumable: a finished run (its log ends with "[train] done") is skipped, an interrupted one
# continues from its last.pt. Relaunch after a reboot / pause:  nohup learned/depth/run_pilots.sh > ~/media/hackeye-models/learned/depth/student/pilots.log 2>&1 &
# Each run is a detached container named d4-<cand>[-nt]; logs in ~/media/hackeye-models/learned/depth/student/<run>.log
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HOME/media/hackeye-models/learned/depth/student"
mkdir -p "$OUT"
# arguments: <cand>:<WxH>[+nt]  (+nt = the control run, --no-teacher); default = the two pilots
RUNS=("$@")
[ $# -eq 0 ] && RUNS=(fastvit:640x352 da3s:448x252)
for r in "${RUNS[@]}"; do
  spec="$r"; extra=""; if [[ "$r" == *+nt ]]; then extra="--no-teacher"; spec="${r%+nt}"; fi
  cand="${spec%%:*}"; size="${spec##*:}"; tag="$cand-$size${extra:+-noteacher}"
  log="$OUT/$tag.log"
  if [ -f "$log" ] && grep -q "\[train\] done" "$log"; then echo "$(date +%T) $tag already done"; continue; fi
  resume=""; [ -f "$OUT/$tag/last.pt" ] && resume="--resume"
  echo "$(date +%T) start $tag $resume"
  DEPTH_NAME="d4-$cand${extra:+-nt}" "$HERE/run.sh" train_student.py train --cand "$cand" --size "$size" $extra $resume >> "$log" 2>&1
  echo "$(date +%T) end $tag rc=$?"
done
