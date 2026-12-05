#!/usr/bin/env bash
# v26.4.5 S0: one Lab analysis run per library recording, over the reference's range (0 -> durationS + 0.5 s), 736p, 6 fps,
# M-1280 + DA2 (the Lab default); each run also builds its c1 collision run + world map. Sequential, waits on 409.
#
#   learned/birdseye/runs_batch.sh [recording ...]       (default: every recording in the reference library)
#
# Log: ~/media/hackeye-models/learned/birdseye/runs.log (one line per run: recording, run id, status). Run ids: runs.tsv next to it.
set -uo pipefail
LAB="${LAB_URL:-http://127.0.0.1:8765}"
LIB="${HACKEYE_REFERENCE_HOST_DIR:-$HOME/media/hackeye/reference}"
OUT="${HACKEYE_LEARNED_HOST_DIR:-$HOME/media/hackeye-models/learned}/birdseye"
MODEL="/hackeye-models/Yolo26m-sem-HackEye26.1-48-1280.pt"
mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/runs.log"; }
post() { while :; do r=$(curl -s -w '\n%{http_code}' -X POST "$LAB$1" -H 'content-type: application/json' -d "$2"); c=${r##*$'\n'}; [ "$c" = 409 ] || break; sleep 30; done; printf '%s' "${r%$'\n'*}"; }
status() { curl -s "$LAB/api/runs/$1" | python3 -c 'import json,sys;print(json.load(sys.stdin).get("status",""))'; }
recs=("$@")
[ ${#recs[@]} -eq 0 ] && mapfile -t recs < <(ls "$LIB")
for rec in "${recs[@]}"; do
  dur=$(python3 -c "import json;print(json.load(open('$LIB/$rec/reference/reference.json'))['metrics']['pose']['durationS'])") || { log "$rec no reference"; continue; }
  end=$(python3 -c "print(round($dur + 0.5, 1))")
  id=$(post /api/runs "{\"recording\":\"$rec\",\"start\":0,\"end\":$end,\"model\":\"$MODEL\",\"profile\":\"736p\",\"fps\":6,\"depth\":\"da2-metric-outdoor-small\"}" \
       | python3 -c 'import json,sys;print(json.load(sys.stdin).get("id",""))')
  [ -z "$id" ] && { log "$rec FAILED to start"; continue; }
  log "$rec 0-$end -> run $id"
  while :; do s=$(status "$id"); case $s in done|failed|cancelled) break;; esac; sleep 30; done
  log "$rec $id $s"; printf '%s\t%s\t%s\n' "$rec" "$id" "$s" >> "$OUT/runs.tsv"
done
log BATCH_DONE
