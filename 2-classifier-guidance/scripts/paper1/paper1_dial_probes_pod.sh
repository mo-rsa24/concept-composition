#!/bin/bash
# Paper 1's dial probes D1 to D4 (supervisor page, 2026-11-30 12:55 UTC) on one RunPod RTX 4090 whose disk mirrors the cluster's
# paths (the experts, the EDM2 checkout, the checkpoint, split.json and mean-empty.pt copied to the same absolute paths).
# Outputs under /datasets/mmolefe/poe_repair_min/dial-probes/<probe>/, copied back to the cluster and read there.
#   bash paper1_dial_probes_pod.sh [d1|d2|d3|d3b|d4|all]
# Seeds: the first 128 tuning touching seeds per count of paper1-first-lone-red/split.json; never evaluation seeds. D3's try j
# starts from the noise of seed s + j * 1,000,000 (try 0 is the seed itself, D1's strength-1 run); D4's training drawings use
# seeds 700000 to 700999, outside every split's sets.
set -uo pipefail
source /workspace/co3/bin/activate
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=/datasets/mmolefe/poe_repair_min/dial-probes
CK=/datasets/mmolefe/poe_repair_min/paper1/paper1-methodA-joint4-w192-u48k/interaction.pt
SPLIT=/datasets/mmolefe/poe_repair_min/paper1/paper1-first-lone-red/split.json
SEL="--split $SPLIT --set tuning --side touching --limit 128"
mkdir -p $OUT/logs
step() { echo "[$(date -u +%H:%M:%S)] $*"; "$@" || { echo "FAILED: $*"; exit 1; }; }
sample() { python "$HERE/paper1_interaction.py" sample --root $OUT --checkpoint $CK --delta-applications 2 --batch 64 "$@"; }
d1() {
  for s in 0 0.5 1 1.5 2; do
    extra=""; [ "$s" = 1 ] && extra="--save-step-predictions"
    [ -s $OUT/d1/scale-$s/count-3/$(printf %06d $(python -c "import json;print(sorted(json.load(open('$SPLIT'))['tuning']['count-3']['touching'])[127])")).png ] && continue
    step sample --run d1/scale-$s --delta-scale $s $SEL --counts 1,2,3 $extra
  done
  echo "D1 DONE"
}
d2() {
  for c in 1 2 3; do step sample --run d2/told-$c --delta-count $c $SEL --counts 2; done
  echo "D2 DONE"
}
d3() {
  for j in 1 2 3 4 5 6 7; do
    for k in 1 2 3; do
      seeds=$(python -c "import json;print(','.join(str(s+$j*1000000) for s in sorted(json.load(open('$SPLIT'))['tuning']['count-$k']['touching'])[:128]))")
      step sample --run d3/try-$j --seeds "$seeds" --counts $k --save-step-predictions
    done
  done
  echo "D3 DONE"
}
d3b() {  # D3's blind check (supervisor page, 2026-11-30 14:05 UTC): 8 tries on fresh seeds, the first 64 touching check seeds per
         # count (the tuning set has only 10 touching seeds at count 1 that D3 did not use); try j starts from seed s + j * 1,000,000
  for j in 0 1 2 3 4 5 6 7; do
    for k in 1 2 3; do
      seeds=$(python -c "import json;print(','.join(str(s+$j*1000000) for s in sorted(json.load(open('$SPLIT'))['check']['count-$k']['touching'])[:64]))")
      step sample --run d3-blind/try-$j --seeds "$seeds" --counts $k --save-step-predictions
    done
  done
  echo "D3B DONE"
}
d4() {
  L="python $HERE/paper1_count_lora.py"
  step $L draw --root $OUT --run d4 --seeds 700000-700999
  step $L filter --root $OUT --run d4
  step $L train --root $OUT --run d4 --minutes 30
  step $L sample --root $OUT --run d4 --strengths 0,0.5,1,1.5
  echo "D4 DONE"
}
case "${1:-all}" in
  d1) d1 ;; d2) d2 ;; d3) d3 ;; d3b) d3b ;; d4) d4 ;;
  all) d1; d2; d3; d4; echo "ALL DONE" ;;
  *) echo "unknown probe $1"; exit 2 ;;
esac
