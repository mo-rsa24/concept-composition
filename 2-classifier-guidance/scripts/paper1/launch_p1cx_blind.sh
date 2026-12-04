#!/bin/bash
# Paper 1, P1-cx's blind sheet (supervisor page, entry 'P1-cw PASSES'; two claims there, each judged on its own: blind counts right
# higher for P1-ct with one-sided exact McNemar p below 0.05; blind contact higher for P1-ct with p below 0.05).
#   P1-ct's single try (paper1-p1cu-626/rows) against the joint model's tuned single try (EXP-F-05's chosen setting,
#   paper1-exp-f05-rival-tuning/final/ema0.100-0001003-g2.0-r10) on the 626 evaluation touching cases, built exactly as P1-cw's sheet
#   (launch_p1cw_blind.sh): paper1_cx_blind.py items (both sets plus the 126 anchor_repair pictures of P1-aq), paper1_sheets.py build
#   (rubric without shadows, shuffle seed 1280, never used by an earlier sheet), pages (128 per page, a 10 percent overlap from seed
#   1281, never used before), check (the leak check over sheet/), then paper1_cx_blind.py lists (P1-bu's reviewer brief with its
#   folder swapped, sets.json, the leak check over calls/), then a check that calls/ holds no CSV.
#   Reader, committed before any call exists: paper1_cx_blind.py read.
# CPU only, no Slurm, no sampling: both sets already exist. Run from a checkout whose 2-classifier-guidance/scripts/paper1 matches
# the commit.
#
#   bash launch_p1cx_blind.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
OUTF=$P/launch/p1cx.submitted.txt
BR=paper1-p1cx-blind-626
JT=$P/paper1-exp-f05-rival-tuning/final/ema0.100-0001003-g2.0-r10

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; the sheet must come from committed code"; exit 3; }
for k in 1 2 3; do
  n=$(ls $P/paper1-p1cu-626/rows/count-$k/ | grep -c png)
  m=$(ls $JT/count-$k/ | grep -c png)
  [ "$n" = "$m" ] || { echo "ABORT: P1-ct count $k has $n pictures, the tuned joint has $m"; exit 3; }
done
for f in $P/paper1-p1aq-blind-626/key.json $P/paper1-p1bu-blind-bt/calls/reviewer-brief.md $JT/summary.json \
         $P/paper1-p1cu-626/rows-c1/summary.json $P/paper1-p1cu-626/rows-c2/summary.json $P/paper1-p1cu-626/rows-c3/summary.json; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
[ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
mkdir -p $P/launch
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-cx blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
cd "$WT"
$PY $HERE/paper1_cx_blind.py items --run $BR
$PY $HERE/paper1_sheets.py build --run $BR --items $BR/items.json --rubric without-shadows --shuffle-seed 1280
$PY $HERE/paper1_sheets.py pages --run $BR --per-page 128 --overlap-percent 10 --overlap-seed 1281
$PY $HERE/paper1_sheets.py check --run $BR
$PY $HERE/paper1_cx_blind.py lists --run $BR
csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
[ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
log "P1-cx blind sheet built ($BR; no CSV in calls/)"
