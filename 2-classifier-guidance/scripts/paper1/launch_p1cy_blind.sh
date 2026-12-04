#!/bin/bash
# Paper 1, P1-cy's blind contact sheet (supervisor page, entry 'P1-cy registered'; one claim: blind contact higher for P1-ct than for
# the joint model's tuned single try, one-sided exact McNemar p below 0.05).
#   The same 626 cases and pictures as P1-cx (paper1-p1cu-626/rows against paper1-exp-f05-rival-tuning/final/ema0.100-0001003-g2.0-r10),
#   plus 60 calibration renders from EXP-F-08's renderer check with renderer-known contact (30 touching, 30 apart).
#   paper1_cy_blind.py items, build (8x nearest neighbour to 512 x 512, fresh names, shuffle seed 1290), lists (14 lists of about 96,
#   two overlap lists of 132 in all from seed 1292, the new reviewer brief, sets.json, the leak check over sheet/ and calls/), then a
#   check that calls/ holds no CSV.
#   Reader, committed before any call exists: paper1_cy_blind.py read.
# CPU only, no Slurm, no sampling: every picture already exists. Run from a checkout whose 2-classifier-guidance/scripts/paper1 matches
# the commit.
#
#   bash launch_p1cy_blind.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
OUTF=$P/launch/p1cy.submitted.txt
BR=paper1-p1cy-blind-626
JT=$P/paper1-exp-f05-rival-tuning/final/ema0.100-0001003-g2.0-r10
F08=$P/paper1-exp-f08-evaluator

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; the sheet must come from committed code"; exit 3; }
for k in 1 2 3; do
  n=$(ls $P/paper1-p1cu-626/rows/count-$k/ | grep -c png)
  m=$(ls $JT/count-$k/ | grep -c png)
  [ "$n" = "$m" ] || { echo "ABORT: P1-ct count $k has $n pictures, the tuned joint has $m"; exit 3; }
done
for f in $JT/summary.json $F08/renders-64/truth.json $F08/renders/f08touch/masks $F08/renders/f08touch/scenes \
         $P/paper1-p1cu-626/rows-c1/summary.json $P/paper1-p1cu-626/rows-c2/summary.json $P/paper1-p1cu-626/rows-c3/summary.json; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
[ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
mkdir -p $P/launch
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-cy blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
cd "$WT"
$PY $HERE/paper1_cy_blind.py items --run $BR
$PY $HERE/paper1_cy_blind.py build --run $BR
$PY $HERE/paper1_cy_blind.py lists --run $BR
csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
[ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
log "P1-cy blind sheet built ($BR; no CSV in calls/)"
