#!/bin/bash
# Paper 1, P1-dc's blind sheet (supervisor page, entry 'P1-cz PASSES its screen'): P1-cz's single try against P1-ct's single try on
# the 626 evaluation touching cases, built as P1-da's sheet (launch_p1da_blind.sh, commit 2748e721).
#   The 626 cases: paper1-p1dc-626/rows against paper1-p1cu-626/rows, plus P1-cy's 60 calibration renders from EXP-F-08's renderer
#   check (30 touching, 30 apart), the same 60 P1-da used.
#   paper1_dc_blind.py items (P1-cz's run records and its weight-1 identities, network calls from the run logs), build (8x nearest
#   neighbour to 512 x 512, fresh names, shuffle seed 1310), lists (14 lists of about 94, two overlap lists of 132 in all from seed
#   1312, P1-da's brief, sets.json, the leak check over sheet/ and calls/), then a check that calls/ holds no CSV.
#   Reader, committed before any call exists: paper1_dc_blind.py read (the registered bar in code: blind counts right of P1-cz not
#   below P1-ct's minus 10, blind contact not below P1-ct's minus 16).
# CPU only, no Slurm, no sampling: run after launch_p1dc.sh's rows and reads have finished. Run from a checkout whose
# 2-classifier-guidance/scripts/paper1 matches the commit.
#
#   bash launch_p1dc_blind.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
OUTF=$P/launch/p1dc.submitted.txt
BR=paper1-p1dc-blind-626
CZ=$P/paper1-p1dc-626

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; the sheet must come from committed code"; exit 3; }
git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/paper1_dc_blind.py >/dev/null \
  || { echo "ABORT: paper1_dc_blind.py is not committed"; exit 3; }
for k in 1 2 3; do
  n=$(ls $P/paper1-p1cu-626/rows/count-$k/ | grep -c png)
  m=$(ls $CZ/rows/count-$k/ | grep -c png)
  [ "$n" = "$m" ] || { echo "ABORT: P1-ct count $k has $n pictures, P1-cz has $m"; exit 3; }
  for f in $CZ/rows-c$k/summary.json $CZ/identity-c$k-same/same-bytes.json $P/paper1-p1cu-626/rows-c$k/summary.json; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
done
for f in $CZ/read-learned/count-read.json $P/paper1-exp-f08-evaluator/renders-64/truth.json $P/paper1-p1da-blind-626/items.json; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
[ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
mkdir -p $P/launch
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-dc blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
cd "$WT"
$PY $HERE/paper1_dc_blind.py items --run $BR
$PY $HERE/paper1_dc_blind.py build --run $BR
$PY $HERE/paper1_dc_blind.py lists --run $BR
csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
[ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
log "P1-dc blind sheet built ($BR; no CSV in calls/)"
