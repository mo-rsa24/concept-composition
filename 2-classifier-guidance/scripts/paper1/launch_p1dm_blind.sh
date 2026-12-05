#!/bin/bash
# Paper 1, P1-dm's blind sheet (supervisor page, 2026-12-05 07:40 UTC, entry 'P1-dk PASSES its screen ... P1-dm registered (blind
# round, bar fixed now)'): P1-dk's single try (paper1-p1dm-626/rows, launch_p1dm.sh) against P1-cz's single try (paper1-p1dc-626/rows)
# on the 626 evaluation touching cases, built as P1-dc's, P1-dd's and D9's sheets (launch_p1dc_blind.sh, launch_p1dd_blind.sh,
# launch_d9_blind.sh).
#   Plus P1-cy's 60 calibration renders from EXP-F-08's renderer check (30 touching, 30 apart), the same 60 D9 used.
#   paper1_dm_blind.py items (P1-dk's run records and its empty-window identities, P1-cz's as P1-dc checked them, network calls from
#   the run logs), build (8x nearest neighbour to 512 x 512, fresh names, shuffle seed 1370, checked against every earlier key.json),
#   lists (14 lists of 93 or 94, two overlap lists of 132 in all from seed 1372, P1-da's brief, sets.json, the leak check over sheet/
#   and calls/), recheck (the leak check again, check-recheck.json), then a check that calls/ holds no CSV.
#   Reader, committed before any call exists: paper1_dm_blind.py read (the registered bar in code: P1-dk's blind counts right and
#   strict contact each at least P1-cz's minus 10, and KID on the 626 at least 25 percent below P1-cz's with the intervals apart, from
#   paper1-p1dm-626/quality/p1dm-quality.json; fail when counts or contact are more than 10 below).
# CPU only, no Slurm, no sampling: run after launch_p1dm.sh's sample and read stages have finished. Run from a checkout whose
# 2-classifier-guidance/scripts/paper1 matches the commit.
#
#   bash launch_p1dm_blind.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
export CUDA_VISIBLE_DEVICES=""
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
OUTF=$P/launch/p1dm.submitted.txt
BR=paper1-p1dm-blind-626
DM=$P/paper1-p1dm-626
CZ=$P/paper1-p1dc-626

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; the sheet must come from committed code"; exit 3; }
git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/paper1_dm_blind.py >/dev/null \
  || { echo "ABORT: paper1_dm_blind.py is not committed"; exit 3; }
for k in 1 2 3; do
  n=$(ls $CZ/rows/count-$k/ | grep -c png)
  m=$(ls $DM/rows/count-$k/ | grep -c png)
  [ "$n" = "$m" ] || { echo "ABORT: count $k: P1-cz $n, P1-dk $m pictures"; exit 3; }
  for f in $DM/rows-c$k/summary.json $DM/identity-c$k/summary.json $DM/identity-c$k-same/same-bytes.json; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
done
for f in $DM/quality/p1dm-quality.json $DM/read-learned/count-read.json $P/paper1-exp-f08-evaluator/renders-64/truth.json \
         $P/paper1-d9-blind-626/items.json; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
[ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
mkdir -p $P/launch
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-dm blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
cd "$WT"
$PY $HERE/paper1_dm_blind.py items --run $BR
$PY $HERE/paper1_dm_blind.py build --run $BR
$PY $HERE/paper1_dm_blind.py lists --run $BR
$PY $HERE/paper1_dm_blind.py recheck --run $BR
csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
[ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
log "P1-dm blind sheet built ($BR; no CSV in calls/)"
