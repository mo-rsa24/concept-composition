#!/bin/bash
# Paper 1, D9's blind round (artifacts/notes/paper-1-investigation/review-experiment-designs.md, 'D9: pick among saved tries on counts
# and contact together'): the old pick (paper1-p1cv-626/pick-ct/best-of-4) against the new pick (paper1-d9-pick/both/best-of-4) over
# P1-cv's four saved P1-ct tries, on the 626 evaluation touching cases, built as P1-dd's sheet (launch_p1dd_blind.sh, commits b1d54a68
# and f0268252) with two sets. A case whose two rules picked the same try shows one picture, whose call counts for both sets.
#   Plus P1-cy's 60 calibration renders from EXP-F-08's renderer check (30 touching, 30 apart), the same 60 P1-dd used.
#   paper1_d9_blind.py items (D9's summary, identity and gate; both picks against their rules, their picks.json and the saved tries),
#   build (8x nearest neighbour to 512 x 512, fresh names, shuffle seed 1350), lists (8 lists of 92 or 93, two overlap lists from seed
#   1352, P1-da's brief, sets.json, the leak check over sheet/ and calls/), then a check that calls/ holds no CSV.
#   Reader, committed before any call exists: paper1_d9_blind.py read (the design's pass, null and fail lines in code, one-sided exact
#   McNemar p below 0.05 on contact for a pass).
# CPU only, no Slurm, no sampling: every picture already exists. Run from a checkout whose 2-classifier-guidance/scripts/paper1 matches
# the commit.
#
#   bash launch_d9_blind.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
export CUDA_VISIBLE_DEVICES=""
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
OUTF=$P/launch/d9.submitted.txt
BR=paper1-d9-blind-626
CV=$P/paper1-p1cv-626
D9=$P/paper1-d9-pick
F08=$P/paper1-exp-f08-evaluator

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; the sheet must come from committed code"; exit 3; }
git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/paper1_d9_blind.py >/dev/null \
  || { echo "ABORT: paper1_d9_blind.py is not committed"; exit 3; }
for k in 1 2 3; do
  n=$(ls $CV/pick-ct/best-of-4/count-$k/ | grep -c png)
  m=$(ls $D9/both/best-of-4/count-$k/ | grep -c png)
  [ "$n" = "$m" ] || { echo "ABORT: count $k: old pick $n, new pick $m pictures"; exit 3; }
done
for f in $CV/pick-ct/picks.json $D9/picks.json $D9/summary.json $F08/renders-64/truth.json $P/paper1-p1dd-blind-626/items.json; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
[ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
mkdir -p $P/launch
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "D9 blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
cd "$WT"
$PY $HERE/paper1_d9_blind.py items --run $BR
$PY $HERE/paper1_d9_blind.py build --run $BR
$PY $HERE/paper1_d9_blind.py lists --run $BR
csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
[ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
log "D9 blind sheet built ($BR; no CSV in calls/)"
