#!/bin/bash
# Paper 1, P1-dd's blind sheet (supervisor page, entry 'P1-dd registered'): P1-cz's single try against the joint model, at equal
# tries (the tuned joint single try) and at equal network calls (the default joint best of 5 with the learned-counter pick), on the
# 626 evaluation touching cases, built as P1-da's sheet (launch_p1da_blind.sh, commit 2748e721) extended to three sets.
#   The 626 cases: paper1-p1dc-626/rows, paper1-exp-f05-rival-tuning/final/ema0.100-0001003-g2.0-r10 and
#   paper1-p1bv-joint-learned-pick/best-of-5, plus P1-cy's 60 calibration renders from EXP-F-08's renderer check (30 touching, 30
#   apart), the same 60 P1-da and P1-dc used.
#   paper1_dd_blind.py items (P1-cz's run records and weight-1 identities, P1-bv's pick and file checks, network calls from the run
#   logs), build (8x nearest neighbour to 512 x 512, fresh names, shuffle seed 1320), lists (21 lists of 92 or 93, two overlap lists
#   of 194 in all from seed 1322, P1-da's brief, sets.json, the leak check over sheet/ and calls/), then a check that calls/ holds no
#   CSV.
#   Reader, committed before any call exists: paper1_dd_blind.py read (the three registered claims in code, each one-sided exact
#   McNemar p below 0.05).
# CPU only, no Slurm, no sampling: every picture already exists. Run from a checkout whose 2-classifier-guidance/scripts/paper1 matches
# the commit.
#
#   bash launch_p1dd_blind.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
OUTF=$P/launch/p1dd.submitted.txt
BR=paper1-p1dd-blind-626
CZ=$P/paper1-p1dc-626
JT=$P/paper1-exp-f05-rival-tuning/final/ema0.100-0001003-g2.0-r10
JB=$P/paper1-p1bv-joint-learned-pick/best-of-5
F04=$P/paper1-exp-f04-matched-compute
F08=$P/paper1-exp-f08-evaluator

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; the sheet must come from committed code"; exit 3; }
git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/paper1_dd_blind.py >/dev/null \
  || { echo "ABORT: paper1_dd_blind.py is not committed"; exit 3; }
for k in 1 2 3; do
  n=$(ls $CZ/rows/count-$k/ | grep -c png)
  m=$(ls $JT/count-$k/ | grep -c png)
  b=$(ls $JB/count-$k/ | grep -c png)
  [ "$n" = "$m" ] && [ "$n" = "$b" ] || { echo "ABORT: count $k: P1-cz $n, tuned joint $m, joint best of 5 $b pictures"; exit 3; }
  for f in $CZ/rows-c$k/summary.json $CZ/identity-c$k-same/same-bytes.json; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
done
for f in $JT/summary.json $JB/../summary.json $JB/../picks.json $F04/compute.json \
         $F04/try-0/repairs.jsonl $F04/try-1/repairs.jsonl $F04/try-2/repairs.jsonl $F04/try-3/repairs.jsonl $F04/try-4/repairs.jsonl \
         $CZ/read-learned/count-read.json $F08/renders-64/truth.json $P/paper1-p1dc-blind-626/items.json; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
[ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
mkdir -p $P/launch
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-dd blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
cd "$WT"
$PY $HERE/paper1_dd_blind.py items --run $BR
$PY $HERE/paper1_dd_blind.py build --run $BR
$PY $HERE/paper1_dd_blind.py lists --run $BR
csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
[ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
log "P1-dd blind sheet built ($BR; no CSV in calls/)"
