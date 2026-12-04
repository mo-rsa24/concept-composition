#!/bin/bash
# Paper 1, P1-da's blind sheet (supervisor page, entry 'the owner asked whether we can beat P1-ct'; at about equal network calls,
# P1-ct's single try against the default joint model's best of 5 with the learned-counter pick).
#   The 626 cases: paper1-p1cu-626/rows against paper1-p1bv-joint-learned-pick/best-of-5 (EXP-F-04's five saved joint tries, P1-bv's
#   pick), plus P1-cy's 60 calibration renders from EXP-F-08's renderer check (30 touching, 30 apart).
#   paper1_da_blind.py items (pick and file checks, network calls from the try logs), build (8x nearest neighbour to 512 x 512,
#   fresh names, shuffle seed 1300), lists (14 lists of about 94, two overlap lists of 132 in all from seed 1302, the brief with
#   P1-cy's contact rule and P1-cx's count rules, sets.json, the leak check over sheet/ and calls/), then a check that calls/ holds
#   no CSV.
#   Reader, committed before any call exists: paper1_da_blind.py read.
# CPU only, no Slurm, no sampling: every picture already exists. Run from a checkout whose 2-classifier-guidance/scripts/paper1 matches
# the commit.
#
#   bash launch_p1da_blind.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
OUTF=$P/launch/p1da.submitted.txt
BR=paper1-p1da-blind-626
JB=$P/paper1-p1bv-joint-learned-pick/best-of-5
F04=$P/paper1-exp-f04-matched-compute
F08=$P/paper1-exp-f08-evaluator

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; the sheet must come from committed code"; exit 3; }
git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/paper1_da_blind.py >/dev/null \
  || { echo "ABORT: paper1_da_blind.py is not committed"; exit 3; }
for k in 1 2 3; do
  n=$(ls $P/paper1-p1cu-626/rows/count-$k/ | grep -c png)
  m=$(ls $JB/count-$k/ | grep -c png)
  [ "$n" = "$m" ] || { echo "ABORT: P1-ct count $k has $n pictures, the joint best of 5 has $m"; exit 3; }
done
for f in $JB/../summary.json $JB/../picks.json $F04/compute.json \
         $F04/try-0/repairs.jsonl $F04/try-1/repairs.jsonl $F04/try-2/repairs.jsonl $F04/try-3/repairs.jsonl $F04/try-4/repairs.jsonl \
         $F08/renders-64/truth.json $F08/renders/f08touch/masks $F08/renders/f08touch/scenes $P/paper1-p1cy-blind-626/items.json \
         $P/paper1-exp-f05-rival-tuning/final/ema0.100-0001003-g2.0-r10/summary.json \
         $P/paper1-p1cu-626/rows-c1/summary.json $P/paper1-p1cu-626/rows-c2/summary.json $P/paper1-p1cu-626/rows-c3/summary.json; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
[ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
mkdir -p $P/launch
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-da blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
cd "$WT"
$PY $HERE/paper1_da_blind.py items --run $BR
$PY $HERE/paper1_da_blind.py build --run $BR
$PY $HERE/paper1_da_blind.py lists --run $BR
csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
[ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
log "P1-da blind sheet built ($BR; no CSV in calls/)"
