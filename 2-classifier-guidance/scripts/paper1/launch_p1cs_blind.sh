#!/bin/bash
# Paper 1, P1-cs's blind sheet (supervisor page, entry 'P1-cs (CT6d revision 1), undo unless both colours read right: PASSES its
# screen bar'; blind bar there: P1-cs single try against B442 single try on the 384, blind both-counts-right higher for P1-cs with
# one-sided exact McNemar p below 0.05, blind too few up by at most 5, blind contact down by at most 10).
#   blind: P1-cs's single try (paper1-p1cs-screen/rows) against B442's single try (paper1-p1ah-screen-b442/rows) on the 384 tuning
#          touching cases, built exactly as P1-cq's sheet (launch_p1cq.sh blind): paper1_tuning_blind.py items (both sets plus the
#          126 anchor_repair pictures of P1-aq), paper1_sheets.py build (rubric without shadows, shuffle seed 1240), pages (128 per
#          page, a 10 percent overlap from seed 1241), check (the leak check over sheet/), then paper1_tuning_blind.py lists (seven
#          lists, two overlap lists, P1-aq's reviewer brief with its folder swapped, sets.json, the leak check over calls/).
#   Reader, committed before any call exists: investigation/p1cs_blind_read.py.
# CPU only, no Slurm. Run from a checkout whose 2-classifier-guidance/scripts/paper1 matches the commit.
#
#   bash launch_p1cs_blind.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
OUTF=$P/launch/p1cs.submitted.txt
BR=paper1-p1cs-blind-384

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; the sheet must come from committed code"; exit 3; }
for f in $P/paper1-p1cs-screen/rows/count-3 $P/paper1-p1ah-screen-b442/rows/count-3 $P/paper1-p1aq-blind-626/key.json \
         $P/paper1-p1aq-blind-626/calls/reviewer-brief.md; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
[ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
mkdir -p $P/launch
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-cs blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
cd "$WT"
$PY $HERE/paper1_tuning_blind.py items --run $BR --sets b442=paper1-p1ah-screen-b442/rows,p1cs=paper1-p1cs-screen/rows
$PY $HERE/paper1_sheets.py build --run $BR --items $BR/items.json --rubric without-shadows --shuffle-seed 1240
$PY $HERE/paper1_sheets.py pages --run $BR --per-page 128 --overlap-percent 10 --overlap-seed 1241
$PY $HERE/paper1_sheets.py check --run $BR
$PY $HERE/paper1_tuning_blind.py lists --run $BR
log "P1-cs blind sheet built ($BR)"
