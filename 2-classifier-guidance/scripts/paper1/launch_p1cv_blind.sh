#!/bin/bash
# Paper 1, P1-cv's blind sheet (supervisor page, entry 'P1-cu PASSES'; bar there: blind counts right of P1-cv not below P1-bt's minus
# 10, blind contact not below P1-bt's minus 16, both by the same call rule on the same sheet).
#   P1-cv's picked pictures (paper1-p1cv-626/rows: P1-ct best of 4, the learned-counter pick on the finished picture) against P1-bt's
#   picked pictures (paper1-p1bt-learned-pick-626/rows) on the 626 evaluation touching cases, built exactly as P1-cr's sheet
#   (paper1_cr_blind.py): paper1_cv_blind.py items (both sets plus the 126 anchor_repair pictures of P1-aq), paper1_sheets.py build
#   (rubric without shadows, shuffle seed 1260), pages (128 per page, a 10 percent overlap from seed 1261), check (the leak check over
#   sheet/), then paper1_cv_blind.py lists (P1-bu's reviewer brief with its folder swapped, sets.json, the leak check over calls/).
#   Reader, committed before any call exists: paper1_cv_blind.py read.
# CPU only, no Slurm. Run after launch_p1cv.sh reads, from a checkout whose 2-classifier-guidance/scripts/paper1 matches the commit.
#
#   bash launch_p1cv_blind.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
OUTF=$P/launch/p1cv.submitted.txt
BR=paper1-p1cv-blind-626

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; the sheet must come from committed code"; exit 3; }
for k in 1 2 3; do
  n=$(ls $P/paper1-p1cv-626/rows/count-$k/ 2>/dev/null | grep -c png || true)
  m=$(ls $P/paper1-p1bt-learned-pick-626/rows/count-$k/ | grep -c png)
  [ "$n" = "$m" ] || { echo "ABORT: P1-cv count $k has $n pictures, P1-bt has $m"; exit 3; }
done
for f in $P/paper1-p1aq-blind-626/key.json $P/paper1-p1bu-blind-bt/calls/reviewer-brief.md $P/paper1-p1cv-626/checks/picker-identity.json; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
[ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
mkdir -p $P/launch
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-cv blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
cd "$WT"
$PY $HERE/paper1_cv_blind.py items --run $BR
$PY $HERE/paper1_sheets.py build --run $BR --items $BR/items.json --rubric without-shadows --shuffle-seed 1260
$PY $HERE/paper1_sheets.py pages --run $BR --per-page 128 --overlap-percent 10 --overlap-seed 1261
$PY $HERE/paper1_sheets.py check --run $BR
$PY $HERE/paper1_cv_blind.py lists --run $BR
log "P1-cv blind sheet built ($BR)"
