#!/bin/bash
# Paper 1, P1-cw's blind sheet (supervisor page, entry 'P1-cv PASSES'; bar there: blind counts right of P1-cw not below P1-bt's minus
# 10, blind contact not below P1-bt's minus 16, both by the same call rule on the same sheet).
#   P1-cw's picked pictures (paper1-p1cw-626/rows: P1-ct best of 3, the learned-counter pick over P1-cv's P1-ct tries 0 to 2) against
#   P1-bt's picked pictures (paper1-p1bt-learned-pick-626/rows) on the 626 evaluation touching cases, built exactly as P1-cv's sheet
#   (launch_p1cv_blind.sh): paper1_cw_blind.py items (both sets plus the 126 anchor_repair pictures of P1-aq), paper1_sheets.py build
#   (rubric without shadows, shuffle seed 1270, never used by an earlier sheet), pages (128 per page, a 10 percent overlap from seed
#   1271, never used before), check (the leak check over sheet/), then paper1_cw_blind.py lists (P1-bu's reviewer brief with its
#   folder swapped, sets.json, the leak check over calls/), then a check that calls/ holds no CSV.
#   Reader, committed before any call exists: paper1_cw_blind.py read.
# CPU only, no Slurm. Run after launch_p1cw.sh pick, from a checkout whose 2-classifier-guidance/scripts/paper1 matches the commit.
#
#   bash launch_p1cw_blind.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
OUTF=$P/launch/p1cw.submitted.txt
BR=paper1-p1cw-blind-626

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; the sheet must come from committed code"; exit 3; }
for k in 1 2 3; do
  n=$(ls $P/paper1-p1cw-626/rows/count-$k/ 2>/dev/null | grep -c png || true)
  m=$(ls $P/paper1-p1bt-learned-pick-626/rows/count-$k/ | grep -c png)
  [ "$n" = "$m" ] || { echo "ABORT: P1-cw count $k has $n pictures, P1-bt has $m"; exit 3; }
done
for f in $P/paper1-p1aq-blind-626/key.json $P/paper1-p1bu-blind-bt/calls/reviewer-brief.md $P/paper1-p1cw-626/checks/picker-identity.json; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
[ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
mkdir -p $P/launch
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-cw blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
cd "$WT"
$PY $HERE/paper1_cw_blind.py items --run $BR
$PY $HERE/paper1_sheets.py build --run $BR --items $BR/items.json --rubric without-shadows --shuffle-seed 1270
$PY $HERE/paper1_sheets.py pages --run $BR --per-page 128 --overlap-percent 10 --overlap-seed 1271
$PY $HERE/paper1_sheets.py check --run $BR
$PY $HERE/paper1_cw_blind.py lists --run $BR
csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
[ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
log "P1-cw blind sheet built ($BR; no CSV in calls/)"
