#!/bin/bash
# Paper 1, P1-cu's blind sheet (supervisor page, entry 'P1-cu registered'; bar there: blind both-counts-right higher for P1-ct with
# one-sided exact McNemar p below 0.05, blind too few up by at most 8, blind contact down by at most 16).
#   P1-ct's single try (paper1-p1cu-626/rows) against B442's single try (paper1-p1bt-learned-pick-626/b442-626) on the 626
#   evaluation touching cases, built exactly as P1-cr's sheet (paper1_cr_blind.py): paper1_cu_blind.py items (both sets plus the
#   126 anchor_repair pictures of P1-aq), paper1_sheets.py build (rubric without shadows, shuffle seed 1250), pages (128 per page,
#   a 10 percent overlap from seed 1251), check (the leak check over sheet/), then paper1_cu_blind.py lists (P1-bu's reviewer brief
#   with its folder swapped, sets.json, the leak check over calls/).
#   Reader, committed before any call exists: paper1_cu_blind.py read.
# CPU only, no Slurm. Run after launch_p1cu.sh's P1-ct pictures exist, from a checkout whose 2-classifier-guidance/scripts/paper1
# matches the commit.
#
#   bash launch_p1cu_blind.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
OUTF=$P/launch/p1cu.submitted.txt
BR=paper1-p1cu-blind-626

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; the sheet must come from committed code"; exit 3; }
for k in 1 2 3; do
  n=$(ls $P/paper1-p1cu-626/rows/count-$k/ 2>/dev/null | grep -c png || true)
  m=$(ls $P/paper1-p1bt-learned-pick-626/b442-626/count-$k/ | grep -c png)
  [ "$n" = "$m" ] || { echo "ABORT: P1-ct count $k has $n pictures, B442 has $m"; exit 3; }
done
for f in $P/paper1-p1aq-blind-626/key.json $P/paper1-p1bu-blind-bt/calls/reviewer-brief.md; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
[ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
mkdir -p $P/launch
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-cu blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
cd "$WT"
$PY $HERE/paper1_cu_blind.py items --run $BR
$PY $HERE/paper1_sheets.py build --run $BR --items $BR/items.json --rubric without-shadows --shuffle-seed 1250
$PY $HERE/paper1_sheets.py pages --run $BR --per-page 128 --overlap-percent 10 --overlap-seed 1251
$PY $HERE/paper1_sheets.py check --run $BR
$PY $HERE/paper1_cu_blind.py lists --run $BR
log "P1-cu blind sheet built ($BR)"
