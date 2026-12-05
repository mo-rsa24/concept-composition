#!/bin/bash
# Paper 1, D2's blind round (review-experiment-designs.md, "D2: the late weight under P1-ct, read blind"; commit 95dee0cd). Code and
# choices: paper1_d2_blind.py. Runs only when paper1-d2-late-weight/screen/d2-screen.json names an arm in "to_blind_round".
#
#   bash launch_d2_blind.sh sample   the arm on the 626 evaluation touching cases (P1-cu's and P1-dc's seeds), one count per job on
#                                    the batch partition, into paper1-d2-late-weight-626/rows-c<k>; rows/count-<k> link to them
#   bash launch_d2_blind.sh sheet    CPU: items, build, lists (P1-dc's sheet with one set); then a check that calls/ holds no CSV
# Reader, committed before any call: python paper1_d2_blind.py read --run paper1-d2-blind-626
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
SPLIT=$P/paper1-first-lone-red/split.json
EVAL="--split $SPLIT --set evaluation --side touching"
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141,mscluster135 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
X=paper1_d2_late_weight.py
R=paper1-d2-late-weight-626
BR=paper1-d2-blind-626
SCREEN=$P/paper1-d2-late-weight/screen/d2-screen.json
OUTF=$P/launch/d2.submitted.txt
STAGE=${1:?sample or sheet}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
[ -e $SCREEN ] || { echo "ABORT: no screen result at $SCREEN"; exit 3; }
ARM=$($PY -c "import json; print(json.load(open('$SCREEN'))['to_blind_round'] or '')")
[ -n "$ARM" ] || { echo "ABORT: no arm passed D2's screen; there is no blind round"; exit 3; }
W=${ARM#d2_w}
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }

if [ "$STAGE" = sample ]; then
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; never overwrite"; exit 3; }
  mkdir -p $P/$R/rows $P/logs
  for k in 1 2 3; do ln -s $P/$R/rows-c$k/count-$k $P/$R/rows/count-$k; done
  log "D2 blind arm $ARM (late weight $W) on the 626 from $(git -C "$WT" rev-parse --short HEAD)"
  for k in 1 2 3; do
    j=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R-c$k $S $R \
      $X sample --late-weight $W sample --run $R/rows-c$k --mode b442-look-undo-both $EVAL --counts $k)
    log "D2 blind arm count $k: $j ($R/rows-c$k)"
  done
elif [ "$STAGE" = sheet ]; then
  [ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
  log "D2 blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD), arm $ARM"
  cd "$WT"
  CUDA_VISIBLE_DEVICES= $PY $HERE/paper1_d2_blind.py items --run $BR
  CUDA_VISIBLE_DEVICES= $PY $HERE/paper1_d2_blind.py build --run $BR
  CUDA_VISIBLE_DEVICES= $PY $HERE/paper1_d2_blind.py lists --run $BR
  csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
  [ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
  log "D2 blind sheet built ($BR; no CSV in calls/)"
else
  echo "usage: bash launch_d2_blind.sh sample | sheet"; exit 2
fi
