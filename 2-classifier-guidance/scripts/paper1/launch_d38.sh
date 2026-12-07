#!/bin/bash
# Paper 1, D38: each expert sees only its own objects (scoped inputs) (artifacts/notes/paper-1-investigation/review-experiment-
# designs.md, section 'D38: each expert sees only its own objects (scoped inputs)', design commit 465652b1). Code: paper1_d38_scoped.py
# (the scoped sampler on top of D33's arm (a), the identity, the automatic read, the sheet and the reader). Run from a worktree pinned
# at the committed code. Batch partition (RTX 3060), at most two of these jobs at once, the exclude list below.
#
#   bash launch_d38.sh run        two GPU jobs, the second held until the first succeeds: the identity at seeds 0 to 7, counts 1 to 3
#                                 (paper1-d38-identity; exits 1 if the zero-mask pictures differ from D33 (a)'s), then the scoped 626
#                                 (paper1-d38-626/scoped) followed by (a): reused from paper1-d33-626/fixed when identity.json says
#                                 so (writes paper1-d38-626/fixed-source.json), otherwise redrawn into paper1-d38-626/fixed
#   bash launch_d38.sh read       CPU here: the automatic read (paper1-d38-626/auto-read), then the sheet: items, build (refuses if
#                                 seeds 1520 to 1524 appear in any earlier key.json or lists.json), lists (leak check), recheck, and a
#                                 check that calls/ holds no CSV, into paper1-d38-blind-150
#   bash launch_d38.sh on-node read   the CPU stage as a batch job (the host's view of /datasets can be stale)
# Reader, committed before any reviewer: python paper1_d38_scoped.py read --run paper1-d38-blind-150
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
EXCLUDE=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
BATCH="--no-requeue --partition=batch --exclude=$EXCLUDE --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
X=paper1_d38_scoped.py
ID=paper1-d38-identity
R=paper1-d38-626
BR=paper1-d38-blind-150
OUTF=$P/launch/d38.submitted.txt
STAGE=${1:?run, read or on-node}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $X launch_d38.sh paper1_d33_regions.py paper1_d15_rule.py paper1_sample.py; do
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$f >/dev/null || { echo "ABORT: $f is not committed"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }

case "$STAGE" in
run)
  for d in $P/$ID $P/$R; do [ ! -e $d ] || { echo "ABORT: $d exists; never overwrite"; exit 3; }; done
  mkdir -p $P/$ID $P/$R/scoped
  log "D38 run from $(git -C "$WT" rev-parse --short HEAD) in $WT (run folders $ID and $R/scoped created)"
  j=$(sbatch --parsable $BATCH --time=00:40:00 --job-name=$ID $S $ID $X identity --run $ID)
  log "D38 identity (seeds 0-7, counts 1-3: zero masks against D33 (a) in the job and as stored, exact; reuse decision): $j ($ID)"
  k=$(sbatch --parsable $BATCH --dependency=afterok:$j --time=02:00:00 --job-name=$R $S $R \
        $X sample --arm scoped --run $R/scoped + $X sample --arm fixed --run $R/fixed)
  log "D38 sample after $j: the scoped 626 (one try, D15's rule layouts, batches of 128, five calls an evaluation), then (a) reused or redrawn: $k ($R)"
  ;;
read)
  [ -e $P/$R/scoped/summary.json ] || { echo "ABORT: missing $P/$R/scoped/summary.json"; exit 3; }
  c=$(find $P/$R/scoped -path '*/count-*/*.png' | wc -l)
  [ "$c" = 626 ] || { echo "ABORT: $P/$R/scoped holds $c pictures, not 626"; exit 3; }
  [ -e $P/$R/fixed-source.json ] || [ -e $P/$R/fixed/summary.json ] || { echo "ABORT: (a) neither reused nor redrawn"; exit 3; }
  for d in $P/$R/auto-read $P/$BR; do [ ! -e $d ] || { echo "ABORT: $d exists; never overwrite"; exit 3; }; done
  log "D38 automatic read and blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  export CUDA_VISIBLE_DEVICES=""
  mkdir -p $P/$R/auto-read
  $PY $HERE/$X auto --run $R/auto-read
  $PY $HERE/$X items --run $BR
  $PY $HERE/$X build --run $BR
  $PY $HERE/$X lists --run $BR
  $PY $HERE/$X recheck --run $BR
  csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
  [ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
  log "D38 automatic read ($R/auto-read/auto-read.json) and blind sheet built ($BR; no CSV in calls/)"
  ;;
on-node)
  what=${2:?read}
  [ "$what" = read ] || { echo "on-node runs read"; exit 2; }
  job=$(sbatch --parsable --no-requeue --partition=batch --exclude=$EXCLUDE --time=01:00:00 --cpus-per-task=4 \
        --job-name=paper1-d38-$what --output=$P/logs/paper1-d38-$what-%j.log --wrap "bash $HERE/launch_d38.sh $what")
  log "D38 $what on a batch node: $job (log $P/logs/paper1-d38-$what-$job.log)"
  ;;
*)
  echo "usage: bash launch_d38.sh run | read | on-node read"; exit 2 ;;
esac
