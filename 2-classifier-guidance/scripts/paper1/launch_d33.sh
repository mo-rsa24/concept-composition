#!/bin/bash
# Paper 1, D33: each expert weighted by place (artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D33: each
# expert weighted by place (region-wise weights, after Divide-and-Denoise)', design commit 5acc9b8e). Code: paper1_d33_regions.py
# (both arms, the identities, the automatic read, the sheet and the reader). Run from a worktree pinned at the committed code.
# Batch partition (RTX 3060), at most two of these jobs at once, the exclude list below.
#
#   bash launch_d33.sh identity   one GPU job: the two identities at seeds 0 to 7, counts 1 to 3, into paper1-d33-identity
#                                 (exits 1 on a failure, and sample refuses without a passing identity.json from this code)
#   bash launch_d33.sh sample     two GPU jobs: (a) fixed and (b) adapt on the 626, into paper1-d33-626/fixed and paper1-d33-626/adapt
#   bash launch_d33.sh read       CPU here: the automatic read (paper1-d33-626/auto-read), then the sheet: items, build (refuses if
#                                 seeds 1500 to 1504 appear in any earlier key.json or lists.json), lists (leak check), recheck, and a
#                                 check that calls/ holds no CSV, into paper1-d33-blind-150
#   bash launch_d33.sh recheck    CPU here: the sheet's recheck (leak check with the current leak words) and the no-CSV check
#   bash launch_d33.sh on-node <read|recheck>   the CPU stage as a batch job (the host's view of /datasets can be stale)
# Reader, committed before any reviewer: python paper1_d33_regions.py read --run paper1-d33-blind-150
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
EXCLUDE=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
BATCH="--no-requeue --partition=batch --exclude=$EXCLUDE --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
X=paper1_d33_regions.py
ID=paper1-d33-identity
R=paper1-d33-626
BR=paper1-d33-blind-150
OUTF=$P/launch/d33.submitted.txt
STAGE=${1:?identity, sample, read, recheck or on-node}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $X launch_d33.sh paper1_d15_rule.py paper1_sample.py; do
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$f >/dev/null || { echo "ABORT: $f is not committed"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }

case "$STAGE" in
identity)
  [ ! -e $P/$ID ] || { echo "ABORT: $P/$ID exists; never overwrite"; exit 3; }
  mkdir -p $P/$ID
  log "D33 identity from $(git -C "$WT" rev-parse --short HEAD) in $WT (run folder created)"
  j=$(sbatch --parsable $BATCH --time=00:40:00 --job-name=$ID $S $ID $X identity --run $ID)
  log "D33 identity (seeds 0-7, counts 1-3: adapt with zero utilities against fixed, exact; fixed with weights one against the plain sum, 1 grey level): $j ($ID)"
  ;;
sample)
  for a in fixed adapt; do [ ! -e $P/$R/$a ] || { echo "ABORT: $P/$R/$a exists; never overwrite"; exit 3; }; done
  for a in fixed adapt; do mkdir -p $P/$R/$a; done
  log "D33 sample from $(git -C "$WT" rev-parse --short HEAD) in $WT (run folders created)"
  for a in fixed adapt; do
    j=$(sbatch --parsable $BATCH --time=02:30:00 --job-name=$R-$a $S $R $X sample --arm $a --run $R/$a)
    log "D33 sample arm $a (the 626, one try, D15's rule layouts, batches of 128): $j ($R/$a)"
  done
  ;;
read)
  for a in fixed adapt; do
    [ -e $P/$R/$a/summary.json ] || { echo "ABORT: missing $P/$R/$a/summary.json"; exit 3; }
    c=$(find $P/$R/$a -path '*/count-*/*.png' | wc -l)
    [ "$c" = 626 ] || { echo "ABORT: $P/$R/$a holds $c pictures, not 626"; exit 3; }
  done
  for d in $P/$R/auto-read $P/$BR; do [ ! -e $d ] || { echo "ABORT: $d exists; never overwrite"; exit 3; }; done
  log "D33 automatic read and blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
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
  log "D33 automatic read ($R/auto-read/auto-read.json) and blind sheet built ($BR; no CSV in calls/)"
  ;;
recheck)
  [ ! -e $P/$BR/check-recheck.json ] || { echo "ABORT: $P/$BR/check-recheck.json exists; never overwrite"; exit 3; }
  log "D33 sheet recheck (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  export CUDA_VISIBLE_DEVICES=""
  $PY $HERE/$X recheck --run $BR
  csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
  [ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
  log "D33 sheet rechecked ($BR/check-recheck.json; no CSV in calls/)"
  ;;
on-node)
  what=${2:?read or recheck}
  case "$what" in read|recheck) ;; *) echo "on-node runs read or recheck"; exit 2 ;; esac
  job=$(sbatch --parsable --no-requeue --partition=batch --exclude=$EXCLUDE --time=01:00:00 --cpus-per-task=4 \
        --job-name=paper1-d33-$what --output=$P/logs/paper1-d33-$what-%j.log --wrap "bash $HERE/launch_d33.sh $what")
  log "D33 $what on a batch node: $job (log $P/logs/paper1-d33-$what-$job.log)"
  ;;
*)
  echo "usage: bash launch_d33.sh identity | sample | read | recheck | on-node <read|recheck>"; exit 2 ;;
esac
