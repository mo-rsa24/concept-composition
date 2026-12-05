#!/bin/bash
# Paper 1, D10's second part: retry steps 16 to 21 when the half-finished picture fails the check (artifacts/notes/paper-1-investigation/
# review-experiment-designs.md, section 'D10, second part', commit a51c4eff). How it is run and read: paper1_d10b_retry.py, committed
# with this file before any picture is drawn. Run from a worktree pinned at the committed code.
#
#   bash launch_d10b.sh stage1     three batch jobs (RTX 3060), one per count k, each stopping at its first failure:
#                                    1. the sampler at --retries 0 on every evaluation touching case of count k, batches of 128 as D2
#                                       drew, step-21 estimates saved (paper1-d10b-stage1/rows-c<k>)
#                                    2. same-bytes against D2's saved 626 (paper1-d2-late-weight-626/rows-c<k>): the identity
#   bash launch_d10b.sh read1      CPU here: paper1_d10b_retry.py stage1 (go or stop, decided in code) into paper1-d10b-stage1/read
#   bash launch_d10b.sh smoke      one batch job: --retries 2 on the first 8 cases of count 2 (paper1-d10b-smoke/rows), a code check
#                                  of the retry path, deciding nothing
#   bash launch_d10b.sh retry      only when stage1.json says go: three batch jobs, the full run (--retries 8 on the 626,
#                                  paper1-d10b-retry-626/rows-c<k>)
#   bash launch_d10b.sh oneretry   only when stage1.json says go: one batch job, the single-retry read (--retries 1, first 32 per
#                                  count, paper1-d10b-one-retry/rows, then its read into paper1-d10b-one-retry/read)
#   bash launch_d10b.sh quality    one batch job: paper1_d10b_blind.py quality (KID, side reads, calls per picture on both sets)
#   bash launch_d10b.sh sheet      CPU here: items, build, lists (the leak check), then a check that calls/ holds no CSV
# Reader, committed before any call: python paper1_d10b_blind.py read --run paper1-d10b-blind-626
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
SPLIT=$P/paper1-first-lone-red/split.json
EVAL="--split $SPLIT --set evaluation --side touching"
BATCH="--no-requeue --partition=batch --exclude=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
X=paper1_d10b_retry.py
L=paper1_look_undo.py
S1=paper1-d10b-stage1
SM=paper1-d10b-smoke
OR=paper1-d10b-one-retry
FR=paper1-d10b-retry-626
Q=paper1-d10b-quality
BR=paper1-d10b-blind-626
B=paper1_d10b_blind.py
D2=$P/paper1-d2-late-weight-626
OUTF=$P/launch/d10b.submitted.txt
STAGE=${1:?stage1, read1, smoke, retry, oneretry, quality or sheet}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$X >/dev/null \
  || { echo "ABORT: $X is not committed"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }

case "$STAGE" in
stage1)
  for k in 1 2 3; do [ -e $D2/rows-c$k/count-$k ] || { echo "ABORT: missing $D2/rows-c$k/count-$k"; exit 3; }; done
  [ ! -e $P/$S1 ] || { echo "ABORT: $P/$S1 exists; never overwrite"; exit 3; }
  log "D10b stage 1 from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  for k in 1 2 3; do
    CMD=($X sample --retries 0 sample --run $S1/rows-c$k --mode b442-look-undo-both $EVAL --counts $k
         + $L same-bytes --run $S1/identity-c$k-same --a $P/$S1/rows-c$k --b $D2/rows-c$k --counts $k)
    job=$(sbatch --parsable $BATCH --time=01:00:00 --job-name=$S1-c$k $S $S1 "${CMD[@]}")
    log "D10b stage 1 count $k: one try at retries 0 with step-21 estimates, then same-bytes against D2's: $job ($S1/rows-c$k)"
  done
  ;;
read1)
  for k in 1 2 3; do
    f=$P/$S1/identity-c$k-same/same-bytes.json; [ $k = 3 ] && f=$P/paper1-d10b-identity-diagnostic/same-again-vs-d2/same-bytes.json
    [ -e $f ] || { echo "ABORT: count $k: no $f (job not finished)"; exit 3; }
  done
  log "D10b stage 1 read (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  CUDA_VISIBLE_DEVICES="" $PY $HERE/$X stage1 --run $S1/read
  log "D10b stage 1 read done ($S1/read/stage1.json)"
  ;;
smoke)
  [ ! -e $P/$SM ] || { echo "ABORT: $P/$SM exists; never overwrite"; exit 3; }
  job=$(sbatch --parsable $BATCH --time=00:30:00 --job-name=$SM $S $SM \
        $X sample --retries 2 sample --run $SM/rows --mode b442-look-undo-both $EVAL --counts 2 --limit 8)
  log "D10b smoke (retries 2, first 8 cases of count 2, code check): $job ($SM/rows)"
  ;;
retry|oneretry)
  $PY -c "import json,sys; sys.exit(0 if json.load(open('$P/$S1/read/stage1.json'))['go'] else 1)" \
    || { echo "ABORT: stage 1 did not go; no retry is run"; exit 3; }
  if [ "$STAGE" = oneretry ]; then
    [ ! -e $P/$OR ] || { echo "ABORT: $P/$OR exists; never overwrite"; exit 3; }
    job=$(sbatch --parsable $BATCH --time=00:45:00 --job-name=$OR $S $OR \
          $X sample --retries 1 sample --run $OR/rows --mode b442-look-undo-both $EVAL --counts 1,2,3 --limit 32 \
          + $X one-retry --run $OR/read)
    log "D10b single-retry read (96 cases, retries 1) from $(git -C "$WT" rev-parse --short HEAD): $job ($OR)"
  else
    [ ! -e $P/$FR ] || { echo "ABORT: $P/$FR exists; never overwrite"; exit 3; }
    log "D10b full run from $(git -C "$WT" rev-parse --short HEAD) in $WT"
    for k in 1 2 3; do
      job=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$FR-c$k $S $FR \
            $X sample --retries 8 sample --run $FR/rows-c$k --mode b442-look-undo-both $EVAL --counts $k)
      log "D10b full run count $k (retries 8): $job ($FR/rows-c$k)"
    done
  fi
  ;;
quality)
  for k in 1 2 3; do [ -e $P/$FR/rows-c$k/d10b-retry.json ] || { echo "ABORT: count $k: the full run has not finished"; exit 3; }; done
  [ ! -e $P/$Q/d10b-quality.json ] || { echo "ABORT: $P/$Q/d10b-quality.json exists; never overwrite"; exit 3; }
  job=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$Q $S $Q $B quality --run $Q)
  log "D10b quality (KID, side reads, calls per picture on both sets) from $(git -C "$WT" rev-parse --short HEAD): $job ($Q)"
  ;;
sheet)
  [ -e $P/$Q/d10b-quality.json ] || { echo "ABORT: no quality read yet"; exit 3; }
  [ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
  log "D10b blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  export CUDA_VISIBLE_DEVICES=""
  $PY $HERE/$B items --run $BR
  $PY $HERE/$B build --run $BR
  $PY $HERE/$B lists --run $BR
  csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
  [ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
  log "D10b blind sheet built ($BR; no CSV in calls/)"
  ;;
*)
  echo "usage: bash launch_d10b.sh stage1 | read1 | smoke | retry | oneretry | quality | sheet"; exit 2 ;;
esac
