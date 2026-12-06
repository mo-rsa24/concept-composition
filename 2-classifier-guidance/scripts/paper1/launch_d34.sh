#!/bin/bash
# Paper 1, D34: tries pruned at step 14 (artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D34: tries pruned
# at step 14 (after Compositional Diffusion with Guided Search)'; design commit 95e9124e). D15's sampler and D9's pick are the paper's
# recipe; paper1_d34_pruned.py runs the four tries to step 14, keeps the first whose step-14 preview the learned counter reads as (k, k)
# (try 0 when none) and finishes only that one. Run from a worktree pinned at the committed code.
#
#   bash launch_d34.sh smoke       one batch job, deciding nothing: sample --prune on and --prune off on case seeds 0 and 1 of count 3
#                                  (one batch of 2) into paper1-d34-smoke; a wiring check before the identity
#   bash launch_d34.sh identity    one batch job (RTX 3060), per count k at case seeds 0 to 7 (one batch of 8), stopping at its first
#                                  failure: the recipe's four tries (paper1_d15_tries.py sample --source rule, unchanged) and D9's pick
#                                  over them; this file with pruning off and D9's pick over its tries; this file with pruning on;
#                                  then identity (byte for byte, exits 1 on any difference). Into paper1-d34-identity.
#   bash launch_d34.sh pruned [after-job-id]
#                                  one batch job, per count k: sample --prune on over the count's evaluation touching cases in batches
#                                  of 128 into paper1-d34-pruned-626/pruned-c<k>, then kept-check (the first 32 pictures byte for byte
#                                  against D15's own picture of the kept try; exits 1 on a difference, so the next count does not run).
#                                  With a job id, it waits for that job to finish without error (the identity).
#   bash launch_d34.sh auto        CPU here: the automatic counts, contact and calls on both sets into paper1-d34-auto
#   bash launch_d34.sh sheet       CPU here: items, build, lists (the leak check), recheck, then a check that calls/ holds no CSV
#   bash launch_d34.sh on-node <auto|sheet>   the CPU stage as a batch job (the host's view of /datasets can be stale)
# Reader, committed before any picture: python paper1_d34_pruned.py read --run paper1-d34-blind-626
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
SPLIT=$P/paper1-first-lone-red/split.json
EVAL="--split $SPLIT --set evaluation --side touching"
EXCLUDE=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
BATCH="--no-requeue --partition=batch --exclude=$EXCLUDE --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
X=paper1_d34_pruned.py
MODE="--mode b442-look-undo-both"
SM=paper1-d34-smoke
ID=paper1-d34-identity
R=paper1-d34-pruned-626
AU=paper1-d34-auto
BR=paper1-d34-blind-626
OUTF=$P/launch/d34.submitted.txt
STAGE=${1:?smoke, identity, pruned, auto, sheet or on-node}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $X paper1_d15_tries.py paper1_d15_rule.py paper1_d13_layout_best.py paper1_d9_pick.py; do
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$f >/dev/null || { echo "ABORT: $f is not committed"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
# seeds a..b plus 1,000,000 j, comma-separated
tryseeds() { $PY -c "import sys; a,b,j=map(int,sys.argv[1:4]); print(','.join(str(s+1000000*j) for s in range(a,b+1)))" $1 $2 $3; }
inputs() {
  for f in $SPLIT $P/paper1-p1ai-counter/counter.pt $P/paper1-d11-layout/interaction-final.pt \
           $P/paper1-p1di-guide-{red,blue,empty}/network-snapshot-0000250-0.100.pkl $P/paper1-d15-layouts/constants.json \
           $P/paper1-d15-pick/summary.json $P/paper1-d15-quality/d15-quality.json; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
}

case "$STAGE" in
smoke)
  inputs
  [ ! -e $P/$SM ] || { echo "ABORT: $P/$SM exists; never overwrite"; exit 3; }
  for a in on off; do mkdir -p $P/$SM/$a; done
  log "D34 smoke from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  CMD=($X sample --prune on --run $SM/on $MODE --seeds 0-1 --counts 3
       + $X sample --prune off --run $SM/off $MODE --seeds 0-1 --counts 3)
  job=$(sbatch --parsable $BATCH --time=00:45:00 --job-name=$SM $S $SM "${CMD[@]}")
  log "D34 smoke (prune on and off at case seeds 0 and 1 of count 3; wiring, deciding nothing): $job ($SM)"
  ;;
identity)
  inputs
  [ ! -e $P/$ID ] || { echo "ABORT: $P/$ID exists; never overwrite"; exit 3; }
  CMD=()
  for k in 1 2 3; do
    for j in 0 1 2 3; do mkdir -p $P/$ID/recipe-try$j-c$k; done
    mkdir -p $P/$ID/pick-recipe-c$k $P/$ID/off-c$k $P/$ID/pick-off-c$k $P/$ID/on-c$k $P/$ID/identity-c$k
    for j in 0 1 2 3; do
      CMD+=(paper1_d15_tries.py sample --source rule --run $ID/recipe-try$j-c$k $MODE --seeds $(tryseeds 0 7 $j) --counts $k +)
    done
    CMD+=(paper1_d9_pick.py pick --run $ID/pick-recipe-c$k --tries-dir "$P/$ID/recipe-try{j}-c$k" --max-tries 4 --seeds 0-7 --counts $k
          + $X sample --prune off --run $ID/off-c$k $MODE --seeds 0-7 --counts $k
          + paper1_d9_pick.py pick --run $ID/pick-off-c$k --tries-dir "$P/$ID/off-c$k/tries/try-{j}" --max-tries 4 --seeds 0-7 --counts $k
          + $X sample --prune on --run $ID/on-c$k $MODE --seeds 0-7 --counts $k
          + $X identity --run $ID/identity-c$k --count $k)
    [ $k = 3 ] || CMD+=(+)
  done
  log "D34 identity from $(git -C "$WT" rev-parse --short HEAD) in $WT (run folders created: $(ls $P/$ID | wc -l))"
  job=$(sbatch --parsable $BATCH --time=02:30:00 --job-name=$ID $S $ID "${CMD[@]}")
  log "D34 identity (seeds 0-7 per count: the recipe's four tries and D9's pick against pruning off, byte for byte; pruning on against pruning off): $job ($ID)"
  ;;
pruned)
  inputs
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; never overwrite"; exit 3; }
  for k in 1 2 3; do mkdir -p $P/$R/pruned-c$k $P/$R/kept-check-c$k; done
  CMD=()
  for k in 1 2 3; do
    CMD+=($X sample --prune on --run $R/pruned-c$k $MODE $EVAL --counts $k + $X kept-check --run $R/kept-check-c$k --count $k)
    [ $k = 3 ] || CMD+=(+)
  done
  DEP=()
  [ -z "${2:-}" ] || DEP=(--dependency=afterok:$2 --kill-on-invalid-dep=yes)
  log "D34 pruned from $(git -C "$WT" rev-parse --short HEAD) in $WT (run folders created: $(ls $P/$R | wc -l))"
  job=$(sbatch --parsable $BATCH "${DEP[@]}" --time=04:00:00 --job-name=$R $S $R "${CMD[@]}")
  log "D34 pruned (626 cases, four tries to step 14, the kept try finished; kept-check on the first 32 per count against D15's tries)${2:+ after job $2}: $job ($R)"
  ;;
auto)
  for k in 1 2 3; do
    for f in $P/$R/pruned-c$k/summary.json $P/$R/kept-check-c$k/kept-check.json $P/$ID/identity-c$k/identity.json; do
      [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
    done
  done
  [ ! -e $P/$AU/auto.json ] || { echo "ABORT: $P/$AU/auto.json exists; never overwrite"; exit 3; }
  mkdir -p $P/$AU
  log "D34 auto (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  CUDA_VISIBLE_DEVICES="" $PY $HERE/$X auto --run $AU
  log "D34 auto done ($AU/auto.json)"
  ;;
sheet)
  [ -e $P/$AU/auto.json ] || { echo "ABORT: missing $P/$AU/auto.json"; exit 3; }
  [ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
  log "D34 blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  export CUDA_VISIBLE_DEVICES=""
  $PY $HERE/$X items --run $BR
  $PY $HERE/$X build --run $BR
  $PY $HERE/$X lists --run $BR
  $PY $HERE/$X recheck --run $BR
  csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
  [ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
  log "D34 blind sheet built ($BR; no CSV in calls/)"
  ;;
on-node)
  what=${2:?auto or sheet}
  case "$what" in auto|sheet) ;; *) echo "on-node runs auto or sheet"; exit 2 ;; esac
  job=$(sbatch --parsable --no-requeue --partition=batch --exclude=$EXCLUDE --time=01:00:00 --cpus-per-task=4 \
        --job-name=paper1-d34-$what --output=$P/logs/paper1-d34-$what-%j.log --wrap "bash $HERE/launch_d34.sh $what")
  log "D34 $what on a batch node: $job (log $P/logs/paper1-d34-$what-$job.log)"
  ;;
*)
  echo "usage: bash launch_d34.sh smoke | identity | pruned [after-job-id] | auto | sheet | on-node <auto|sheet>"; exit 2 ;;
esac
