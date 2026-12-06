#!/bin/bash
# Paper 1, D32: the pick with no trained counter (CompLift's per-expert lift) (artifacts/notes/paper-1-investigation/
# review-experiment-designs.md, section 'D32: the pick with no trained counter (CompLift's per-expert lift)', design commit 95e9124e).
# Run from a worktree pinned at the committed code. Stage 2 is added only if stage 1's line is 'go'.
#
#   bash launch_d32.sh stage1    one batch job (RTX 3060) running paper1_d32_lift.py lift into paper1-d32-lift. The run folder is
#                                created before the job is submitted; the job refuses to start if any output already exists.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
EXCLUDE=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
BATCH="--no-requeue --partition=batch --exclude=$EXCLUDE --export=ALL,FREE_MIN_MIB=6000,TRAIN_MONITOR=0"
S=$HERE/paper1_gpu.sbatch
X=paper1_d32_lift.py
R=paper1-d32-lift
OUTF=$P/launch/d32.submitted.txt
STAGE=${1:?stage1}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $X paper1_best_sampler.py paper1_d20_counter.py paper1_sample.py paper1-sealed-recipe.json; do
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$f >/dev/null || { echo "ABORT: $f is not committed"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }

case "$STAGE" in
stage1)
  for f in errors.npz check.json lift-errors.png; do
    [ ! -e $P/$R/$f ] || { echo "ABORT: $P/$R/$f exists; never overwrite"; exit 3; }
  done
  for f in $P/paper1-p1ai-counter/counter.pt $P/paper1-p1ai-counter/data.pt; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
  mkdir -p $P/$R
  job=$(sbatch --parsable $BATCH --time=05:00:00 --job-name=$R $S $R $X lift --run $R)
  log "D32 stage 1 job $job from $(git -C "$WT" rev-parse --short HEAD) into $P/$R"
  ;;
*) echo "unknown stage $STAGE"; exit 2 ;;
esac
