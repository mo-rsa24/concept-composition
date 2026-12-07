#!/bin/bash
# Paper 1, D37: the count condition, with geometry held fixed (artifacts/notes/paper-1-investigation/review-experiment-designs.md,
# section 'D37: the count condition, with geometry held fixed', design commit 465652b1). Run from a worktree pinned at the committed
# code; each stage is one batch job, submitted by hand once the stage before it has finished (at most two jobs at once).
#
#   bash launch_d37.sh step1               CPU: the scene list, scene d37_000's four colour versions, the renderer check
#   bash launch_d37.sh render <start> <n>  CPU: four versions of scenes start .. start+n-1
#   bash launch_d37.sh check               CPU: the renderer check over all 200 scenes
#   bash launch_d37.sh reads               GPU (RTX 3060): the reads into paper1-d37-reads
#   bash launch_d37.sh identity-diag       GPU: where the identity's gap comes from (deciding nothing)
#   bash launch_d37.sh sheet               CPU: the sheet of four scenes and read.md
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
EXCLUDE=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
CPU="--no-requeue --partition=batch --exclude=$EXCLUDE --export=ALL,REPO=$WT"
GPU="--no-requeue --partition=batch --exclude=$EXCLUDE --export=ALL,REPO=$WT,FREE_MIN_MIB=6000,TRAIN_MONITOR=0"
C=$HERE/investigation/d37.sbatch
OUTF=$P/launch/d37.submitted.txt
STAGE=${1:?step1, render, check, reads or sheet}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in investigation/d37_colour_counts.py investigation/d37_recolour_render.py investigation/d37.sbatch paper1_d32_lift.py; do
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$f >/dev/null || { echo "ABORT: $f is not committed"; exit 3; }
done
mkdir -p $P/launch $P/logs $P/paper1-d37-renders $P/paper1-d37-reads
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
at=$(git -C "$WT" rev-parse --short HEAD)

case "$STAGE" in
step1)  job=$(sbatch --parsable $CPU --time=02:00:00 --job-name=paper1-d37-step1 $C step1) ;;
render) job=$(sbatch --parsable $CPU --time=12:00:00 --job-name=paper1-d37-render-$2 $C render "${2:?start}" "${3:?count}") ;;
check)  job=$(sbatch --parsable $CPU --time=02:00:00 --job-name=paper1-d37-check $C check 0:200 all) ;;
reads)
  for f in errors.npz read.json; do [ ! -e $P/paper1-d37-reads/$f ] || { echo "ABORT: $f exists; never overwrite"; exit 3; }; done
  job=$(sbatch --parsable $GPU --time=06:00:00 --job-name=paper1-d37-reads $HERE/paper1_gpu.sbatch paper1-d37-reads \
        investigation/d37_colour_counts.py reads --run paper1-d37-reads --renders paper1-d37-renders) ;;
identity-diag)
  job=$(sbatch --parsable $GPU --time=02:00:00 --job-name=paper1-d37-identity-diag $HERE/paper1_gpu.sbatch paper1-d37-reads \
        investigation/d37_colour_counts.py identity-diag --run paper1-d37-reads --renders paper1-d37-renders) ;;
sheet)  job=$(sbatch --parsable $CPU --time=01:00:00 --job-name=paper1-d37-sheet $C sheet) ;;
*) echo "unknown stage $STAGE"; exit 2 ;;
esac
log "D37 $* job $job from $at"
