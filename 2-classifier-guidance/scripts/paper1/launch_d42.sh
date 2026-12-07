#!/bin/bash
# Paper 1, D42: where the count label acts in an expert's output (condition sensitivity) (artifacts/notes/paper-1-investigation/
# review-experiment-designs.md, section 'D42: where the count label acts in an expert's output (condition sensitivity)').
# investigation/d42_label_sensitivity.py holds every rule. Run from a worktree pinned at the committed code.
#
#   bash launch_d42.sh run    creates the run folder, then one batch job (RTX 3060): the reads (labels 1 and 3, both experts, on D37's
#                             200 scenes x 4 versions, D37's noisy pictures, 128 pictures per call), then the sheet and read.md.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
R=paper1-d42-label
EXCLUDE=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
GPU="--no-requeue --partition=batch --exclude=$EXCLUDE --export=ALL,REPO=$WT,FREE_MIN_MIB=6000,TRAIN_MONITOR=0"
X=investigation/d42_label_sensitivity.py
OUTF=$P/launch/d42.submitted.txt
STAGE=${1:?run}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $X investigation/d37_colour_counts.py paper1_d32_lift.py paper1_gpu.sbatch; do
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$f >/dev/null || { echo "ABORT: $f is not committed"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }

case "$STAGE" in
run)
  for f in $P/paper1-d37-reads/errors.npz $P/paper1-d37-renders/lists/scenes.jsonl; do [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
  [ ! -e $P/$R ] || [ -z "$(find $P/$R -type f | head -1)" ] || { echo "ABORT: $P/$R holds files; never overwrite"; exit 3; }
  mkdir -p $P/$R
  job=$(sbatch --parsable $GPU --time=03:00:00 --job-name=paper1-d42-label $HERE/paper1_gpu.sbatch $R \
        $X reads --run $R --renders paper1-d37-renders --d37 paper1-d37-reads + $X sheet --run $R --renders paper1-d37-renders)
  log "D42 (reads, then sheet) from $(git -C "$WT" rev-parse --short HEAD) in $WT: $job ($R)"
  ;;
*)
  echo "usage: bash launch_d42.sh run"; exit 2 ;;
esac
