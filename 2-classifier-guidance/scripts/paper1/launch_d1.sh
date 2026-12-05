#!/bin/bash
# Paper 1, D1 (artifacts/notes/paper-1-investigation/review-experiment-designs.md, "D1: what the second application adds, at the
# same noisy picture"; kept 2026-12-05 05:19 UTC, commit 95dee0cd). Code and choices: paper1_d1_second_application.py.
# Batch partition (RTX 3060), from a worktree pinned at the committed code, into paper1-d1-second-application/:
#   job 1  real          the reads on 96 held-out real joint scenes noised at the 32 sampler levels (identity g2(f=0) == d1)
#   job 2  trajectories  P1-cz re-run on its 384 tuning cases with a state recorder (first 32 seeds per count kept); its pictures
#                        checked byte for byte against P1-cz's rows; then the reads on the 96 recorded trajectories
# Then, on the host (CPU): python paper1_d1_second_application.py decide --run paper1-d1-second-application/decide
#
#   bash launch_d1.sh          both jobs
#   bash launch_d1.sh traj     job 2 only, into p1cz-states-2 (the first job 2, 100229, sampled into p1cz-states and stopped before
#                              saving any state, because the removal tries' own denoisers had empty recorders; nothing is overwritten)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141,mscluster135 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
X=paper1_d1_second_application.py
R=paper1-d1-second-application
CZ=$P/paper1-p1cz-screen/rows
OUTF=$P/launch/d1.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $CZ/count-3 $P/paper1-methodA-joint4-w192-u48k-centre/interaction.pt $P/paper1-g04-subsets/validation-300.txt; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
STAGE=${1:-both}
if [ "$STAGE" = both ]; then [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; D1 writes a new folder only"; exit 3; }; fi
[ ! -e $P/$R/p1cz-states-2 ] || { echo "ABORT: $P/$R/p1cz-states-2 exists"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "D1 submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"

if [ "$STAGE" = both ]; then
a=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R-real $S $R \
  $X measure --part real --run $R/real)
log "D1 real noised scenes: $a ($R/real)"
fi
b=$(sbatch --parsable $BATCH --time=02:30:00 --job-name=$R-traj $S $R \
  $X states --run $R/p1cz-states-2 \
  + paper1_look_undo.py same-bytes --run $R/p1cz-states-same --a $P/$R/p1cz-states-2 --b $CZ \
  + $X measure --part trajectories --run $R/trajectories --states $R/p1cz-states-2)
log "D1 P1-cz trajectories (re-run, byte check, reads): $b ($R/p1cz-states-2, $R/trajectories)"
