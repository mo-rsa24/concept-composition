#!/bin/bash
# Paper 1, D4, D6 and D8: a smoke run of paper1_sampler_options.py on 2 pictures per count before any design's arm is launched. It
# checks that every option runs end to end and that the two cheap identities hold at this batch: a fork with no added noise from a
# saved state reproduces its reference (P1-cz's loop at step 18, the joint model's at step 21), and the churn branch at noise 0
# reproduces the reference. Its pictures are not any design's data and are not read. Batch partition (RTX 3060), from a worktree
# pinned at the committed code, into paper1-d6-smoke/.
#
#   bash launch_d4_d6_d8_smoke.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
T2="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 2"
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141,mscluster135 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
X=paper1_sampler_options.py
M="--mode b442-look-undo-both"
R=paper1-d6-smoke
SNAP="--snapshot-steps 5,10,14,18,21,25"
OUTF=$P/launch/d4-d6-d8.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
[ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; the smoke run writes a new folder only"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "smoke submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"
a=$(sbatch --parsable $BATCH --time=01:00:00 --job-name=$R $S $R \
  $X $SNAP sample --run $R/p1cz-ref $M $T2 \
  + $X --fork-from $R/p1cz-ref --fork-step 18 --fork-noise 0 sample --run $R/p1cz-id18 $M $T2 \
  + paper1_look_undo.py same-bytes --run $R/p1cz-id18-same --a $P/$R/p1cz-id18 --b $P/$R/p1cz-ref \
  + $X --churn 0 --churn-exercise sample --run $R/id-noise0 $M $T2 \
  + paper1_look_undo.py same-bytes --run $R/id-noise0-same --a $P/$R/id-noise0 --b $P/$R/p1cz-ref \
  + $X --fork-from $R/p1cz-ref --fork-step 14 --fork-draw 0 sample --run $R/p1cz-f14 $M $T2 \
  + $X --fork-step 0 --fork-draw 0 sample --run $R/p1cz-f0 $M $T2 \
  + $X --churn 0.1 sample --run $R/churn $M $T2 \
  + $X --restarts 3 sample --run $R/restart $M $T2 \
  + $X --second-weights 0-31:0 --corrector-steps 2 --corrector-size 0.05 sample --run $R/corrector $M $T2 \
  + $X joint --run $R/joint-ref $SNAP --limit 2 \
  + $X joint --run $R/joint-id21 --fork-from $R/joint-ref --fork-step 21 --fork-noise 0 --limit 2 \
  + paper1_look_undo.py same-bytes --run $R/joint-id21-same --a $P/$R/joint-id21 --b $P/$R/joint-ref \
  + $X joint --run $R/joint-f10 --fork-from $R/joint-ref --fork-step 10 --fork-draw 0 --limit 2)
log "smoke: $a ($R)"
