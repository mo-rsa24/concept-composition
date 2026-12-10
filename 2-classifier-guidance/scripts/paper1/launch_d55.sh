#!/bin/bash
# Paper 1, design D55 (paper1_d55.py's docstring holds the design's bars, the choices fixed before anything trains and the seeds).
# Registered in artifacts/notes/paper-1-investigation/review-experiment-designs.md: "2026-12-10 07:12 UTC: D55" (commit f4b60a6a),
# with the build's choices appended before the run; the owner's approval of 10 December, about 1 GPU-hour on batch. Batch
# partition only (RTX 3060, 12 GB), never biggpu or bigbatch.
#
#   bash launch_d55.sh run    seven jobs:
#     train    the 15 VAEs (V0 to V4 at seeds 0, 1, 2) in one job, V0 seed 0 first (its reproduction check decides the control)
#     read-Vk  five jobs, one per candidate, after train: the reads for seeds 0, 1, 2
#     bars     after the five reads: the bars and d55-read.md, then study 4b's block experts on the best candidate that passes
#              "raises" (a recorded skip when none does)
#   bash launch_d55.sh bars   one job: the bars and the experts step alone (if the reads finished and the bars job did not run)
#
# Step 0 runs on the CPU in the session (paper1_d55.py step0 --run paper1-d55), not here. Run from a worktree pinned at the
# committed code; that worktree is REPO for the jobs. Ids go to /datasets/mmolefe/poe_repair_min/paper1/launch/d55.submitted.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
EX=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142,mscluster136
BATCH="--parsable --no-requeue --partition=batch --exclude=$EX --export=ALL,REPO=$WT,FREE_MIN_MIB=9000"
G=$HERE/paper1_d55.sbatch
D=paper1_d55.py
R=paper1-d55
OUTF=$P/launch/d55.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
COMMIT=$(git -C "$WT" rev-parse --short HEAD)
running() { squeue -u "$USER" -h -o "%j" | grep -c '^paper1-d55' || true; }

case "${1:-}" in
run)
  [ "$(running)" -eq 0 ] || { echo "ABORT: D55 jobs are already queued"; exit 3; }
  J1=$(sbatch $BATCH --time=04:00:00 --job-name=paper1-d55-train $G train $D train --run $R --all)
  log "D55 train, the 15 VAEs, from $COMMIT in $WT: $J1"
  READS=""
  for c in V0 V1 V2 V3 V4; do
    J=$(sbatch $BATCH --time=03:00:00 --dependency=afterok:$J1 --job-name=paper1-d55-read-$c $G read-$c \
        $D read --run $R --cand $c --seed 0 + $D read --run $R --cand $c --seed 1 + $D read --run $R --cand $c --seed 2)
    log "D55 read $c, seeds 0 to 2, after $J1, from $COMMIT in $WT: $J"
    READS="$READS:$J"
  done
  J7=$(sbatch $BATCH --time=03:00:00 --dependency=afterok$READS --job-name=paper1-d55-bars $G bars \
      $D bars --run $R + $D experts --run $R)
  log "D55 bars and the experts step, after$READS, from $COMMIT in $WT: $J7"
  ;;
bars)
  J=$(sbatch $BATCH --time=03:00:00 --job-name=paper1-d55-bars $G bars $D bars --run $R + $D experts --run $R)
  log "D55 bars and the experts step from $COMMIT in $WT: $J"
  ;;
*) echo "usage: launch_d55.sh run | bars"; exit 2 ;;
esac
