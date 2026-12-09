#!/bin/bash
# Paper 1, design D50 stages A and B (paper1_d50.py's docstring holds the design, the bars and the seeds). Registered in
# artifacts/notes/paper-1-investigation/review-experiment-designs.md, section "2026-12-09 14:20 UTC: D50" (commit daf97757); the
# owner's "Do them now", 9 December. Batch partition (RTX 3060, 12 GB), four jobs, at most four D50 jobs at once.
#
#   bash launch_d50.sh all    four jobs:
#     identity  paper1_d48.py sample at K 20, size 0.05, 20 per combination, first 8 unseen combinations (160 pictures), then
#               paper1_d50.py b-identity against D48's plain-k20 pictures (exits 1 on a difference)
#     a-b1      stage A (the digit expert's 2,000 pictures, the colour expert's 2,000, the read), then waits for the identity to
#               pass, then B1 (K 20, size 0.15)
#     b2        B2 (K 50, size 0.05), only after the identity job succeeds (afterok; cancelled if it fails)
#     b3        B3 (K 50, size 0.15), only after the identity job succeeds; then waits for B1's and B2's npz files and runs
#               stage B's read
#   bash launch_d50.sh b-read  one job: stage B's read alone (if b3's wait ran out)
#   Every sample line carries --resume, so the same line continues a job that its time limit cut off.
#
# Run from a worktree pinned at the committed code; that worktree is REPO for the jobs. Ids go to
# /datasets/mmolefe/poe_repair_min/paper1/launch/d50.submitted.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
EX=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142,mscluster136
BATCH="--parsable --no-requeue --partition=batch --exclude=$EX --export=ALL,REPO=$WT,FREE_MIN_MIB=9000"
G=$HERE/paper1_d50.sbatch
D=paper1_d50.py
S=paper1_d48.py
B=paper1-d50-b
OUTF=$P/launch/d50.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
COMMIT=$(git -C "$WT" rev-parse --short HEAD)
running() { squeue -u "$USER" -h -o "%j" | grep -c '^paper1-d50' || true; }

case "${1:-}" in
all)
  [ "$(running)" -eq 0 ] || { echo "ABORT: D50 jobs are already queued"; exit 3; }
  mkdir -p $P/paper1-d50-a $P/$B/identity $P/$B/plain-k20-s0.15 $P/$B/plain-k50-s0.05 $P/$B/plain-k50-s0.15
  J1=$(sbatch $BATCH --time=01:30:00 --job-name=paper1-d50-identity $G identity \
      $S sample --run $B/identity --system plain --set unseen --k 20 --size 0.05 --per-combination 20 --combinations 8 --resume \
      + $D b-identity --run $B/identity)
  log "D50 identity (K 20, size 0.05, 20 per combination, 8 combinations, against D48) from $COMMIT in $WT: $J1"
  J2=$(sbatch $BATCH --time=06:00:00 --job-name=paper1-d50-a-b1 $G a-b1 \
      $D expert-sample --run paper1-d50-a --expert digit --resume \
      + $D expert-sample --run paper1-d50-a --expert colour --resume \
      + $D expert-read --run paper1-d50-a \
      + $D wait-identity --run $B --hours 3 \
      + $S sample --run $B/plain-k20-s0.15 --system plain --set unseen --k 20 --size 0.15 --per-combination 20 --resume)
  log "D50 stage A then B1 (K 20, size 0.15) from $COMMIT in $WT: $J2"
  J3=$(sbatch $BATCH --time=09:00:00 --dependency=afterok:$J1 --kill-on-invalid-dep=yes --job-name=paper1-d50-b2 $G b2 \
      $S sample --run $B/plain-k50-s0.05 --system plain --set unseen --k 50 --size 0.05 --per-combination 20 --resume)
  log "D50 B2 (K 50, size 0.05) after $J1 from $COMMIT in $WT: $J3"
  J4=$(sbatch $BATCH --time=14:00:00 --dependency=afterok:$J1 --kill-on-invalid-dep=yes --job-name=paper1-d50-b3 $G b3 \
      $S sample --run $B/plain-k50-s0.15 --system plain --set unseen --k 50 --size 0.15 --per-combination 20 --resume \
      + $D wait --run $B --files $B/plain-k20-s0.15/unseen.npz,$B/plain-k50-s0.05/unseen.npz --hours 6 \
      + $D b-read --run $B)
  log "D50 B3 (K 50, size 0.15) then stage B's read, after $J1, from $COMMIT in $WT: $J4"
  ;;
b-read)
  [ "$(running)" -lt 4 ] || { echo "ABORT: four D50 jobs are queued"; exit 3; }
  R=$(sbatch $BATCH --time=01:00:00 --job-name=paper1-d50-b-read $G b-read $D b-read --run $B)
  log "D50 stage B read from $COMMIT in $WT: $R"
  ;;
*) echo "usage: launch_d50.sh all | b-read"; exit 2 ;;
esac
