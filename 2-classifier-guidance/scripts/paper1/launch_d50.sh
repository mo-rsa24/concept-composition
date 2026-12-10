#!/bin/bash
# Paper 1, design D50 stages A and B (paper1_d50.py's docstring holds the design, the bars and the seeds). Registered in
# artifacts/notes/paper-1-investigation/review-experiment-designs.md, section "2026-12-09 14:20 UTC: D50" (commit daf97757); the
# owner's "Do them now", 9 December. Batch partition (RTX 3060, 12 GB), four jobs, at most four D50 jobs at once.
#
#   Stage A ran first (job 103075, commit 070dd528), with the registered identity against D48's batch-of-100 pictures (job 103074),
#   which failed at 0 of 8 identity seeds: batch size changes floating-point results.
#   B0 redrawn in batches of 20, supervisor's choice, 9 December, because batch size changes floating-point results: 115 of 160
#   pictures differ, typically 2 pixels by 1 grey level. The 0.957 bar and the arm rule are unchanged.
#
#   bash launch_d50.sh b      four jobs, about 10.5 GPU-hours:
#     b0        B0 (K 20, size 0.05, 20 per combination, batches of 20), then paper1_d50.py b0-identity: B0 at the first 8
#               combinations equals the first identity run's 160 pictures byte for byte (exits 1 otherwise)
#     b1        B1 (K 20, size 0.15), only after the b0 job succeeds (afterok; cancelled if it fails)
#     b2        B2 (K 50, size 0.05), only after the b0 job succeeds
#     b3        B3 (K 50, size 0.15), only after the b0 job succeeds; then waits for B1's and B2's npz files and runs stage
#               B's read
#   bash launch_d50.sh b-read  one job: stage B's read alone (if b3's wait ran out)
#
#   Stage C (paper1_d50c.py's docstring holds stage C's choices, bars and seeds; CoInD's code cloned at commit 99056cc9 into
#   /home-mscluster/mmolefe/Playground/PhD/replications/coind; the owner's "Sure", 10 December):
#   bash launch_d50.sh c-smoke  one job: paper1_d50c.py smoke (config, data, 20 steps per lambda, both samplers' counts)
#   bash launch_d50.sh c-probe  one job, diagnostic: peak memory and seconds per step at smaller batches (C_PROBE=lambda:batch,...)
#   bash launch_d50.sh c        four jobs, only after the smoke passed:
#     c0-train  CoInD at lambda 0, 50,000 steps;  c1-train  lambda 1, 50,000 steps (both --resume)
#     c-check   after both trainings: the wrapper check (exits 1 if either network differs by more than 0.03), C0's unseen and
#               seen pictures, then waits for C1's and runs stage C's read
#     c1-sample after both trainings: waits for the wrapper check to pass, then C1's unseen and seen pictures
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
D50C=paper1_d50c.py
C=paper1-d50-c
CTRAIN="--parsable --no-requeue --partition=batch --exclude=$EX --export=ALL,REPO=$WT,FREE_MIN_MIB=${C_TRAIN_FREE_MIB:-9000}"
OUTF=$P/launch/d50.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
COMMIT=$(git -C "$WT" rev-parse --short HEAD)
running() { squeue -u "$USER" -h -o "%j" | grep -c '^paper1-d50' || true; }

case "${1:-}" in
b)
  [ "$(running)" -eq 0 ] || { echo "ABORT: D50 jobs are already queued"; exit 3; }
  python3 -c "import json,sys; sys.exit(0 if json.load(open('$P/paper1-d50-a/d50-a-read.json'))['against_the_bars'] else 1)" \
    || { echo "ABORT: stage A's read is missing"; exit 3; }
  mkdir -p $P/$B/plain-k20-s0.05 $P/$B/plain-k20-s0.15 $P/$B/plain-k50-s0.05 $P/$B/plain-k50-s0.15
  J1=$(sbatch $BATCH --time=03:00:00 --job-name=paper1-d50-b0 $G b0 \
      $S sample --run $B/plain-k20-s0.05 --system plain --set unseen --k 20 --size 0.05 --per-combination 20 --resume \
      + $D b0-identity --run $B/identity)
  log "D50 B0 (K 20, size 0.05, batches of 20) then b0-identity from $COMMIT in $WT: $J1"
  DEP="--dependency=afterok:$J1 --kill-on-invalid-dep=yes"
  J2=$(sbatch $BATCH --time=04:00:00 $DEP --job-name=paper1-d50-b1 $G b1 \
      $S sample --run $B/plain-k20-s0.15 --system plain --set unseen --k 20 --size 0.15 --per-combination 20 --resume)
  log "D50 B1 (K 20, size 0.15) after $J1 from $COMMIT in $WT: $J2"
  J3=$(sbatch $BATCH --time=08:00:00 $DEP --job-name=paper1-d50-b2 $G b2 \
      $S sample --run $B/plain-k50-s0.05 --system plain --set unseen --k 50 --size 0.05 --per-combination 20 --resume)
  log "D50 B2 (K 50, size 0.05) after $J1 from $COMMIT in $WT: $J3"
  J4=$(sbatch $BATCH --time=12:00:00 $DEP --job-name=paper1-d50-b3 $G b3 \
      $S sample --run $B/plain-k50-s0.15 --system plain --set unseen --k 50 --size 0.15 --per-combination 20 --resume \
      + $D wait --run $B --files $B/plain-k20-s0.05/unseen.npz,$B/plain-k20-s0.15/unseen.npz,$B/plain-k50-s0.05/unseen.npz --hours 6 \
      + $D b-read --run $B)
  log "D50 B3 (K 50, size 0.15) then stage B's read, after $J1, from $COMMIT in $WT: $J4"
  ;;
b-read)
  [ "$(running)" -lt 4 ] || { echo "ABORT: four D50 jobs are queued"; exit 3; }
  R=$(sbatch $BATCH --time=01:00:00 --job-name=paper1-d50-b-read $G b-read $D b-read --run $B)
  log "D50 stage B read from $COMMIT in $WT: $R"
  ;;
c-smoke)
  [ "$(running)" -lt 4 ] || { echo "ABORT: four D50 jobs are queued"; exit 3; }
  R=$(sbatch $BATCH --time=01:00:00 --job-name=paper1-d50-c-smoke $G c-smoke $D50C smoke --run $C/smoke)
  log "D50 stage C smoke from $COMMIT in $WT: $R"
  ;;
c-probe)
  [ "$(running)" -lt 4 ] || { echo "ABORT: four D50 jobs are queued"; exit 3; }
  R=$(sbatch $BATCH --time=00:40:00 --job-name=paper1-d50-c-probe $G c-probe $D50C probe --run $C/probe --probe ${C_PROBE:-1:64,1:128,1:192,0:128})
  log "D50 stage C memory probe (diagnostic, after lambda 1 at batch 256 ran out of memory on a 3060) from $COMMIT in $WT: $R"
  ;;
c)
  [ "$(running)" -eq 0 ] || { echo "ABORT: D50 jobs are already queued"; exit 3; }
  python3 -c "import json,sys; sys.exit(0 if json.load(open('$P/$C/smoke/smoke.json'))['passes'] else 1)" \
    || { echo "ABORT: stage C's smoke has not passed"; exit 3; }
  T0=$(sbatch $CTRAIN --time=${C_TRAIN_TIME:-23:00:00} --job-name=paper1-d50-c0-train $G c0-train $D50C train --run $C/train-C0 --arm C0 --resume)
  log "D50 C0 training (lambda 0) from $COMMIT in $WT: $T0"
  T1=$(sbatch $CTRAIN --time=${C_TRAIN_TIME:-23:00:00} --job-name=paper1-d50-c1-train $G c1-train $D50C train --run $C/train-C1 --arm C1 --resume)
  log "D50 C1 training (lambda 1) from $COMMIT in $WT: $T1"
  DEP="--dependency=afterok:$T0:$T1 --kill-on-invalid-dep=yes"
  S0=$(sbatch $BATCH --time=${C_SAMPLE_TIME:-12:00:00} $DEP --job-name=paper1-d50-c-check $G c-check \
      $D50C wrapper-check --run $C/wrapper-check \
      + $D50C sample --run $C/C0 --arm C0 --set unseen --resume + $D50C sample --run $C/C0 --arm C0 --set seen --resume \
      + $D50C wait --run $C --files $C/C1/unseen.npz,$C/C1/seen.npz --hours 8 \
      + $D50C read --run $C)
  log "D50 C wrapper check, C0 sampling, then stage C's read, after $T0 and $T1, from $COMMIT in $WT: $S0"
  S1=$(sbatch $BATCH --time=${C_SAMPLE_TIME:-12:00:00} $DEP --job-name=paper1-d50-c1-sample $G c1-sample \
      $D50C wait-check --run $C --hours 4 \
      + $D50C sample --run $C/C1 --arm C1 --set unseen --resume + $D50C sample --run $C/C1 --arm C1 --set seen --resume)
  log "D50 C1 sampling after the wrapper check, after $T0 and $T1, from $COMMIT in $WT: $S1"
  ;;
c-read)
  [ "$(running)" -lt 4 ] || { echo "ABORT: four D50 jobs are queued"; exit 3; }
  R=$(sbatch $BATCH --time=01:00:00 --job-name=paper1-d50-c-read $G c-read $D50C read --run $C)
  log "D50 stage C read from $COMMIT in $WT: $R"
  ;;
*) echo "usage: launch_d50.sh b | b-read | c-smoke | c-probe | c | c-read"; exit 2 ;;
esac
