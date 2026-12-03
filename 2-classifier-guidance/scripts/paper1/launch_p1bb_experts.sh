#!/bin/bash
# Paper 1, stage 1 of the staged big run (P1-bb, supervisor page 2026-12-03 06:17 UTC): train the red, blue and empty-scene experts
# at edm2-img64-s and queue the read that judges them. Run once, from the cluster host, out of a worktree pinned at the commit that
# added this file (jobs run the code beside it):
#
#   bash launch_p1bb_experts.sh
#
# What it starts (p1bb_expert.sbatch trains one expert and resumes from its newest saved state):
#   red    mscluster106 card 0, inside the owner's held job 98040 (ends 2026-12-04 12:46:49 UTC), stopping cleanly 45 minutes before
#          the hold ends if not finished. A bigbatch continuation job, held back with --begin until just after the hold ends,
#          resumes it if needed; the node-106 process releases it (start time now) the moment it returns, finished or not.
#   blue   the same on card 1.
#   empty  a bigbatch job (21-hour clean stop), then a continuation job after it (afterany) that resumes it if needed.
#   read   a batch-partition job after all three continuation jobs succeed (afterok): the bigger experts' lone pictures at the 626
#          touching evaluation seeds, then the count read of the current and the bigger experts together
#          (paper1_p1bb_expert_read.py; bar 470 of 626 against 411).
# A continuation job exits 1 if its expert is still unfinished when it returns, so afterok never passes a half-trained expert.
# Job ids and final checkpoint paths go to /datasets/mmolefe/poe_repair_min/paper1/launch/p1bb-experts.txt as soon as submitted.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
LAUNCH=$P/launch/p1bb-experts.txt
HOLD=98040
HOLD_END=2026-12-04T12:46:49
BEGIN=2026-12-04T12:50:00          # continuation jobs for the node-106 runs wait until the hold has ended, unless released earlier
EXCLUDE=$(cat "$HERE/bigbatch-exclude.txt")
SB="$HERE/p1bb_expert.sbatch"
[ -e "$LAUNCH" ] && { echo "REFUSED: $LAUNCH exists; P1-bb was launched already"; exit 3; }
[ -z "$(git -C "$WT" status --porcelain --untracked-files=no)" ] || { echo "REFUSED: $WT has uncommitted tracked changes"; exit 3; }
CODE=$(git -C "$WT" rev-parse --short HEAD)
mkdir -p "$P/logs" "$P/launch"

clean_sbatch() {   # sbatch without any SLURM_ variable of the calling shell
  env $(env | sed -n 's/^\(SLURM_[A-Z_0-9]*\)=.*/-u \1/p') sbatch --parsable "$@"
}

RC=$(clean_sbatch --partition=bigbatch --no-requeue --time=22:00:00 --exclude="$EXCLUDE" --begin=$BEGIN \
  --job-name=paper1-p1bb-expert-red-cont --export=ALL,REPO=$WT,MUST_FINISH=1 "$SB" red) || { echo "sbatch red continuation failed"; exit 1; }
BC=$(clean_sbatch --partition=bigbatch --no-requeue --time=22:00:00 --exclude="$EXCLUDE" --begin=$BEGIN \
  --job-name=paper1-p1bb-expert-blue-cont --export=ALL,REPO=$WT,MUST_FINISH=1 "$SB" blue) || { echo "sbatch blue continuation failed"; exit 1; }
E1=$(clean_sbatch --partition=bigbatch --no-requeue --time=22:00:00 --exclude="$EXCLUDE" \
  --job-name=paper1-p1bb-expert-empty --export=ALL,REPO=$WT,MUST_FINISH=0 "$SB" empty) || { echo "sbatch empty failed"; exit 1; }
E2=$(clean_sbatch --partition=bigbatch --no-requeue --time=22:00:00 --exclude="$EXCLUDE" --dependency=afterany:$E1 \
  --job-name=paper1-p1bb-expert-empty-cont --export=ALL,REPO=$WT,MUST_FINISH=1 "$SB" empty) || { echo "sbatch empty continuation failed"; exit 1; }
R=paper1-p1bb-read
RD=$(REPO=$WT clean_sbatch --partition=batch --no-requeue --exclude=mscluster171,mscluster121 --time=02:00:00 \
  --dependency=afterok:$RC:$BC:$E2 --export=ALL,FREE_MIN_MIB=9000 --job-name=$R "$HERE/paper1_gpu.sbatch" $R \
  paper1_p1bb_expert_read.py draw --run $R --colour red + paper1_p1bb_expert_read.py draw --run $R --colour blue \
  + paper1_p1bb_expert_read.py both --run $R) || { echo "sbatch read failed"; exit 1; }

NOW=$(date +%s)
STOP_106=$(( $(date -d "${HOLD_END}Z" +%s) - NOW - 2700 ))   # clean stop 45 minutes before the hold ends
cat > "$LAUNCH" <<EOF
# Paper 1, P1-bb (stage 1 of the staged big run): bigger experts, edm2-img64-s. Written $(date -u +%FT%TZ) by
# 2-classifier-guidance/scripts/paper1/launch_p1bb_experts.sh at code $CODE (worktree $WT).
#
# Stage 2 depends on the three FINAL jobs below with: --dependency=afterok:$RC:$BC:$E2
# Each final job exits 0 only if its expert's final snapshot exists.
#
# expert  where it trains first                                   final job (depend on this)   final checkpoint (0.100 averaged weights)
red      mscluster106 card 0, inside held job $HOLD (srun step)    $RC (bigbatch, begins $BEGIN or when released)   $P/paper1-p1bb-expert-red/network-snapshot-0002000-0.100.pkl
blue     mscluster106 card 1, inside held job $HOLD (srun step)    $BC (bigbatch, begins $BEGIN or when released)   $P/paper1-p1bb-expert-blue/network-snapshot-0002000-0.100.pkl
empty    bigbatch job $E1                                          $E2 (bigbatch, afterany:$E1)   $P/paper1-p1bb-expert-empty/network-snapshot-0002000-0.100.pkl
#
# The judging read: batch job $RD (afterok:$RC:$BC:$E2), run $R, output $P/$R/count-read.json (bar: both right on at least 470 of 626).
# Logs: $P/logs/paper1-p1bb-expert-red-106.log, ...-blue-106.log, and $P/logs/<job name>-<job id>.log for the Slurm jobs.
JOBS red_final=$RC blue_final=$BC empty_first=$E1 empty_final=$E2 read=$RD
EOF
echo "wrote $LAUNCH"; cat "$LAUNCH"

# The node-106 runs, as srun steps of the hold so they outlive this shell.
for spec in "red 0 $RC" "blue 1 $BC"; do
  set -- $spec
  LOG=$P/logs/paper1-p1bb-expert-$1-106.log
  CARD=$2 STOP_AFTER=$STOP_106 REPO=$WT MUST_FINISH=0 RELEASE_JOB=$3 \
    nohup setsid srun --jobid=$HOLD --overlap --ntasks=1 bash "$SB" "$1" > "$LOG" 2>&1 < /dev/null &
  echo "started $1 on mscluster106 card $2 (stop after ${STOP_106}s), log $LOG"
done
