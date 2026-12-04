#!/bin/bash
# Paper 1, CT9 revision 1: P1-df, registered on the supervisor page, 2026-12-04 21:04 UTC (the entry 'CT9: P1-ci, the adversarial
# fine-tune, FAILS'; bar and prediction there). Part (a), the discriminator gate, is paper1_p1df_gate.py; its rule is in that file's
# docstring and constants. Part (b), the fine-tune, is built only if the gate passes.
# Every job runs on the batch partition (RTX 3060, 12 GB) from the worktree this file sits in, which must be pinned at a pushed commit.
#
#   bash launch_p1df.sh debug     one short batch job into paper1-p1df-debug/: setting 1 for 20 updates, held-out readings at
#                                 0, 10 and 20; checks the code runs on the card (not part of the gate)
#   bash launch_p1df.sh gate      one batch job into paper1-p1df-gate/: the gate rule (setting 1, then setting 2 only if setting 1
#                                 misses), gate.json at the end
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
BATCH="--no-requeue --partition=batch --exclude=mscluster135,mscluster171,mscluster121,mscluster141 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
G=paper1_p1df_gate.py
OUTF=$P/launch/p1df.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $P/paper1-methodA-joint4-w192-u48k-centre/interaction.pt $P/paper1-methodA-joint4-w192-u48k-centre/centre-head.pt \
         $P/paper1-methodA-joint4-w192-u48k-centre/train.json; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-df ${1:-} submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"

case "${1:-}" in
debug)
D=paper1-p1df-debug
[ -e $P/$D ] && { echo "ABORT: $P/$D exists"; exit 3; }
j=$(sbatch --parsable $BATCH --time=01:00:00 --job-name=$D $S $D \
  $G train --run $D/s1 --disc-lr 2e-3 --r1 1.0 --updates 20 --eval-every 10 --no-wandb)
log "debug: $j ($D)"
  ;;
gate)
R=paper1-p1df-gate
[ -e $P/$R/gate.json ] && { echo "ABORT: $P/$R/gate.json exists"; exit 3; }
j=$(sbatch --parsable $BATCH --time=08:00:00 --job-name=$R $S $R $G gate --run $R)
log "gate: $j ($R)"
  ;;
*) echo "usage: bash launch_p1df.sh debug | gate"; exit 2 ;;
esac
