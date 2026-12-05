#!/bin/bash
# Paper 1, P1-dg: a measurement with no bar separating two readings of why P1-df's discriminator gate failed (supervisor page,
# 2026-12-05 02:08 UTC, the entry 'CT9 closes'). Every choice is in paper1_p1dg.py's docstring, committed before any number.
# Every job runs on the batch partition (RTX 3060, 12 GB) from the worktree this file sits in, pinned at a pushed commit.
#
#   bash launch_p1dg.sh debug     one short job into paper1-p1dg-debug/: the trainer on P1-df's data with P1-df setting 1's hinge and
#                                 R1 for 50 updates (its first block must read d_loss 2.22969, P1-df's), each finals arm for 20
#                                 updates, and the KID pairs with 20 bootstrap replicates
#   bash launch_p1dg.sh main      two jobs: paper1-p1dg-measure/ (items 1, 2 and 4: the four finals arms, then the KID floor) and
#                                 paper1-p1dg-guess-bce/ (item 3)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
BATCH="--no-requeue --partition=batch --exclude=mscluster135,mscluster171,mscluster121,mscluster141 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
G=paper1_p1dg.py
OUTF=$P/launch/p1dg.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $P/paper1-methodA-joint4-w192-u48k-centre/interaction.pt $P/paper1-methodA-joint4-w192-u48k-centre/train.json \
         $P/paper1-p1cj-states/c1/count-1/060000.png $P/paper1-p1cj-states/c3/count-3/061023.png; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-dg ${1:-} submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"

case "${1:-}" in
debug)
D=paper1-p1dg-debug
[ -e $P/$D ] && { echo "ABORT: $P/$D exists"; exit 3; }
j=$(sbatch --parsable $BATCH --time=01:00:00 --job-name=$D $S $D \
  $G guess --run $D/guess-hinge --loss hinge --r1 1.0 --updates 50 --eval-every 50 --block-every 50 \
  + $G finals --run $D/finals --updates 20 --eval-every 10 --block-every 10 \
  + $G kid --run $D/kid --boot 20)
log "debug: $j ($D)"
  ;;
main)
M=paper1-p1dg-measure
B=paper1-p1dg-guess-bce
[ -e $P/$M ] && { echo "ABORT: $P/$M exists"; exit 3; }
[ -e $P/$B ] && { echo "ABORT: $P/$B exists"; exit 3; }
j=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$M $S $M $G finals --run $M/finals + $G kid --run $M/kid)
log "items 1, 2 and 4: $j ($M)"
j=$(sbatch --parsable $BATCH --time=05:00:00 --job-name=$B $S $B $G guess --run $B)
log "item 3: $j ($B)"
  ;;
*) echo "usage: bash launch_p1dg.sh debug | main"; exit 2 ;;
esac
