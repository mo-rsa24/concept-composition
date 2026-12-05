#!/bin/bash
# Paper 1, P1-dk (supervisor page, 2026-12-05 07:14 UTC, entry 'P1-dj (autoguidance on steps 16 to 31) FAILS ... revision 2,
# P1-dk, registered'; bar unchanged): P1-dj with one change, P1-di placement a at w 1.5 applied only on sampler steps 23 to 31
# (paper1_autoguide_look_undo.py --guide-steps 23-31; P1-dj's step rule, in its docstring). Batch partition (RTX 3060), from a
# worktree pinned at the committed code, into paper1-p1dk-screen/. Run this file from inside that worktree.
#
#   bash launch_p1dk.sh screen    three jobs:
#        1. identity: the empty window (--guide-steps none, w 1.5) on the 384 tuning touching cases; must equal P1-cz's screen
#           rows byte for byte (paper1_look_undo.py same-bytes, non-zero exit on any difference)
#        2. P1-dk: placement a, w 1.5, steps 23 to 31 on the 384 (rows-a-w1.5-s23-31)
#        3. after 1 and 2 both exit 0: the learned read, the blob read (extra) and the table of P1-cz's rows, P1-dk's rows and P1-dj's
#           rows (reference, steps 16 to 31 guided), then the quality reads (ghosts, colour, KID with intervals) and the guarded
#           classifier (investigation/p1dk_measure.py), all three sets read in this one job
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
TUNE="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 128"
BATCH="--no-requeue --partition=batch --exclude=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
X=paper1_autoguide_look_undo.py
I=paper1_improved_sampler.py
CZ=$P/paper1-p1cz-screen/rows
DJ=$P/paper1-p1dj-screen/rows-a-w1.5-s16-31
R=paper1-p1dk-screen
OUTF=$P/launch/p1dk.submitted.txt
LU="--mode b442-look-undo-both"
STAGE=${1:?screen}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $CZ/count-3 $CZ/summary.json $DJ/count-3 $P/paper1-p1ai-counter/counter.pt $SPLIT \
         $P/paper1-p1di-guide-{red,blue,empty}/network-snapshot-0000250-0.100.pkl; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
CODE=$(git -C "$WT" rev-parse --short HEAD)

case "$STAGE" in
screen)
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; P1-dk writes a new folder only"; exit 3; }
  ROWS=$R/rows-a-w1.5-s23-31
  a=$(sbatch --parsable $BATCH --time=02:30:00 --job-name=$R-identity $S $R \
    $X --placement a --guide-weight 1.5 --guide-steps none --late-weight 0.5 sample --run $R/identity-none $LU $TUNE \
    + paper1_look_undo.py same-bytes --run $R/identity-none-same --a $P/$R/identity-none --b $CZ)
  log "P1-dk identity, empty window, placement a, w 1.5, against P1-cz's screen rows, from $CODE in $WT: $a ($R/identity-none)"
  b=$(sbatch --parsable $BATCH --time=02:30:00 --job-name=$R-rows $S $R \
    $X --placement a --guide-weight 1.5 --guide-steps 23-31 --late-weight 0.5 sample --run $ROWS $LU $TUNE)
  log "P1-dk screen, placement a, w 1.5, steps 23-31, from $CODE in $WT: $b ($ROWS)"
  SETS="p1cz_screen=paper1-p1cz-screen/rows,p1dk=$ROWS,p1dj_reference=paper1-p1dj-screen/rows-a-w1.5-s16-31"
  c=$(sbatch --parsable $BATCH --dependency=afterok:$a:$b --time=03:30:00 --job-name=$R-read $S $R \
    $I read-learned --run $R/read-learned --folders $CZ,$P/$ROWS,$DJ $TUNE \
    + paper1_count_read.py read --run $R/read-blob --folders $CZ,$P/$ROWS,$DJ $TUNE \
    + $I table --run $R/table --blob-read $P/$R/read-blob/count-read.json --learned-read $P/$R/read-learned/count-read.json \
        --methods "P1-cz=$CZ;P1-dk (placement a, w 1.5, steps 23-31)=$P/$ROWS;P1-dj reference (placement a, w 1.5, steps 16-31)=$DJ" \
    + investigation/p1dk_measure.py quality --run $R/quality --sets $SETS \
    + investigation/p1dk_measure.py classifier --run $R/quality --sets $SETS)
  log "P1-dk screen reads after $a and $b: learned, blob, table, quality, guarded classifier: $c ($R/quality)"
  ;;
*) echo "usage: bash launch_p1dk.sh screen"; exit 2 ;;
esac
