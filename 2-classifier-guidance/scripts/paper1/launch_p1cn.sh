#!/bin/bash
# Paper 1, P1-cn (CT6d): remove, look ahead, undo (supervisor page, 2026-12-04 06:52 UTC, "three new angles on the closed count
# ideas"; rule and bar there). Code: paper1_look_undo.py. Three batch jobs (RTX 3060) from a worktree pinned at the committed code
# (run this file from inside that worktree), all into paper1-p1cn-screen/:
#   identity-force-keep   every removal kept whatever the look-ahead reads, against P1-bs's 384 rows by file bytes and pixels
#   identity-off          removal disabled (B442's planner at step 14 through the same sampler loop), against B442's 384 rows
#   rows                  P1-cn on the 384 tuning touching cases; then the learned read and the blob read (a labelled extra) of
#                         B442, P1-bs and P1-cn, and the table (counts right, contact, mostly purple, per count, failures,
#                         evaluations per picture); removals made and undone are in rows/removal-log.json, seconds in
#                         rows/summary.json
#
#   bash launch_p1cn.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
TUNE="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 128"
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141,mscluster135 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
F=paper1_improved_sampler.py
X=paper1_look_undo.py
B442=$P/paper1-p1ah-screen-b442/rows
BSR=$P/paper1-p1bs-screen/rows
R=paper1-p1cn-screen
CN=$P/$R/rows
OUTF=$P/launch/p1cn.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $B442/count-3 $BSR/count-3 $P/paper1-p1ai-counter/counter.pt $SPLIT; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
[ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; P1-cn writes a new folder only"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-cn submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"

a=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R-keep $S $R \
  $X sample --run $R/identity-force-keep --mode force-keep $TUNE \
  + $X same-bytes --run $R/identity-force-keep-same --a $P/$R/identity-force-keep --b $BSR)
log "P1-cn identity, force-keep against P1-bs: $a ($R/identity-force-keep)"
b=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R-off $S $R \
  $X sample --run $R/identity-off --mode off $TUNE \
  + $X same-bytes --run $R/identity-off-same --a $P/$R/identity-off --b $B442)
log "P1-cn identity, removal off against B442: $b ($R/identity-off)"
c=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-screen $S $R \
  $X sample --run $R/rows --mode look-undo $TUNE \
  + $F read-learned --run $R/read-learned --folders $B442,$BSR,$CN $TUNE \
  + paper1_count_read.py read --run $R/read-blob-extra --folders $B442,$BSR,$CN $TUNE \
  + $F table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
      --methods "B442=$B442;P1-bs (removal at step 18)=$BSR;P1-cn (removal at step 18, undone when the look-ahead reads that colour short)=$CN")
log "P1-cn screen, reads and table: $c ($R/rows)"
