#!/bin/bash
# Paper 1, P1-db (CT6f), add with look-ahead: P1-ct unchanged, then at step 18, after P1-ct's removals, for each colour the learned
# counter reads below its target on the preview the removals leave, the step-14 repair's add (a copy of that colour's median-size
# object pasted at the free allowed centre nearest the objects' mean centre), one copy at a time, each kept only if the 4-step
# look-ahead's learned counts are exactly the targets for both colours, otherwise undone (supervisor page, 2026-12-04 14:05 UTC,
# "the owner asked whether we can beat P1-ct"; bar there). Code: paper1_look_undo.py --mode b442-look-undo-both-add. Two batch jobs
# (RTX 3060) from a worktree pinned at the committed code, into paper1-p1db-screen/:
#   identity-p1ct   the same code with every step-18 add planned, tried and undone (--mode b442-look-undo-both-add-undo-all)
#                   against P1-ct's 384 rows, by file bytes and pixels; every step-14 record checked equal to B442's
#   rows            P1-db on the 384 tuning touching cases; the learned read and the blob read (a labelled extra) of B442, P1-ct
#                   and P1-db; the table. Adds tried, kept and undone by reason: rows/add-log.json; removals: rows/removal-log.json
#
#   bash launch_p1db.sh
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
CTR=$P/paper1-p1ct-screen/rows
R=paper1-p1db-screen
DB=$P/$R/rows
OUTF=$P/launch/p1db.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $B442/count-3 $B442/repairs.jsonl $CTR/count-3 $CTR/repairs.jsonl $P/paper1-p1ai-counter/counter.pt $SPLIT; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
[ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; P1-db writes a new folder only"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-db submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"

a=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R-identity $S $R \
  $X sample --run $R/identity-p1ct --mode b442-look-undo-both-add-undo-all --b442-rows $B442 $TUNE \
  + $X same-bytes --run $R/identity-p1ct-same --a $P/$R/identity-p1ct --b $CTR)
log "P1-db identity, every step-18 add undone, against P1-ct: $a ($R/identity-p1ct)"
b=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-screen $S $R \
  $X sample --run $R/rows --mode b442-look-undo-both-add --b442-rows $B442 $TUNE \
  + $F read-learned --run $R/read-learned --folders $B442,$CTR,$DB $TUNE \
  + paper1_count_read.py read --run $R/read-blob-extra --folders $B442,$CTR,$DB $TUNE \
  + $F table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
      --methods "B442=$B442;P1-ct (B442's step 14, removal at step 18 undone when the look-ahead reads either colour short)=$CTR;P1-db (P1-ct, then a copy added at step 18 for a colour read short, undone unless the look-ahead reads both colours exactly right)=$DB")
log "P1-db screen, reads and table: $b ($R/rows)"
