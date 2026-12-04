#!/bin/bash
# Paper 1, P1-cs (CT6d revision 1): P1-cn with a removal kept only if the look-ahead reads both colours at least at the target
# (supervisor page, 2026-12-04 07:17 UTC, "P1-cn diagnosis and its one revision, P1-cs"; bar there). Code: paper1_look_undo.py
# --mode look-undo-both. Two batch jobs (RTX 3060) from a worktree pinned at the committed code, into paper1-p1cs-screen/:
#   identity-p1cn   this code with the removed-colour check (--mode look-undo) against P1-cn's 384 rows, by file bytes and pixels
#   rows            P1-cs on the 384 tuning touching cases; the learned read and the blob read (a labelled extra) of B442, P1-bs,
#                   P1-cn and P1-cs; the table. Removals tried, kept and undone by reason: rows/removal-log.json
#
#   bash launch_p1cs.sh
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
CNR=$P/paper1-p1cn-screen/rows
R=paper1-p1cs-screen
CS=$P/$R/rows
OUTF=$P/launch/p1cs.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $B442/count-3 $BSR/count-3 $CNR/count-3 $P/paper1-p1ai-counter/counter.pt $SPLIT; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
[ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; P1-cs writes a new folder only"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-cs submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"

a=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R-identity $S $R \
  $X sample --run $R/identity-p1cn --mode look-undo $TUNE \
  + $X same-bytes --run $R/identity-p1cn-same --a $P/$R/identity-p1cn --b $CNR)
log "P1-cs identity, removed-colour check against P1-cn: $a ($R/identity-p1cn)"
b=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-screen $S $R \
  $X sample --run $R/rows --mode look-undo-both $TUNE \
  + $F read-learned --run $R/read-learned --folders $B442,$BSR,$CNR,$CS $TUNE \
  + paper1_count_read.py read --run $R/read-blob-extra --folders $B442,$BSR,$CNR,$CS $TUNE \
  + $F table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
      --methods "B442=$B442;P1-bs (removal at step 18)=$BSR;P1-cn (removal undone when the look-ahead reads that colour short)=$CNR;P1-cs (removal undone when the look-ahead reads either colour short)=$CS")
log "P1-cs screen, reads and table: $b ($R/rows)"
