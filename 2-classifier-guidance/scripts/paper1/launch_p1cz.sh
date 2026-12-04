#!/bin/bash
# Paper 1, P1-cz (QI15; supervisor page, 2026-12-04 14:05 UTC, entry 'the owner asked whether we can beat P1-ct'; bar there):
# P1-ct's sampler (paper1_look_undo.py --mode b442-look-undo-both) with P1-cm's halved late pass (the second application of the
# correction at 0.5 on steps 16 to 31, everywhere the sampler evaluates the denoiser). Code: paper1_halved_look_undo.py,
# investigation/p1cz_measure.py. Batch partition (RTX 3060), from a worktree pinned at the committed code, into paper1-p1cz-screen/:
#   job 1  identity-ct     the same code at weight 1 against P1-ct's 384 screen rows, by file bytes and pixels; every step-14
#                          record checked equal to B442's (as P1-ct's own run checked)
#   job 2  rows            P1-cz on the 384 tuning touching cases; the learned read and the blob read (a labelled extra) of B442,
#                          P1-cm halved, P1-ct and P1-cz; the table; then P1-cz's step-14 records checked equal to P1-cm halved's
#   job 3  quality         (after job 2) ghosts, colour, KID with intervals for all four sets, then the guarded classifier
#
#   bash launch_p1cz.sh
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
X=paper1_halved_look_undo.py
B442=$P/paper1-p1ah-screen-b442/rows
CMH=$P/paper1-p1cm-screen/rows-halved
CT=$P/paper1-p1ct-screen/rows
R=paper1-p1cz-screen
CZ=$P/$R/rows
OUTF=$P/launch/p1cz.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $B442/count-3 $B442/repairs.jsonl $CMH/count-3 $CMH/repairs.jsonl $CT/count-3 $CT/repairs.jsonl \
         $P/paper1-p1ai-counter/counter.pt $SPLIT; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
[ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; P1-cz writes a new folder only"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-cz submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"

a=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R-identity $S $R \
  $X --late-weight 1 sample --run $R/identity-ct --mode b442-look-undo-both --b442-rows $B442 $TUNE \
  + paper1_look_undo.py same-bytes --run $R/identity-ct-same --a $P/$R/identity-ct --b $CT)
log "P1-cz identity, weight 1, against P1-ct's screen rows: $a ($R/identity-ct)"
b=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-screen $S $R \
  $X --late-weight 0.5 sample --run $R/rows --mode b442-look-undo-both $TUNE \
  + $F read-learned --run $R/read-learned --folders $B442,$CMH,$CT,$CZ $TUNE \
  + paper1_count_read.py read --run $R/read-blob-extra --folders $B442,$CMH,$CT,$CZ $TUNE \
  + $F table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
      --methods "B442=$B442;P1-cm halved (B442, second application at 0.5 on steps 16-31)=$CMH;P1-ct (B442's step 14, removal at step 18 undone when the look-ahead reads either colour short)=$CT;P1-cz (P1-ct with the second application at 0.5 on steps 16-31)=$CZ" \
  + $X step14-check --a $CZ --b $CMH --run $R/step14-check)
log "P1-cz screen, reads, table and step-14 check against P1-cm halved: $b ($R/rows)"
c=$(sbatch --parsable $BATCH --dependency=afterok:$b --time=03:00:00 --job-name=$R-quality $S $R/quality \
  investigation/p1cz_measure.py quality --run $R/quality \
  + investigation/p1cz_measure.py classifier --run $R/quality)
log "P1-cz quality reads and guarded classifier after $b: $c ($R/quality)"
