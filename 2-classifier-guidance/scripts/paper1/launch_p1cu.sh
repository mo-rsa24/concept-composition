#!/bin/bash
# Paper 1, P1-cu: P1-ct's single try (paper1_look_undo.py --mode b442-look-undo-both, the code of commit c2a4ffff) on the 626
# evaluation touching cases with the seeds B442's 626 single try used (supervisor page, entry 'P1-cu registered'; bar there, read
# blind by paper1_cu_blind.py). B442's 626 single try: paper1-p1bt-learned-pick-626/b442-626, whose count-<k> link to
# paper1-p1af-centre-repair-c<k>/rows/count-<k> (paper1_layout_repair.py, one count per run, the evaluation split's touching seeds;
# paper1_best_sampler.py was identity-checked against those folders). Batch jobs (RTX 3060), at most three running, into
# paper1-p1cu-626/:
#   identity-c<k>   mode b442-undo-all (every step-18 removal planned, tried, then undone) on count k, against B442's count-k
#                   pictures by file bytes and pixels (identity-c<k>-same/same-bytes.json); three jobs, one per count
#   rows-c<k>       P1-ct on count k; each starts only after its count's identity passed (afterok)
#   rows            count-<k> links to rows-c<k>/count-<k>, so the reads see one folder
#   read            after all three: the learned read and the blob read (a labelled extra) of B442's single try and P1-ct, the table
#
#   bash launch_p1cu.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
EVAL="--split $SPLIT --set evaluation --side touching"
BATCH="--no-requeue --kill-on-invalid-dep=yes --partition=batch --exclude=mscluster171,mscluster121,mscluster141,mscluster135 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
F=paper1_improved_sampler.py
X=paper1_look_undo.py
B6=$P/paper1-p1bt-learned-pick-626/b442-626
R=paper1-p1cu-626
CT=$P/$R/rows
OUTF=$P/launch/p1cu.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $B6/count-1/020002.png $B6/count-2 $B6/count-3 $P/paper1-p1ai-counter/counter.pt $SPLIT; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
[ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; P1-cu writes a new folder only"; exit 3; }
mkdir -p $P/launch $P/logs $CT
for k in 1 2 3; do ln -s $P/$R/rows-c$k/count-$k $CT/count-$k; done
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-cu submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"

after=""
for k in 1 2 3; do
  a=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R-identity-c$k $S $R \
    $X sample --run $R/identity-c$k --mode b442-undo-all $EVAL --counts $k \
    + $X same-bytes --run $R/identity-c$k-same --a $P/$R/identity-c$k --b $B6 --counts $k)
  log "P1-cu identity count $k, every step-18 removal undone, against B442's 626: $a ($R/identity-c$k)"
  b=$(sbatch --parsable $BATCH --time=01:30:00 --dependency=afterok:$a --job-name=$R-rows-c$k $S $R \
    $X sample --run $R/rows-c$k --mode b442-look-undo-both $EVAL --counts $k)
  log "P1-cu P1-ct count $k after $a: $b ($R/rows-c$k)"
  after="$after:$b"
done
c=$(sbatch --parsable $BATCH --time=01:00:00 --dependency=afterok$after --job-name=$R-read $S $R \
  $F read-learned --run $R/read-learned --folders $B6,$CT $EVAL --counts 1,2,3 \
  + paper1_count_read.py read --run $R/read-blob-extra --folders $B6,$CT $EVAL --counts 1,2,3 \
  + $F table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
      --methods "B442 single try (626)=$B6;P1-ct single try (626)=$CT")
log "P1-cu reads and table after$after: $c ($R/read-learned, $R/table)"
