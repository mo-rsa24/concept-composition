#!/bin/bash
# Paper 1, P1-dc's sampling (supervisor page, entry 'P1-cz PASSES its screen'; bar there, read blind by paper1_dc_blind.py):
# P1-cz's single try (paper1_halved_look_undo.py --late-weight 0.5, P1-ct's mode b442-look-undo-both with the halved late pass;
# code of commit 6db97342) on the 626 evaluation touching cases with the seeds P1-cu used for P1-ct's 626 single try
# (launch_p1cu.sh, commit 927d718b: the same --split/--set/--side flags, one count per job, so the same case seeds).
# Batch partition (RTX 3060), from a worktree pinned at the committed code, at most three jobs running, into paper1-p1dc-626/:
#   identity-c<k>   the same driver at weight 1 on count k against P1-ct's 626 rows (paper1-p1cu-626/rows) by file bytes and pixels
#                   (identity-c<k>-same/same-bytes.json), every step-14 record checked equal to B442's (paper1-p1af-centre-repair-c<k>/
#                   rows, as P1-cz's screen identity did); three jobs, one per count
#   rows-c<k>       P1-cz on count k; each starts only after its count's identity passed (afterok)
#   rows            count-<k> links to rows-c<k>/count-<k>, so the reads see one folder
#   read            after all three: the learned read and the blob read (a labelled extra) of P1-ct and P1-cz, the table
#   quality         after the read: investigation/p1dc_measure.py quality and classifier (ghosts, colour, KID with intervals, the
#                   guarded classifier) for P1-ct and P1-cz on the 626
# P1-cz's step-14 plans may differ from B442's (the step-14 look-ahead reaches steps 16 and 17); on the 384 they equalled P1-cm
# halved's. No P1-cm halved run exists on the 626, so that check is not repeated here.
#
#   bash launch_p1dc.sh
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
X=paper1_halved_look_undo.py
CT=$P/paper1-p1cu-626/rows
R=paper1-p1dc-626
CZ=$P/$R/rows
OUTF=$P/launch/p1dc.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $CT/count-1/$(ls $CT/count-1 | head -1) $CT/count-2 $CT/count-3 $P/paper1-p1ai-counter/counter.pt $SPLIT \
         $P/paper1-p1af-centre-repair-c1/rows/repairs.jsonl $P/paper1-p1af-centre-repair-c2/rows/repairs.jsonl \
         $P/paper1-p1af-centre-repair-c3/rows/repairs.jsonl; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
[ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; P1-dc writes a new folder only"; exit 3; }
mkdir -p $P/launch $P/logs $CZ
for k in 1 2 3; do ln -s $P/$R/rows-c$k/count-$k $CZ/count-$k; done
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-dc submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"

after=""
for k in 1 2 3; do
  a=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R-identity-c$k $S $R \
    $X --late-weight 1 sample --run $R/identity-c$k --mode b442-look-undo-both --b442-rows $P/paper1-p1af-centre-repair-c$k/rows \
      $EVAL --counts $k \
    + paper1_look_undo.py same-bytes --run $R/identity-c$k-same --a $P/$R/identity-c$k --b $CT --counts $k)
  log "P1-dc identity count $k, weight 1, against P1-ct's 626 rows: $a ($R/identity-c$k)"
  b=$(sbatch --parsable $BATCH --time=01:30:00 --dependency=afterok:$a --job-name=$R-rows-c$k $S $R \
    $X --late-weight 0.5 sample --run $R/rows-c$k --mode b442-look-undo-both $EVAL --counts $k)
  log "P1-dc P1-cz count $k after $a: $b ($R/rows-c$k)"
  after="$after:$b"
done
c=$(sbatch --parsable $BATCH --time=01:00:00 --dependency=afterok$after --job-name=$R-read $S $R \
  $F read-learned --run $R/read-learned --folders $CT,$CZ $EVAL --counts 1,2,3 \
  + paper1_count_read.py read --run $R/read-blob-extra --folders $CT,$CZ $EVAL --counts 1,2,3 \
  + $F table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
      --methods "P1-ct single try (626)=$CT;P1-cz single try (626, P1-ct with the second application at 0.5 on steps 16-31)=$CZ")
log "P1-dc reads and table after$after: $c ($R/read-learned, $R/table)"
d=$(sbatch --parsable $BATCH --time=03:00:00 --dependency=afterok:$c --job-name=$R-quality $S $R \
  investigation/p1dc_measure.py quality --run $R/quality \
  + investigation/p1dc_measure.py classifier --run $R/quality)
log "P1-dc quality reads and guarded classifier after $c: $d ($R/quality)"
