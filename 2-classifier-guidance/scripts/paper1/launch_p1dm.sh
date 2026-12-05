#!/bin/bash
# Paper 1, P1-dm (supervisor page, 2026-12-05 07:40 UTC, entry 'P1-dk PASSES its screen ... P1-dm registered (blind round, bar fixed
# now)'): P1-dk's single try (paper1_autoguide_look_undo.py --placement a --guide-weight 1.5 --guide-steps 23-31 --late-weight 0.5,
# code of commit 249b5859, unchanged here) on the 626 evaluation touching cases with the seeds and batch layout P1-dc used for
# P1-cz's 626 (launch_p1dc.sh, commit 33432df7: the same --split/--set/--side flags, one count per job, batches of 128), against
# P1-cz's 626 rows (paper1-p1dc-626/rows). Batch partition (RTX 3060), from a worktree pinned at the committed code, at most three
# jobs at once, into paper1-p1dm-626/. Run this file from inside that worktree.
#
#   bash launch_p1dm.sh sample    three jobs, one per count k, each in order (a failure stops the job):
#        identity-c<k>        the empty window (--guide-steps none, w 1.5) on the first 128 cases of count k (--limit 128: one batch
#                             of 128, P1-cz's own first batch); identity-c<k>-same: must equal P1-cz's 626 rows byte for byte
#                             (paper1_look_undo.py same-bytes, non-zero exit on any difference)
#        rows-c<k>            P1-dk on all of count k's cases (134, 236, 256), placement a, w 1.5, steps 23 to 31
#        rows                 count-<k> links to rows-c<k>/count-<k>, so the reads see one folder
#   bash launch_p1dm.sh read      one job, after all three sample jobs exited 0 (submitted by hand then, so at most three jobs are
#                                 ever queued): the learned read, the blob read (extra) and the table of P1-cz's and P1-dk's 626,
#                                 then investigation/p1dm_measure.py quality (counts and contact, ghosts, isolated colour, all-pixel
#                                 colour, KID with qi_measure.kid_pair and its bootstrap interval) and classifier (the guarded
#                                 classifier), both sets read in this one job
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
EVAL="--split $SPLIT --set evaluation --side touching"
BATCH="--no-requeue --partition=batch --exclude=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
X=paper1_autoguide_look_undo.py
I=paper1_improved_sampler.py
CZ=$P/paper1-p1dc-626/rows
R=paper1-p1dm-626
DK=$P/$R/rows
OUTF=$P/launch/p1dm.submitted.txt
LU="--mode b442-look-undo-both"
STAGE=${1:?sample or read}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $CZ/count-1 $CZ/count-2 $CZ/count-3 $P/paper1-p1dc-626/rows-c3/summary.json $P/paper1-p1ai-counter/counter.pt $SPLIT \
         $P/paper1-p1di-guide-{red,blue,empty}/network-snapshot-0000250-0.100.pkl; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
CODE=$(git -C "$WT" rev-parse --short HEAD)

case "$STAGE" in
sample)
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; P1-dm writes a new folder only"; exit 3; }
  mkdir -p $DK
  for k in 1 2 3; do ln -s $P/$R/rows-c$k/count-$k $DK/count-$k; done
  for k in 1 2 3; do
    a=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R-c$k $S $R \
      $X --placement a --guide-weight 1.5 --guide-steps none --late-weight 0.5 sample --run $R/identity-c$k $LU $EVAL --counts $k \
        --limit 128 \
      + paper1_look_undo.py same-bytes --run $R/identity-c$k-same --a $P/$R/identity-c$k --b $CZ --counts $k \
      + $X --placement a --guide-weight 1.5 --guide-steps 23-31 --late-weight 0.5 sample --run $R/rows-c$k $LU $EVAL --counts $k)
    log "P1-dm count $k: identity (empty window, first 128 cases, against P1-cz's 626 rows) then P1-dk (a, w 1.5, steps 23-31), from $CODE in $WT: $a ($R/identity-c$k, $R/rows-c$k)"
  done
  ;;
read)
  for k in 1 2 3; do
    [ -e $P/$R/identity-c$k-same/same-bytes.json ] && [ -e $P/$R/rows-c$k/summary.json ] \
      || { echo "ABORT: count $k's identity or rows not finished"; exit 3; }
  done
  SETS="P1-cz single try (626)=$CZ;P1-dk single try (626, placement a, w 1.5, steps 23-31)=$DK"
  c=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R-read $S $R \
    $I read-learned --run $R/read-learned --folders $CZ,$DK $EVAL --counts 1,2,3 \
    + paper1_count_read.py read --run $R/read-blob-extra --folders $CZ,$DK $EVAL --counts 1,2,3 \
    + $I table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
        --methods "$SETS" \
    + investigation/p1dm_measure.py quality --run $R/quality \
    + investigation/p1dm_measure.py classifier --run $R/quality)
  log "P1-dm reads on the 626 (learned, blob extra, table, quality with KID, guarded classifier), from $CODE in $WT: $c ($R/quality)"
  ;;
*) echo "usage: bash launch_p1dm.sh sample|read"; exit 2 ;;
esac
