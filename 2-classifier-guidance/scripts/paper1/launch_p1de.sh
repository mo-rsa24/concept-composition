#!/bin/bash
# Paper 1, P1-de (supervisor page, 2026-12-04 15:56 UTC, entry 'the owner chose P1-cz as the paper's method; P1-de registered to
# recover its contact, before any build'; bar there): P1-cz's sampler with the second application of the correction at 1.0 inside
# P1-cm's contact band and 0.5 outside it on steps 16 to 31, everywhere the sampler evaluates the denoiser. Code:
# paper1_band_look_undo.py, investigation/p1de_measure.py. Batch partition (RTX 3060), from a worktree pinned at the committed code,
# into paper1-p1de-screen/:
#   job 1  identity-cz     the same code at band weight 0.5 against P1-cz's 384 screen rows, by file bytes and pixels
#   job 2  rows            P1-de on the 384 tuning touching cases (band area per step in rows/mask_area.json); the learned read and
#                          the blob read (a labelled extra) of B442, P1-ct, P1-cz and P1-de; the table
#   job 3  quality         (after job 2) ghosts, colour, KID with intervals for all four sets, the band area copied in, then the
#                          guarded classifier
#
#   bash launch_p1de.sh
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
X=paper1_band_look_undo.py
B442=$P/paper1-p1ah-screen-b442/rows
CT=$P/paper1-p1ct-screen/rows
CZ=$P/paper1-p1cz-screen/rows
R=paper1-p1de-screen
DE=$P/$R/rows
OUTF=$P/launch/p1de.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $B442/count-3 $CT/count-3 $CZ/count-3 $CZ/repairs.jsonl $P/paper1-p1ai-counter/counter.pt $SPLIT; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
[ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; P1-de writes a new folder only"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-de submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"

a=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R-identity $S $R \
  $X --band-weight 0.5 sample --run $R/identity-cz --mode b442-look-undo-both $TUNE \
  + paper1_look_undo.py same-bytes --run $R/identity-cz-same --a $P/$R/identity-cz --b $CZ)
log "P1-de identity, band weight 0.5, against P1-cz's screen rows: $a ($R/identity-cz)"
b=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-screen $S $R \
  $X --band-weight 1 sample --run $R/rows --mode b442-look-undo-both $TUNE \
  + $F read-learned --run $R/read-learned --folders $B442,$CT,$CZ,$DE $TUNE \
  + paper1_count_read.py read --run $R/read-blob-extra --folders $B442,$CT,$CZ,$DE $TUNE \
  + $F table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
      --methods "B442=$B442;P1-ct (B442's step 14, removal at step 18 undone when the look-ahead reads either colour short)=$CT;P1-cz (P1-ct with the second application at 0.5 on steps 16-31)=$CZ;P1-de (P1-cz with the second application at 1.0 inside the contact band on steps 16-31)=$DE")
log "P1-de screen, reads and table: $b ($R/rows)"
c=$(sbatch --parsable $BATCH --dependency=afterok:$b --time=03:00:00 --job-name=$R-quality $S $R/quality \
  investigation/p1de_measure.py quality --run $R/quality \
  + investigation/p1de_measure.py classifier --run $R/quality)
log "P1-de quality reads and guarded classifier after $b: $c ($R/quality)"
