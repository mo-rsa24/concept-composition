#!/bin/bash
# Paper 1, P1-cm (supervisor page, entry 'P1-ck (QI9), twice early and once late'; bar there: P1-ck's bar against B442, unchanged):
# B442's sampler with pass 2 on steps 16 to 31 kept only inside the contact band (band arm) or at half weight (halved arm).
# Code: paper1_late_band.py, investigation/p1cm_measure.py. Runs on the batch partition from a worktree pinned at the committed
# code (run this file from inside that worktree). Two jobs; each command stops its job at the first failure:
#   job 1  1. identity ones: m = 1 on steps 16-31 on the 384 tuning touching cases; must equal B442's screen rows byte for byte
#             (paper1_late_band.py identical exits 1 otherwise, which stops the job)
#          2. identity zeros: m = 0 on steps 16-31; must equal P1-ck's 0-15 arm (paper1-p1ck-screen/rows-0-15) byte for byte
#          3. band arm, 4. halved arm (384 cases each; the band arm writes mask_area.json)
#          5. the learned counter's read and the blob counter's read (a labelled extra) of B442, P1-ck's two arms and P1-cm's two
#             arms; the table (counts right, contact, mostly purple, failure types)
#   job 2  (after job 1 succeeds) the quality reads: ghosts, colour, KID with intervals, then the guarded classifier
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
TUNE="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 128"
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
F=paper1_late_band.py
B442=$P/paper1-p1ah-screen-b442/rows
CK15=$P/paper1-p1ck-screen/rows-0-15
CK21=$P/paper1-p1ck-screen/rows-0-21
R=paper1-p1cm-screen
OUTF=$P/launch/p1cm.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $B442/count-3 $CK15/count-3 $CK21/count-3 $P/paper1-methodA-joint4-w192-u48k-centre/interaction.pt \
         $P/paper1-p1ai-counter/counter.pt $SPLIT; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
[ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; never overwrite"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-cm submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"

A=$P/$R/rows-band
B=$P/$R/rows-halved
job=$(sbatch --parsable $BATCH --time=04:00:00 --job-name=$R $S $R \
  $F --mode ones sample --run $R/identity-ones $TUNE \
  + $F identical --a $P/$R/identity-ones --b $B442 --run $R/identity-ones-same --expect 384 \
  + $F --mode zeros sample --run $R/identity-zeros $TUNE \
  + $F identical --a $P/$R/identity-zeros --b $CK15 --run $R/identity-zeros-same --expect 384 \
  + $F --mode band sample --run $R/rows-band $TUNE \
  + $F --mode halved sample --run $R/rows-halved $TUNE \
  + paper1_improved_sampler.py read-learned --run $R/read-learned --folders $B442,$CK15,$CK21,$A,$B $TUNE \
  + paper1_count_read.py read --run $R/read-blob-extra --folders $B442,$CK15,$CK21,$A,$B $TUNE \
  + paper1_improved_sampler.py table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json \
      --learned-read $P/$R/read-learned/count-read.json \
      --methods "B442=$B442;P1-ck two passes on steps 0-15=$CK15;P1-ck two passes on steps 0-21=$CK21;P1-cm band on steps 16-31=$A;P1-cm halved on steps 16-31=$B")
log "P1-cm identities (ones, zeros), band and halved arms, count reads and table: $job ($R)"
job2=$(sbatch --parsable $BATCH --dependency=afterok:$job --time=04:00:00 --job-name=$R-quality $S $R/quality \
  investigation/p1cm_measure.py quality --run $R/quality \
  + investigation/p1cm_measure.py classifier --run $R/quality)
log "P1-cm quality reads and guarded classifier after $job: $job2 ($R/quality)"
