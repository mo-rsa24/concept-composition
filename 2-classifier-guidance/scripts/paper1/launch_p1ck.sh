#!/bin/bash
# Paper 1, P1-ck (supervisor page, 2026-12-04 04:28 UTC; bar there): B442's sampler with two correction passes per step only early.
# Code: paper1_pass_schedule.py. Runs on the batch partition from a worktree pinned at the committed code (run this file from inside
# that worktree). One job, in order, stopping at the first failure:
#   1. identity: schedule 0-31:2 (two passes everywhere) on the 384 tuning touching cases, then paper1_best_sampler.py same
#      against B442's screen rows (must be identical)
#   2. arm 0-15: two passes on steps 0 to 15, one on 16 to 31
#   3. arm 0-21: two passes on steps 0 to 21, one on 22 to 31
#   4. the learned counter's read and the blob counter's read (a labelled extra) of B442, both arms; the table (counts right,
#      contact, mostly purple, failure types)
# The quality reads (ghosts, colour, KID, classifier) are investigation/qi_measure.py p1ck, run afterwards.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
TUNE="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 128"
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
F=paper1_pass_schedule.py
B442=$P/paper1-p1ah-screen-b442/rows
R=paper1-p1ck-screen
OUTF=$P/launch/p1ck.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $B442/count-3 $P/paper1-methodA-joint4-w192-u48k-centre/interaction.pt $P/paper1-p1ai-counter/counter.pt $SPLIT; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
[ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; never overwrite"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-ck submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"

A=$P/$R/rows-0-15
B=$P/$R/rows-0-21
job=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R $S $R \
  $F --schedule 0-31:2 sample --run $R/identity $TUNE \
  + paper1_best_sampler.py same --a $P/$R/identity --b $B442 --counts 1,2,3 --run $R/identity-same \
  + $F --schedule 0-15:2,16-31:1 sample --run $R/rows-0-15 $TUNE \
  + $F --schedule 0-21:2,22-31:1 sample --run $R/rows-0-21 $TUNE \
  + paper1_improved_sampler.py read-learned --run $R/read-learned --folders $B442,$A,$B $TUNE \
  + paper1_count_read.py read --run $R/read-blob-extra --folders $B442,$A,$B $TUNE \
  + paper1_improved_sampler.py table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json \
      --learned-read $P/$R/read-learned/count-read.json \
      --methods "B442=$B442;P1-ck two passes on steps 0-15=$A;P1-ck two passes on steps 0-21=$B")
log "P1-ck identity, arms 0-15 and 0-21, reads and table: $job ($R)"
