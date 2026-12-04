#!/bin/bash
# Paper 1, P1-ct (CT6d revision 2): B442's step-14 repair exactly as B442, then at step 18 P1-bs's removals of each colour the
# learned counter reads over its target, each kept only if the 4-step look-ahead reads both colours at least at the target (P1-cs's
# undo) (supervisor page, 2026-12-04 07:46 UTC, "P1-cs blind diagnosis, and CT6d's second revision P1-ct"; bar there). Code:
# paper1_look_undo.py --mode b442-look-undo-both. Two batch jobs (RTX 3060) from a worktree pinned at the committed code, into
# paper1-p1ct-screen/:
#   identity-b442   the same code with every step-18 removal undone (--mode b442-undo-all) against B442's 384 rows, by file bytes
#                   and pixels; every step-14 record checked equal to B442's
#   rows            P1-ct on the 384 tuning touching cases; the learned read and the blob read (a labelled extra) of B442, P1-bs,
#                   P1-cs and P1-ct; the table. Removals tried, kept and undone by reason: rows/removal-log.json; step-14 and
#                   step-18 action counts: rows/summary.json actions_per_step
#
#   bash launch_p1ct.sh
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
CSR=$P/paper1-p1cs-screen/rows
R=paper1-p1ct-screen
CT=$P/$R/rows
OUTF=$P/launch/p1ct.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $B442/count-3 $B442/repairs.jsonl $BSR/count-3 $CSR/count-3 $P/paper1-p1ai-counter/counter.pt $SPLIT; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
[ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; P1-ct writes a new folder only"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-ct submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"

a=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R-identity $S $R \
  $X sample --run $R/identity-b442 --mode b442-undo-all --b442-rows $B442 $TUNE \
  + $X same-bytes --run $R/identity-b442-same --a $P/$R/identity-b442 --b $B442)
log "P1-ct identity, every step-18 removal undone, against B442: $a ($R/identity-b442)"
b=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-screen $S $R \
  $X sample --run $R/rows --mode b442-look-undo-both --b442-rows $B442 $TUNE \
  + $F read-learned --run $R/read-learned --folders $B442,$BSR,$CSR,$CT $TUNE \
  + paper1_count_read.py read --run $R/read-blob-extra --folders $B442,$BSR,$CSR,$CT $TUNE \
  + $F table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
      --methods "B442=$B442;P1-bs (step 14 skips when the counters disagree, removal at step 18)=$BSR;P1-cs (P1-bs, removal undone when the look-ahead reads either colour short)=$CSR;P1-ct (B442's step 14, removal at step 18 undone when the look-ahead reads either colour short)=$CT")
log "P1-ct screen, reads and table: $b ($R/rows)"
