#!/bin/bash
# Paper 1, P1-bm and P1-bn (supervisor page, 2026-12-03 11:08 UTC; bars there). Code: paper1_improved_sampler.py. Every job runs
# on the batch partition from a worktree pinned at the committed code (run this file from inside that worktree).
#
#   bash launch_p1bm_p1bn.sh    three jobs:
#     paper1-p1bn-screen     P1-bn, B442 with the agreement rule, single try, on the 384 tuning touching cases
#     paper1-p1bn-identity   the same wrapper with the rule off, then a pixel comparison against B442's screen rows
#     paper1-p1bm-screen     (after P1-bn) P1-bm, the learned counter's pick of P1-aj's four finished tries; try 0 against B442;
#                            both counters' reads of B442, B442 best of 4, P1-bm and P1-bn; the table; four W&B runs
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
TUNE="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 128"
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
F=paper1_improved_sampler.py
B442=$P/paper1-p1ah-screen-b442/rows
AJ=$P/paper1-p1aj-screen-n4/rows
BM=$P/paper1-p1bm-screen/rows
BN=$P/paper1-p1bn-screen/rows
OUTF=$P/launch/p1bm-p1bn.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $B442/count-3 $AJ/tries/try-3/count-3 $AJ/repairs.jsonl $P/paper1-methodA-joint4-w192-u48k-centre/interaction.pt \
         $P/paper1-p1ai-counter/counter.pt $SPLIT; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-bm and P1-bn submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"

R=paper1-p1bn-screen
bn=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R $S $R \
  $F sample --run $R/rows --rule agree $TUNE)
log "P1-bn screen: $bn ($R)"

R=paper1-p1bn-identity
id=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R $S $R \
  $F sample --run $R/rows --rule off $TUNE \
  + paper1_best_sampler.py same --a $P/$R/rows --b $B442 --counts 1,2,3 --run $R/same)
log "P1-bn identity check: $id ($R)"

R=paper1-p1bm-screen
W=paper1_wandb_read.py
NB="the blob counter's read (colour components)"
NL="the learned counter's read (P1-ai centre maps)"
bm=$(sbatch --parsable $BATCH --time=01:00:00 --dependency=afterok:$bn --job-name=$R $S $R \
  $F pick-finished --run $R/rows --tries-run $AJ --tries 4 $TUNE \
  + paper1_best_sampler.py same --a $AJ/tries/try-0 --b $B442 --counts 1,2,3 --run $R/try0-same \
  + paper1_count_read.py read --run $R/read --folders $B442,$AJ,$BM,$BN $TUNE \
  + $F read-learned --run $R/read-learned --folders $B442,$AJ,$BM,$BN $TUNE \
  + $F table --run $R/table --blob-read $P/$R/read/count-read.json --learned-read $P/$R/read-learned/count-read.json \
      --methods "B442=$B442;B442 best of 4 (blob pick at step 22)=$AJ;P1-bm best of 4 (learned pick on finished)=$BM;P1-bn agreement repair=$BN" \
  + $W --group "method improvements" --run $R/wandb-bm-blob --read $P/$R/read/count-read.json --pictures $BM --reference $P/$R/read/count-read.json \
      --reference-pictures $AJ --title "Best of 4 picked by the learned counter on the finished picture (blob read)" \
      --notes "P1-bm: B442's four finished tries, picked by $NL; scored by $NB against B442 best of 4 picked by the blob counter at step 22. Bar: +20 counts right on the blob read, contact down at most 10." \
      --tags P1-bm,screen,blob-read \
  + $W --group "method improvements" --run $R/wandb-bm-learned --read $P/$R/read-learned/count-read.json --pictures $BM --reference $P/$R/read-learned/count-read.json \
      --reference-pictures $AJ --title "Best of 4 picked by the learned counter on the finished picture (learned read)" \
      --notes "P1-bm scored by $NL, which also did the picking, so this read is true by construction for picked cases; reported beside the blob read." \
      --tags P1-bm,screen,learned-read \
  + $W --group "method improvements" --run $R/wandb-bn-blob --read $P/$R/read/count-read.json --pictures $BN --reference $P/$R/read/count-read.json \
      --reference-pictures $B442 --title "Layout repair that acts only when both counters agree (blob read)" \
      --notes "P1-bn: B442 single try, repair at step 14 acting per colour only when the learned and blob counters agree on missing or extra; scored by $NB against B442. Bar: +20 counts right on the learned read and not lower on the blob read, contact down at most 10, too-many failures down by a third on the learned read." \
      --tags P1-bn,screen,blob-read \
  + $W --group "method improvements" --run $R/wandb-bn-learned --read $P/$R/read-learned/count-read.json --pictures $BN --reference $P/$R/read-learned/count-read.json \
      --reference-pictures $B442 --title "Layout repair that acts only when both counters agree (learned read)" \
      --notes "P1-bn scored by $NL against B442." --tags P1-bn,screen,learned-read)
log "P1-bm pick, reads, table and W&B: $bm ($R), after $bn"
