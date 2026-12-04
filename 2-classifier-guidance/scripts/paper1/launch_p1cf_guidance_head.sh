#!/bin/bash
# Paper 1, P1-cf: the learned-direction guidance head (the squares toy's G1) on CLEVR (supervisor page, 2026-12-04 03:59 UTC; bar,
# prediction and screen there; board step CT10). Code: paper1_guidance_head.py. Every job runs the committed code from the worktree
# this file sits in (run it from inside a worktree pinned at the commit).
#
#   bash launch_p1cf_guidance_head.sh <variant>
#     (1) batch (RTX 3060), paper1-p1cf-prep/: checks 1 to 3 (checks/checks.json); a 100-update smoke, the same stopped at 50 and
#         resumed, and their comparison (compare/compare.json)
#     (2) bigbatch (RTX 3090), paper1-p1cf-g1-<variant>/: the training, after the prep passes; two parts, the second resuming the
#         first from resume.pt if the first reached its time limit (it does nothing when train.json exists)
#     (3) batch, paper1-p1cf-screen/methodA-w192/: the comparator (paper1-methodA-joint4-w192-u48k/interaction.pt, one application
#         per step) on the 384 tuning touching cases, now
#     (4) batch, paper1-p1cf-screen/g1-<variant>/: the head's head.pt on the same cases, one application per step, after (2)
#     (5) batch, paper1-p1cf-screen/read/: the learned counter's read and the blob read of both, and the table (counts right, contact,
#         mostly purple, failure types), after (3) and (4); the band read is in each screen folder's band.json and summary.json
set -euo pipefail
VARIANT=${1:?usage: bash launch_p1cf_guidance_head.sh faithful|cheaper}
case "$VARIANT" in faithful|cheaper) ;; *) echo "variant must be faithful or cheaper"; exit 2 ;; esac
TRAIN_TIME=${TRAIN_TIME:-22:00:00}
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
TUNE="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 128"
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141 --export=ALL,FREE_MIN_MIB=9000,TRAIN_MONITOR=0"
BIG="--no-requeue --partition=bigbatch --exclude=$(cat "$HERE/bigbatch-exclude.txt") --export=ALL,TRAIN_MONITOR=0"
S=$HERE/paper1_gpu.sbatch
G=paper1_guidance_head.py
PREP=paper1-p1cf-prep
R=paper1-p1cf-g1-$VARIANT
SCR=paper1-p1cf-screen
COMP=$P/paper1-methodA-joint4-w192-u48k/interaction.pt
OUTF=$P/launch/p1cf.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $COMP $P/paper1-methodA-joint4-w192-u48k/train.json $P/paper1-pack-joint4-touching/s1/count-3 \
         $P/paper1-p1ai-counter/counter.pt $SPLIT; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
for d in $P/$PREP $P/$R $P/$SCR; do
  [ ! -e $d ] || { echo "ABORT: $d exists; nothing is overwritten"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-cf ($VARIANT) submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"

pr=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$PREP $S $PREP \
  $G checks --run $PREP/checks --variant $VARIANT \
  + $G train --run $PREP/smoke --variant $VARIANT --updates 100 --val-every 50 --resume-every 50 --no-wandb \
  + $G train --run $PREP/resumed --variant $VARIANT --updates 100 --val-every 50 --resume-every 50 --stop-at 50 --no-wandb \
  + $G train --run $PREP/resumed --variant $VARIANT --updates 100 --val-every 50 --resume-every 50 --resume --no-wandb \
  + $G compare --run $PREP/compare --a $PREP/smoke --b $PREP/resumed)
log "prep (checks 1 to 3, smoke, resume, compare): $pr ($PREP)"

TITLE="P1-cf: learned-direction guidance head (G1) on CLEVR, $VARIANT"
NOTES="P1-cf ($VARIANT): a head on the three frozen experts' inner decoder features gives phi(x, sigma, k); D_new = D_red + D_blue - D_empty + sigma^2 grad_x phi, trained with Method A's EDM2 loss on D_new; 6,546 joint4 touching scenes, batch 64, Adam 2e-4, seed 0, patience 8,000, no centre head. Bar: contact and counts right each within 15 of Method A width 192 on the 384 tuning cases, mostly purple not above it by more than 5."
t1=$(sbatch --parsable $BIG --time=$TRAIN_TIME --dependency=afterok:$pr --job-name=$R-part1 $S $R \
  $G train --run $R --variant $VARIANT --resume --wandb-group "method improvements" --wandb-tags P1-cf,training \
    --wandb-title "$TITLE" --wandb-notes "$NOTES")
t2=$(sbatch --parsable $BIG --time=$TRAIN_TIME --dependency=afterany:$t1 --job-name=$R-part2 $S $R \
  $G train --run $R --variant $VARIANT --resume --wandb-group "method improvements" --wandb-tags P1-cf,training \
    --wandb-title "$TITLE" --wandb-notes "$NOTES")
log "training: $t1 then $t2 ($R)"

ca=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$SCR-methodA $S $SCR \
  $G sample --run $SCR/methodA-w192 --checkpoint $COMP $TUNE)
log "comparator screen: $ca ($SCR/methodA-w192)"
cg=$(sbatch --parsable $BATCH --time=06:00:00 --dependency=afterok:$t2 --job-name=$SCR-g1 $S $SCR \
  $G sample --run $SCR/g1-$VARIANT --head $P/$R/head.pt $TUNE)
log "G1 screen: $cg ($SCR/g1-$VARIANT), after $t2"

A=$P/$SCR/methodA-w192
B=$P/$SCR/g1-$VARIANT
F=paper1_improved_sampler.py
rd=$(sbatch --parsable $BATCH --time=01:00:00 --dependency=afterok:$ca:$cg --job-name=$SCR-read $S $SCR \
  $F read-learned --run $SCR/read-learned --folders $A,$B $TUNE \
  + paper1_count_read.py read --run $SCR/read-blob --folders $A,$B $TUNE \
  + $F table --run $SCR/table --blob-read $P/$SCR/read-blob/count-read.json --learned-read $P/$SCR/read-learned/count-read.json \
      --methods "Method A width 192, one application=$A;G1 guidance head ($VARIANT)=$B")
log "reads and table: $rd ($SCR/read-learned, read-blob, table), after $ca and $cg"
