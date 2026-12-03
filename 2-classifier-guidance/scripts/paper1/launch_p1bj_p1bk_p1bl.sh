#!/bin/bash
# Paper 1, P1-bj, P1-bk and P1-bl (supervisor page, 2026-12-03 09:21 UTC; bars there). Code: paper1_fk_product.py (Feynman-Kac
# weights toward the exact noised product, the toy check, the best-of-8 merge), paper1_twist_weight.py (the classifier), and
# paper1_empty_check.py (the empty-model check). Every job runs on the batch partition from a worktree pinned at the committed code.
#
#   bash launch_p1bj_p1bk_p1bl.sh check       identity checks (N = 1, equal weights, no churn, against the plain sum and B442; N = 8
#                                             equal weights against P1-aj's tries) and the 2-D toy, into paper1-p1bj-check/
#   bash launch_p1bj_p1bk_p1bl.sh bj          P1-bj (a) and (b), the one-particle stochastic controls, B442 tries 4 to 7, then the
#                                             merge, the count read and W&B
#   bash launch_p1bj_p1bk_p1bl.sh bk-draw     the corrected sampler's pictures at seeds 30,000,000 and up, then the classifier
#   bash launch_p1bj_p1bk_p1bl.sh bk-sample   P1-bj (b) with the classifier's log-odds added, then the count read and W&B
#   bash launch_p1bj_p1bk_p1bl.sh bl          the empty-model check
#   bash launch_p1bj_p1bk_p1bl.sh review      after the mathematical review (MATH-10 to MATH-13): a GPU smoke, then weight stopped below
#                                             sigma 0.05, 0.2, 0.5 on both samplers (N = 8), 256 against 32 steps on 33 cases (11 per
#                                             count), then the weighted-draw picks of every particle run and the count reads
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
TUNE="--split $SPLIT --set tuning --side touching --limit 128"
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
F=paper1_fk_product.py
B442=$P/paper1-p1ah-screen-b442/rows
AJ=$P/paper1-p1aj-screen-n4/rows
OUTF=$P/launch/p1bj-p1bk-p1bl.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $B442/count-3 $AJ/tries/try-3/count-3 $AJ/repairs.jsonl $P/paper1-methodA-joint4-w192-u48k-centre/interaction.pt \
         $P/paper1-p1ai-counter/counter.pt $P/paper1-pack-joint4-touching/s1/count-3 $SPLIT; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
tuning_seeds() {   # the tuning touching seeds of count $1 (first 128), each plus $2, comma-separated
  python3 -c "import json,sys; s=sorted(json.load(open('$SPLIT'))['tuning']['count-$1']['touching'])[:128]; print(','.join(str(v+$2) for v in s))"
}

case "${1:-}" in
check)
  R=paper1-p1bj-check
  id=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R $S $R \
    paper1_sample.py plainsum --run $R/plainsum-ref --seeds 10000-10127 --counts 1 \
    + $F sample --run $R/plain-n1 --base plain --particles 1 --equal-weights --churn 0 --seeds 10000-10127 --counts 1 \
    + paper1_best_sampler.py same --a $P/$R/plain-n1 --b $P/$R/plainsum-ref --counts 1 --run $R/plain-n1-same \
    + $F sample --run $R/corrected-n1 --base corrected --particles 1 --equal-weights --churn 0 $TUNE --counts 1 \
    + paper1_best_sampler.py same --a $P/$R/corrected-n1 --b $B442 --counts 1 --run $R/corrected-n1-same \
    + $F sample --run $R/corrected-n8-equal --base corrected --particles 8 --equal-weights --churn 0 --split $SPLIT --set tuning --side touching --limit 16 --counts 1 \
    + paper1_best_sampler.py same --a $P/$R/corrected-n8-equal/particles/p-3 --b $AJ/tries/try-3 --counts 1 --run $R/corrected-n8-p3-same \
    + $F sample --run $R/corrected-n8-smoke --base corrected --particles 8 --split $SPLIT --set tuning --side touching --limit 16 --counts 3 \
    + $F toy --run $R/toy --steps 32,256,1024)
  log "P1-bj checks: $id ($R)"
  ;;
bj)
  log "P1-bj submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  IDS=""
  for k in 1 2 3; do
    for base in plain corrected; do
      R=paper1-p1bj-$base
      id=$(sbatch --parsable $BATCH --time=04:00:00 --job-name=$R-c$k $S $R $F sample --run $R/rows --base $base --counts $k $TUNE)
      IDS="$IDS:$id"; log "P1-bj $base N=8 count $k: $id"
    done
    R=paper1-p1bj-b442-best8
    id=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-c$k $S $R \
      paper1_best_sampler.py sample --run $R/more/c$k --tries 4 --seeds $(tuning_seeds $k 4000000) --counts $k)
    IDS="$IDS:$id"; log "B442 tries 4-7 count $k (seeds + 4,000,000): $id"
  done
  for base in plain corrected; do
    R=paper1-p1bj-$base-sde1
    id=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R $S $R $F sample --run $R/rows --base $base --particles 1 --equal-weights $TUNE)
    IDS="$IDS:$id"; log "P1-bj $base one particle, stochastic sampler, no weights: $id"
  done
  R=paper1-p1bj-read
  FOLDERS=$P/paper1-p1bj-plain/rows,$P/paper1-p1bj-corrected/rows,$P/paper1-p1bj-plain-sde1/rows,$P/paper1-p1bj-corrected-sde1/rows,$P/$R/b442-best8,$B442,$AJ
  id=$(sbatch --parsable $BATCH --dependency=afterok$IDS --time=02:00:00 --job-name=$R $S $R \
    $F best8 --run $R/b442-best8 --more $P/paper1-p1bj-b442-best8/more $TUNE \
    + $F summarize --run $R/plain --folder $P/paper1-p1bj-plain/rows \
    + $F summarize --run $R/corrected --folder $P/paper1-p1bj-corrected/rows \
    + $F summarize --run $R/plain-sde1 --folder $P/paper1-p1bj-plain-sde1/rows \
    + $F summarize --run $R/corrected-sde1 --folder $P/paper1-p1bj-corrected-sde1/rows \
    + paper1_count_read.py read --run $R $TUNE --counts 1,2,3 --folders $FOLDERS \
    + paper1_wandb_read.py --run $R/wandb-plain --read $P/$R/count-read.json --pictures $P/paper1-p1bj-plain/rows \
      --reference $P/$R/count-read.json --reference-pictures $P/paper1-p1bj-plain-sde1/rows --group "sampling gap" --tags P1-bj \
      --title "P1-bj (a): Feynman-Kac weights toward the exact product on the plain sum, 8 particles" \
      --notes "against one particle of the same stochastic sampler without weights, 384 tuning touching cases" \
    + paper1_wandb_read.py --run $R/wandb-corrected --read $P/$R/count-read.json --pictures $P/paper1-p1bj-corrected/rows \
      --reference $P/$R/count-read.json --reference-pictures $P/$R/b442-best8 --group "sampling gap" --tags P1-bj \
      --title "P1-bj (b): Feynman-Kac product weights on B442's corrected sampler with repair, 8 particles" \
      --notes "against B442 best of 8 (P1-aj pick rule) on the same 384 tuning touching cases; bar +20 counts, contact down at most 10")
  log "P1-bj read (after${IDS//:/ }): $id"
  ;;
bk-draw)
  IDS=""
  for k in 1 2 3; do
    R=paper1-p1bk-negatives
    id=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-c$k $S $R \
      $F sample --run $R/rows --base corrected --particles 1 --equal-weights --seeds 30000000-30001023 --counts $k)
    IDS="$IDS:$id"; log "P1-bk corrected sampler pictures count $k (seeds 30,000,000 to 30,001,023): $id"
  done
  R=paper1-p1bk-twist
  id=$(sbatch --parsable $BATCH --dependency=afterok$IDS --time=02:00:00 --job-name=$R $S $R \
    paper1_twist_weight.py train --run $R --negatives $P/paper1-p1bk-negatives/rows)
  log "P1-bk classifier (after${IDS//:/ }): $id"
  ;;
bk-sample)
  [ -f $P/paper1-p1bk-twist/twist.pt ] || { echo "ABORT: no twist.pt"; exit 3; }
  IDS=""
  for k in 1 2 3; do
    R=paper1-p1bk-twisted
    id=$(sbatch --parsable $BATCH --time=04:00:00 --job-name=$R-c$k $S $R \
      $F sample --run $R/rows --base corrected --twist $P/paper1-p1bk-twist/twist.pt --counts $k $TUNE)
    IDS="$IDS:$id"; log "P1-bk twisted count $k: $id"
  done
  R=paper1-p1bk-read
  id=$(sbatch --parsable $BATCH --dependency=afterok$IDS --time=01:00:00 --job-name=$R $S $R \
    $F summarize --run $R/twisted --folder $P/paper1-p1bk-twisted/rows \
    + paper1_count_read.py read --run $R $TUNE --counts 1,2,3 \
      --folders $P/paper1-p1bk-twisted/rows,$P/paper1-p1bj-corrected/rows,$P/paper1-p1bj-read/b442-best8,$B442 \
    + paper1_wandb_read.py --run $R/wandb --read $P/$R/count-read.json --pictures $P/paper1-p1bk-twisted/rows \
      --reference $P/$R/count-read.json --reference-pictures $P/paper1-p1bj-corrected/rows --group "sampling gap" --tags P1-bk \
      --title "P1-bk: classifier log-odds (joint scenes against the corrected sampler) added to P1-bj (b)'s weights" \
      --notes "against P1-bj (b) on the same 384 tuning touching cases; bar +20 counts, contact down at most 10")
  log "P1-bk read (after${IDS//:/ }): $id"
  ;;
bl)
  R=paper1-p1bl-empty
  id=$(sbatch --parsable $BATCH --time=01:00:00 --job-name=$R $S $R \
    paper1_sample.py lone --run $R/draws --expert empty --seeds 31000000-31000255 \
    + paper1_empty_check.py compare --run $R --draws $P/$R/draws/empty)
  log "P1-bl empty-model check: $id"
  ;;
review)
  log "review runs from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  R=paper1-p1bj-review-smoke
  SM=$(sbatch --parsable $BATCH --time=00:30:00 --job-name=$R $S $R \
    $F sample --run $R/rows --base corrected --particles 4 --ess 2 --weight-stop 0.2 --steps 64 --counts 1 --split $SPLIT --set tuning --side touching --limit 2)
  log "review smoke: $SM"
  IDS=""
  for base in plain corrected; do
    for stop in 0.05 0.2 0.5; do
      R=paper1-p1bj-$base-stop$stop
      id=$(sbatch --parsable $BATCH --dependency=afterok:$SM --time=05:00:00 --job-name=$R $S $R $F sample --run $R/rows --base $base --weight-stop $stop $TUNE)
      IDS="$IDS:$id"; log "P1-bj $base N=8 weight stopped below sigma $stop: $id"
    done
    for st in 32 256; do
      R=paper1-p1bj-$base-steps$st
      id=$(sbatch --parsable $BATCH --dependency=afterok:$SM --time=05:00:00 --job-name=$R $S $R $F sample --run $R/rows --base $base --steps $st \
        --split $SPLIT --set tuning --side touching --limit 11)
      IDS="$IDS:$id"; log "P1-bj $base N=8 at $st steps, 33 cases: $id"
    done
  done
  R=paper1-p1bj-review-read
  FULL=""
  for name in plain corrected plain-n16 corrected-n4 corrected-n16; do FULL="$FULL,$P/$R/draw-$name,$P/paper1-p1bj-$name/rows"; done
  for base in plain corrected; do for stop in 0.05 0.2 0.5; do
    FULL="$FULL,$P/paper1-p1bj-$base-stop$stop/rows/pick-draw,$P/paper1-p1bj-$base-stop$stop/rows"; done; done
  FULL="$FULL,$P/$R/draw-twisted,$P/paper1-p1bk-twisted/rows,$P/paper1-p1bj-plain-sde1/rows,$P/paper1-p1bj-corrected-sde1/rows,$P/paper1-p1bj-read/b442-best8,$B442,$AJ"
  SUB=""
  for base in plain corrected; do for st in 32 256; do SUB="$SUB,$P/paper1-p1bj-$base-steps$st/rows/pick-draw,$P/paper1-p1bj-$base-steps$st/rows"; done; done
  id=$(sbatch --parsable $BATCH --dependency=afterok$IDS:99304:99315 --time=02:00:00 --job-name=$R $S $R \
    $F repick --run $R/draw-plain --folder $P/paper1-p1bj-plain/rows \
    + $F repick --run $R/draw-corrected --folder $P/paper1-p1bj-corrected/rows \
    + $F repick --run $R/draw-plain-n16 --folder $P/paper1-p1bj-plain-n16/rows \
    + $F repick --run $R/draw-corrected-n4 --folder $P/paper1-p1bj-corrected-n4/rows \
    + $F repick --run $R/draw-corrected-n16 --folder $P/paper1-p1bj-corrected-n16/rows \
    + $F repick --run $R/draw-twisted --folder $P/paper1-p1bk-twisted/rows \
    + paper1_count_read.py read --run $R/full $TUNE --counts 1,2,3 --folders ${FULL#,} \
    + paper1_count_read.py read --run $R/subset --split $SPLIT --set tuning --side touching --limit 11 --counts 1,2,3 --folders ${SUB#,} \
    + paper1_wandb_read.py --run $R/wandb-corrected-draw --read $P/$R/full/count-read.json --pictures $P/$R/draw-corrected \
      --reference $P/$R/full/count-read.json --reference-pictures $P/paper1-p1bj-read/b442-best8 --group "sampling gap" --tags P1-bj,weighted-draw \
      --title "P1-bj (b): product weights on the corrected sampler, 8 particles, final pick a weighted draw" \
      --notes "against B442 best of 8 on the same 384 tuning touching cases; every case ends with one surviving starting particle, so this is selection among 8 draws" \
    + paper1_wandb_read.py --run $R/wandb-plain-draw --read $P/$R/full/count-read.json --pictures $P/$R/draw-plain \
      --reference $P/$R/full/count-read.json --reference-pictures $P/paper1-p1bj-plain-sde1/rows --group "sampling gap" --tags P1-bj,weighted-draw \
      --title "P1-bj (a): product weights on the plain sum, 8 particles, final pick a weighted draw" \
      --notes "against one particle of the same stochastic sampler on the same 384 tuning touching cases")
  log "review read (after${IDS//:/ } 99304 99315): $id"
  ;;
*) echo "usage: launch_p1bj_p1bk_p1bl.sh check|bj|bk-draw|bk-sample|bl|review"; exit 2 ;;
esac
