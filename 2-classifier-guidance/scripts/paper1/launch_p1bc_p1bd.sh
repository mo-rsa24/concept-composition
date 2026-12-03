#!/bin/bash
# Paper 1, the staged big run's stages 2 and 3 (P1-bc, P1-bd; supervisor page, 2026-12-03 06:17 UTC entry).
#
# Each training is paper1_combined.py train (the centre-head correction plus boundary weighting at factor 4, 96,000 updates, weights
# averaged at 0.999, width 192, everything else as paper1-methodA-joint4-w192-u48k-centre), run as a chain of bigbatch jobs of 22
# hours each: the first starts fresh, each later one starts after the previous one ends however it ended (afterany) and resumes
# from <run>/resume.pt, or exits at once when <run>/done.json exists. A job that pauses before the last update exits 75, so the
# reads, which wait on the chain's last job with afterok, run only when training reached 96,000.
#
# After each training, on the batch partition, the averaged weights at the last update (interaction-final.pt) draw the 626
# evaluation touching cases twice per step with layout repair at step 14 held 8 (paper1_best_sampler.py), in two jobs:
#   single try (repair-rows), read beside B442 (paper1-p1am-b442/rows);
#   best of 4 picked at step 22 (best4-rows), read beside B442 and B442 best of 4 (paper1-p1aj-n4-626/rows);
# each read by paper1_count_read.py and logged by paper1_wandb_read.py (group "big run").
#
#   bash launch_p1bc_p1bd.sh submit xs                       the current experts, now
#   bash launch_p1bc_p1bd.sh submit s <red> <blue> <empty> <job>   the bigger experts (edm2-img64-s), every job also afterok:<job>
#                                                             (stage 1's judging read)
# Run from a worktree pinned at the committed code; that worktree is REPO for every job.
# Sets per expert size E (xs or s):
#   stage 2: paper1-p1bc-combined-E-n7274 (7,274 scenes, seed 0); queued first.
#   stage 3: paper1-p1bd-combined-E-n1500 and -n3000 (seed 0; the nested subsets of the 7,274 pack); -n7274-seed1 and -seed2;
#            -n7274-no-centre (--centre-weight 0) and -n7274-no-boundary (--boundary-factor 1); and
#            -n7274-sampling-ablations: stage 2's model drawn without repair, single try and best of 4 (sampling only).
#   The top size is 7,274: no larger set of equal-count touching scenes exists (the 8,300,000 renders are already in the pack).
# ONLY="<names>" (space-separated among: stage2 sizes seeds no-centre no-boundary sampling) submits only those sets; with ONLY set and
# stage2 not in it, T2=<job> names stage 2's last training job for the sampling ablations. bigbatch takes at most 48 submitted
# jobs per user, so a set that did not fit is submitted later this way.
# Ids are appended to /datasets/mmolefe/poe_repair_min/paper1/launch/p1bc-p1bd.submitted.txt.
set -euo pipefail
ONLY=${ONLY:-}
want() { [ -z "$ONLY" ] || [[ " $ONLY " == *" $1 "* ]]; }
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
EX=$(cat $HERE/bigbatch-exclude.txt)
SPLIT=$P/paper1-first-lone-red/split.json
ME="--mean-empty $P/paper1-first-lone-red/mean-empty.pt"
EVAL="--split $SPLIT --set evaluation --side touching --counts 1,2,3"
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121 --export=ALL,FREE_MIN_MIB=9000"
B442=$P/paper1-p1am-b442/rows
B442N4=$P/paper1-p1aj-n4-626/rows
PACK=$P/paper1-pack-joint4-touching/s1
SUB=$P/paper1-pack-joint4-subsets
OUTF=$P/launch/p1bc-p1bd.submitted.txt

[ "${1:-}" = submit ] || { echo "usage: launch_p1bc_p1bd.sh submit xs | submit s <red> <blue> <empty> <stage-1 read job>"; exit 2; }
E=${2:?xs or s}
case "$E" in
  xs) NETS=""; GATE=""; SEGS=3; GH=40; ST=4; BT=8; REF=""
      EXPERTS="the current experts (edm2-img64-xs)" ;;
  s)  RED=${3:?red}; BLUE=${4:?blue}; EMPTY=${5:?empty}; STAGE1=${6:?stage-1 read job}
      NETS="--red-net $RED --blue-net $BLUE --empty-net $EMPTY"; GATE="afterok:$STAGE1"; SEGS=4; GH=80; ST=6; BT=12
      REF="--eval-reference none"; EXPERTS="the bigger experts (edm2-img64-s, stage 1)" ;;
  *) echo "expert size must be xs or s"; exit 2 ;;
esac
[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
[ -f $HERE/paper1_combined.py ] || { echo "ABORT: no paper1_combined.py in $HERE"; exit 3; }
for d in $PACK $SUB/n1500 $SUB/n3000 $B442 $B442N4; do [ -d $d ] || { echo "ABORT: missing $d"; exit 3; }; done
[ -s $P/paper1-inductive-targets/targets.pt ] && [ -s $P/paper1-pack-joint4-touching/centre-maps.pt ] \
  || { echo "ABORT: no boundary targets or centre maps"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "submit $E from $(git -C "$WT" rev-parse --short HEAD) in $WT; experts: $EXPERTS${GATE:+; every job also $GATE}"

dep() {   # dep <afterok|afterany>:<ids> -> the --dependency option, with the stage-1 gate added for the bigger experts
  local d=$1
  [ -n "$GATE" ] && d="$d,$GATE"
  echo "--dependency=$d"
}

# train <run> <positives> <seed> <extra args> <title> <notes> -> sets LAST to the chain's last job id
train() {
  local R=$1 POS=$2 SEED=$3 EXTRA=$4 TITLE=$5 NOTES=$6 prev="" id k D
  for k in $(seq 1 $SEGS); do
    if [ -z "$prev" ]; then D=${GATE:+--dependency=$GATE}; else D=$(dep afterany:$prev); fi
    id=$(sbatch --parsable --no-requeue --partition=bigbatch --job-name=$R-part$k --time=22:00:00 --exclude=$EX $D \
      $HERE/paper1_gpu.sbatch $R \
      paper1_combined.py train --run $R --positives $POS --seed $SEED --width 192 $NETS $EXTRA \
        --eval-every 1000 $REF --gpu-hours-stop $GH --stop-after-hours 21 \
        --wandb-title "$TITLE" --wandb-notes "$NOTES" --wandb-tags "P1-bc,P1-bd,big-run,paper1,experts-$E" --wandb-group "big run")
    log "  training $R part $k of $SEGS: $id (bigbatch, 22 h${prev:+, afterany:$prev}${GATE:+, $GATE})"
    prev=$id
  done
  LAST=$prev
}

# reads <run> <after job> <title> <notes>: single try with repair, and best of 4, on the 626, each read and logged
reads() {
  local R=$1 T=$2 TITLE=$3 NOTES=$4 id
  local CK=$P/$R/interaction-final.pt
  id=$(sbatch --parsable $BATCH $(dep afterok:$T) --time=0$ST:00:00 --job-name=$R-repair $HERE/paper1_gpu.sbatch $R \
    paper1_best_sampler.py sample --run $R/repair-rows --checkpoint $CK $NETS --repair-steps 14 --hold 8 $ME $EVAL \
    + paper1_count_read.py read --run $R/repair-read $ME --folders $P/$R/repair-rows,$B442 $EVAL \
    + paper1_wandb_read.py --run $R/repair-wandb --read $P/$R/repair-read/count-read.json --pictures $P/$R/repair-rows \
        --reference $P/$R/repair-read/count-read.json --reference-pictures $B442 \
        --title "$TITLE: 626 test cases, single try with layout repair" --notes "$NOTES" \
        --tags "P1-bc,P1-bd,big-run,paper1,read,experts-$E" --group "big run")
  log "  read $R single try with repair: $id (batch, afterok:$T; $R/repair-rows beside B442)"
  id=$(sbatch --parsable $BATCH $(dep afterok:$T) --time=$BT:00:00 --job-name=$R-best4 $HERE/paper1_gpu.sbatch $R \
    paper1_best_sampler.py sample --run $R/best4-rows --checkpoint $CK $NETS --repair-steps 14 --hold 8 --tries 4 --pick-step 22 $ME $EVAL \
    + paper1_count_read.py read --run $R/best4-read $ME --folders $P/$R/best4-rows,$B442,$B442N4 $EVAL \
    + paper1_wandb_read.py --run $R/best4-wandb --read $P/$R/best4-read/count-read.json --pictures $P/$R/best4-rows \
        --reference $P/$R/best4-read/count-read.json --reference-pictures $B442 \
        --title "$TITLE: 626 test cases, best of 4 with layout repair" --notes "$NOTES" \
        --tags "P1-bc,P1-bd,big-run,paper1,read,best-of-4,experts-$E" --group "big run")
  log "  read $R best of 4: $id (batch, afterok:$T; $R/best4-rows beside B442 and B442 best of 4)"
}

BASE_NOTES="The combined recipe: the centre-head correction plus boundary weighting (factor 4), 96,000 updates, weights averaged at 0.999, width 192, on $EXPERTS; the averaged weights at the last update are drawn twice per step with layout repair at step 14."
BAR2="Bar (stage 2): blind, single try, at least 20 above B442's 442 with p below 0.05, or level on counts with red meeting blue at least 15 above 562; with best of 4, above 514 at p below 0.05."
BAR3="Stage 3 has no pass bar: a point on the paper's curve."

# ---- stage 2 first, so it holds the earliest place in the queue ----
R2=paper1-p1bc-combined-$E-n7274
T2=${T2:-}
if want stage2; then
train $R2 $PACK 0 "" "Combined recipe, $E experts, 7,274 scenes, seed 0" "$BASE_NOTES $BAR2"
T2=$LAST
log "stage 2 $R2: last training job $T2"
reads $R2 $T2 "Combined recipe, $E experts, 7,274 scenes, seed 0" "$BASE_NOTES $BAR2"
fi

# ---- stage 3 ----
want sizes && for n in 1500 3000; do
  R=paper1-p1bd-combined-$E-n$n
  train $R $SUB/n$n 0 "" "Combined recipe, $E experts, $n scenes, seed 0" "$BASE_NOTES Data size $n of 7,274 (nested subset). $BAR3"
  log "stage 3 $R: last training job $LAST"
  reads $R $LAST "Combined recipe, $E experts, $n scenes, seed 0" "$BASE_NOTES Data size $n. $BAR3"
done
want seeds && for s in 1 2; do
  R=paper1-p1bd-combined-$E-n7274-seed$s
  train $R $PACK $s "" "Combined recipe, $E experts, 7,274 scenes, seed $s" "$BASE_NOTES Training seed $s in place of 0. $BAR3"
  log "stage 3 $R: last training job $LAST"
  reads $R $LAST "Combined recipe, $E experts, 7,274 scenes, seed $s" "$BASE_NOTES Training seed $s. $BAR3"
done
if want no-centre; then
R=paper1-p1bd-combined-$E-n7274-no-centre
train $R $PACK 0 "--centre-weight 0" "Combined recipe without the centre head, $E experts" "$BASE_NOTES Ablation: no centre head (weight 0). $BAR3"
log "stage 3 $R: last training job $LAST"
reads $R $LAST "Combined recipe without the centre head, $E experts" "$BASE_NOTES Ablation: no centre head. $BAR3"
fi
if want no-boundary; then
R=paper1-p1bd-combined-$E-n7274-no-boundary
train $R $PACK 0 "--boundary-factor 1" "Combined recipe without boundary weighting, $E experts" "$BASE_NOTES Ablation: no boundary weighting (factor 1). $BAR3"
log "stage 3 $R: last training job $LAST"
reads $R $LAST "Combined recipe without boundary weighting, $E experts" "$BASE_NOTES Ablation: no boundary weighting. $BAR3"
fi

# ---- stage 3, sampling-only ablations on stage 2's model: no repair, single try and best of 4 ----
if want sampling; then
[ -n "$T2" ] || { echo "ABORT: the sampling ablations need T2, stage 2's last training job"; exit 2; }
R=paper1-p1bd-combined-$E-n7274-sampling-ablations
CK=$P/$R2/interaction-final.pt
NOTES="$BASE_NOTES Sampling ablations on stage 2's model ($R2): layout repair removed, single try and best of 4. $BAR3"
id=$(sbatch --parsable $BATCH $(dep afterok:$T2) --time=$BT:00:00 --job-name=$R $HERE/paper1_gpu.sbatch $R \
  paper1_best_sampler.py sample --run $R/no-repair-rows --checkpoint $CK $NETS --repair-steps -1 $ME $EVAL \
  + paper1_best_sampler.py sample --run $R/best4-no-repair-rows --checkpoint $CK $NETS --repair-steps -1 --tries 4 --pick-step 22 $ME $EVAL \
  + paper1_count_read.py read --run $R/read $ME --folders $P/$R/no-repair-rows,$P/$R/best4-no-repair-rows,$B442 $EVAL \
  + paper1_wandb_read.py --run $R/no-repair-wandb --read $P/$R/read/count-read.json --pictures $P/$R/no-repair-rows \
      --reference $P/$R/read/count-read.json --reference-pictures $B442 \
      --title "Combined recipe, $E experts: 626 test cases, single try, no repair" --notes "$NOTES" \
      --tags "P1-bd,big-run,paper1,read,ablation,experts-$E" --group "big run" \
  + paper1_wandb_read.py --run $R/best4-no-repair-wandb --read $P/$R/read/count-read.json --pictures $P/$R/best4-no-repair-rows \
      --reference $P/$R/read/count-read.json --reference-pictures $B442 \
      --title "Combined recipe, $E experts: 626 test cases, best of 4, no repair" --notes "$NOTES" \
      --tags "P1-bd,big-run,paper1,read,ablation,best-of-4,experts-$E" --group "big run")
log "stage 3 $R (sampling only on $R2): $id (batch, afterok:$T2)"
fi
log "submit $E done"
