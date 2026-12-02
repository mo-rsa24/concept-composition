#!/bin/bash
# Paper 1, P1-am and P1-ak (supervisor page, 2026-12-02 02:20 UTC entry, "the owner chose: prioritise Paper 1").
#
# P1-am: the centre-head correction (paper1-methodA-joint4-w192-u48k-centre, trained on RunPod by batch2_pod_jobs.sh n) trained again
# with seeds 1 and 2, every other setting the same (the 7,274 equal joint scenes, width 192, 48,000 updates asked, centre weight 10,
# patience 8,000, stop at 14 GPU-hours), monitor on. Each new seed is then drawn on the 626 evaluation touching cases two ways:
#   with layout repair (the B442 recipe: twice per step, repair at step 14 held 8), split by count into three jobs as B442 was
#     (jobs 98434 to 98436), from the pinned worktree p1x-20d1c4da, each read on its own count; then one read over all 626 beside
#     B442's own pictures (paper1-p1am-b442/rows, links to paper1-p1af-centre-repair-c<k>/rows/count-<k>), logged to W&B;
#   without repair (twice per step), read and logged to W&B beside the seed-0 centre head twice per step, for the ablation table.
# Bar (P1-am): none to pass; the spread over seeds 0, 1 and 2 is reported; a seed below 410 blind is flagged as a stability problem.
#
# P1-ak: the two-count correction (P1-s, job 98089: --two-count on paper1-methodA-joint4-w192-u48k-twocount/pack, the 7,274 equal
# scenes and 7,278 unequal ones, seed 0, width 192, 48,000 updates, stop at 16 GPU-hours, no patience) with the centre head added
# (--centre-weight 10, maps for all 14,552 scenes from paper1_centre_maps_twocount.py in paper1-p1ak-centre-maps), through
# paper1_twocount_centre.py, which lifts paper1_interaction.py's one guard against the pair. Screens chained as 98089's were:
#   the 626 evaluation cases twice per step (overlap, contact and count reads beside the centre head alone, Method A twice per step
#     and the paste), then the 2,304 unequal-count cases (seeds 40,000 to 40,255, nine count pairs) read beside the paste and
#     Method A twice per step;
#   the 384 tuning touching cases twice per step, against Method A twice per step on the same cases (98095's screen);
#   with layout repair, from p1x-20d1c4da: the 384 tuning cases and the 626 evaluation cases (the 626 read beside B442). The repair
#     samples equal counts only (one asked count k for both colours), so the unequal cases get no repair screen.
# Bar (P1-ak): on the unequal-count cases, counts right at least 5 percentage points above the plain two-count run (98089's
# mixed/read); on the 626 equal cases, within 10 of the centre head alone.
#
#   bash launch_p1am_p1ak.sh submit       run from a worktree pinned at the committed code; that worktree is REPO for the jobs
#                                         except the layout-repair sampling, which runs from p1x-20d1c4da
# Ids are appended to /datasets/mmolefe/poe_repair_min/paper1/launch/p1am-p1ak.submitted.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P1X=/home-mscluster/mmolefe/Playground/PhD/.worktrees/p1x-20d1c4da
P=/datasets/mmolefe/poe_repair_min/paper1
EX=$(cat $HERE/bigbatch-exclude.txt)
SPLIT=$P/paper1-first-lone-red/split.json
ME="--mean-empty $P/paper1-first-lone-red/mean-empty.pt"
EVAL="--split $SPLIT --set evaluation --side touching --counts 1,2,3"
TUNE="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 128"
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121 --export=ALL,FREE_MIN_MIB=9000"
BATCH_P1X="--no-requeue --partition=batch --exclude=mscluster171,mscluster121 --export=ALL,FREE_MIN_MIB=9000,REPO=$P1X"
REPAIR="--repair-step 14 --hold 8"
CENTRE=paper1-methodA-joint4-w192-u48k-centre                 # B442's correction, seed 0
CT=$P/$CENTRE-twice                                           # the centre head alone, twice per step, on the 626
TWICE=$P/paper1-methodA-joint4-w192-u48k-twice                # Method A twice per step, on the 626
PLAIN=paper1-methodA-joint4-w192-u48k-twocount                # P1-s, job 98089
Q=$P/paper1-mixed-counts
MIX="--seeds 40000-40255 --pairs 1:2,1:3,2:1,2:3,3:1,3:2,1:1,2:2,3:3"
UNIFORM=$P/paper1-p1u-schedule-uniform/read/count-read.json   # Method A twice per step on the 384 tuning cases
B442=$P/paper1-p1am-b442/rows
MAPS=$P/paper1-p1ak-centre-maps/centre-maps.pt
OUTF=$P/launch/p1am-p1ak.submitted.txt

[ "${1:-}" = submit ] || { echo "usage: launch_p1am_p1ak.sh submit"; exit 2; }
[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
[ -f $P1X/2-classifier-guidance/scripts/paper1/paper1_layout_repair.py ] || { echo "ABORT: no layout repair in $P1X"; exit 3; }
[ -s $P/$CENTRE/interaction.pt ] && [ -s $CT/read/count-read.json ] || { echo "ABORT: no centre-head run at $P/$CENTRE"; exit 3; }
[ -s $MAPS ] || { echo "ABORT: no two-count centre maps at $MAPS (paper1_centre_maps_twocount.py)"; exit 3; }
[ -d $P/$PLAIN/pack/count-3-2 ] || { echo "ABORT: no two-count pack at $P/$PLAIN/pack"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "submit from $(git -C "$WT" rev-parse --short HEAD) in $WT (repair sampling from $P1X)"

# B442's 626 pictures as one folder, for reads that put a new seed beside it (links only; the pictures stay where they are)
mkdir -p $B442
for c in 1 2 3; do [ -e $B442/count-$c ] || ln -s $P/paper1-p1af-centre-repair-c$c/rows/count-$c $B442/count-$c; done

# ---- P1-am: the centre-head correction with seeds 1 and 2 ----
for s in 1 2; do
  R=paper1-p1am-centre-s$s
  NOTES="The best correction (Method A, width 192, trained with the object-centre head at weight 10 on the 7,274 equal joint scenes) trained again with random seed $s in place of 0; nothing else changes. Why: to show how much the result moves with the training seed. Bar: none to pass; the spread over seeds 0, 1 and 2 on the 626 test cases with layout repair is reported, and a seed below 410 of 626 counts right on the blind count is flagged as a stability problem."
  T=$(sbatch --parsable --no-requeue --job-name=$R --time=22:00:00 --exclude=$EX $HERE/paper1_gpu.sbatch $R \
    paper1_interaction.py train --run $R --positives $P/paper1-pack-joint4-touching/s1 --seed $s --updates 48000 --width 192 \
      --centre-weight 10 --patience 8000 --gpu-hours-stop 14 --eval-every 1000 \
      --wandb-title "Centre-head correction, training seed $s" --wandb-notes "$NOTES" \
      --wandb-tags "P1-am,centre-head,robustness,paper1" --wandb-group "robustness")
  log "P1-am seed $s training: $T ($R, bigbatch, 22 h)"

  N=$(sbatch --parsable $BATCH --dependency=afterok:$T --time=03:00:00 --job-name=$R-twice $HERE/paper1_gpu.sbatch $R \
    paper1_interaction.py sample --run $R/twice-rows --checkpoint $P/$R/interaction.pt --delta-applications 2 $EVAL \
    + paper1_count_read.py read --run $R/twice-read $ME --folders $P/$R/twice-rows $EVAL \
    + paper1_wandb_read.py --run $R/twice-wandb --read $P/$R/twice-read/count-read.json \
        --reference $CT/read/count-read.json --reference-pictures $CT/rows \
        --title "Centre-head correction, training seed $s: 626 test cases, twice per step, no repair" --notes "$NOTES" \
        --tags "P1-am,P1-an,robustness,paper1,read" --group "robustness")
  log "P1-am seed $s without repair: $N ($R/twice-rows, after $T)"

  RR=paper1-p1am-centre-s$s-repair
  IDS=""
  for c in 1 2 3; do
    id=$(sbatch --parsable $BATCH_P1X --dependency=afterok:$T --time=08:00:00 --job-name=$RR-c$c $HERE/paper1_gpu.sbatch $RR-c$c \
      paper1_layout_repair.py sample --run $RR-c$c/rows --checkpoint $P/$R/interaction.pt $REPAIR \
        --split $SPLIT --set evaluation --side touching --counts $c \
      + paper1_count_read.py read --run $RR-c$c/read --folders $P/$RR-c$c/rows --split $SPLIT --set evaluation --side touching --counts $c)
    IDS="$IDS:$id"
    log "P1-am seed $s with repair, count $c: $id ($RR-c$c, after $T, REPO $P1X)"
  done
  mkdir -p $P/$RR/rows
  for c in 1 2 3; do [ -e $P/$RR/rows/count-$c ] || ln -s $P/$RR-c$c/rows/count-$c $P/$RR/rows/count-$c; done
  id=$(sbatch --parsable $BATCH --dependency=afterok$IDS --time=01:00:00 --job-name=$RR-read $HERE/paper1_gpu.sbatch $RR \
    paper1_count_read.py read --run $RR/read $ME --folders $P/$RR/rows,$B442 $EVAL \
    + paper1_wandb_read.py --run $RR/wandb --read $P/$RR/read/count-read.json --pictures $P/$RR/rows \
        --reference $P/$RR/read/count-read.json --reference-pictures $B442 \
        --title "Centre-head correction, training seed $s: 626 test cases with layout repair" --notes "$NOTES" \
        --tags "P1-am,robustness,paper1,read" --group "robustness")
  log "P1-am seed $s with repair, all 626 read beside B442: $id ($RR, after ${IDS#:})"
done

# ---- P1-ak: the two-count correction with the object-centre head ----
RK=paper1-p1ak-twocount-centre
KNOTES="Changes one thing from the two-count correction (P1-s: told red's and blue's counts separately, trained on 7,274 equal and 7,278 unequal-count touching scenes): the object-centre head is added at weight 10, as in the best correction. Why: the centre head gave the best counts on equal scenes, and the two-count input is what lets the correction be asked for unequal counts. Bar: on the unequal-count cases, counts right at least 5 percentage points above the plain two-count run; on the 626 equal test cases, within 10 of the centre head alone."
T=$(sbatch --parsable --no-requeue --job-name=$RK --time=22:00:00 --exclude=$EX $HERE/paper1_gpu.sbatch $RK \
  paper1_twocount_centre.py train --run $RK --positives $P/$PLAIN/pack --seed 0 --updates 48000 --width 192 --gpu-hours-stop 16 \
    --two-count --centre-weight 10 --centre-maps $MAPS --eval-every 1000 \
    --wandb-title "Two-count correction with the object-centre head" --wandb-notes "$KNOTES" \
    --wandb-tags "P1-ak,two-count,centre-head,paper1" --wandb-group "count fixes")
log "P1-ak training: $T ($RK, bigbatch, 22 h)"

READF=$P/$RK/rows,$CT/rows,$TWICE/rows,$P/paper1-first-row-paste-lower
id=$(sbatch --parsable $BATCH --dependency=afterok:$T --time=06:00:00 --job-name=$RK-read $HERE/paper1_gpu.sbatch $RK \
  paper1_interaction.py sample --run $RK/rows --checkpoint $P/$RK/interaction.pt --delta-applications 2 $EVAL \
  + paper1_overlap_stats.py --run $RK/read --pictures $READF --red-dir $P/paper1-first-lone-red --blue-dir $P/paper1-first-lone-blue $ME $EVAL \
  + paper1_sample.py contact --run $RK/read --folders $READF $ME $EVAL \
  + paper1_count_read.py read --run $RK/read --folders $READF $ME $EVAL \
  + paper1_mixed_counts.py methoda --run $RK/mixed/methodA-twice --checkpoint $P/$RK/interaction.pt --delta-applications 2 $MIX \
  + paper1_mixed_counts.py read --run $RK/mixed/read --folders $Q/paste,$Q/methodA-twice,$P/$RK/mixed/methodA-twice \
      --red-dir $Q/lone-red --blue-dir $Q/lone-blue $MIX \
  + paper1_wandb_read.py --run $RK/wandb-read --read $P/$RK/read/count-read.json --pictures $P/$RK/rows \
      --reference $P/$RK/read/count-read.json --reference-pictures $CT/rows \
      --title "Two-count correction with the object-centre head: read on the 626 test cases" --notes "$KNOTES" \
      --tags "P1-ak,two-count,centre-head,paper1,read" --group "count fixes")
log "P1-ak 626 test cases and unequal-count read: $id ($RK/rows, $RK/mixed, after $T)"

id=$(sbatch --parsable $BATCH --dependency=afterok:$T --time=03:00:00 --job-name=$RK-screen $HERE/paper1_gpu.sbatch $RK \
  paper1_interaction.py sample --run $RK/screen --checkpoint $P/$RK/interaction.pt --delta-applications 2 $TUNE \
  + paper1_count_read.py read --run $RK/screen-read $ME --folders $P/$RK/screen $TUNE \
  + paper1_wandb_read.py --run $RK/screen-wandb --read $P/$RK/screen-read/count-read.json --reference $UNIFORM \
      --title "Two-count correction with the object-centre head: 384 tuning cases" --notes "$KNOTES" \
      --tags "P1-ak,screen,paper1" --group "count fixes")
log "P1-ak 384 tuning screen: $id ($RK/screen, after $T)"

R1=$(sbatch --parsable $BATCH_P1X --dependency=afterok:$T --time=04:00:00 --job-name=$RK-repair-screen $HERE/paper1_gpu.sbatch $RK \
  paper1_layout_repair.py sample --run $RK/repair-screen --checkpoint $P/$RK/interaction.pt $REPAIR $TUNE \
  + paper1_count_read.py read --run $RK/repair-screen-read $ME --folders $P/$RK/repair-screen $TUNE)
log "P1-ak 384 tuning screen with layout repair: $R1 ($RK/repair-screen, after $T, REPO $P1X)"
R2=$(sbatch --parsable $BATCH_P1X --dependency=afterok:$T --time=08:00:00 --job-name=$RK-repair-rows $HERE/paper1_gpu.sbatch $RK \
  paper1_layout_repair.py sample --run $RK/repair-rows --checkpoint $P/$RK/interaction.pt $REPAIR $EVAL \
  + paper1_count_read.py read --run $RK/repair-read $ME --folders $P/$RK/repair-rows,$B442 $EVAL)
log "P1-ak 626 test cases with layout repair: $R2 ($RK/repair-rows, read beside B442, after $T, REPO $P1X)"
id=$(sbatch --parsable $BATCH --dependency=afterok:$R1:$R2 --time=01:00:00 --job-name=$RK-repair-wandb $HERE/paper1_gpu.sbatch $RK \
  paper1_wandb_read.py --run $RK/repair-screen-wandb --read $P/$RK/repair-screen-read/count-read.json --reference $UNIFORM \
      --title "Two-count correction with the object-centre head and layout repair: 384 tuning cases" --notes "$KNOTES" \
      --tags "P1-ak,screen,layout-repair,paper1" --group "count fixes" \
  + paper1_wandb_read.py --run $RK/repair-wandb --read $P/$RK/repair-read/count-read.json --pictures $P/$RK/repair-rows \
      --reference $P/$RK/repair-read/count-read.json --reference-pictures $B442 \
      --title "Two-count correction with the object-centre head and layout repair: 626 test cases" --notes "$KNOTES" \
      --tags "P1-ak,layout-repair,paper1,read" --group "count fixes")
log "P1-ak repair reads to W&B: $id (after $R1 and $R2)"
