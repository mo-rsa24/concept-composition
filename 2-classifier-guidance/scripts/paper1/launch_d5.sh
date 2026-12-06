#!/bin/bash
# Paper 1, design D5: the minimum joint set pilot at 100 and 500 scenes, under the EXP-G-04 protocol (paper1_d5.py's docstring holds
# the design, the protocol's budget and every choice). Approved on supervisor.md, entry "the owner gave their direct yes ... EXP-G-06
# ... and D5"; registered in artifacts/notes/paper-1-investigation/review-experiment-designs.md (commit 95dee0cd).
#
#   bash launch_d5.sh smoke    one batch job: the correction's micro-batch split check (CPU unsplit against CPU and GPU split), a
#                              straight 40-update correction against one stopped at 20 and resumed, EDM2's accumulation check, a
#                              joint smoke training in two parts (6,144 then 12,288 images), its validation and 4 pictures, and the
#                              read on existing picture folders
#   bash launch_d5.sh smoke-joint  the smoke's joint half again, in paper1-d5-smoke/joint32 (after job 100609 ran out of memory at 64
#                              images per pass), then the read on existing picture folders
#   bash launch_d5.sh launch   the five trainings in three chains (one job running per chain, so at most three at once), each
#                              training in two one-day parts (the second exits at once if the first finished), then each model's
#                              pictures on the 384 and the 626, then the read
#
# Run from a worktree pinned at the committed code; that worktree is REPO for the jobs. Batch partition (RTX 3060, 12 GB).
# Ids are appended to /datasets/mmolefe/poe_repair_min/paper1/launch/d5.submitted.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
EX=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
BATCH="--parsable --no-requeue --partition=batch --exclude=$EX --export=ALL,FREE_MIN_MIB=10000,REPO=$WT"
G=$HERE/paper1_gpu.sbatch
D=paper1_d5.py
OUTF=$P/launch/d5.submitted.txt
MICRO=${MICRO:-2}          # the correction's chunks per update on a 12 GB card (the smoke's split check covers this number)
BATCH_GPU=${BATCH_GPU:-32} # the joint model's images per pass (EDM2 accumulates 256 per update); 64 ran out of memory on a 3060 (job 100609)
PART=22                    # one-day parts: each training part stops after this many hours and the next continues it

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
COMMIT=$(git -C "$WT" rev-parse --short HEAD)

case "${1:-}" in
smoke)
  S=paper1-d5-smoke
  mkdir -p $P/$S
  cat > $P/$S/pictures-override.json <<EOF
{"corr-n100": {"384": "$P/paper1-p1u-schedule-uniform/rows", "626": "$P/paper1-methodA-joint4-w192-u48k-centre-twice/rows"},
 "corr-n500": {"384": "$P/paper1-p1u-schedule-uniform/rows", "626": "$P/paper1-methodA-joint4-w192-u48k-centre-twice/rows"},
 "joint-n100": {"384": "$P/paper1-p1u-schedule-uniform/rows", "626": "$P/paper1-joint-rival/rows"},
 "joint-n500": {"384": "$P/paper1-p1u-schedule-uniform/rows", "626": "$P/paper1-joint-rival/rows"},
 "joint-full": {"384": "$P/paper1-p1u-schedule-uniform/rows", "626": "$P/paper1-joint-rival/rows"}}
EOF
  for r in split corr-a corr-b joint joint/rows read; do mkdir -p $P/$S/$r; done
  JS="--images 12288 --snapshot-at 6144,12288 --status 3072 --checkpoint-images 6144 --batch-gpu $BATCH_GPU"
  id=$(sbatch $BATCH --time=04:00:00 --job-name=$S $G $S \
    $D corr-split-check --run $S/split --micro $MICRO --cpu \
    + $D corr-split-check --run $S/split --micro $MICRO \
    + $D corr-split-compare --run $S/split \
    + $D corr-train --run $S/corr-a --subset d0-n100 --updates 40 --val-every 20 --patience 0 --micro-batches $MICRO --no-wandb \
    + $D corr-train --run $S/corr-b --subset d0-n100 --updates 40 --val-every 20 --patience 0 --micro-batches $MICRO --no-wandb --stop-at 20 \
    + $D corr-train --run $S/corr-b --subset d0-n100 --updates 40 --val-every 20 --patience 0 --micro-batches $MICRO --no-wandb --resume \
    + $D corr-compare --run $S/split --a $S/corr-a --b $S/corr-b \
    + $D joint-split-check --run $S/split \
    + $D joint-pack --run $S/joint --subset d0-n100 \
    + $D joint-train --run $S/joint $JS --part-hours 0.04 \
    + $D joint-train --run $S/joint $JS \
    + $D joint-validate --run $S/joint --no-wandb \
    + paper1_joint_model.py sample --run $S/joint/rows --model $P/$S/joint --seeds 20000-20003 --counts 1,3 \
    + $D read --run $S/read --no-wandb --pictures-override $P/$S/pictures-override.json)
  log "D5 smoke from $COMMIT in $WT: $id ($S, batch)"
  ;;
smoke-joint)
  S=paper1-d5-smoke
  for r in joint32 joint32/rows read; do mkdir -p $P/$S/$r; done
  JS="--images 12288 --snapshot-at 6144,12288 --status 3072 --checkpoint-images 6144 --batch-gpu $BATCH_GPU"
  id=$(sbatch $BATCH --time=02:00:00 --job-name=$S-joint32 $G $S \
    $D joint-pack --run $S/joint32 --subset d0-n100 \
    + $D joint-train --run $S/joint32 $JS --part-hours 0.04 \
    + $D joint-train --run $S/joint32 $JS \
    + $D joint-validate --run $S/joint32 --no-wandb \
    + paper1_joint_model.py sample --run $S/joint32/rows --model $P/$S/joint32 --seeds 20000-20003 --counts 1,3 \
    + $D read --run $S/read --no-wandb --pictures-override $P/$S/pictures-override.json)
  log "D5 smoke, joint half at $BATCH_GPU per pass, from $COMMIT in $WT: $id ($S/joint32, batch)"
  ;;
launch)
  for r in corr-n100 corr-n500 joint-n100 joint-n500 joint-full read; do mkdir -p $P/paper1-d5-$r; done
  for r in corr-n100 corr-n500 joint-n100 joint-n500 joint-full; do mkdir -p $P/paper1-d5-$r/rows-384 $P/paper1-d5-$r/rows-626; done
  BAR="Bar (fixed on the design page): supports the claim if at 100 or at 500 scenes the correction's M (both counts right by the learned counter and contact by the pixel rule, single try, no repair, on the 626) is at least 0.05 above the joint model's with paired McNemar p below 0.05; null if inside 0.05 at both sizes; against if the joint model leads by 0.05 or more at both."
  WHY="Why: the paper's claim that the correction on frozen experts needs less joint data than a joint model, tested at small sizes."
  title() { case $1 in corr-*) echo "D5: the correction with its centre head on ${1#corr-n} joint scenes";;
                       joint-full) echo "D5: the joint model from scratch on all 6,546 joint scenes (the protocol's target)";;
                       joint-*) echo "D5: the joint model from scratch on ${1#joint-n} joint scenes";; esac; }
  SEEDS384="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 128"
  SEEDS626="--split $SPLIT --set evaluation --side touching --counts 1,2,3"
  after=""
  LAST=""
  chain() {  # chain <names...>: each training's two parts, then its pictures, one after another
    local prev="" name R sub T1 T2 S
    for name in "$@"; do
      R=paper1-d5-$name
      case $name in corr-n100) sub=d0-n100;; corr-n500) sub=d0-n500;; joint-n100) sub=d0-n100;; joint-n500) sub=d0-n500;; joint-full) sub=full;; esac
      local dep=${prev:+--dependency=afterany:$prev}
      NOTES="$(title $name). $WHY $BAR"
      if [[ $name == corr-* ]]; then
        TRAIN=($D corr-train --run $R --subset $sub --micro-batches $MICRO --resume --part-hours $PART
               --wandb-title "$(title $name)" --wandb-notes "$NOTES" --wandb-tags "D5,EXP-G-04,paper1,minimum-joint-set" --wandb-group "D5")
        PICS=($D check-finished --run $R
              + paper1_interaction.py sample --run $R/rows-384 --checkpoint $P/$R/interaction.pt --delta-applications 2 $SEEDS384
              + paper1_interaction.py sample --run $R/rows-626 --checkpoint $P/$R/interaction.pt --delta-applications 2 $SEEDS626)
      else
        TRAIN=($D joint-pack --run $R --subset $sub + $D joint-train --run $R --batch-gpu $BATCH_GPU --part-hours $PART)
        PICS=($D check-finished --run $R
              + $D joint-validate --run $R --wandb-title "$(title $name): validation on the 300" --wandb-notes "$NOTES"
                  --wandb-tags "D5,EXP-G-04,paper1,minimum-joint-set" --wandb-group "D5"
              + paper1_joint_model.py sample --run $R/rows-384 --model $P/$R $SEEDS384
              + paper1_joint_model.py sample --run $R/rows-626 --model $P/$R $SEEDS626)
      fi
      T1=$(sbatch $BATCH $dep --time=23:50:00 --job-name=$R-part1 $G $R "${TRAIN[@]}")
      log "D5 $name training part 1: $T1 ($R${prev:+, after $prev})"
      T2=$(sbatch $BATCH --dependency=afterany:$T1 --time=23:50:00 --job-name=$R-part2 $G $R "${TRAIN[@]}")
      log "D5 $name training part 2: $T2 (after $T1; exits at once if part 1 finished)"
      S=$(sbatch $BATCH --dependency=afterany:$T2 --time=04:00:00 --job-name=$R-pictures $G $R "${PICS[@]}")
      log "D5 $name pictures on the 384 and the 626: $S (after $T2)"
      prev=$S
    done
    LAST=$prev
  }
  chain corr-n100 corr-n500;  A=$LAST
  chain joint-n100 joint-n500; B=$LAST
  chain joint-full;            C=$LAST
  RD=paper1-d5-read
  id=$(sbatch $BATCH --dependency=afterany:$A:$B:$C --time=04:00:00 --job-name=$RD $G $RD \
    $D read --run $RD --wandb-title "D5: the minimum joint set pilot, reads on the 384 and the 626" \
      --wandb-notes "Counts right, contact and M per model on the 384 and the 626; paired McNemar at 100 and 500 scenes; KID on the 384; nearest-training-scene distances. $BAR" \
      --wandb-tags "D5,EXP-G-04,paper1,read" --wandb-group "D5")
  log "D5 read: $id ($RD, after $A, $B and $C)"
  ;;
*) echo "usage: launch_d5.sh smoke | launch"; exit 2;;
esac
