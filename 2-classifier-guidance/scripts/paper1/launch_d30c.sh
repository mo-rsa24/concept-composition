#!/bin/bash
# Paper 1, design D30c: each side's better recipe, at a second training seed (artifacts/notes/paper-1-investigation/
# review-experiment-designs.md, section "D30c: ..."; the owner's yes in e8f72106). paper1_d30c.py's docstring holds every choice,
# including where each recipe sets its seed and what the second seed is.
#
#   bash launch_d30c.sh checks   one batch job, paper1-d30c-checks: the identity of the four trainings (scene list SHA-256 and
#                                augmentation flag against the seed-0 set, resolved settings differing only in the seed, training code
#                                equal to the pinned commits); the joint-model wrapper at seed 0 against D30's own check runs (an
#                                augmented smoke base against paper1-d30-checks/base-a, a 40-update fine-tune against ft-aug) and at
#                                seed 1 (EDM2's seed 20261125, other weights; other draws). Each command stops the job on a failure.
#   bash launch_d30c.sh train <checks job id>
#                                after the checks job succeeds (afterok), three lanes, one job running per lane (at most three of
#                                this design's jobs at once). Every stage is two parts of at most 23:50 (the second resumes or exits at
#                                once); every part starts with the cell's identity. Hours are the seed-0 sets' measured ones on a 3060.
#                                  lane 1: correction n1000-aug (11.3 h), its fine-tune (9.8 h)
#                                  lane 2: joint base n500-aug (11.7 h), its fine-tune (5.6 h), then the correction n500's fine-tune
#                                          (9.5 h; also after lane 3's correction n500, afterok)
#                                  lane 3: correction n500 (7.5 h), joint base n1000 (11.9 h), its fine-tune (5.0 h)
#                                A stage waits afterok on the stage it starts from and afterany on the job before it in its lane.
#
# Run from a worktree pinned at the committed code; that worktree is REPO for the jobs. Batch partition (RTX 3060, 12 GB; the joint
# model runs 32 per pass, accumulated to 256). Ids are appended to /datasets/mmolefe/poe_repair_min/paper1/launch/d30c.submitted.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
EX=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
BATCH="--parsable --no-requeue --partition=batch --exclude=$EX --export=ALL,FREE_MIN_MIB=10000,REPO=$WT"
G=$HERE/paper1_gpu.sbatch
X=paper1_d30c.py
OUTF=$P/launch/d30c.submitted.txt
PART=22
CK=paper1-d30c-checks

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $X paper1_d30.py paper1_d30_edm2.py paper1_d30_edm2_train.py paper1_d14.py; do
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$f >/dev/null || { echo "ABORT: $f is not committed"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
COMMIT=$(git -C "$WT" rev-parse --short HEAD)

BAR="Bar (fixed on the design page, blind round on the 626, all eight sets on one sheet): per cell, supports the correction if its lower seed is above the joint model's higher seed on counts right, the mean lead is more than 10, and its mean contact is no more than 5 behind; against if the joint model's mean is ahead by more than 10 on counts right or contact; inconclusive otherwise."
WHY="Why: whether the correction's count lead at 500 and 1,000 joint scenes, each side with its better recipe on D30's sheet, exceeds the spread between training seeds on both sides."

case "${1:-}" in
checks)
  [ ! -e $P/$CK ] || { echo "ABORT: $P/$CK exists; never overwrite"; exit 3; }
  for r in identity-joint-n500-aug identity-joint-n1000 identity-corr-n500 identity-corr-n1000-aug base-s0 base-s1 ft-s0 ft-s1 compare; do
    mkdir -p $P/$CK/$r
  done
  SB="--augment --images 4096 --snapshot-at 2048,4096 --status 512 --checkpoint-images 1024 --deterministic"
  FT="--cell n500-aug --base-run paper1-d30-checks/base-a --updates 40 --snap-every 20 --no-wandb --no-gate"
  id=$(sbatch $BATCH --time=03:00:00 --job-name=$CK $G $CK \
    $X identity --cell joint-n500-aug --run $CK/identity-joint-n500-aug \
    + $X identity --cell joint-n1000 --run $CK/identity-joint-n1000 \
    + $X identity --cell corr-n500 --run $CK/identity-corr-n500 \
    + $X identity --cell corr-n1000-aug --run $CK/identity-corr-n1000-aug \
    + $X joint --as-seed 0 base-pack --run $CK/base-s0 --subset d0-n500 \
    + $X joint --as-seed 0 base-train --run $CK/base-s0 $SB \
    + $X base-compare-ref --run $CK/compare --a $CK/base-s0 --ref paper1-d30-checks/base-a --expect same --seed 20261124 \
    + $X joint --as-seed 1 base-pack --run $CK/base-s1 --subset d0-n500 \
    + $X joint --as-seed 1 base-train --run $CK/base-s1 $SB \
    + $X base-compare-ref --run $CK/compare --a $CK/base-s1 --ref paper1-d30-checks/base-a --expect differ --seed 20261125 \
    + $X joint --as-seed 0 ft-train $FT --run $CK/ft-s0 \
    + $X ft-compare-ref --run $CK/compare --a $CK/ft-s0 --ref paper1-d30-checks/ft-aug --expect same \
    + $X joint --as-seed 1 ft-train $FT --run $CK/ft-s1 \
    + $X ft-compare-ref --run $CK/compare --a $CK/ft-s1 --ref paper1-d30-checks/ft-aug --expect differ)
  log "D30c checks from $COMMIT in $WT: $id ($CK, batch)"
  ;;
train)
  CHECKS=${2:?give the checks job id}
  for c in n500-aug n1000; do
    [ ! -e $P/paper1-d30c-joint-base-$c-s1/train.json ] || { echo "ABORT: joint base $c already trained"; exit 3; }
    mkdir -p $P/paper1-d30c-joint-base-$c-s1/identity $P/paper1-d30c-joint-ft-$c-s1/{zero,check-start,identity}
  done
  for c in n500 n1000-aug; do
    [ ! -e $P/paper1-d30c-corr-$c-s1/train.json ] || { echo "ABORT: correction $c already trained"; exit 3; }
    mkdir -p $P/paper1-d30c-corr-$c-s1/identity $P/paper1-d30c-corr-ft-$c-s1/{zero,check-start,identity}
  done
  label() {  # label <kind> <cell>
    local n=${2%-aug} aug="without flips and shifts"; [[ $2 == *-aug ]] && aug="with flips and shifts"; n=${n#n}
    case $1 in
      joint-base) echo "D30c: the joint model from scratch on $n joint scenes, $aug, training seed 1";;
      joint-ft)   echo "D30c: EXP-G-06's layout fine-tune of the $n-scene joint model, $aug, training seed 1";;
      corr)       echo "D30c: the correction with its centre head on $n joint scenes, $aug, training seed 1";;
      corr-ft)    echo "D30c: D11's layout fine-tune on the $n-scene correction, $aug, training seed 1";;
    esac
  }
  submit() {  # submit <dependency> <job name> <run> <command...>; prints the id
    local dep=$1 name=$2 run=$3; shift 3
    sbatch $BATCH --dependency=$dep --time=23:50:00 --job-name=$name $G $run "$@"
  }
  joint_base() {  # joint_base <cell> <dependency>; sets LAST
    local c=$1 R=paper1-d30c-joint-base-$1-s1 sub aug="" a b
    case $c in n1000*) sub=d0-n1000;; n500*) sub=d0-n500;; esac
    [[ $c == *-aug ]] && aug=--augment
    local ID=($X identity --cell joint-$c --run $R/identity)
    local TRAIN=($X joint base-pack --run $R --subset $sub + $X joint base-train --run $R $aug --part-hours $PART)
    a=$(submit $2 $R-part1 $R "${ID[@]}" + "${TRAIN[@]}")
    log "D30c joint $c base part 1: $a ($R, after $2)"
    b=$(sbatch $BATCH --dependency=afterany:$a --time=23:50:00 --job-name=$R-part2 $G $R "${ID[@]}" + "${TRAIN[@]}" \
        + $X joint base-validate --run $R --wandb-group D30c --wandb-tags "D30c,paper1,minimum-joint-set,seed-1,base" \
          --wandb-title "$(label joint-base $c): validation on the 300" --wandb-notes "$(label joint-base $c). $WHY $BAR")
    log "D30c joint $c base part 2 and its validation on the 300: $b (after $a; training exits at once if part 1 finished)"
    LAST=$b
  }
  joint_ft() {  # joint_ft <cell> <dependency>; sets LAST
    local c=$1 L=paper1-d30c-joint-ft-$1-s1 B=paper1-d30c-joint-base-$1-s1 a b
    local ID=($X identity --cell joint-$c --run $L/identity)
    local FTC=($X joint ft-train --cell $c --base-run $B --run $L --resume --part-hours $PART --wandb-group D30c
               --wandb-tags "D30c,paper1,layout,stage-2,batch-3060,seed-1" --wandb-title "$(label joint-ft $c)"
               --wandb-notes "$(label joint-ft $c): EXP-G-06's fine-tune (13,000 updates of 64) on the subset's scenes and layouts only, from the base's kept snapshot. $WHY $BAR")
    local PRE=($X joint ft-train --cell $c --base-run $B --run $L/zero --updates 0 --no-wandb
               + $X joint ft-check-start --cell $c --base-run $B --run $L/check-start --zero-run $L/zero)
    a=$(submit $2 $L-part1 $L "${ID[@]}" + "${PRE[@]}" + "${FTC[@]}")
    log "D30c joint $c fine-tune part 1 (identity, start checks, then the fine-tune): $a ($L, after $2)"
    b=$(sbatch $BATCH --dependency=afterany:$a --time=23:50:00 --job-name=$L-part2 $G $L "${ID[@]}" + "${FTC[@]}")
    log "D30c joint $c fine-tune part 2: $b (after $a; exits at once if part 1 finished)"
    LAST=$b
  }
  corr() {  # corr <cell> <dependency>; sets LAST
    local c=$1 R=paper1-d30c-corr-$1-s1 a b
    local ID=($X identity --cell corr-$c --run $R/identity)
    local TRAIN=($X corr-train --cell $c --run $R --wandb-group D30c --wandb-tags "D30c,EXP-G-04,paper1,minimum-joint-set,stage-1,seed-1"
                 --wandb-title "$(label corr $c)" --wandb-notes "$(label corr $c). $WHY $BAR")
    a=$(submit $2 $R-part1 $R "${ID[@]}" + "${TRAIN[@]}")
    log "D30c correction $c part 1: $a ($R, after $2)"
    b=$(sbatch $BATCH --dependency=afterany:$a --time=23:50:00 --job-name=$R-part2 $G $R "${ID[@]}" + "${TRAIN[@]}")
    log "D30c correction $c part 2: $b (after $a; exits at once if part 1 finished)"
    LAST=$b
  }
  corr_ft() {  # corr_ft <cell> <dependency>; sets LAST
    local c=$1 L=paper1-d30c-corr-ft-$1-s1 a b
    local ID=($X identity --cell corr-$c --run $L/identity)
    local FTC=($X corr-ft --cell $c --run $L --wandb-group D30c --wandb-tags "D30c,paper1,layout,stage-2,batch-3060,seed-1"
               --wandb-title "$(label corr-ft $c)"
               --wandb-notes "$(label corr-ft $c): D11's fine-tune (P1-cb's control plus the layout input; 13,000 updates) on the subset's scenes and layouts only. $WHY $BAR")
    local PRE=($X corr-ft --cell $c --run $L/zero --zero + $X corr-check-start --cell $c --run $L/check-start --zero-run $L/zero)
    a=$(submit $2 $L-part1 $L "${ID[@]}" + "${PRE[@]}" + "${FTC[@]}")
    log "D30c correction $c fine-tune part 1 (identity, start checks, then the fine-tune): $a ($L, after $2)"
    b=$(sbatch $BATCH --dependency=afterany:$a --time=23:50:00 --job-name=$L-part2 $G $L "${ID[@]}" + "${FTC[@]}" \
        + paper1_d14.py sampling-checkpoint --run $L)
    log "D30c correction $c fine-tune part 2 and the sampling file: $b (after $a)"
    LAST=$b
  }
  # lane 1
  corr n1000-aug afterok:$CHECKS;            corr_ft n1000-aug afterok:$LAST
  # lane 3 first (lane 2's last stage waits on its correction n500)
  corr n500 afterok:$CHECKS;                 C500=$LAST
  joint_base n1000 afterok:$CHECKS,afterany:$C500;      joint_ft n1000 afterok:$LAST
  # lane 2
  joint_base n500-aug afterok:$CHECKS;       joint_ft n500-aug afterok:$LAST
  corr_ft n500 afterok:$C500,afterany:$LAST
  ;;
*) echo "usage: bash launch_d30c.sh checks | train <checks job id>"; exit 2;;
esac
