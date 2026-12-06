#!/bin/bash
# Paper 1, design D30: the rival that D14 is read against (artifacts/notes/paper-1-investigation/review-experiment-designs.md,
# section "D30: ...", commits 49d764f1 and 946b3e41; the owner's yes and the supervisor's reading on supervisor.md, 2026-12-06
# 14:29 UTC). paper1_d30.py's docstring holds every choice. This launcher trains; sampling is a separate step the supervisor starts.
#
#   bash launch_d30.sh checks   one batch job, paper1-d30-checks: selftest; update 1 and 4 of EDM2's own loop in D5's mode, D30
#                               without augmentation, and the augmented network with every draw "left as it is" (plus D30 with
#                               augmentation and D5's script, reported); an augmented smoke base straight against one stopped and
#                               resumed; a plain smoke base; EXP-G-06's start identity on both; an augmented 40-update fine-tune
#                               straight against one stopped at 20 and resumed. Each command stops the job on a failure.
#   bash launch_d30.sh train <checks job id>
#                               after the checks job succeeds (afterok), three chains, one job running per chain (at most three of
#                               this design's jobs at once):
#                                 chain 1: base n1000, two one-day parts (the second validates); its layout fine-tune, two parts;
#                                          then cell n500's fine-tune on D5's paper1-d5-joint-n500 (also after D5's job
#                                          $D5_N500_LAST, which validates it), two parts, after base-reuse-check
#                                 chain 2: base n1000-aug, then its fine-tune
#                                 chain 3: base n500-aug, then its fine-tune
#                               A fine-tune's first part runs its zero-update run and EXP-G-06's start identity first (the fine-tune
#                               refuses to start without them).
#
# Run from a worktree pinned at the committed code; that worktree is REPO for the jobs. Batch partition (RTX 3060, 12 GB).
# Ids are appended to /datasets/mmolefe/poe_repair_min/paper1/launch/d30.submitted.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
EX=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
BATCH="--parsable --no-requeue --partition=batch --exclude=$EX --export=ALL,FREE_MIN_MIB=10000,REPO=$WT"
G=$HERE/paper1_gpu.sbatch
D=paper1_d30.py
OUTF=$P/launch/d30.submitted.txt
PART=22                    # one-day parts
D5_N500_LAST=${D5_N500_LAST:-100635}           # D5's joint-n500 pictures job, which runs its joint-validate (launch/d5.submitted.txt)
CK=paper1-d30-checks

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $D paper1_d30_edm2.py paper1_d30_edm2_train.py; do
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$f >/dev/null || { echo "ABORT: $f is not committed"; exit 3; }
done
for f in $P/paper1-pack-joint4-touching/centre-maps.pt $P/paper1-g04-subsets/subsets.json $P/paper1-g04-subsets/d0-n500.txt \
         $P/paper1-g04-subsets/d0-n1000.txt $P/paper1-g04-subsets/validation-300.txt $P/paper1-exp-g04-protocol/protocol.json; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
COMMIT=$(git -C "$WT" rev-parse --short HEAD)

BAR="Bar (fixed on the design page, blind round on the 626, each D14 set against its rival on one sheet): supports the correction at this N if ahead by more than 10 on counts or contact, neither more than 5 behind, paired test p below 0.05; against if the rival is ahead by more than 10 on either; inconclusive otherwise."
WHY="Why: the fair rival for the data claim, a joint model given the same layouts and trained only on the same 500 or 1,000 joint scenes the same way."
title() {  # title <base|layout> <cell>
  local what=$1 cell=$2 n=${2%-aug} aug="without augmentation"
  [[ $cell == *-aug ]] && aug="with augmentation"
  n=${n#n}
  if [ $what = base ]; then echo "D30: the joint model from scratch on $n joint scenes, $aug"
  else echo "D30: EXP-G-06's layout fine-tune of the $n-scene joint model, $aug"; fi
}

case "${1:-}" in
checks)
  [ ! -e $P/$CK ] || { echo "ABORT: $P/$CK exists; never overwrite"; exit 3; }
  for r in selftest pack first-update base-a base-b base-p base-resume ft-aug/zero ft-aug/check-start ft-aug-b ft-resume \
           ft-plain/zero ft-plain/check-start; do mkdir -p $P/$CK/$r; done
  SB="--images 4096 --snapshot-at 2048,4096 --status 512 --checkpoint-images 1024"
  FT="--cell n500-aug --base-run $CK/base-a --updates 40 --snap-every 20 --no-wandb"
  id=$(sbatch $BATCH --time=03:00:00 --job-name=$CK $G $CK \
    $D selftest --run $CK/selftest \
    + $D base-pack --run $CK/pack --subset d0-n500 \
    + $D first-update --run $CK/first-update --pack $CK/pack \
    + $D base-pack --run $CK/base-a --subset d0-n500 \
    + $D base-train --run $CK/base-a --augment $SB --deterministic \
    + $D base-pack --run $CK/base-b --subset d0-n500 \
    + $D base-train --run $CK/base-b --augment $SB --deterministic --slice-nimg 2048 \
    + $D base-train --run $CK/base-b --augment $SB --deterministic \
    + $D base-compare --run $CK/base-resume --a $CK/base-a --b $CK/base-b \
    + $D base-validate --run $CK/base-a --no-wandb \
    + $D base-pack --run $CK/base-p --subset d0-n500 \
    + $D base-train --run $CK/base-p $SB \
    + $D base-validate --run $CK/base-p --no-wandb \
    + $D ft-train --cell n500-aug --base-run $CK/base-a --run $CK/ft-aug/zero --updates 0 --no-wandb \
    + $D ft-check-start --cell n500-aug --base-run $CK/base-a --run $CK/ft-aug/check-start --zero-run $CK/ft-aug/zero \
    + $D ft-train $FT --run $CK/ft-aug \
    + $D ft-train $FT --run $CK/ft-aug-b --no-gate --stop-at 20 \
    + $D ft-train $FT --run $CK/ft-aug-b --no-gate --resume \
    + $D ft-compare --run $CK/ft-resume --a $CK/ft-aug --b $CK/ft-aug-b \
    + $D ft-train --cell n500 --base-run $CK/base-p --run $CK/ft-plain/zero --updates 0 --no-wandb \
    + $D ft-check-start --cell n500 --base-run $CK/base-p --run $CK/ft-plain/check-start --zero-run $CK/ft-plain/zero)
  log "D30 checks from $COMMIT in $WT: $id ($CK, batch)"
  ;;
train)
  CHECKS=${2:?give the checks job id}
  for c in n1000 n1000-aug n500-aug; do [ ! -e $P/paper1-d30-base-$c/train.json ] || { echo "ABORT: base $c already trained"; exit 3; }; done
  for c in n1000 n1000-aug n500-aug; do mkdir -p $P/paper1-d30-base-$c; done
  for c in n1000 n1000-aug n500-aug n500; do mkdir -p $P/paper1-d30-layout-$c/zero $P/paper1-d30-layout-$c/check-start; done
  mkdir -p $P/paper1-d30-layout-n500/reuse
  base() {  # base <cell> <dependency>; sets LAST
    local cell=$1 dep=$2 R=paper1-d30-base-$1 sub aug=""
    case $cell in n1000*) sub=d0-n1000;; n500*) sub=d0-n500;; esac
    [[ $cell == *-aug ]] && aug=--augment
    local TRAIN=($D base-pack --run $R --subset $sub + $D base-train --run $R $aug --part-hours $PART)
    local VAL=($D base-validate --run $R --wandb-title "$(title base $cell): validation on the 300"
               --wandb-notes "$(title base $cell). $WHY $BAR" --wandb-tags "D30,EXP-G-04,paper1,minimum-joint-set,base" --wandb-group "D30")
    local a b
    a=$(sbatch $BATCH --dependency=$dep --time=23:50:00 --job-name=$R-part1 $G $R "${TRAIN[@]}")
    log "D30 $cell base part 1: $a ($R, after $dep)"
    b=$(sbatch $BATCH --dependency=afterany:$a --time=23:50:00 --job-name=$R-part2 $G $R "${TRAIN[@]}" + "${VAL[@]}")
    log "D30 $cell base part 2 and its validation on the 300: $b (after $a; training exits at once if part 1 finished)"
    LAST=$b
  }
  layout() {  # layout <cell> <dependency>; sets LAST
    local cell=$1 dep=$2 L=paper1-d30-layout-$1
    local FT=($D ft-train --cell $cell --run $L --resume --part-hours $PART
              --wandb-group "D30" --wandb-tags "D30,paper1,layout,stage-2,batch-3060" --wandb-title "$(title layout $cell)"
              --wandb-notes "$(title layout $cell): EXP-G-06's fine-tune (13,000 updates of 64) on the subset's scenes and layouts only, from the base's kept snapshot. $WHY $BAR")
    local PRE=($D ft-train --cell $cell --run $L/zero --updates 0 --no-wandb
               + $D ft-check-start --cell $cell --run $L/check-start --zero-run $L/zero)
    [ $cell = n500 ] && PRE=($D base-reuse-check --run $L/reuse + "${PRE[@]}")
    local a b
    a=$(sbatch $BATCH --dependency=$dep --time=23:50:00 --job-name=$L-part1 $G $L "${PRE[@]}" + "${FT[@]}")
    log "D30 $cell layout fine-tune part 1 (start checks, then the fine-tune): $a ($L, after $dep)"
    b=$(sbatch $BATCH --dependency=afterany:$a --time=23:50:00 --job-name=$L-part2 $G $L "${FT[@]}")
    log "D30 $cell layout fine-tune part 2: $b (after $a; exits at once if part 1 finished)"
    LAST=$b
  }
  base n1000 afterok:$CHECKS;      layout n1000 afterok:$LAST
  layout n500 afterany:$LAST:$D5_N500_LAST
  base n1000-aug afterok:$CHECKS;  layout n1000-aug afterok:$LAST
  base n500-aug afterok:$CHECKS;   layout n500-aug afterok:$LAST
  ;;
*) echo "usage: bash launch_d30.sh checks | train <checks job id>"; exit 2;;
esac
