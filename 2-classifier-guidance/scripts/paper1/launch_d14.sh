#!/bin/bash
# Paper 1, design D14: the best version trained on 500 and 1,000 joint scenes, with and without augmentation
# (artifacts/notes/paper-1-investigation/review-experiment-designs.md, section "D14: ...", commit 60d34085, and "D14's counter fixed
# before any build", commit 39156939; the owner's yes in 182effaf). paper1_d14.py's docstring holds every choice.
#
#   bash launch_d14.sh checks   one batch job, paper1-d14-checks: selftest; update 1 with augmentation split into 2 chunks against
#                               unsplit (CPU and GPU); the design's identity (update 1 with augmentation off against D5's functions,
#                               on d0-n1000 and d0-n500; the augmented network with every scene left as it is against the plain
#                               one); a 40-update augmented smoke run against one stopped at 20 and resumed; a stage-2 smoke on that
#                               smoke run (zero-update run, the start identities, 20 updates with augmentation, the sampling file);
#                               then the two subsets' counters (data, training, check). Each command stops the job on a failure.
#   bash launch_d14.sh train <checks job id>
#                               after the checks job succeeds (afterok), three chains, one job running per chain (at most three of
#                               this design's jobs at once):
#                                 chain 1: correction n1000, two one-day parts; its layout fine-tune, two parts; then cell n500's
#                                          fine-tune on D5's paper1-d5-corr-n500 (also after D5's job $D5_N500_LAST), two parts
#                                 chain 2: correction n1000-aug, two parts; its fine-tune, two parts
#                                 chain 3: correction n500-aug, two parts; its fine-tune, two parts
#                               A fine-tune's first part runs its zero-update run and the start identities first (the fine-tune
#                               refuses to start without them); its second part writes interaction-final-sampling.pt.
#
# Run from a worktree pinned at the committed code; that worktree is REPO for the jobs. Batch partition (RTX 3060, 12 GB).
# Ids are appended to /datasets/mmolefe/poe_repair_min/paper1/launch/d14.submitted.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
EX=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
BATCH="--parsable --no-requeue --partition=batch --exclude=$EX --export=ALL,FREE_MIN_MIB=10000,REPO=$WT"
G=$HERE/paper1_gpu.sbatch
D=paper1_d14.py
OUTF=$P/launch/d14.submitted.txt
MICRO=2                    # the correction's chunks per update on a 12 GB card (checked by the split check)
PART=22                    # one-day parts
PLAN=paper1-p1bz-ca-cb-prep/plan/plan.json    # D11's fine-tune: 13,000 updates, 2 micro-batches, 32.43 GPU-hours on a 3060
D5_N500=paper1-d5-corr-n500
D5_N500_LAST=${D5_N500_LAST:-100628}           # D5's corr-n500 training part 2 (launch/d5.submitted.txt)
CK=paper1-d14-checks

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$D >/dev/null || { echo "ABORT: $D is not committed"; exit 3; }
for f in $P/$PLAN $P/paper1-p1ai-counter/counter.pt $P/paper1-p1ai-counter/data.pt $P/paper1-pack-joint4-touching/centre-maps.pt \
         $P/paper1-g04-subsets/subsets.json $P/paper1-g04-subsets/d0-n500.txt $P/paper1-g04-subsets/d0-n1000.txt \
         $P/paper1-g04-subsets/validation-300.txt $P/paper1-exp-g04-protocol/protocol.json; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
COMMIT=$(git -C "$WT" rev-parse --short HEAD)

BAR="Bar (fixed on the design page, blind round on the 626, strict contact rule, five sets on one sheet): per set, target met if counts right at least 607 and contact at least 605; near if both at least 600; short if either below 600. Augmentation at each size: helps if counts or contact up by at least 10 and neither down by more than 5; null if both within 5; else a trade."
WHY="Why: how far the best version falls when its correction, layout fine-tune and counter see only 1,000 or 500 joint scenes (15 and 7.6 percent), and how much flips and shifts of those scenes recover."
title() {  # title <corr|layout> <cell>
  local what=$1 cell=$2 n=${2%-aug} aug="without augmentation"
  [[ $cell == *-aug ]] && aug="with augmentation"
  n=${n#n}
  if [ $what = corr ]; then echo "D14: the correction with its centre head on $n joint scenes, $aug"
  else echo "D14: D11's layout fine-tune on the $n-scene correction, $aug"; fi
}

case "${1:-}" in
checks)
  [ ! -e $P/$CK ] || { echo "ABORT: $P/$CK exists; never overwrite"; exit 3; }
  for r in selftest split smoke-a smoke-b ft-smoke counter-n500 counter-n1000; do mkdir -p $P/$CK/$r; done
  SMOKE="--subset d0-n1000 --augment --updates 40 --val-every 20 --patience 0 --micro-batches $MICRO --no-wandb"
  FS=$CK/ft-smoke
  id=$(sbatch $BATCH --time=02:00:00 --job-name=$CK $G $CK \
    $D selftest --run $CK/selftest \
    + $D corr-split-check --run $CK/split --micro $MICRO --cpu \
    + $D corr-split-check --run $CK/split --micro $MICRO \
    + paper1_d5.py corr-split-compare --run $CK/split \
    + $D corr-first-update --run $CK/first-update --subset d0-n1000 --micro $MICRO \
    + $D corr-first-update --run $CK/first-update --subset d0-n500 --micro $MICRO \
    + $D corr-train --run $CK/smoke-a $SMOKE \
    + $D corr-train --run $CK/smoke-b $SMOKE --stop-at 20 \
    + $D corr-train --run $CK/smoke-b $SMOKE --resume \
    + paper1_d5.py corr-compare --run $CK/split --a $CK/smoke-a --b $CK/smoke-b \
    + $D ft-train --cell n1000-aug --start-run $CK/smoke-a --run $FS/zero --updates 0 --no-wandb --eval-every 0 \
    + $D ft-check-start --cell n1000-aug --start-run $CK/smoke-a --run $FS/check-start --zero-run $FS/zero \
    + $D ft-train --cell n1000-aug --start-run $CK/smoke-a --run $FS --updates 20 --val-every 10 --micro-batches $MICRO \
        --no-wandb --eval-every 0 \
    + $D sampling-checkpoint --run $FS \
    + $D counter-data --run $CK/counter-n500 --subset d0-n500 \
    + $D counter-train --run $CK/counter-n500 --subset d0-n500 \
    + $D counter-check --run $CK/counter-n500 --subset d0-n500 \
    + $D counter-data --run $CK/counter-n1000 --subset d0-n1000 \
    + $D counter-train --run $CK/counter-n1000 --subset d0-n1000 \
    + $D counter-check --run $CK/counter-n1000 --subset d0-n1000)
  log "D14 checks from $COMMIT in $WT: $id ($CK, batch)"
  ;;
train)
  CHECKS=${2:?give the checks job id}
  for c in n1000 n1000-aug n500-aug; do mkdir -p $P/paper1-d14-corr-$c; done
  for c in n1000 n1000-aug n500-aug n500; do mkdir -p $P/paper1-d14-layout-$c/zero $P/paper1-d14-layout-$c/check-start; done
  mkdir -p $P/paper1-d14-layout-n500/reuse
  corr() {  # corr <cell> <dependency>; sets LAST
    local cell=$1 dep=$2 R=paper1-d14-corr-$1 sub aug=""
    case $cell in n1000*) sub=d0-n1000;; n500*) sub=d0-n500;; esac
    [[ $cell == *-aug ]] && aug=--augment
    local TRAIN=($D corr-train --run $R --subset $sub $aug --micro-batches $MICRO --resume --part-hours $PART
                 --wandb-title "$(title corr $cell)" --wandb-notes "$(title corr $cell). $WHY $BAR"
                 --wandb-tags "D14,EXP-G-04,paper1,minimum-joint-set,stage-1" --wandb-group "D14")
    local a b
    a=$(sbatch $BATCH --dependency=$dep --time=23:50:00 --job-name=$R-part1 $G $R "${TRAIN[@]}")
    log "D14 $cell correction part 1: $a ($R, after $dep)"
    b=$(sbatch $BATCH --dependency=afterany:$a --time=23:50:00 --job-name=$R-part2 $G $R "${TRAIN[@]}")
    log "D14 $cell correction part 2: $b (after $a; exits at once if part 1 finished)"
    LAST=$b
  }
  layout() {  # layout <cell> <dependency>; sets LAST
    local cell=$1 dep=$2 L=paper1-d14-layout-$1
    local FT=($D ft-train --cell $cell --run $L --updates-from $PLAN --resume --part-hours $PART --eval-every 0
              --wandb-group "D14" --wandb-tags "D14,paper1,layout,stage-2,batch-3060" --wandb-title "$(title layout $cell)"
              --wandb-notes "$(title layout $cell): D11's fine-tune (P1-cb's control plus the layout input; 13,000 updates) on the subset's scenes and layouts only. $WHY $BAR")
    local PRE=($D ft-train --cell $cell --run $L/zero --updates 0 --no-wandb --eval-every 0
               + $D ft-check-start --cell $cell --run $L/check-start --zero-run $L/zero)
    [ $cell = n500 ] && PRE=($D corr-reuse-check --run $L/reuse + "${PRE[@]}")
    local a b
    a=$(sbatch $BATCH --dependency=$dep --time=23:50:00 --job-name=$L-part1 $G $L "${PRE[@]}" + "${FT[@]}")
    log "D14 $cell layout fine-tune part 1 (start checks, then the fine-tune): $a ($L, after $dep)"
    b=$(sbatch $BATCH --dependency=afterany:$a --time=23:50:00 --job-name=$L-part2 $G $L "${FT[@]}" + $D sampling-checkpoint --run $L)
    log "D14 $cell layout fine-tune part 2 and the sampling file: $b (after $a)"
    LAST=$b
  }
  corr n1000 afterok:$CHECKS;      layout n1000 afterany:$LAST
  layout n500 afterany:$LAST:$D5_N500_LAST
  corr n1000-aug afterok:$CHECKS;  layout n1000-aug afterany:$LAST
  corr n500-aug afterok:$CHECKS;   layout n500-aug afterany:$LAST
  ;;
*) echo "usage: bash launch_d14.sh checks | train <checks job id>"; exit 2;;
esac
