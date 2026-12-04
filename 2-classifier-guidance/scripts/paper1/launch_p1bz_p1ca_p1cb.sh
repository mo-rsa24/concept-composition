#!/bin/bash
# Paper 1, P1-bz (rollout training), P1-ca (trained to be right after two applications) and their control P1-cb (supervisor page,
# 2026-12-04 02:50 UTC; bars and predictions there). Code: paper1_rollout_train.py. Every job runs the committed code from the
# worktree this file sits in (run it from inside a worktree pinned at the commit).
#
#   bash launch_p1bz_p1ca_p1cb.sh checks   one batch job into paper1-p1bz-ca-cb-prep/: each variant trained for zero updates (check 1,
#                                          the validation loss against 0.025149), then checks 2 and 3 (checks/checks.json)
#   bash launch_p1bz_p1ca_p1cb.sh train    (1) one bigbatch job into paper1-p1bz-ca-cb-prep/: per variant a 50-update smoke, the same
#                                          stopped at 25 and resumed, their comparison (check 4); then the update count (plan/plan.json);
#                                          (2) after it, the three trainings on bigbatch (paper1-p1cb-control, paper1-p1bz-rollout,
#                                          paper1-p1ca-k2), each resumable (resubmitting the same line continues it);
#                                          (3) after each, its screen on batch: B442's single-try sampler (twice per step, repair at
#                                          step 14 held 8) with the run's interaction-final.pt on the 384 tuning touching cases;
#                                          (4) after the three screens, one batch job: the learned counter's read and the blob read of
#                                          B442, P1-cb, P1-bz and P1-ca, the table (counts right, contact, mostly purple, failure
#                                          types), one-sided exact McNemar of P1-bz and P1-ca against P1-cb on counts right and on
#                                          contact (and P1-cb against B442, reported), and W&B.
#   bash launch_p1bz_p1ca_p1cb.sh batch <screen ids>   the prep and the trainings on the batch partition instead (see the stage);
#                                          the train stage's screens are re-chained onto each run's last part
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
TUNE="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 128"
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141 --export=ALL,FREE_MIN_MIB=9000"
BIG="--no-requeue --partition=bigbatch --exclude=$(cat "$HERE/bigbatch-exclude.txt")"
S=$HERE/paper1_gpu.sbatch
T=paper1_rollout_train.py
PREP=paper1-p1bz-ca-cb-prep
START=$P/paper1-methodA-joint4-w192-u48k-centre
B442=$P/paper1-p1ah-screen-b442/rows
OUTF=$P/launch/p1bz-p1ca-p1cb.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $START/interaction.pt $START/centre-head.pt $START/train.json $B442/count-3 $P/paper1-p1ai-counter/counter.pt $SPLIT; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-bz, P1-ca, P1-cb submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"

case "${1:-}" in
checks)
Z=""
CHAIN=""
for v in control rollout k2; do
  CHAIN="$CHAIN + $T train --run $PREP/zero-$v --variant $v --updates 0 --no-wandb --eval-every 0"
  Z="$Z,$PREP/zero-$v"
done
ck=$(sbatch --parsable $BATCH --time=01:00:00 --job-name=$PREP-checks $S $PREP ${CHAIN# + } \
  + $T checks --run $PREP/checks --zero-runs ${Z#,})
log "checks 1 to 3: $ck ($PREP/zero-*, $PREP/checks)"
  ;;
train)
CHAIN=""
for v in control rollout k2; do
  CHAIN="$CHAIN + $T train --run $PREP/smoke-$v --variant $v --updates 50 --resume-every 25 --no-wandb"
  CHAIN="$CHAIN + $T train --run $PREP/resume-$v --variant $v --updates 50 --resume-every 25 --stop-at 25 --no-wandb --eval-every 0"
  CHAIN="$CHAIN + $T train --run $PREP/resume-$v --variant $v --updates 50 --resume-every 25 --resume --no-wandb --eval-every 0"
  CHAIN="$CHAIN + $T compare --run $PREP/compare-$v --a $PREP/smoke-$v --b $PREP/resume-$v"
done
prep=$(sbatch --parsable $BIG --time=03:00:00 --job-name=$PREP $S $PREP ${CHAIN# + } \
  + $T plan --run $PREP/plan --smokes control=$PREP/smoke-control,rollout=$PREP/smoke-rollout,k2=$PREP/smoke-k2 --gpu-hours 12)
log "prep (smoke, resume, check 4, update count): $prep ($PREP)"

declare -A CODE=([control]=P1-cb [rollout]=P1-bz [k2]=P1-ca)
declare -A RUNS=([control]=paper1-p1cb-control [rollout]=paper1-p1bz-rollout [k2]=paper1-p1ca-k2)
declare -A SCREENS=([control]=paper1-p1cb-screen [rollout]=paper1-p1bz-screen [k2]=paper1-p1ca-screen)
declare -A TITLES=(
  [control]="P1-cb: the centre-head correction trained on, unchanged loss (control)"
  [rollout]="P1-bz: the centre-head correction trained half on states the composed sampler reached (1 to 4 Heun steps)"
  [k2]="P1-ca: the centre-head correction trained to be right after two applications (K_train 2)")
declare -A NOTES=(
  [control]="P1-cb: fine-tunes paper1-methodA-joint4-w192-u48k-centre (update 21,750) with its own loss and centre head at weight 10; batch 64, Adam 2e-4, seed 0, fresh optimiser; the control for P1-bz and P1-ca, same updates."
  [rollout]="P1-bz: half of each batch as the control; the other half real scenes noised to a schedule step, run 1 to 4 Heun steps by experts plus delta twice per step (no gradient), and delta trained to predict the real scene there. Bar: counts right +20 or contact +10 over P1-cb on the 384 tuning cases (learned counter, pixel contact), neither down more than 10, mostly purple up at most 5."
  [k2]="P1-ca: the loss on the guess after two applications of delta plus the one-pass loss, equally weighted, gradients through both. Bar: counts right +20 or contact +10 over P1-cb on the 384 tuning cases, neither down more than 10, mostly purple up at most 5.")
SCR=""
for v in control rollout k2; do
  R=${RUNS[$v]}
  tr=$(sbatch --parsable $BIG --time=13:30:00 --dependency=afterok:$prep --job-name=$R $S $R \
    $T train --run $R --variant $v --updates-from $PREP/plan/plan.json --resume --gpu-hours-stop 12 \
      --wandb-group "method improvements" --wandb-tags ${CODE[$v]},training \
      --wandb-title "${TITLES[$v]}" --wandb-notes "${NOTES[$v]}")
  log "training $v: $tr ($R), after $prep"
  Q=${SCREENS[$v]}
  sc=$(sbatch --parsable $BATCH --time=01:30:00 --dependency=afterok:$tr --job-name=$Q $S $Q \
    paper1_best_sampler.py sample --run $Q/rows --checkpoint $P/$R/interaction-final.pt $TUNE)
  log "screen $v: $sc ($Q/rows), after $tr"
  SCR="$SCR:$sc"
done
R=paper1-p1bz-ca-cb-read
CB=$P/paper1-p1cb-screen/rows; BZ=$P/paper1-p1bz-screen/rows; CA=$P/paper1-p1ca-screen/rows
F=paper1_improved_sampler.py
W=paper1_wandb_read.py
rd=$(sbatch --parsable $BATCH --time=01:00:00 --dependency=afterok$SCR --job-name=$R $S $R \
  $F read-learned --run $R/read-learned --folders $B442,$CB,$BZ,$CA $TUNE \
  + paper1_count_read.py read --run $R/read-blob-extra --folders $B442,$CB,$BZ,$CA $TUNE \
  + $F table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
      --methods "B442=$B442;P1-cb control, trained on=$CB;P1-bz rollout training=$BZ;P1-ca trained after two applications=$CA" \
  + $F paired --run $R/paired-counts --read $P/$R/read-learned/count-read.json --a $BZ,$CA --b $CB --field counts_right \
  + $F paired --run $R/paired-contact --read $P/$R/read-learned/count-read.json --a $BZ,$CA --b $CB --field contact \
  + $F paired --run $R/paired-control-counts --read $P/$R/read-learned/count-read.json --a $CB --b $B442 --field counts_right \
  + $F paired --run $R/paired-control-contact --read $P/$R/read-learned/count-read.json --a $CB --b $B442 --field contact \
  + $W --group "method improvements" --run $R/wandb-cb --read $P/$R/read-learned/count-read.json --pictures $CB \
      --reference $P/$R/read-learned/count-read.json --reference-pictures $B442 --title "P1-cb screen: control, trained on (learned read)" \
      --notes "${NOTES[control]} Screened with B442's single-try sampler against B442; reported, not judged." --tags P1-cb,screen,learned-read \
  + $W --group "method improvements" --run $R/wandb-bz --read $P/$R/read-learned/count-read.json --pictures $BZ \
      --reference $P/$R/read-learned/count-read.json --reference-pictures $CB --title "P1-bz screen: rollout training against the control (learned read)" \
      --notes "${NOTES[rollout]}" --tags P1-bz,screen,learned-read \
  + $W --group "method improvements" --run $R/wandb-ca --read $P/$R/read-learned/count-read.json --pictures $CA \
      --reference $P/$R/read-learned/count-read.json --reference-pictures $CB --title "P1-ca screen: trained after two applications against the control (learned read)" \
      --notes "${NOTES[k2]}" --tags P1-ca,screen,learned-read)
log "reads, table, McNemar and W&B: $rd ($R), after$SCR"
  ;;
batch)
# The same work on the batch partition (RTX 3060, 12 GB, one-day limit), the supervisor's move of 2026-12-04: the prep's smoke runs
# find each variant's split (chunks of the batch of 64, gradients added); a 200-update control run on the 3060 against the centre-head
# training's 3090 timing converts the 12 GPU-hours on a 3090 (plan/plan.json, the path P1-ci reads); the split check compares update
# 1 split on the GPU with the same update unsplit on the CPU; each training runs as one-day parts chained afterany, each part
# resuming from resume.pt. Screens and the read job are the train stage's jobs, re-chained onto the last part with scontrol.
SCREEN_IDS=${2:?the three screen job ids control,rollout,k2 of the train stage}
CHAIN=""
for v in control rollout k2; do
  CHAIN="$CHAIN + $T train --run $PREP/smoke-$v --variant $v --updates 50 --resume-every 25 --no-wandb"
  CHAIN="$CHAIN + $T train --run $PREP/resume-$v --variant $v --updates 50 --resume-every 25 --stop-at 25 --no-wandb --eval-every 0"
  CHAIN="$CHAIN + $T train --run $PREP/resume-$v --variant $v --updates 50 --resume-every 25 --resume --no-wandb --eval-every 0"
  CHAIN="$CHAIN + $T compare --run $PREP/compare-$v --a $PREP/smoke-$v --b $PREP/resume-$v"
done
CHAIN="$CHAIN + $T train --run $PREP/timing-control --variant control --updates 200 --no-wandb --eval-every 0"
prep=$(sbatch --parsable $BATCH --time=06:00:00 --job-name=$PREP $S $PREP ${CHAIN# + } \
  + $T plan --run $PREP/plan --smokes control=$PREP/smoke-control,rollout=$PREP/smoke-rollout,k2=$PREP/smoke-k2 \
      --timing $PREP/timing-control --gpu-hours 12)
log "prep on batch (smoke, resume, check 4, split, 3060 timing, update count): $prep ($PREP)"
CHAIN=""
for v in control rollout k2; do
  CHAIN="$CHAIN + $T split-check --run $PREP/split-$v/gpu --variant $v --micro-from $PREP/smoke-$v"
  CHAIN="$CHAIN + $T split-check --run $PREP/split-$v/cpu --variant $v --micro 1 --cpu"
  CHAIN="$CHAIN + $T split-compare --run $PREP/split-$v --a $PREP/split-$v/gpu --b $PREP/split-$v/cpu"
done
sp=$(sbatch --parsable $BATCH --cpus-per-task=6 --time=04:00:00 --dependency=afterok:$prep --job-name=$PREP-split $S $PREP ${CHAIN# + })
log "split check (GPU split against CPU unsplit, update 1): $sp ($PREP/split-*), after $prep"
declare -A CODE=([control]=P1-cb [rollout]=P1-bz [k2]=P1-ca)
declare -A RUNS=([control]=paper1-p1cb-control [rollout]=paper1-p1bz-rollout [k2]=paper1-p1ca-k2)
declare -A TITLES=(
  [control]="P1-cb: the centre-head correction trained on, unchanged loss (control)"
  [rollout]="P1-bz: the centre-head correction trained half on states the composed sampler reached (1 to 4 Heun steps)"
  [k2]="P1-ca: the centre-head correction trained to be right after two applications (K_train 2)")
IFS=, read -r SC_CONTROL SC_ROLLOUT SC_K2 <<< "$SCREEN_IDS"
declare -A SCREEN=([control]=$SC_CONTROL [rollout]=$SC_ROLLOUT [k2]=$SC_K2)
for v in control rollout k2; do
  R=${RUNS[$v]}
  dep=afterok:$prep
  for part in 1 2 3 4; do
    id=$(sbatch --parsable $BATCH --time=1-00:00:00 --dependency=$dep --job-name=$R-part$part $S $R \
      $T train --run $R --variant $v --updates-from $PREP/plan/plan.json --resume --part-hours 23 \
        --wandb-group "method improvements" --wandb-tags ${CODE[$v]},training,batch-3060 --wandb-title "${TITLES[$v]}")
    log "training $v part $part: $id ($R), after $dep"
    dep=afterany:$id
  done
  echo "${SCREEN[$v]} afterok:$id" >> $P/launch/p1bz-p1ca-p1cb.rechain.txt
  log "screen $v ${SCREEN[$v]}: to re-chain onto afterok:$id"
done
  ;;
*) echo "usage: bash launch_p1bz_p1ca_p1cb.sh checks | train | batch <screen ids control,rollout,k2>"; exit 2 ;;
esac
