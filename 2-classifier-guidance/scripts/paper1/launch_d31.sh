#!/bin/bash
# Paper 1, design D31: the pair no joint scene shows, 3 red with 3 blue held out (artifacts/notes/paper-1-investigation/
# review-experiment-designs.md, section "D31: ...", commit 95e9124e; the owner's yes in commit 97dfef1e). paper1_d31.py's docstring
# holds every choice. This launcher trains; sampling, the sheet and the reader (paper1_d31_tries.py) are a separate step the
# supervisor starts.
#
#   bash launch_d31.sh checks   one batch job, paper1-d31-checks: selftest; the pack (copy and identity); the correction's update-1
#                               identities (start, draws and update-0 validation against cmd_train's own 0-update run on the pack; CPU
#                               unsplit against 2 chunks), its resume check, its stage-2 start identities and a 20-update fine-tune
#                               smoke; the joint model's first-update check on the pack's zip (paper1_d30.py), a plain smoke base
#                               straight against one stopped and resumed, the fine-tune's start identities on it, a 40-update fine-tune
#                               straight against one stopped at 20 and resumed. Each command stops the job on a failure.
#   bash launch_d31.sh train <checks job id>
#                               after the checks job succeeds (afterok), three chains, one job running per chain (at most three of
#                               this design's jobs at once):
#                                 chain 1: the correction, stage 1 in up to three one-day parts (each exits at once if the run
#                                          finished), then stage 2 (its start checks, then the fine-tune) in two parts
#                                 chain 2: the joint model's base in two parts (the second validates), then its layout fine-tune (its
#                                          start checks first) in two parts
#                                 chain 3: the counter (data, training, check), held until --begin so it ends after the sampler and
#                                          the reader are committed
#
# Run from a worktree pinned at the committed code; that worktree is REPO for the jobs. Batch partition (RTX 3060, 12 GB).
# Ids are appended to /datasets/mmolefe/poe_repair_min/paper1/launch/d31.submitted.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
EX=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
BATCH="--parsable --no-requeue --partition=batch --exclude=$EX --export=ALL,FREE_MIN_MIB=10000,REPO=$WT"
G=$HERE/paper1_gpu.sbatch
D=paper1_d31.py
OUTF=$P/launch/d31.submitted.txt
PART=22                    # one-day parts
MICRO=2                    # the correction's chunks per update on a 12 GB card (checked by the split check)
PLAN=paper1-p1bz-ca-cb-prep/plan/plan.json    # D11's fine-tune: 13,000 updates, 2 micro-batches, 32.43 GPU-hours on a 3060
MAPS=$P/paper1-p1ak-centre-maps/centre-maps.pt
CK=paper1-d31-checks
PACK=paper1-d31-pack
S1=paper1-d31-corr
S2=paper1-d31-corr-layout
JB=paper1-d31-joint
JL=paper1-d31-joint-layout
CT=paper1-d31-counter
COUNTER_BEGIN=${COUNTER_BEGIN:-now+8hours}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $D paper1-d31-pack-identity.json paper1_d30.py paper1_d30_edm2.py paper1_d30_edm2_train.py paper1_twocount_centre.py; do
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$f >/dev/null || { echo "ABORT: $f is not committed"; exit 3; }
done
for f in $P/paper1-methodA-joint4-w192-u48k-twocount/pack/count-1-2 $MAPS $P/$PLAN $P/paper1-p1ai-counter/counter.pt \
         $P/paper1-p1ai-counter/data.pt $P/paper1-methodA-joint4-w192-u48k-centre/train.json $P/paper1-p1ak-twocount-centre/train.json; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
COMMIT=$(git -C "$WT" rev-parse --short HEAD)

BAR="Bar (fixed on the design page, blind round on the 256 cases of the 626 that ask for 3 red and 3 blue, both sides on one sheet): composition generalises better if the correction is ahead by more than 10 on counts right or on contact, neither more than 5 behind, paired test p below 0.05; against if the joint model is ahead by more than 10 on either; inconclusive otherwise."
WHY="Why: every comparison so far was on pairs the joint model trained on; here no joint training scene shows 3 red with 3 blue, the configuration composition should generalise to."

case "${1:-}" in
checks)
  [ ! -e $P/$CK ] || { echo "ABORT: $P/$CK exists; never overwrite"; exit 3; }
  [ ! -e $P/$PACK ] || { echo "ABORT: $P/$PACK exists; never overwrite"; exit 3; }
  for r in selftest pack recipe-zero first-update split smoke-a smoke-b ft-smoke/zero ft-smoke/check-start joint-pack joint-first-update \
           base-a base-b base-resume jft-a/zero jft-a/check-start jft-b jft-resume; do mkdir -p $P/$CK/$r; done
  mkdir -p $P/$PACK
  SMOKE="--updates 40 --val-every 20 --patience 0 --micro-batches $MICRO --no-wandb"
  SB="--images 4096 --snapshot-at 2048,4096 --status 512 --checkpoint-images 1024"
  JFT="--base-run $CK/base-a --updates 40 --snap-every 20 --no-wandb"
  id=$(sbatch $BATCH --time=05:00:00 --job-name=$CK $G $CK \
    $D selftest --run $CK/selftest \
    + $D pack --run $CK/pack \
    + paper1_twocount_centre.py train --run $CK/recipe-zero --positives $PACK --two-count --centre-weight 10 --centre-maps $MAPS \
        --seed 0 --width 192 --updates 0 --patience 8000 --no-wandb --eval-every 0 \
    + $D corr-first-update --run $CK/first-update --recipe-zero $CK/recipe-zero \
    + $D corr-split-check --run $CK/split --micro $MICRO --cpu \
    + $D corr-split-check --run $CK/split --micro $MICRO \
    + paper1_d5.py corr-split-compare --run $CK/split \
    + $D corr-train --run $CK/smoke-a $SMOKE \
    + $D corr-train --run $CK/smoke-b $SMOKE --stop-at 20 \
    + $D corr-train --run $CK/smoke-b $SMOKE --resume \
    + paper1_d5.py corr-compare --run $CK/split --a $CK/smoke-a --b $CK/smoke-b \
    + $D corr-ft-train --start-run $CK/smoke-a --run $CK/ft-smoke/zero --updates 0 --no-wandb --eval-every 0 \
    + $D corr-ft-check-start --start-run $CK/smoke-a --run $CK/ft-smoke/check-start --zero-run $CK/ft-smoke/zero \
    + $D corr-ft-train --start-run $CK/smoke-a --run $CK/ft-smoke --updates 20 --val-every 10 --micro-batches $MICRO --no-wandb --eval-every 0 \
    + $D joint-pack --run $CK/joint-pack \
    + paper1_d30.py first-update --run $CK/joint-first-update --pack $CK/joint-pack \
    + $D joint-pack --run $CK/base-a \
    + $D base-train --run $CK/base-a $SB --deterministic \
    + $D joint-pack --run $CK/base-b \
    + $D base-train --run $CK/base-b $SB --deterministic --slice-nimg 2048 \
    + $D base-train --run $CK/base-b $SB --deterministic \
    + paper1_d30.py base-compare --run $CK/base-resume --a $CK/base-a --b $CK/base-b \
    + $D joint-validate --run $CK/base-a --no-wandb \
    + $D jft-train --base-run $CK/base-a --run $CK/jft-a/zero --updates 0 --no-wandb \
    + $D jft-check-start --base-run $CK/base-a --run $CK/jft-a/check-start --zero-run $CK/jft-a/zero \
    + $D jft-train $JFT --run $CK/jft-a \
    + $D jft-train $JFT --run $CK/jft-b --no-gate --stop-at 20 \
    + $D jft-train $JFT --run $CK/jft-b --no-gate --resume \
    + paper1_d30.py ft-compare --run $CK/jft-resume --a $CK/jft-a --b $CK/jft-b)
  log "D31 checks from $COMMIT in $WT: $id ($CK, batch)"
  ;;
train)
  CHECKS=${2:?give the checks job id}
  for d in $S1 $S2 $JB $JL $CT; do
    [ ! -e $P/$d/train.json ] && [ ! -e $P/$d/resume.pt ] && [ ! -e $P/$d/counter.pt ] || { echo "ABORT: $P/$d already holds a run"; exit 3; }
  done
  grep -q "D31 correction stage 1 part 1" $OUTF 2>/dev/null && { echo "ABORT: the trainings were submitted already ($OUTF)"; exit 3; }
  mkdir -p $P/$S1 $P/$S2/zero $P/$S2/check-start $P/$JB $P/$JL/zero $P/$JL/check-start $P/$CT
  # chain 1: the correction
  T1="D31: the two-count correction with its centre head on every touching joint scene but 3 red with 3 blue (stage 1)"
  TRAIN=($D corr-train --run $S1 --micro-batches $MICRO --resume --part-hours $PART --wandb-title "$T1"
         --wandb-notes "$T1: D13's recipe (Method A, width 192, centre head 10, 48,000 updates, patience 8,000) with P1-s's two-count input, on the 10,643-scene pack (9,578 trained, 1,065 held out). $WHY $BAR"
         --wandb-tags "D31,paper1,held-out-pair,stage-1,batch-3060" --wandb-group "D31")
  a=$(sbatch $BATCH --dependency=afterok:$CHECKS --time=23:50:00 --job-name=$S1-part1 $G $S1 "${TRAIN[@]}")
  log "D31 correction stage 1 part 1: $a ($S1, after afterok:$CHECKS)"
  b=$(sbatch $BATCH --dependency=afterany:$a --time=23:50:00 --job-name=$S1-part2 $G $S1 "${TRAIN[@]}")
  log "D31 correction stage 1 part 2: $b (after $a; exits at once if the run finished)"
  c=$(sbatch $BATCH --dependency=afterany:$b --time=23:50:00 --job-name=$S1-part3 $G $S1 "${TRAIN[@]}")
  log "D31 correction stage 1 part 3: $c (after $b; exits at once if the run finished)"
  T2="D31: D11's layout fine-tune of the two-count correction, 3 red with 3 blue held out (stage 2)"
  FT=($D corr-ft-train --start-run $S1 --run $S2 --updates-from $PLAN --resume --part-hours $PART --eval-every 0
      --wandb-group "D31" --wandb-tags "D31,paper1,held-out-pair,layout,stage-2,batch-3060" --wandb-title "$T2"
      --wandb-notes "$T2: P1-cb's control fine-tune plus D11's layout input, 13,000 updates, on the pack's scenes and layouts only. $WHY $BAR")
  PRE=($D corr-ft-train --start-run $S1 --run $S2/zero --updates 0 --no-wandb --eval-every 0
       + $D corr-ft-check-start --start-run $S1 --run $S2/check-start --zero-run $S2/zero)
  d=$(sbatch $BATCH --dependency=afterany:$c --time=23:50:00 --job-name=$S2-part1 $G $S2 "${PRE[@]}" + "${FT[@]}")
  log "D31 correction stage 2 part 1 (start checks, then the fine-tune): $d ($S2, after $c)"
  e=$(sbatch $BATCH --dependency=afterany:$d --time=23:50:00 --job-name=$S2-part2 $G $S2 "${FT[@]}")
  log "D31 correction stage 2 part 2: $e (after $d; exits at once if the run finished)"
  # chain 2: the joint model
  T3="D31: the joint model from scratch on every touching joint scene but 3 red with 3 blue"
  JTRAIN=($D joint-pack --run $JB + $D base-train --run $JB --part-hours $PART)
  JVAL=($D joint-validate --run $JB --wandb-title "$T3: validation on the held-out tenth" --wandb-notes "$T3: D5's joint recipe as D30 trains it, label labels6(red, blue). $WHY $BAR"
        --wandb-tags "D31,paper1,held-out-pair,base" --wandb-group "D31")
  f=$(sbatch $BATCH --dependency=afterok:$CHECKS --time=23:50:00 --job-name=$JB-part1 $G $JB "${JTRAIN[@]}")
  log "D31 joint base part 1: $f ($JB, after afterok:$CHECKS)"
  g=$(sbatch $BATCH --dependency=afterany:$f --time=23:50:00 --job-name=$JB-part2 $G $JB "${JTRAIN[@]}" + "${JVAL[@]}")
  log "D31 joint base part 2 and its validation on the held-out tenth: $g (after $f; training exits at once if part 1 finished)"
  T4="D31: EXP-G-06's layout fine-tune of the joint model, 3 red with 3 blue held out"
  JFT=($D jft-train --base-run $JB --run $JL --resume --part-hours $PART --wandb-group "D31"
       --wandb-tags "D31,paper1,held-out-pair,layout,stage-2,batch-3060" --wandb-title "$T4"
       --wandb-notes "$T4: 13,000 updates of 64 on the pack's scenes and layouts only, from the base's kept snapshot. $WHY $BAR")
  JPRE=($D jft-train --base-run $JB --run $JL/zero --updates 0 --no-wandb
        + $D jft-check-start --base-run $JB --run $JL/check-start --zero-run $JL/zero)
  h=$(sbatch $BATCH --dependency=afterok:$g --time=23:50:00 --job-name=$JL-part1 $G $JL "${JPRE[@]}" + "${JFT[@]}")
  log "D31 joint layout fine-tune part 1 (start checks, then the fine-tune): $h ($JL, after afterok:$g)"
  i=$(sbatch $BATCH --dependency=afterany:$h --time=23:50:00 --job-name=$JL-part2 $G $JL "${JFT[@]}")
  log "D31 joint layout fine-tune part 2: $i (after $h; exits at once if the run finished)"
  # chain 3: the counter
  j=$(sbatch $BATCH --dependency=afterok:$CHECKS --begin=$COUNTER_BEGIN --time=04:00:00 --job-name=$CT $G $CT \
    $D counter-data --run $CT + $D counter-train --run $CT + $D counter-check --run $CT)
  log "D31 counter (P1-ai's recipe on the pack, 2,448 updates): $j ($CT, after afterok:$CHECKS, begin $COUNTER_BEGIN)"
  ;;
*) echo "usage: bash launch_d31.sh checks | train <checks job id>"; exit 2;;
esac
