#!/bin/bash
# Paper 1, CT9: P1-ci (adversarial fine-tune) and P1-cj (the fair Method C push), registered on the supervisor page, 2026-12-04
# 04:21 UTC (the QI7 entry; bars and predictions there). Code: paper1_adversarial_ft.py, paper1_methodc_push.py, paper1_ct9_read.py.
# Every job runs the committed code from the worktree this file sits in (run it from inside a worktree pinned at the commit).
# Training runs on bigbatch (inside the cap of six; a job past the cap waits in the queue); sampling, P1-cj's small classifier and
# every read run on batch.
#
#   bash launch_p1ci_p1cj.sh debug            one short batch job into paper1-ct9-debug/: every new code path once on a GPU
#                                             (3 adversarial updates in 4 chunks, a 4-seed state save, a 50-update classifier,
#                                             the push at w 0 against the same seeds unpushed, the push at w 2, the reader on
#                                             B442 and P1-bx's existing screens); not a registered check
#   bash launch_p1ci_p1cj.sh ci <cb_prep> <cb_screen>
#                                             (1) one bigbatch job, paper1-p1ci-prep/checks: receptive field, weight 0 against the
#                                             control over 20 updates (and the control against itself), the 100-update smoke at
#                                             weight 0.03 straight against stopped at 50 and resumed;
#                                             (2) after (1) and after <cb_prep> (P1-cb's prep job, which writes the update count to
#                                             paper1-p1bz-ca-cb-prep/plan/plan.json), the three trainings on bigbatch,
#                                             paper1-p1ci-adv<w> for w 0.01, 0.03, 0.1, each resumable (resubmitting continues it);
#                                             (3) after each, its screen on batch: B442's sampler with the run's interaction-final.pt
#                                             on the 384 tuning touching cases;
#                                             (4) after the three screens and <cb_screen> (P1-cb's screen job), one batch job: both
#                                             counters' reads, the table, and paper1_ct9_read.py's quality reads of P1-cb, the three
#                                             P1-ci runs and B442, against P1-cb
#   bash launch_p1ci_p1cj.sh ci-batch <cb_prep> <cb_screen> <micro> [parts]
#                                             the move to batch (supervisor page, 2026-12-04 06:28 UTC): the same as "ci" on the
#                                             batch partition, running the code of the worktree pinned at 2f5a147a; every training
#                                             command takes --micro-batches <micro>, the control's own split on batch, so each update
#                                             is the same 64 examples cut into the same chunks as P1-cb's; checks after nothing, the
#                                             three trainings after the checks and <cb_prep>, each in [parts] (3) one-day parts
#                                             chained afterany (a part resumes from resume.pt; once train.json exists a part does
#                                             nothing); each screen after its last part; the read after the three screens and
#                                             <cb_screen>. At most 3 of these jobs run at once by construction.
#   bash launch_p1ci_p1cj.sh cj-states        three batch jobs: B442's sampler saving every step's state on seeds 60000-61023
#                                             (count 1: 60000-60341, count 2: 60342-60682, count 3: 60683-61023)
#   bash launch_p1ci_p1cj.sh cj <s1> <s2> <s3>
#                                             after the three state jobs: (a) the classifier; after it (b) the identity, w 0 on the
#                                             384 against B442's screen rows; (c) the grid w 0, 0.5, 1, 2, 4, 8 on the 33 check
#                                             cases, its learned read and the choice; after (c) (d) the screen at the chosen w on the
#                                             384; after (d) (e) the reads, table and quality reads of B442 and P1-cj, against B442
#                                             (the first run of this mode, jobs 99815 to 99819: its classifier failed its held-out
#                                             check, so 99816 to 99819 were cancelled a minute in; see paper1_methodc_push.py train)
#   bash launch_p1ci_p1cj.sh cj-cls           two batch jobs, the repaired classifiers on the saved states: paper1-p1cj-cls-renoised
#                                             and paper1-p1cj-cls-final (--fake-source renoised, final)
#   bash launch_p1ci_p1cj.sh cj-push <cls run>
#                                             (b) to (e) above with the chosen classifier, into paper1-p1cj2-identity, -grid, -screen
#                                             and -read
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
TUNE="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 128"
CHECK="--split $SPLIT --set check --side touching --counts 1,2,3 --limit 11"
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141 --export=ALL,FREE_MIN_MIB=9000"
BIG="--no-requeue --partition=bigbatch --exclude=$(cat "$HERE/bigbatch-exclude.txt")"
S=$HERE/paper1_gpu.sbatch
A=paper1_adversarial_ft.py
C=paper1_methodc_push.py
Q=paper1_ct9_read.py
F=paper1_improved_sampler.py
B442=$P/paper1-p1ah-screen-b442/rows
PLAN=paper1-p1bz-ca-cb-prep/plan/plan.json
CB=$P/paper1-p1cb-screen/rows
OUTF=$P/launch/p1ci-p1cj.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $P/paper1-methodA-joint4-w192-u48k-centre/interaction.pt $P/paper1-methodA-joint4-w192-u48k-centre/centre-head.pt \
         $B442/count-3 $P/paper1-p1ai-counter/counter.pt $SPLIT; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "CT9 ${1:-} submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"

case "${1:-}" in
debug)
D=paper1-ct9-debug
j=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$D $S $D \
  $A train --run $D/adv --updates 3 --adv-weight 0.03 --micro-batches 4 --no-wandb --eval-every 0 \
  + $C states --run $D/states --seeds 60000-60003 --counts 1 \
  + $C train --run $D/cls --states $P/$D/states --updates 50 \
  + $C sample --run $D/w0 --classifier $P/$D/cls/cls.pt --push-weight 0 --seeds 60000-60003 --counts 1 \
  + paper1_best_sampler.py same --a $P/$D/w0 --b $P/$D/states --counts 1 --run $D/same \
  + $C sample --run $D/w2 --classifier $P/$D/cls/cls.pt --push-weight 2 --seeds 60000-60003 --counts 1 \
  + $Q quality --run $D/quality --sets "B442=$B442;P1-bx=$P/paper1-p1bx-screen/rows" \
      --learned-read $P/paper1-p1bx-screen/read-learned/count-read.json --reference B442)
log "debug: $j ($D)"
  ;;
ci)
CBPREP=${2:?P1-cb prep job id (writes $PLAN)}
CBSCREEN=${3:?P1-cb screen job id}
PREP=paper1-p1ci-prep
TRDEP=$CBPREP; [ -e $P/$PLAN ] && TRDEP=""          # the plan exists: the prep finished, no wait on it
RDDEP=":$CBSCREEN"; [ -e $P/paper1-p1cb-screen/rows/summary.json ] && RDDEP=""
ck=$(sbatch --parsable $BIG --time=01:30:00 --job-name=$PREP $S $PREP $A checks --run $PREP/checks)
log "P1-ci checks: $ck ($PREP/checks)"
SCR=""
FOLDERS="$CB"
METHODS="P1-cb control=$CB"
for w in 0.01 0.03 0.1; do
  R=paper1-p1ci-adv$w
  tr=$(sbatch --parsable $BIG --time=13:30:00 --dependency=afterok:$ck${TRDEP:+:$TRDEP} --job-name=$R $S $R \
    $A train --run $R --adv-weight $w --updates-from $PLAN --resume --gpu-hours-stop 12 \
      --wandb-group "method improvements" --wandb-tags P1-ci,training \
      --wandb-title "P1-ci: the centre-head correction fine-tuned with a patch discriminator, weight $w" \
      --wandb-notes "P1-ci (CT9): P1-cb's fine-tune of paper1-methodA-joint4-w192-u48k-centre (update 21,750), same draws and updates, plus a 16-pixel patch discriminator on D_new against real scenes, both re-noised to the training sigma; hinge, R1 on real; weight ramped from 0 over 2,000 updates to $w. Bar on the supervisor page (QI7 entry).")
  log "P1-ci training w $w: $tr ($R), after $ck ${TRDEP}"
  sc=$(sbatch --parsable $BATCH --time=02:00:00 --dependency=afterok:$tr --job-name=$R-screen $S $R-screen \
    paper1_best_sampler.py sample --run $R-screen/rows --checkpoint $P/$R/interaction-final.pt $TUNE)
  log "P1-ci screen w $w: $sc ($R-screen/rows), after $tr"
  SCR="$SCR:$sc"
  FOLDERS="$FOLDERS,$P/$R-screen/rows"
  METHODS="$METHODS;P1-ci w $w=$P/$R-screen/rows"
done
FOLDERS="$FOLDERS,$B442"
METHODS="$METHODS;B442=$B442"
R=paper1-p1ci-read
rd=$(sbatch --parsable $BATCH --time=02:00:00 --dependency=afterok$SCR$RDDEP --job-name=$R $S $R \
  $F read-learned --run $R/read-learned --folders $FOLDERS $TUNE \
  + paper1_count_read.py read --run $R/read-blob --folders $FOLDERS $TUNE \
  + $F table --run $R/table --blob-read $P/$R/read-blob/count-read.json --learned-read $P/$R/read-learned/count-read.json \
      --methods "$METHODS" \
  + $Q quality --run $R/quality --sets "$METHODS" --learned-read $P/$R/read-learned/count-read.json --reference "P1-cb control")
log "P1-ci reads: $rd ($R), after$SCR$RDDEP"
  ;;
ci-batch)
CBPREP=${2:?P1-cb prep job id on batch}
CBSCREEN=${3:?P1-cb screen job id}
MICRO=${4:?the micro-batches P1-cb uses on batch}
PARTS=${5:-3}
CODEWT=/home-mscluster/mmolefe/Playground/PhD/.worktrees/ct9-2f5a147a
[ "$(git -C $CODEWT rev-parse --short HEAD)" = 2f5a147a ] || { echo "ABORT: $CODEWT is not at 2f5a147a"; exit 3; }
cmp -s $CODEWT/2-classifier-guidance/scripts/paper1/$A $HERE/$A || { echo "ABORT: $A differs from the one at 2f5a147a"; exit 3; }
export REPO=$CODEWT
S=$CODEWT/2-classifier-guidance/scripts/paper1/paper1_gpu.sbatch
PREP=paper1-p1ci-prep
ck=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$PREP-batch $S $PREP $A checks --run $PREP/checks-batch --micro-batches $MICRO)
log "P1-ci checks on batch: $ck ($PREP/checks-batch, micro-batches $MICRO, code 2f5a147a)"
SCR=""
FOLDERS="$CB"
METHODS="P1-cb control=$CB"
for w in 0.01 0.03 0.1; do
  R=paper1-p1ci-adv$w
  DEP="afterok:$ck:$CBPREP"
  for part in $(seq 1 $PARTS); do
    tr=$(sbatch --parsable $BATCH --time=1-00:00:00 --dependency=$DEP --job-name=$R-part$part $S $R \
      $A train --run $R --adv-weight $w --updates-from $PLAN --resume --gpu-hours-stop 12 --micro-batches $MICRO \
        --wandb-group "method improvements" --wandb-tags P1-ci,training \
        --wandb-title "P1-ci: the centre-head correction fine-tuned with a patch discriminator, weight $w" \
        --wandb-notes "P1-ci (CT9): P1-cb's fine-tune of paper1-methodA-joint4-w192-u48k-centre (update 21,750), same draws, updates and micro-batch split, plus a 16-pixel patch discriminator on D_new against real scenes, both re-noised to the training sigma; hinge, R1 on real; weight ramped from 0 over 2,000 updates to $w. Bar on the supervisor page (QI7 entry).")
    log "P1-ci training w $w part $part: $tr ($R), after $DEP"
    DEP="afterany:$tr"
  done
  sc=$(sbatch --parsable $BATCH --time=02:00:00 --dependency=afterok:$tr --job-name=$R-screen $S $R-screen \
    paper1_best_sampler.py sample --run $R-screen/rows --checkpoint $P/$R/interaction-final.pt $TUNE)
  log "P1-ci screen w $w: $sc ($R-screen/rows), after $tr"
  SCR="$SCR:$sc"
  FOLDERS="$FOLDERS,$P/$R-screen/rows"
  METHODS="$METHODS;P1-ci w $w=$P/$R-screen/rows"
done
FOLDERS="$FOLDERS,$B442"
METHODS="$METHODS;B442=$B442"
R=paper1-p1ci-read
rd=$(sbatch --parsable $BATCH --time=02:00:00 --dependency=afterok$SCR:$CBSCREEN --job-name=$R $S $R \
  $F read-learned --run $R/read-learned --folders $FOLDERS $TUNE \
  + paper1_count_read.py read --run $R/read-blob --folders $FOLDERS $TUNE \
  + $F table --run $R/table --blob-read $P/$R/read-blob/count-read.json --learned-read $P/$R/read-learned/count-read.json \
      --methods "$METHODS" \
  + $Q quality --run $R/quality --sets "$METHODS" --learned-read $P/$R/read-learned/count-read.json --reference "P1-cb control")
log "P1-ci reads: $rd ($R), after$SCR:$CBSCREEN"
  ;;
cj-states)
declare -A SEEDS=([1]=60000-60341 [2]=60342-60682 [3]=60683-61023)
for k in 1 2 3; do
  R=paper1-p1cj-states
  j=$(sbatch --parsable $BATCH --time=04:00:00 --job-name=$R-c$k $S $R $C states --run $R/c$k --seeds ${SEEDS[$k]} --counts $k)
  log "P1-cj states count $k: $j ($R/c$k, seeds ${SEEDS[$k]})"
done
  ;;
cj)
S1=${2:?}; S2=${3:?}; S3=${4:?}
ST=$P/paper1-p1cj-states
CLS=paper1-p1cj-cls
cl=$(sbatch --parsable $BATCH --time=02:00:00 --dependency=afterok:$S1:$S2:$S3 --job-name=$CLS $S $CLS \
  $C train --run $CLS --states $ST/c1,$ST/c2,$ST/c3)
log "P1-cj classifier: $cl ($CLS), after $S1 $S2 $S3"
I=paper1-p1cj-identity
id=$(sbatch --parsable $BATCH --time=02:30:00 --dependency=afterok:$cl --job-name=$I $S $I \
  $C sample --run $I/rows --classifier $P/$CLS/cls.pt --push-weight 0 $TUNE \
  + paper1_best_sampler.py same --a $P/$I/rows --b $B442 --counts 1,2,3 --run $I/same)
log "P1-cj identity (w 0 on the 384 against B442): $id ($I), after $cl"
G=paper1-p1cj-grid
GRID="0 0.5 1 2 4 8"
CHAIN=""; GF=""
for w in $GRID; do
  CHAIN="$CHAIN + $C sample --run $G/w-$w --classifier $P/$CLS/cls.pt --push-weight $w $CHECK"
  GF="$GF,$P/$G/w-$w"
done
gr=$(sbatch --parsable $BATCH --time=03:00:00 --dependency=afterok:$cl --job-name=$G $S $G ${CHAIN# + } \
  + $F read-learned --run $G/read-learned --folders ${GF#,} $CHECK \
  + $C choose --run $G/choice --learned-read $P/$G/read-learned/count-read.json --grid ${GRID// /,} --grid-root $P/$G)
log "P1-cj grid and choice: $gr ($G), after $cl"
SC=paper1-p1cj-screen
sc=$(sbatch --parsable $BATCH --time=03:00:00 --dependency=afterok:$gr --job-name=$SC $S $SC \
  $C sample --run $SC/rows --classifier $P/$CLS/cls.pt --push-weight-from $P/$G/choice/choice.json $TUNE)
log "P1-cj screen: $sc ($SC/rows), after $gr"
R=paper1-p1cj-read
M="B442=$B442;P1-cj=$P/$SC/rows"
rd=$(sbatch --parsable $BATCH --time=02:00:00 --dependency=afterok:$sc --job-name=$R $S $R \
  $F read-learned --run $R/read-learned --folders $B442,$P/$SC/rows $TUNE \
  + paper1_count_read.py read --run $R/read-blob --folders $B442,$P/$SC/rows $TUNE \
  + $F table --run $R/table --blob-read $P/$R/read-blob/count-read.json --learned-read $P/$R/read-learned/count-read.json --methods "$M" \
  + $Q quality --run $R/quality --sets "$M" --learned-read $P/$R/read-learned/count-read.json --reference B442)
log "P1-cj reads: $rd ($R), after $sc"
  ;;
cj-cls)
ST=$P/paper1-p1cj-states
for src in renoised final; do
  R=paper1-p1cj-cls-$src
  j=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R $S $R $C train --run $R --states $ST/c1,$ST/c2,$ST/c3 --fake-source $src)
  log "P1-cj classifier ($src): $j ($R)"
done
  ;;
cj-push)
CLS=${2:?the chosen classifier run}
[ -e $P/$CLS/cls.pt ] || { echo "ABORT: no $P/$CLS/cls.pt"; exit 3; }
I=paper1-p1cj2-identity
id=$(sbatch --parsable $BATCH --time=02:30:00 --job-name=$I $S $I \
  $C sample --run $I/rows --classifier $P/$CLS/cls.pt --push-weight 0 $TUNE \
  + paper1_best_sampler.py same --a $P/$I/rows --b $B442 --counts 1,2,3 --run $I/same)
log "P1-cj identity (w 0 on the 384 against B442, classifier $CLS): $id ($I)"
G=paper1-p1cj2-grid
GRID="0 0.5 1 2 4 8"
CHAIN=""; GF=""
for w in $GRID; do
  CHAIN="$CHAIN + $C sample --run $G/w-$w --classifier $P/$CLS/cls.pt --push-weight $w $CHECK"
  GF="$GF,$P/$G/w-$w"
done
gr=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$G $S $G ${CHAIN# + } \
  + $F read-learned --run $G/read-learned --folders ${GF#,} $CHECK \
  + $C choose --run $G/choice --learned-read $P/$G/read-learned/count-read.json --grid ${GRID// /,} --grid-root $P/$G)
log "P1-cj grid and choice: $gr ($G)"
SC=paper1-p1cj2-screen
sc=$(sbatch --parsable $BATCH --time=03:00:00 --dependency=afterok:$gr --job-name=$SC $S $SC \
  $C sample --run $SC/rows --classifier $P/$CLS/cls.pt --push-weight-from $P/$G/choice/choice.json $TUNE)
log "P1-cj screen: $sc ($SC/rows), after $gr"
R=paper1-p1cj2-read
M="B442=$B442;P1-cj=$P/$SC/rows"
rd=$(sbatch --parsable $BATCH --time=02:00:00 --dependency=afterok:$sc --job-name=$R $S $R \
  $F read-learned --run $R/read-learned --folders $B442,$P/$SC/rows $TUNE \
  + paper1_count_read.py read --run $R/read-blob --folders $B442,$P/$SC/rows $TUNE \
  + $F table --run $R/table --blob-read $P/$R/read-blob/count-read.json --learned-read $P/$R/read-learned/count-read.json --methods "$M" \
  + $Q quality --run $R/quality --sets "$M" --learned-read $P/$R/read-learned/count-read.json --reference B442)
log "P1-cj reads: $rd ($R), after $sc"
  ;;
*) echo "usage: bash launch_p1ci_p1cj.sh debug | ci <cb_prep> <cb_screen> | cj-states | cj <s1> <s2> <s3> | cj-cls | cj-push <cls run>"; exit 2 ;;
esac
