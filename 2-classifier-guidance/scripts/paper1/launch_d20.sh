#!/bin/bash
# Paper 1, D20: a counter trained only on single-colour renders (artifacts/notes/paper-1-investigation/review-experiment-designs.md,
# section 'D20: a counter trained only on single-colour renders', design commit 5c51dcfb). Run from a worktree pinned at the committed
# code.
#
#   bash launch_d20.sh stage1    one batch job (RTX 3060) running paper1_d20_counter.py data, train, check and d13 in order into
#                                paper1-d20-counter, stopping at the first failure. The run folder is created before the job is
#                                submitted; the job refuses to start if any output already exists.
#   bash launch_d20.sh sample2   stage 2 (paper1_d20_tries.py): two batch jobs (the cap is two at once), counts 1 and 2, and count 3,
#                                each stopping at its first failure. Per count k, first the identity: D14's n500 counter swapped back in
#                                on the first 128 cases (identity-c<k>), then `identity` against D14's n500 try 0 (first 32 byte for
#                                byte, all 128 reported; exits 1 so nothing after it runs); then D20's tries 0-3 (d20-try<j>-c<k>):
#                                try 0 from the case seeds, tries 1-3 from s + 1,000,000 j. Every run folder is created before submitting.
#   bash launch_d20.sh post2     after both sample2 jobs: one CPU batch job (the host's view of /datasets lags) running post2-run.
#   bash launch_d20.sh post2-run the links, the pick identity (D14's n500 counter through the wrapper over D14's n500 tries, against
#                                paper1-d14-pick-n500), D20's pick, then the sheet: items, build, lists (the leak check), recheck, and a
#                                check that calls/ holds no CSV. Stops at the first failure.
# Reader, committed before any try: python paper1_d20_tries.py read --run paper1-d20-blind-626
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
EXCLUDE=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
BATCH="--no-requeue --partition=batch --exclude=$EXCLUDE --export=ALL,FREE_MIN_MIB=6000,TRAIN_MONITOR=0"
S=$HERE/paper1_gpu.sbatch
X=paper1_d20_counter.py
R=paper1-d20-counter
T=paper1_d20_tries.py
TR=paper1-d20-tries-626
PK=paper1-d20-pick
PI=paper1-d20-pick-identity
BR=paper1-d20-blind-626
D14R=$P/paper1-d14-tries-626
D14WT=/home-mscluster/mmolefe/Playground/PhD/.worktrees/p1d14-d9e60e17
SPLIT=$P/paper1-first-lone-red/split.json
EVAL="--split $SPLIT --set evaluation --side touching"
MODE="--mode b442-look-undo-both"
OUTF=$P/launch/d20.submitted.txt
STAGE=${1:?stage1, sample2, post2 or post2-run}
seeds_of() { $PY -c "import json,sys; k,j=map(int,sys.argv[2:4]); s=sorted(json.load(open(sys.argv[1]))['evaluation'][f'count-{k}']['touching']); print(','.join(str(v+1000000*j) for v in s))" $SPLIT $1 $2; }

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $X $T paper1_best_sampler.py paper1_count_read.py paper1_sample.py; do
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$f >/dev/null || { echo "ABORT: $f is not committed"; exit 3; }
done
[ "$(git -C $D14WT rev-parse HEAD)" = d9e60e170ed0f47e701f87a301cb12ff9f1e630c ] || { echo "ABORT: $D14WT is not at d9e60e17"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }

case "$STAGE" in
stage1)
  for f in data.pt counter.pt check.json d13-read.json; do
    [ ! -e $P/$R/$f ] || { echo "ABORT: $P/$R/$f exists; never overwrite"; exit 3; }
  done
  for f in $P/paper1-p1ai-counter/counter.pt $P/paper1-p1ai-counter/data.pt $P/paper1-d13-blind-626/key.json; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
  mkdir -p $P/$R
  job=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R $S $R \
        $X data --run $R + $X train --run $R + $X check --run $R + $X d13 --run $R)
  log "D20 stage 1 job $job from $(git -C "$WT" rev-parse --short HEAD) into $P/$R"
  ;;
sample2)
  for f in $P/$R/counter.pt $P/paper1-d14-checks/counter-n500/counter.pt $P/paper1-d14-layout-n500/interaction-final-sampling.pt \
           $D14R/layout-source.json $P/paper1-d14-pick-n500/picks.json; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
  for k in 1 2 3; do [ -e $D14R/n500-try0-c$k/summary.json ] || { echo "ABORT: missing D14's n500 try 0 for count $k"; exit 3; }; done
  [ ! -e $P/$TR ] || { echo "ABORT: $P/$TR exists; never overwrite"; exit 3; }
  for k in 1 2 3; do
    mkdir -p $P/$TR/identity-c$k $P/$TR/identity-c$k-same
    for j in 0 1 2 3; do mkdir -p $P/$TR/d20-try$j-c$k; done
  done
  log "D20 stage 2 sample from $(git -C "$WT" rev-parse --short HEAD) in $WT (run folders created: $(ls $P/$TR | wc -l))"
  for group in "1 2" "3"; do
    CMD=()
    for k in $group; do
      [ ${#CMD[@]} = 0 ] || CMD+=(+)
      CMD+=($T sample --counter n500 --run $TR/identity-c$k $MODE $EVAL --counts $k --limit 128
            + $T identity --run $TR/identity-c$k-same --count $k)
    done
    for k in $group; do
      CMD+=(+ $T sample --counter d20 --run $TR/d20-try0-c$k $MODE $EVAL --counts $k)
      for j in 1 2 3; do CMD+=(+ $T sample --counter d20 --run $TR/d20-try$j-c$k $MODE --seeds $(seeds_of $k $j) --counts $k); done
    done
    name=$TR-c${group// /}
    job=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$name $S $TR "${CMD[@]}")
    log "D20 stage 2 counts $group: identity per count (D14's n500 counter swapped back in, first 128; first 32 against D14's n500 try 0 byte for byte) then D20 tries 0-3 (D20's counter in the step-18 removal; D14's n500 network, rule layouts, sampler): $job ($TR)"
  done
  ;;
post2)
  job=$(sbatch --parsable --no-requeue --partition=batch --exclude=$EXCLUDE --time=02:00:00 --cpus-per-task=4 \
        --job-name=paper1-d20-post2 --output=$P/logs/paper1-d20-post2-%j.log --wrap "bash $HERE/launch_d20.sh post2-run")
  log "D20 stage 2 pick identity, pick and sheet on a batch node: $job (log $P/logs/paper1-d20-post2-$job.log)"
  ;;
post2-run)
  for k in 1 2 3; do
    f=$P/$TR/identity-c$k-same/identity.json
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
    $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['pass'] else 1)" $f || { echo "ABORT: $f does not pass"; exit 3; }
    for j in 0 1 2 3; do [ -e $P/$TR/d20-try$j-c$k/summary.json ] || { echo "ABORT: missing $P/$TR/d20-try$j-c$k/summary.json"; exit 3; }; done
  done
  for d in $P/$PK $P/$PI $P/$TR/tries $P/$BR; do [ ! -e $d ] || { echo "ABORT: $d exists; never overwrite"; exit 3; }; done
  log "D20 stage 2 post (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  for k in 1 2 3; do for j in 0 1 2 3; do
    mkdir -p $P/$TR/tries/try-$j; ln -s $P/$TR/d20-try$j-c$k/count-$k $P/$TR/tries/try-$j/count-$k
  done; done
  cd "$WT"
  export CUDA_VISIBLE_DEVICES=""
  $PY $HERE/$T pick-identity --run $PI
  $PY $HERE/$T pick --run $PK
  $PY $HERE/$T items --run $BR
  $PY $HERE/$T build --run $BR
  $PY $HERE/$T lists --run $BR
  $PY $HERE/$T recheck --run $BR
  csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
  [ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
  log "D20 stage 2 pick identity passed, picked ($PK), blind sheet built ($BR; leak check clean; no CSV in calls/)"
  ;;
*) echo "unknown stage $STAGE"; exit 2 ;;
esac
