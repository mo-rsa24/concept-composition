#!/bin/bash
# Paper 1, D23: the frozen recipe, read once on the sealed set (artifacts/notes/paper-1-investigation/review-experiment-designs.md,
# section 'D23: the frozen recipe, read once on the sealed set', commit 30e73c11, and '2026-12-06 12:56 UTC: D23's sealed seeds,
# replaced', commit d76f28ad). Sealed seeds 90,000 to 90,255; nothing else may sample 90,000 to 91,999. Run from a worktree pinned at
# the committed code; paper1-sealed-recipe.json (beside paper1_d23_sealed.py) is committed before any stage below runs.
#
#   bash launch_d23.sh cases          one batch job (RTX 3060): verify (every hash against the recipe; no picture at 090000-091999
#                                     anywhere), the split identity (the 626's rule redrawn at 20,000 to 20,255 must give the 626's
#                                     lists exactly; exits 1 otherwise, before any sealed seed is drawn), then the lone red and blue
#                                     experts at 90,000 to 90,255, counts 1 to 3, and paper1_sample.py split into
#                                     paper1-d23-sealed-cases/split.json
#   bash launch_d23.sh record-cases   CPU batch job, run from the build worktree: paper1_d23_sealed.py cases writes the cases per count
#                                     and the split's SHA-256 into paper1-sealed-recipe.json; committed before any method picture
#   bash launch_d23.sh sample         three batch jobs, at most two running: the paper's recipe (D15 rule layouts) tries 0-3, the
#                                     training-layout recipe (D13) tries 0-3, then (after the first) the joint model's tries 0-4; each
#                                     begins with verify --stage-name methods. Try 0 from the sealed split in batches of 128 per count,
#                                     tries 1-3 (1-4) from seeds s + 1,000,000 j in seed order.
#   bash launch_d23.sh pick           CPU here: verify, links tries-rule and tries-training, paper1_d9_pick.py over each set
#   bash launch_d23.sh sheet          CPU here: items, build, lists (the leak check), recheck, no CSV in calls/
#   bash launch_d23.sh on-node <pick|sheet|record-cases>   the CPU stage as a batch job (the host's view of /datasets can be stale)
# Reader, committed before any sealed picture: python paper1_d23_sealed.py read --run paper1-d23-blind
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
EXCLUDE=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
BATCH="--no-requeue --partition=batch --exclude=$EXCLUDE --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
X=paper1_d23_sealed.py
CR=paper1-d23-sealed-cases
SPLIT=$P/$CR/split.json
SEALED_EVAL="--split $SPLIT --set evaluation --side touching"
MEAN=$P/paper1-first-lone-red/mean-empty.pt
MODE="--mode b442-look-undo-both"
R=paper1-d23-tries
BR=paper1-d23-blind
OUTF=$P/launch/d23.submitted.txt
STAGE=${1:?cases, record-cases, sample, pick, sheet or on-node}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code and the committed recipe"; exit 3; }
for f in $X paper1-sealed-recipe.json paper1_d15_tries.py paper1_d13_layout_best.py paper1_d9_pick.py investigation/exp_f04_matched_compute.py; do
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$f >/dev/null || { echo "ABORT: $f is not committed"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
cases_recorded() { $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('cases') else 1)" $HERE/paper1-sealed-recipe.json; }
# count k's sealed touching seeds plus 1,000,000 j, in seed order, comma-separated, from the committed recipe (verify checks on the node
# that the sealed split's SHA-256 equals the recipe's)
seeds_of() { $PY -c "import json,sys; k,j=map(int,sys.argv[2:4]); s=sorted(json.load(open(sys.argv[1]))['cases']['touching_seeds'][str(k)]); print(','.join(str(v+1000000*j) for v in s))" $HERE/paper1-sealed-recipe.json $1 $2; }

case "$STAGE" in
cases)
  ! cases_recorded || { echo "ABORT: the recipe already records cases"; exit 3; }
  [ ! -e $P/$CR ] || { echo "ABORT: $P/$CR exists; never overwrite"; exit 3; }
  mkdir -p $P/$CR/identity/lone-red $P/$CR/identity/lone-blue $P/$CR/lone-red $P/$CR/lone-blue
  log "D23 cases from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  CMD=($X verify --run $CR --stage-name cases
       + paper1_sample.py lone --run $CR/identity/lone-red --expert red --counts 1,2,3 --seeds 20000-20255
       + paper1_sample.py lone --run $CR/identity/lone-blue --expert blue --counts 1,2,3 --seeds 20000-20255
       + paper1_sample.py split --run $CR/identity --set evaluation --red-dir $P/$CR/identity/lone-red --blue-dir $P/$CR/identity/lone-blue
         --mean-empty $MEAN --counts 1,2,3 --seeds 20000-20255
       + $X split-identity --run $CR/identity
       + paper1_sample.py lone --run $CR/lone-red --expert red --counts 1,2,3 --seeds 90000-90255
       + paper1_sample.py lone --run $CR/lone-blue --expert blue --counts 1,2,3 --seeds 90000-90255
       + paper1_sample.py split --run $CR --set evaluation --red-dir $P/$CR/lone-red --blue-dir $P/$CR/lone-blue
         --mean-empty $MEAN --counts 1,2,3 --seeds 90000-90255)
  job=$(sbatch --parsable $BATCH --time=01:00:00 --job-name=$CR $S $CR "${CMD[@]}")
  log "D23 cases (verify; split identity at 20000-20255 against the 626; lone red and blue at 90000-90255; split): $job ($CR)"
  ;;
record-cases)
  [ -e $SPLIT ] && [ -e $P/$CR/identity/identity.json ] || { echo "ABORT: the cases job has not finished"; exit 3; }
  ! cases_recorded || { echo "ABORT: the recipe already records cases"; exit 3; }
  log "D23 record cases (CPU, $(hostname -s)) in $WT"
  cd "$WT"
  CUDA_VISIBLE_DEVICES="" $PY $HERE/$X cases
  log "D23 cases recorded in $HERE/paper1-sealed-recipe.json (commit it before any method picture)"
  ;;
sample)
  cases_recorded || { echo "ABORT: the recipe records no cases; run record-cases and commit"; exit 3; }
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; never overwrite"; exit 3; }
  for k in 1 2 3; do for j in 0 1 2 3; do mkdir -p $P/$R/rule-try$j-c$k $P/$R/training-try$j-c$k; done; done
  mkdir -p $P/$R/joint
  log "D23 sample from $(git -C "$WT" rev-parse --short HEAD) in $WT (run folders created: $(ls $P/$R | wc -l))"
  jobs=()
  for src in rule training; do
    CMD=($X verify --run $R --stage-name methods)
    for k in 1 2 3; do
      CMD+=(+ paper1_d15_tries.py sample --source $src --run $R/$src-try0-c$k $MODE $SEALED_EVAL --counts $k)
      for j in 1 2 3; do
        CMD+=(+ paper1_d15_tries.py sample --source $src --run $R/$src-try$j-c$k $MODE --seeds $(seeds_of $k $j) --counts $k)
      done
    done
    job=$(sbatch --parsable $BATCH --time=05:00:00 --job-name=$R-$src $S $R "${CMD[@]}")
    jobs+=($job)
    log "D23 $src-layout recipe, tries 0-3 at counts 1-3 on the sealed cases: $job ($R/$src-try<j>-c<k>)"
  done
  CMD=($X verify --run $R --stage-name methods + $X sample-joint --run $R/joint)
  job=$(sbatch --parsable $BATCH --time=01:30:00 --dependency=afterany:${jobs[0]} --job-name=$R-joint $S $R "${CMD[@]}")
  log "D23 joint model with repair, tries 0-4 on the sealed cases (after ${jobs[0]}, so at most two run): $job ($R/joint)"
  ;;
pick)
  cases_recorded || { echo "ABORT: the recipe records no cases"; exit 3; }
  for k in 1 2 3; do
    for j in 0 1 2 3; do for src in rule training; do
      [ -e $P/$R/$src-try$j-c$k/summary.json ] || { echo "ABORT: missing $P/$R/$src-try$j-c$k/summary.json"; exit 3; }
    done; done
  done
  for j in 0 1 2 3 4; do [ -e $P/$R/joint/try-$j/repairs.jsonl ] || { echo "ABORT: missing joint try $j"; exit 3; }; done
  for d in $P/paper1-d23-pick-rule $P/paper1-d23-pick-training $P/paper1-d23-pick-joint $P/$R/tries-rule $P/$R/tries-training; do
    [ ! -e $d ] || { echo "ABORT: $d exists; never overwrite"; exit 3; }
  done
  log "D23 pick (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  export CUDA_VISIBLE_DEVICES=""
  $PY $HERE/$X verify --run $R --stage-name pick
  for src in rule training; do
    for k in 1 2 3; do for j in 0 1 2 3; do
      mkdir -p $P/$R/tries-$src/try-$j
      ln -s $P/$R/$src-try$j-c$k/count-$k $P/$R/tries-$src/try-$j/count-$k
    done; done
    $PY $HERE/paper1_d9_pick.py pick --run paper1-d23-pick-$src --tries-dir "$P/$R/tries-$src/try-{j}" --max-tries 4 $SEALED_EVAL --counts 1,2,3
  done
  $PY $HERE/paper1_d9_pick.py pick --run paper1-d23-pick-joint --tries-dir "$P/$R/joint/try-{j}" --max-tries 5 $SEALED_EVAL --counts 1,2,3
  log "D23 pick done (paper1-d23-pick-rule, -training, -joint)"
  ;;
sheet)
  for f in $P/paper1-d23-pick-rule/summary.json $P/paper1-d23-pick-training/summary.json $P/paper1-d23-pick-joint/summary.json; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
  [ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
  log "D23 blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  export CUDA_VISIBLE_DEVICES=""
  $PY $HERE/$X items --run $BR
  $PY $HERE/$X build --run $BR
  $PY $HERE/$X lists --run $BR
  $PY $HERE/$X recheck --run $BR
  csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
  [ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
  log "D23 blind sheet built ($BR; no CSV in calls/)"
  ;;
on-node)
  what=${2:?pick, sheet or record-cases}
  case "$what" in pick|sheet|record-cases) ;; *) echo "on-node runs pick, sheet or record-cases"; exit 2 ;; esac
  job=$(sbatch --parsable --no-requeue --partition=batch --exclude=$EXCLUDE --time=01:00:00 --cpus-per-task=4 \
        --job-name=paper1-d23-$what --output=$P/logs/paper1-d23-$what-%j.log --wrap "bash $HERE/launch_d23.sh $what")
  log "D23 $what on a batch node: $job (log $P/logs/paper1-d23-$what-$job.log)"
  ;;
*)
  echo "usage: bash launch_d23.sh cases | record-cases | sample | pick | sheet | on-node <pick|sheet|record-cases>"; exit 2 ;;
esac
