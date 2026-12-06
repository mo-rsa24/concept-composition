#!/bin/bash
# Paper 1, D26 part 2: training seeds 1 and 2 through the paper's recipe, read blind with seed 0 on one sheet
# (artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D26: accuracy of the reviewers by method, and the two
# other training seeds', design commit 30e73c11). Code: paper1_d26_seeds.py (sampler wrapper, seed-0 identity, sheet, reader) and
# paper1_d11_layout.py train (D11's layout fine-tune, recipe unchanged, --start set). Run from a worktree pinned at the committed code.
# Batch partition (RTX 3060), at most two of these jobs at once, the exclude list below.
#
#   bash launch_d26.sh checks       one job: a zero-update D11 run from seed 0's correction, then D11's check-start on it (update-0
#                                   validation loss against 0.025149; exits 1 on a difference), then zero-update runs from seeds 1 and
#                                   2 (read beside it, deciding nothing), into paper1-d26-layout-checks
#   bash launch_d26.sh train <n> [dep]   D11's fine-tune from paper1-p1am-centre-s<n> into paper1-d26-layout-s<n>: plan.json's 13,000
#                                   updates, seed 0 draws, monitor every 1,000 updates, one part of at most 23 hours (resumable);
#                                   refuses unless checks passed; [dep] an sbatch dependency such as afterok:123
#   bash launch_d26.sh part2 <n> <id>    the next part of seed n's fine-tune after job <id> (afterany)
#   bash launch_d26.sh identity     one job: seed 0 through paper1_d26_seeds.py sample on the first 128 cases of each count (one batch
#                                   of 128), each followed by the identity against D15's try 0 (first 32 byte for byte; exits 1)
#   bash launch_d26.sh sample <n>   one job for seed n (1 or 2): tries 0 to 3 on the 626 for counts 1, 2, 3 (try 0 from the case seeds
#                                   in the sampler's batches of 128, tries 1-3 from seed + 1,000,000 j), refusing unless the seed's
#                                   fine-tune finished and all three identities passed
#   bash launch_d26.sh pick <n>     CPU here: links tries-s<n>/try-<j>/count-<k>, then paper1_d9_pick.py pick into paper1-d26-pick-s<n>
#   bash launch_d26.sh sheet        CPU here: items, build, lists (leak check), recheck, then a check that calls/ holds no CSV
#   bash launch_d26.sh on-node <pick <n>|sheet>   the CPU stage as a batch job (the host's view of /datasets can be stale)
# Reader, committed before any try: python paper1_d26_seeds.py read --run paper1-d26-blind-626
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
SPLIT=$P/paper1-first-lone-red/split.json
EVAL="--split $SPLIT --set evaluation --side touching"
EXCLUDE=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
BATCH="--no-requeue --partition=batch --exclude=$EXCLUDE --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
X=paper1_d26_seeds.py
D=paper1_d11_layout.py
MODE="--mode b442-look-undo-both"
PLAN=paper1-p1bz-ca-cb-prep/plan/plan.json
CK=paper1-d26-layout-checks
R=paper1-d26-tries-626
BR=paper1-d26-blind-626
OUTF=$P/launch/d26.submitted.txt
STAGE=${1:?checks, train, part2, identity, sample, pick, sheet or on-node}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $X $D launch_d26.sh paper1_d15_tries.py paper1_d13_layout_best.py; do
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$f >/dev/null || { echo "ABORT: $f is not committed"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
seeds_of() { $PY -c "import json,sys; k,j=map(int,sys.argv[2:4]); s=sorted(json.load(open(sys.argv[1]))['evaluation'][f'count-{k}']['touching']); print(','.join(str(v+1000000*j) for v in s))" $SPLIT $1 $2; }
start_of() { case "$1" in 1|2) echo $P/paper1-p1am-centre-s$1 ;; *) echo "seed must be 1 or 2" >&2; exit 2 ;; esac; }
checks_pass() {
  $PY -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d['all_pass'] else 1)" $P/$CK/check-start-s0/check-start.json \
    || { echo "ABORT: $P/$CK/check-start-s0/check-start.json does not pass (run checks first)"; exit 3; }
}
train_line() {   # $1 seed, $2 dependency (may be empty)
  local n=$1 dep=${2:-} st
  st=$(start_of $n)
  sbatch --parsable $BATCH --time=1-00:00:00 ${dep:+--dependency=$dep} --job-name=paper1-d26-layout-s$n $S paper1-d26-layout-s$n \
    $D train --run paper1-d26-layout-s$n --start $st --updates-from $PLAN --resume --part-hours 23 --eval-every 1000 \
      --wandb-group "method improvements" --wandb-tags D26,training,batch-3060,seed-$n \
      --wandb-title "D26: D11's layout fine-tune from the correction's training seed $n" \
      --wandb-notes "D26 part 2: paper1_d11_layout.py train, D11's recipe, draws and 13,000 updates unchanged, start paper1-p1am-centre-s$n"
}

case "$STAGE" in
checks)
  [ ! -e $P/$CK ] || { echo "ABORT: $P/$CK exists; never overwrite"; exit 3; }
  for d in zero-s0 check-start-s0 zero-s1 zero-s2; do mkdir -p $P/$CK/$d; done
  log "D26 checks from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  a=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$CK $S $CK \
    $D train --run $CK/zero-s0 --updates 0 --no-wandb --eval-every 0 \
    + $D check-start --run $CK/check-start-s0 --zero-run $CK/zero-s0 \
    + $D train --run $CK/zero-s1 --start $(start_of 1) --updates 0 --no-wandb --eval-every 0 \
    + $D train --run $CK/zero-s2 --start $(start_of 2) --updates 0 --no-wandb --eval-every 0)
  log "D26 checks (seed 0 zero-update run and D11's check-start against 0.025149; seeds 1 and 2 zero-update runs, deciding nothing): $a ($CK)"
  ;;
train)
  n=${2:?seed 1 or 2}
  checks_pass
  [ ! -e $P/paper1-d26-layout-s$n ] || { echo "ABORT: $P/paper1-d26-layout-s$n exists; resume it with part2"; exit 3; }
  mkdir -p $P/paper1-d26-layout-s$n
  log "D26 fine-tune seed $n from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  j=$(train_line $n "${3:-}")
  log "D26 fine-tune seed $n part 1: $j (paper1-d26-layout-s$n, start $(start_of $n))${3:+, after $3}"
  ;;
part2)
  n=${2:?seed 1 or 2}; prev=${3:?the job id of the previous part}
  j=$(train_line $n afterany:$prev)
  log "D26 fine-tune seed $n next part: $j (paper1-d26-layout-s$n), after afterany:$prev"
  ;;
identity)
  for k in 1 2 3; do [ -e $P/paper1-d15-tries-626/rule-try0-c$k/summary.json ] || { echo "ABORT: D15's try 0 count $k missing"; exit 3; }; done
  for k in 1 2 3; do
    for d in $P/$R/s0-identity-c$k $P/$R/s0-identity-c$k-same; do [ ! -e $d ] || { echo "ABORT: $d exists; never overwrite"; exit 3; }; done
  done
  for k in 1 2 3; do mkdir -p $P/$R/s0-identity-c$k $P/$R/s0-identity-c$k-same; done
  log "D26 seed-0 identity from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  CMD=()
  for k in 1 2 3; do
    [ ${#CMD[@]} = 0 ] || CMD+=(+)
    CMD+=($X sample --net 0 --run $R/s0-identity-c$k $MODE $EVAL --counts $k --limit 128
          + $X identity --run $R/s0-identity-c$k-same --count $k)
  done
  j=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R-s0-identity $S $R "${CMD[@]}")
  log "D26 seed-0 identity (first 128 cases per count through the wrapper; first 32 against D15's rule-try0-c<k> byte for byte): $j ($R/s0-identity-c<k>)"
  ;;
sample)
  n=${2:?seed 1 or 2}; start_of $n >/dev/null
  [ -e $P/paper1-d26-layout-s$n/train.json ] && [ -e $P/paper1-d26-layout-s$n/interaction-final.pt ] \
    || { echo "ABORT: the seed $n fine-tune has not finished (no train.json or interaction-final.pt)"; exit 3; }
  for k in 1 2 3; do
    $PY -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d['pass'] and d['identical_first_32']==32 else 1)" \
      $P/$R/s0-identity-c$k-same/identity.json || { echo "ABORT: seed-0 identity count $k has not passed"; exit 3; }
  done
  for k in 1 2 3; do for j in 0 1 2 3; do [ ! -e $P/$R/s$n-try$j-c$k ] || { echo "ABORT: $P/$R/s$n-try$j-c$k exists"; exit 3; }; done; done
  for k in 1 2 3; do for j in 0 1 2 3; do mkdir -p $P/$R/s$n-try$j-c$k; done; done
  log "D26 sample seed $n from $(git -C "$WT" rev-parse --short HEAD) in $WT (run folders created)"
  CMD=()
  for k in 1 2 3; do
    [ ${#CMD[@]} = 0 ] || CMD+=(+)
    CMD+=($X sample --net $n --run $R/s$n-try0-c$k $MODE $EVAL --counts $k)
    for j in 1 2 3; do CMD+=(+ $X sample --net $n --run $R/s$n-try$j-c$k $MODE --seeds $(seeds_of $k $j) --counts $k); done
  done
  job=$(sbatch --parsable $BATCH --time=05:00:00 --job-name=$R-s$n $S $R "${CMD[@]}")
  log "D26 sample seed $n (tries 0-3, counts 1-3, the rule's layouts, D15's sampler, paper1-d26-layout-s$n/interaction-final.pt): $job ($R/s$n-try<j>-c<k>)"
  ;;
pick)
  n=${2:?seed 1 or 2}; start_of $n >/dev/null
  PK=paper1-d26-pick-s$n
  for k in 1 2 3; do for j in 0 1 2 3; do
    [ -e $P/$R/s$n-try$j-c$k/summary.json ] || { echo "ABORT: missing $P/$R/s$n-try$j-c$k/summary.json"; exit 3; }
  done; done
  for d in $P/$PK $P/$R/tries-s$n; do [ ! -e $d ] || { echo "ABORT: $d exists; never overwrite"; exit 3; }; done
  log "D26 pick seed $n (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  for k in 1 2 3; do for j in 0 1 2 3; do
    mkdir -p $P/$R/tries-s$n/try-$j
    ln -s $P/$R/s$n-try$j-c$k/count-$k $P/$R/tries-s$n/try-$j/count-$k
  done; done
  cd "$WT"
  CUDA_VISIBLE_DEVICES="" $PY $HERE/paper1_d9_pick.py pick --run $PK --tries-dir "$P/$R/tries-s$n/try-{j}" --max-tries 4 $EVAL --counts 1,2,3
  log "D26 pick seed $n done ($PK)"
  ;;
sheet)
  for d in $P/paper1-d15-pick $P/paper1-d26-pick-s1 $P/paper1-d26-pick-s2; do
    [ -e $d/summary.json ] || { echo "ABORT: missing $d/summary.json"; exit 3; }
    for k in 1 2 3; do
      c=$(ls $d/both/best-of-4/count-$k/ | grep -c png)
      m=$($PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))['evaluation'][f'count-{sys.argv[2]}']['touching']))" $SPLIT $k)
      [ "$c" = "$m" ] || { echo "ABORT: count $k: $d holds $c pictures, the split $m"; exit 3; }
    done
  done
  [ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
  log "D26 blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  export CUDA_VISIBLE_DEVICES=""
  $PY $HERE/$X items --run $BR
  $PY $HERE/$X build --run $BR
  $PY $HERE/$X lists --run $BR
  $PY $HERE/$X recheck --run $BR
  csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
  [ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
  log "D26 blind sheet built ($BR; no CSV in calls/)"
  ;;
on-node)
  what=${2:?pick <n> or sheet}
  case "$what" in pick) arg="pick ${3:?seed}"; name=pick-s$3 ;; sheet) arg=sheet; name=sheet ;; *) echo "on-node runs pick <n> or sheet"; exit 2 ;; esac
  job=$(sbatch --parsable --no-requeue --partition=batch --exclude=$EXCLUDE --time=01:00:00 --cpus-per-task=4 \
        --job-name=paper1-d26-$name --output=$P/logs/paper1-d26-$name-%j.log --wrap "bash $HERE/launch_d26.sh $arg")
  log "D26 $arg on a batch node: $job (log $P/logs/paper1-d26-$name-$job.log)"
  ;;
*)
  echo "usage: bash launch_d26.sh checks | train <n> [dep] | part2 <n> <id> | identity | sample <n> | pick <n> | sheet | on-node <pick <n>|sheet>"; exit 2 ;;
esac
