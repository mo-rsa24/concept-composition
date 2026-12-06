#!/bin/bash
# Paper 1, D15: layouts made by a rule in place of training scenes (artifacts/notes/paper-1-investigation/review-experiment-designs.md,
# section 'D15: layouts made by a rule in place of training scenes'; design commit 60d34085). D13's pipeline (launch_d13.sh, commits
# f9fcfbdb and a580cf96) with paper1_d11_layout.layouts_for replaced by paper1_d15_rule.rule_layouts through
# paper1_d15_tries.py sample --source rule. Run from a worktree pinned at the committed code.
#
#   bash launch_d15.sh layouts   CPU here: paper1_d15_rule.py constants (re-derive the rule's constants from the single-colour masks,
#                                exits 1 on a difference) then sheet (the 30 rule layouts beside 30 training layouts, and the rule's
#                                check over all 626 x 4 try seeds) into paper1-d15-layouts. Before any sampling.
#   bash launch_d15.sh smoke     one batch job: source training and source rule on the first 8 cases of count 3 (one batch of 8), into
#                                paper1-d15-smoke; a wiring check of the layout rows (mismatches must be 0), deciding nothing
#   bash launch_d15.sh sample    three batch jobs (RTX 3060), one per count k, each stopping at its first failure:
#                                  1. the identity: source training (layouts_for restored) on the first 128 cases of count k (one batch
#                                     of 128, as D13 drew) into identity-c<k>, then paper1_d15_tries.py identity against D13's try 0
#                                     (paper1-d13-tries-626/d13-try0-c<k>): the first 32 byte for byte (exits 1 on any difference, so
#                                     nothing after it runs), all 128 reported
#                                  2. D15 tries j = 0..3 (source rule): try 0 from the case seeds in D2's batch layout, tries 1-3 from
#                                     seeds s + 1,000,000 j in seed order, as D13's (rule-try<j>-c<k>)
#                                Every run folder is created here before any job is submitted.
#   bash launch_d15.sh pick      CPU here: links tries/try-<j>/count-<k> to rule-try<j>-c<k>/count-<k>, then paper1_d9_pick.py pick over
#                                the four tries into paper1-d15-pick (code unchanged; D10, D12 and D13 picked with the same)
#   bash launch_d15.sh copying   CPU here: paper1_d15_tries.py copying (the copying share for D15 and the same read on D13)
#   bash launch_d15.sh quality   one batch job: paper1_d15_tries.py quality (KID and the side reads on both picked sets of 626)
#   bash launch_d15.sh sheet     CPU here: items, build, lists (the leak check), recheck, then a check that calls/ holds no CSV
#   bash launch_d15.sh on-node <pick|copying|sheet>   the CPU stage as a batch job (the host's view of /datasets can be stale)
# Reader, committed before any try: python paper1_d15_tries.py read --run paper1-d15-blind-626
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
X=paper1_d15_tries.py
RL=paper1_d15_rule.py
MODE="--mode b442-look-undo-both"
R=paper1-d15-tries-626
SM=paper1-d15-smoke
LY=paper1-d15-layouts
PK=paper1-d15-pick
CP=paper1-d15-copying
Q=paper1-d15-quality
BR=paper1-d15-blind-626
D13R=$P/paper1-d13-tries-626
OUTF=$P/launch/d15.submitted.txt
IDENTITY_CASES=128
STAGE=${1:?layouts, smoke, sample, pick, copying, quality, sheet or on-node}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $X $RL paper1_d13_layout_best.py paper1_d13_tries.py; do
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$f >/dev/null || { echo "ABORT: $f is not committed"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
# count k's evaluation touching seeds plus 1,000,000 j, in seed order, comma-separated
seeds_of() { $PY -c "import json,sys; k,j=map(int,sys.argv[2:4]); s=sorted(json.load(open(sys.argv[1]))['evaluation'][f'count-{k}']['touching']); print(','.join(str(v+1000000*j) for v in s))" $SPLIT $1 $2; }
inputs() {
  for f in $SPLIT $P/paper1-p1ai-counter/counter.pt $P/paper1-d11-layout/interaction-final.pt \
           $P/paper1-pack-joint4-touching/centre-maps.pt $P/paper1-p1di-guide-{red,blue,empty}/network-snapshot-0000250-0.100.pkl \
           $P/$LY/constants.json $P/$LY/rule-beside-training.png; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
  $PY -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d['pass'] else 1)" $P/$LY/constants.json \
    || { echo "ABORT: $P/$LY/constants.json does not pass"; exit 3; }
}

case "$STAGE" in
layouts)
  for f in constants.json rule-beside-training.png; do [ ! -e $P/$LY/$f ] || { echo "ABORT: $P/$LY/$f exists; never overwrite"; exit 3; }; done
  mkdir -p $P/$LY
  log "D15 layouts (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  CUDA_VISIBLE_DEVICES="" $PY $HERE/$RL constants --run $LY
  CUDA_VISIBLE_DEVICES="" $PY $HERE/$RL sheet --run $LY
  log "D15 layouts done ($LY/rule-beside-training.png)"
  ;;
smoke)
  inputs
  [ ! -e $P/$SM ] || { echo "ABORT: $P/$SM exists; never overwrite"; exit 3; }
  for a in training rule; do mkdir -p $P/$SM/$a; done
  log "D15 smoke from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  CMD=($X sample --source training --run $SM/training $MODE $EVAL --counts 3 --limit 8
       + $X sample --source rule --run $SM/rule $MODE $EVAL --counts 3 --limit 8)
  job=$(sbatch --parsable $BATCH --time=00:40:00 --job-name=$SM $S $SM "${CMD[@]}")
  log "D15 smoke (source training and source rule on the first 8 cases of count 3; layout-row wiring, deciding nothing): $job ($SM)"
  ;;
sample)
  inputs
  for k in 1 2 3; do
    for f in $D13R/d13-try0-c$k/count-$k $D13R/d13-try0-c$k/summary.json; do [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
  done
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; never overwrite"; exit 3; }
  for k in 1 2 3; do
    mkdir -p $P/$R/identity-c$k $P/$R/identity-c$k-same
    for j in 0 1 2 3; do mkdir -p $P/$R/rule-try$j-c$k; done
  done
  log "D15 sample from $(git -C "$WT" rev-parse --short HEAD) in $WT (run folders created: $(ls $P/$R | wc -l))"
  for k in 1 2 3; do
    CMD=($X sample --source training --run $R/identity-c$k $MODE $EVAL --counts $k --limit $IDENTITY_CASES
         + $X identity --run $R/identity-c$k-same --count $k
         + $X sample --source rule --run $R/rule-try0-c$k $MODE $EVAL --counts $k)
    for j in 1 2 3; do
      CMD+=(+ $X sample --source rule --run $R/rule-try$j-c$k $MODE --seeds $(seeds_of $k $j) --counts $k)
    done
    job=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-c$k $S $R "${CMD[@]}")
    log "D15 count $k: identity (layouts_for restored, first $IDENTITY_CASES cases; first 32 against D13's d13-try0-c$k byte for byte) then D15 tries 0-3 (rule layouts; D13's sampler and network): $job ($R/rule-try<j>-c$k)"
  done
  ;;
pick)
  for k in 1 2 3; do
    f=$P/$R/identity-c$k-same/identity.json
    [ -e $f ] || { echo "ABORT: missing $f (the sample job for count $k has not finished)"; exit 3; }
    for j in 0 1 2 3; do
      [ -e $P/$R/rule-try$j-c$k/summary.json ] || { echo "ABORT: missing $P/$R/rule-try$j-c$k/summary.json"; exit 3; }
    done
  done
  for d in $P/$PK $P/$R/tries; do [ ! -e $d ] || { echo "ABORT: $d exists; never overwrite"; exit 3; }; done
  log "D15 pick (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  for k in 1 2 3; do
    for j in 0 1 2 3; do
      mkdir -p $P/$R/tries/try-$j
      ln -s $P/$R/rule-try$j-c$k/count-$k $P/$R/tries/try-$j/count-$k
    done
  done
  cd "$WT"
  CUDA_VISIBLE_DEVICES="" $PY $HERE/paper1_d9_pick.py pick --run $PK --tries-dir "$P/$R/tries/try-{j}" --max-tries 4 $EVAL --counts 1,2,3
  log "D15 pick done ($PK)"
  ;;
copying)
  for f in $P/$PK/summary.json $P/paper1-d13-pick/summary.json $P/paper1-d13-copying/distances.json; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
  [ ! -e $P/$CP/distances.json ] || { echo "ABORT: $P/$CP/distances.json exists; never overwrite"; exit 3; }
  mkdir -p $P/$CP
  log "D15 copying read (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  CUDA_VISIBLE_DEVICES="" $PY $HERE/$X copying --run $CP
  log "D15 copying read done ($CP)"
  ;;
quality)
  for f in $P/$PK/summary.json $P/paper1-d13-pick/summary.json; do [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
  [ ! -e $P/$Q/d15-quality.json ] || { echo "ABORT: $P/$Q/d15-quality.json exists; never overwrite"; exit 3; }
  mkdir -p $P/$Q
  log "D15 quality submit from $(git -C "$WT" rev-parse --short HEAD)"
  job=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$Q $S $Q $X quality --run $Q)
  log "D15 quality (KID and side reads on both picked sets): $job ($Q)"
  ;;
sheet)
  for k in 1 2 3; do
    for d in $P/$PK $P/paper1-d13-pick; do
      n=$(ls $d/both/best-of-4/count-$k/ | grep -c png)
      m=$($PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))['evaluation'][f'count-{sys.argv[2]}']['touching']))" $SPLIT $k)
      [ "$n" = "$m" ] || { echo "ABORT: count $k: $d holds $n pictures, the split $m"; exit 3; }
    done
  done
  for f in $P/$Q/d15-quality.json $P/$CP/distances.json; do [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
  [ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
  log "D15 blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  export CUDA_VISIBLE_DEVICES=""
  $PY $HERE/$X items --run $BR
  $PY $HERE/$X build --run $BR
  $PY $HERE/$X lists --run $BR
  $PY $HERE/$X recheck --run $BR
  csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
  [ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
  log "D15 blind sheet built ($BR; no CSV in calls/)"
  ;;
on-node)
  what=${2:?pick, copying or sheet}
  case "$what" in pick|copying|sheet) ;; *) echo "on-node runs pick, copying or sheet"; exit 2 ;; esac
  job=$(sbatch --parsable --no-requeue --partition=batch --exclude=$EXCLUDE --time=01:00:00 --cpus-per-task=4 \
        --job-name=paper1-d15-$what --output=$P/logs/paper1-d15-$what-%j.log --wrap "bash $HERE/launch_d15.sh $what")
  log "D15 $what on a batch node: $job (log $P/logs/paper1-d15-$what-$job.log)"
  ;;
*)
  echo "usage: bash launch_d15.sh layouts | smoke | sample | pick | copying | quality | sheet | on-node <pick|copying|sheet>"; exit 2 ;;
esac
