#!/bin/bash
# Paper 1, D13: the layout input inside the best version (artifacts/notes/paper-1-investigation/review-experiment-designs.md, section
# 'D13: the layout input inside the best version'; design commit c0790918). D12's pipeline (launch_d12.sh, commits 2d924c69 and
# 3a7f0a9c) with the correction swapped by paper1_d13_layout_best.py --arm {d13,p1cb,identity}. Run from a worktree pinned at the
# committed code.
#
#   bash launch_d13.sh smoke     one batch job: the three arms on the first 8 cases of count 3 (one batch of 8), into
#                                paper1-d13-smoke; a wiring check of the layout rows (mismatches must be 0), deciding nothing
#   bash launch_d13.sh sample    three batch jobs (RTX 3060), one per count k, each stopping at its first failure:
#                                  1. the identity: D12's own correction as a layout network (layout input at zero), layouts given,
#                                     on the first 128 cases of count k (one batch of 128, as D2, D10 and D12 drew) into
#                                     identity-c<k>, then paper1_d13_tries.py identity against D12's try 0
#                                     (paper1-d12-tries-626/try0-c<k>): the first 32 byte for byte (the registered identity; exits 1
#                                     on any difference, so nothing after it runs), all 128 reported
#                                  2. D13 tries j = 0..3 (D11's network, layout given): try 0 from the case seeds in D2's batch layout,
#                                     tries 1-3 from seeds s + 1,000,000 j in seed order, as D12's (d13-try<j>-c<k>)
#                                  3. P1-cb in the same pipeline, tries j = 0..3, the same seeds and batches (p1cb-try<j>-c<k>)
#                                Every run folder is created here before any job is submitted.
#   bash launch_d13.sh pick      CPU here: links tries/<arm>/try-<j>/count-<k> to <arm>-try<j>-c<k>/count-<k>, then paper1_d9_pick.py
#                                pick over each arm's four tries: D13 into paper1-d13-pick, P1-cb into paper1-d13-p1cb-pick (code
#                                unchanged; D10 and D12 picked with the same)
#   bash launch_d13.sh copying   CPU here: paper1_d13_tries.py copying (D11's distance read on the three picked sets; the copying limit)
#   bash launch_d13.sh quality   one batch job: paper1_d13_tries.py quality (KID and the side reads on the three picked sets of 626)
#   bash launch_d13.sh sheet     CPU here: items, build, lists (the leak check), recheck, then a check that calls/ holds no CSV
# Reader, committed before any try: python paper1_d13_tries.py read --run paper1-d13-blind-626
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
SPLIT=$P/paper1-first-lone-red/split.json
EVAL="--split $SPLIT --set evaluation --side touching"
BATCH="--no-requeue --partition=batch --exclude=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
X=paper1_d13_layout_best.py
T=paper1_d13_tries.py
MODE="--mode b442-look-undo-both"
R=paper1-d13-tries-626
SM=paper1-d13-smoke
PK=paper1-d13-pick
PKC=paper1-d13-p1cb-pick
CP=paper1-d13-copying
Q=paper1-d13-quality
BR=paper1-d13-blind-626
D12R=$P/paper1-d12-tries-626
OUTF=$P/launch/d13.submitted.txt
IDENTITY_CASES=128
STAGE=${1:?smoke, sample, pick, copying, quality or sheet}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$X >/dev/null \
  || { echo "ABORT: $X is not committed"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
# count k's evaluation touching seeds plus 1,000,000 j, in seed order, comma-separated
seeds_of() { $PY -c "import json,sys; k,j=map(int,sys.argv[2:4]); s=sorted(json.load(open(sys.argv[1]))['evaluation'][f'count-{k}']['touching']); print(','.join(str(v+1000000*j) for v in s))" $SPLIT $1 $2; }
inputs() {
  for f in $SPLIT $P/paper1-p1ai-counter/counter.pt $P/paper1-methodA-joint4-w192-u48k-centre/interaction.pt \
           $P/paper1-d11-layout/interaction-final.pt $P/paper1-p1cb-control/interaction-final.pt \
           $P/paper1-pack-joint4-touching/centre-maps.pt $P/paper1-p1di-guide-{red,blue,empty}/network-snapshot-0000250-0.100.pkl; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
}

case "$STAGE" in
smoke)
  inputs
  [ ! -e $P/$SM ] || { echo "ABORT: $P/$SM exists; never overwrite"; exit 3; }
  for a in identity d13 p1cb; do mkdir -p $P/$SM/$a; done
  log "D13 smoke from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  CMD=()
  for a in identity d13 p1cb; do
    [ ${#CMD[@]} -eq 0 ] || CMD+=(+)
    CMD+=($X --arm $a sample --run $SM/$a $MODE $EVAL --counts 3 --limit 8)
  done
  job=$(sbatch --parsable $BATCH --time=00:40:00 --job-name=$SM $S $SM "${CMD[@]}")
  log "D13 smoke (identity, d13, p1cb on the first 8 cases of count 3; layout-row wiring, deciding nothing): $job ($SM)"
  ;;
sample)
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$T >/dev/null \
    || { echo "ABORT: $T (the identity check and the reader) is not committed"; exit 3; }
  inputs
  for k in 1 2 3; do
    for f in $D12R/try0-c$k/count-$k $D12R/try0-c$k/summary.json; do [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
  done
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; never overwrite"; exit 3; }
  for k in 1 2 3; do
    mkdir -p $P/$R/identity-c$k $P/$R/identity-c$k-same
    for j in 0 1 2 3; do mkdir -p $P/$R/d13-try$j-c$k $P/$R/p1cb-try$j-c$k; done
  done
  log "D13 sample from $(git -C "$WT" rev-parse --short HEAD) in $WT (run folders created: $(ls $P/$R | wc -l))"
  for k in 1 2 3; do
    CMD=($X --arm identity sample --run $R/identity-c$k $MODE $EVAL --counts $k --limit $IDENTITY_CASES
         + $T identity --run $R/identity-c$k-same --count $k)
    for a in d13 p1cb; do
      CMD+=(+ $X --arm $a sample --run $R/$a-try0-c$k $MODE $EVAL --counts $k)
      for j in 1 2 3; do
        CMD+=(+ $X --arm $a sample --run $R/$a-try$j-c$k $MODE --seeds $(seeds_of $k $j) --counts $k)
      done
    done
    job=$(sbatch --parsable $BATCH --time=05:00:00 --job-name=$R-c$k $S $R "${CMD[@]}")
    log "D13 count $k: identity (D12's correction as a layout network, layouts given, first $IDENTITY_CASES cases; first 32 against D12's try0-c$k byte for byte) then D13 tries 0-3 then P1-cb tries 0-3 (D12's sampler: late weight 0, a, w 1.5, steps 23-31): $job ($R/{d13,p1cb}-try<j>-c$k)"
  done
  ;;
pick)
  for k in 1 2 3; do
    f=$P/$R/identity-c$k-same/identity.json
    [ -e $f ] || { echo "ABORT: missing $f (the sample job for count $k has not finished)"; exit 3; }
    for a in d13 p1cb; do
      for j in 0 1 2 3; do
        [ -e $P/$R/$a-try$j-c$k/summary.json ] || { echo "ABORT: missing $P/$R/$a-try$j-c$k/summary.json"; exit 3; }
      done
    done
  done
  for d in $P/$PK $P/$PKC $P/$R/tries; do [ ! -e $d ] || { echo "ABORT: $d exists; never overwrite"; exit 3; }; done
  log "D13 pick (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  for a in d13 p1cb; do
    for k in 1 2 3; do
      for j in 0 1 2 3; do
        mkdir -p $P/$R/tries/$a/try-$j
        ln -s $P/$R/$a-try$j-c$k/count-$k $P/$R/tries/$a/try-$j/count-$k
      done
    done
  done
  cd "$WT"
  CUDA_VISIBLE_DEVICES="" $PY $HERE/paper1_d9_pick.py pick --run $PK --tries-dir "$P/$R/tries/d13/try-{j}" --max-tries 4 $EVAL --counts 1,2,3
  CUDA_VISIBLE_DEVICES="" $PY $HERE/paper1_d9_pick.py pick --run $PKC --tries-dir "$P/$R/tries/p1cb/try-{j}" --max-tries 4 $EVAL --counts 1,2,3
  log "D13 pick done ($PK, $PKC)"
  ;;
copying)
  for f in $P/$PK/summary.json $P/$PKC/summary.json $P/paper1-d12-pick/summary.json; do [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
  [ ! -e $P/$CP/distances.json ] || { echo "ABORT: $P/$CP/distances.json exists; never overwrite"; exit 3; }
  mkdir -p $P/$CP
  log "D13 copying read (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  CUDA_VISIBLE_DEVICES="" $PY $HERE/$T copying --run $CP
  log "D13 copying read done ($CP)"
  ;;
quality)
  for f in $P/$PK/summary.json $P/$PKC/summary.json $P/paper1-d12-pick/summary.json; do [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
  [ ! -e $P/$Q/d13-quality.json ] || { echo "ABORT: $P/$Q/d13-quality.json exists; never overwrite"; exit 3; }
  mkdir -p $P/$Q
  log "D13 quality submit from $(git -C "$WT" rev-parse --short HEAD)"
  job=$(sbatch --parsable $BATCH --time=02:30:00 --job-name=$Q $S $Q $T quality --run $Q)
  log "D13 quality (KID and side reads on the three picked sets): $job ($Q)"
  ;;
sheet)
  for k in 1 2 3; do
    for d in $P/$PK $P/$PKC $P/paper1-d12-pick; do
      n=$(ls $d/both/best-of-4/count-$k/ | grep -c png)
      m=$($PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))['evaluation'][f'count-{sys.argv[2]}']['touching']))" $SPLIT $k)
      [ "$n" = "$m" ] || { echo "ABORT: count $k: $d holds $n pictures, the split $m"; exit 3; }
    done
  done
  for f in $P/$Q/d13-quality.json $P/$CP/distances.json; do [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
  [ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
  log "D13 blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  export CUDA_VISIBLE_DEVICES=""
  $PY $HERE/$T items --run $BR
  $PY $HERE/$T build --run $BR
  $PY $HERE/$T lists --run $BR
  $PY $HERE/$T recheck --run $BR
  csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
  [ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
  log "D13 blind sheet built ($BR; no CSV in calls/)"
  ;;
*)
  echo "usage: bash launch_d13.sh smoke | sample | pick | copying | quality | sheet"; exit 2 ;;
esac
