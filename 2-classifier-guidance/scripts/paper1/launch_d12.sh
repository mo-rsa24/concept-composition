#!/bin/bash
# Paper 1, D12: late autoguidance inside the four-try pick at late weight 0 (artifacts/notes/paper-1-investigation/
# review-experiment-designs.md, section 'D12: late autoguidance inside the four-try pick at late weight 0'; design commit a51c4eff).
# D10's first part (launch_d10.sh, commit ca2c5838) with P1-dk's autoguidance (placement a, w 1.5, steps 23 to 31; commit 249b5859),
# drawn by paper1_d12_autoguide.py. Run from a worktree pinned at the committed code.
#
#   bash launch_d12.sh sample    three batch jobs (RTX 3060), one per count k, each stopping at its first failure:
#                                  1. the design's identity: autoguidance weight 1 on steps 23-31 (guides evaluated, torch.lerp at 1) on
#                                     the first 128 cases of count k (one batch of 128, as D2 and D10 drew) into identity-w1-c<k>, then
#                                     same-bytes against D10's try 0 (D2's paper1-d2-late-weight-626/rows-c<k>) (identity-w1-c<k>-same;
#                                     exits 1 on any difference, so nothing after it runs)
#                                  2. the empty window (w 1.5, --guide-steps none, as P1-dm's identity) on the same 128 cases
#                                     (identity-none-c<k>), same-bytes against the same rows (identity-none-c<k>-same)
#                                  3. try 0: w 1.5, steps 23-31, late weight 0 on every case of count k from the case seeds, the batch
#                                     layout D2 drew its 626 in (try0-c<k>)
#                                  4. for j = 1, 2, 3: the same from seeds s + 1,000,000 j, in seed order, as D10's tries (try<j>-c<k>)
#   bash launch_d12.sh pick      CPU here: links tries/try-<j>/count-<k> to try<j>-c<k>/count-<k>, then paper1_d9_pick.py pick over
#                                the four tries into paper1-d12-pick (code unchanged since feb80ea2; D10 picked with the same)
#   bash launch_d12.sh quality   one batch job: paper1_d12_tries.py quality (KID and the side reads on both picked sets of 626)
#   bash launch_d12.sh sheet     CPU here: items, build, lists (the leak check), recheck, then a check that calls/ holds no CSV
# Reader, committed before any call: python paper1_d12_tries.py read --run paper1-d12-blind-626
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
SPLIT=$P/paper1-first-lone-red/split.json
EVAL="--split $SPLIT --set evaluation --side touching"
BATCH="--no-requeue --partition=batch --exclude=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster139 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
X=paper1_d12_autoguide.py
L=paper1_look_undo.py
AG="--placement a --guide-weight 1.5 --guide-steps 23-31 --late-weight 0"
R=paper1-d12-tries-626
PK=paper1-d12-pick
Q=paper1-d12-quality
BR=paper1-d12-blind-626
D2=$P/paper1-d2-late-weight-626
OUTF=$P/launch/d12.submitted.txt
IDENTITY_CASES=128
STAGE=${1:?sample, pick, quality or sheet}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$X >/dev/null \
  || { echo "ABORT: $X is not committed"; exit 3; }
if [ "$STAGE" != sample ]; then
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/paper1_d12_tries.py >/dev/null \
    || { echo "ABORT: paper1_d12_tries.py (the reader) is not committed"; exit 3; }
fi
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
# count k's evaluation touching seeds plus 1,000,000 j, in seed order, comma-separated
seeds_of() { $PY -c "import json,sys; k,j=map(int,sys.argv[2:4]); s=sorted(json.load(open(sys.argv[1]))['evaluation'][f'count-{k}']['touching']); print(','.join(str(v+1000000*j) for v in s))" $SPLIT $1 $2; }

case "$STAGE" in
sample)
  for k in 1 2 3; do
    for f in $D2/rows-c$k/count-$k $D2/rows-c$k/summary.json; do [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
  done
  for f in $SPLIT $P/paper1-p1ai-counter/counter.pt $P/paper1-methodA-joint4-w192-u48k-centre/interaction.pt \
           $P/paper1-p1di-guide-{red,blue,empty}/network-snapshot-0000250-0.100.pkl; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; never overwrite"; exit 3; }
  log "D12 sample from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  for k in 1 2 3; do
    CMD=($X --placement a --guide-weight 1 --guide-steps 23-31 --late-weight 0 sample --run $R/identity-w1-c$k
           --mode b442-look-undo-both $EVAL --counts $k --limit $IDENTITY_CASES
         + $L same-bytes --run $R/identity-w1-c$k-same --a $P/$R/identity-w1-c$k --b $D2/rows-c$k --counts $k
         + $X --placement a --guide-weight 1.5 --guide-steps none --late-weight 0 sample --run $R/identity-none-c$k
           --mode b442-look-undo-both $EVAL --counts $k --limit $IDENTITY_CASES
         + $L same-bytes --run $R/identity-none-c$k-same --a $P/$R/identity-none-c$k --b $D2/rows-c$k --counts $k
         + $X $AG sample --run $R/try0-c$k --mode b442-look-undo-both $EVAL --counts $k)
    for j in 1 2 3; do
      CMD+=(+ $X $AG sample --run $R/try$j-c$k --mode b442-look-undo-both --seeds $(seeds_of $k $j) --counts $k)
    done
    job=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-c$k $S $R "${CMD[@]}")
    log "D12 count $k: identities (w 1 on steps 23-31, then the empty window; first $IDENTITY_CASES cases against D10's try 0, D2's rows-c$k) then tries 0-3 (a, w 1.5, steps 23-31, late weight 0): $job ($R/try<j>-c$k)"
  done
  ;;
pick)
  for k in 1 2 3; do
    for f in $P/$R/identity-w1-c$k-same/same-bytes.json $P/$R/identity-none-c$k-same/same-bytes.json; do
      [ -e $f ] || { echo "ABORT: missing $f (the sample job for count $k has not finished)"; exit 3; }
    done
    for j in 0 1 2 3; do
      [ -e $P/$R/try$j-c$k/summary.json ] || { echo "ABORT: missing $P/$R/try$j-c$k/summary.json"; exit 3; }
    done
  done
  [ ! -e $P/$PK ] || { echo "ABORT: $P/$PK exists; never overwrite"; exit 3; }
  [ ! -e $P/$R/tries ] || { echo "ABORT: $P/$R/tries exists; never overwrite"; exit 3; }
  log "D12 pick (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  for k in 1 2 3; do
    for j in 0 1 2 3; do
      mkdir -p $P/$R/tries/try-$j
      ln -s $P/$R/try$j-c$k/count-$k $P/$R/tries/try-$j/count-$k
    done
  done
  cd "$WT"
  CUDA_VISIBLE_DEVICES="" $PY $HERE/paper1_d9_pick.py pick --run $PK --tries-dir "$P/$R/tries/try-{j}" --max-tries 4 $EVAL --counts 1,2,3
  log "D12 pick done ($PK)"
  ;;
quality)
  for f in $P/$PK/summary.json $P/paper1-d10-pick/summary.json; do [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
  [ ! -e $P/$Q/d12-quality.json ] || { echo "ABORT: $P/$Q/d12-quality.json exists; never overwrite"; exit 3; }
  log "D12 quality submit from $(git -C "$WT" rev-parse --short HEAD)"
  job=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$Q $S $Q paper1_d12_tries.py quality --run $Q)
  log "D12 quality (KID and side reads on both picked sets): $job ($Q)"
  ;;
sheet)
  for k in 1 2 3; do
    n=$(ls $P/$PK/both/best-of-4/count-$k/ | grep -c png)
    m=$(ls $P/paper1-d10-pick/both/best-of-4/count-$k/ | grep -c png)
    [ "$n" = "$m" ] || { echo "ABORT: count $k: new pick $n, reference $m pictures"; exit 3; }
  done
  [ -e $P/$Q/d12-quality.json ] || { echo "ABORT: missing $P/$Q/d12-quality.json"; exit 3; }
  [ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
  log "D12 blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  export CUDA_VISIBLE_DEVICES=""
  $PY $HERE/paper1_d12_tries.py items --run $BR
  $PY $HERE/paper1_d12_tries.py build --run $BR
  $PY $HERE/paper1_d12_tries.py lists --run $BR
  $PY $HERE/paper1_d12_tries.py recheck --run $BR
  csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
  [ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
  log "D12 blind sheet built ($BR; no CSV in calls/)"
  ;;
*)
  echo "usage: bash launch_d12.sh sample | pick | quality | sheet"; exit 2 ;;
esac
