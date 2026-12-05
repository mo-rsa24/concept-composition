#!/bin/bash
# Paper 1, D10's first part: four tries at late weight 0, picked on counts and contact (artifacts/notes/paper-1-investigation/
# review-experiment-designs.md, section 'D10, first part, approved by the owner'; commit 791782f4). How it is read:
# paper1_d10_tries.py, committed with this file before any try is drawn. Run from a worktree pinned at the committed code.
#
#   bash launch_d10.sh sample    three batch jobs (RTX 3060), one per count k, each stopping at its first failure:
#                                  1. the identity: try 0 re-drawn at late weight 0 on the first 128 cases of count k (one batch of 128, D2's first batch)
#                                     (identity-try0-c<k>), then same-bytes against D2's saved 626 (identity-try0-c<k>-same; exits 1
#                                     on any difference, so no try is drawn after a failed identity)
#                                  2. for j = 1, 2, 3: late weight 0 on every case of count k from seeds s + 1,000,000 j (try<j>-c<k>)
#                                All with paper1_d2_late_weight.py sample --late-weight 0 sample --mode b442-look-undo-both, D2's command.
#   bash launch_d10.sh pick      CPU here: links tries/try-<j>/count-<k> (try 0 is D2's rows-c<k>), then paper1_d9_pick.py pick over
#                                the four tries into paper1-d10-pick (code unchanged since feb80ea2)
#   bash launch_d10.sh quality   one batch job: paper1_d10_tries.py quality (KID and the side reads on both picked sets of 626)
#   bash launch_d10.sh sheet     CPU here: items, build, lists (the leak check), then a check that calls/ holds no CSV
# Reader, committed before any call: python paper1_d10_tries.py read --run paper1-d10-blind-626
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
SPLIT=$P/paper1-first-lone-red/split.json
EVAL="--split $SPLIT --set evaluation --side touching"
BATCH="--no-requeue --partition=batch --exclude=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
X=paper1_d2_late_weight.py
L=paper1_look_undo.py
R=paper1-d10-tries-626-b
PK=paper1-d10-pick
Q=paper1-d10-quality
BR=paper1-d10-blind-626
D2=$P/paper1-d2-late-weight-626
OUTF=$P/launch/d10.submitted.txt
IDENTITY_CASES=128
STAGE=${1:?sample, pick, quality or sheet}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/paper1_d10_tries.py >/dev/null \
  || { echo "ABORT: paper1_d10_tries.py is not committed"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
# count k's evaluation touching seeds plus 1,000,000 j, in seed order, comma-separated
seeds_of() { $PY -c "import json,sys; k,j=map(int,sys.argv[2:4]); s=sorted(json.load(open(sys.argv[1]))['evaluation'][f'count-{k}']['touching']); print(','.join(str(v+1000000*j) for v in s))" $SPLIT $1 $2; }

case "$STAGE" in
sample)
  for k in 1 2 3; do
    for f in $D2/rows-c$k/count-$k $D2/rows-c$k/summary.json; do [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
  done
  for f in $SPLIT $P/paper1-p1ai-counter/counter.pt $P/paper1-methodA-joint4-w192-u48k-centre/interaction.pt; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; never overwrite"; exit 3; }
  log "D10 sample from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  for k in 1 2 3; do
    CMD=($X sample --late-weight 0 sample --run $R/identity-try0-c$k --mode b442-look-undo-both $EVAL --counts $k --limit $IDENTITY_CASES
         + $L same-bytes --run $R/identity-try0-c$k-same --a $P/$R/identity-try0-c$k --b $D2/rows-c$k --counts $k)
    for j in 1 2 3; do
      CMD+=(+ $X sample --late-weight 0 sample --run $R/try$j-c$k --mode b442-look-undo-both --seeds $(seeds_of $k $j) --counts $k)
    done
    job=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-c$k $S $R "${CMD[@]}")
    log "D10 count $k: identity (try 0 at late weight 0, first $IDENTITY_CASES cases, against D2's) then tries 1-3: $job ($R/try<j>-c$k)"
  done
  ;;
pick)
  for k in 1 2 3; do
    for j in 1 2 3; do
      for f in $P/$R/try$j-c$k/summary.json $P/$R/identity-try0-c$k-same/same-bytes.json; do
        [ -e $f ] || { echo "ABORT: missing $f (the sample job for count $k has not finished)"; exit 3; }
      done
    done
  done
  [ ! -e $P/$PK ] || { echo "ABORT: $P/$PK exists; never overwrite"; exit 3; }
  [ ! -e $P/$R/tries ] || { echo "ABORT: $P/$R/tries exists; never overwrite"; exit 3; }
  log "D10 pick (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  for k in 1 2 3; do
    for j in 0 1 2 3; do
      mkdir -p $P/$R/tries/try-$j
      if [ $j = 0 ]; then src=$D2/rows-c$k/count-$k; else src=$P/$R/try$j-c$k/count-$k; fi
      ln -s $src $P/$R/tries/try-$j/count-$k
    done
  done
  cd "$WT"
  CUDA_VISIBLE_DEVICES="" $PY $HERE/paper1_d9_pick.py pick --run $PK --tries-dir "$P/$R/tries/try-{j}" --max-tries 4 $EVAL --counts 1,2,3
  log "D10 pick done ($PK)"
  ;;
quality)
  for f in $P/$PK/summary.json $P/paper1-d9-pick/summary.json; do [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
  [ ! -e $P/$Q/d10-quality.json ] || { echo "ABORT: $P/$Q/d10-quality.json exists; never overwrite"; exit 3; }
  log "D10 quality submit from $(git -C "$WT" rev-parse --short HEAD)"
  job=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$Q $S $Q paper1_d10_tries.py quality --run $Q)
  log "D10 quality (KID and side reads on both picked sets): $job ($Q)"
  ;;
sheet)
  for k in 1 2 3; do
    n=$(ls $P/$PK/both/best-of-4/count-$k/ | grep -c png)
    m=$(ls $P/paper1-d9-pick/both/best-of-4/count-$k/ | grep -c png)
    [ "$n" = "$m" ] || { echo "ABORT: count $k: new pick $n, reference $m pictures"; exit 3; }
  done
  [ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
  log "D10 blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  export CUDA_VISIBLE_DEVICES=""
  $PY $HERE/paper1_d10_tries.py items --run $BR
  $PY $HERE/paper1_d10_tries.py build --run $BR
  $PY $HERE/paper1_d10_tries.py lists --run $BR
  csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
  [ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
  log "D10 blind sheet built ($BR; no CSV in calls/)"
  ;;
*)
  echo "usage: bash launch_d10.sh sample | pick | quality | sheet"; exit 2 ;;
esac
