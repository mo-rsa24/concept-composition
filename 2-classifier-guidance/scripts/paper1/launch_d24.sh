#!/bin/bash
# Paper 1, D24: the joint model's own five tries, picked with our rule (artifacts/notes/paper-1-investigation/review-experiment-designs.md,
# section 'D24: the joint model's own five tries, picked with our rule'; design commit 30e73c11). No sampling. Run from a worktree pinned
# at the committed code.
#
#   bash launch_d24.sh pick    CPU here: paper1_d9_pick.py pick, unchanged, over EXP-F-04's five saved joint tries
#                              (paper1-exp-f04-matched-compute/try-{j}) into paper1-d24-pick, with P1-bv's picks.json as the old picks:
#                              the registered identity (old counts-only rule equals P1-bv's saved picks on 626 of 626, every N) is
#                              checked in the same run, which exits 1 on any difference
#   bash launch_d24.sh sheet   CPU here: paper1_d24_blind.py items, build, lists (the leak check), recheck, then a check that calls/
#                              holds no CSV
#   bash launch_d24.sh on-node <pick|sheet>   the CPU stage as a batch job (the host's view of /datasets can be stale)
# Reader, committed before any reviewer: python paper1_d24_blind.py read --run paper1-d24-blind-626
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
SPLIT=$P/paper1-first-lone-red/split.json
EVAL="--split $SPLIT --set evaluation --side touching"
EXCLUDE=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
X=paper1_d24_blind.py
F04=$P/paper1-exp-f04-matched-compute
P1BV=$P/paper1-p1bv-joint-learned-pick
PK=paper1-d24-pick
BR=paper1-d24-blind-626
OUTF=$P/launch/d24.submitted.txt
STAGE=${1:?pick, sheet or on-node}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; the picks and the sheet must come from committed code"; exit 3; }
for f in $X paper1_d9_pick.py paper1_d15_tries.py paper1_da_blind.py; do
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$f >/dev/null || { echo "ABORT: $f is not committed"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }

case "$STAGE" in
pick)
  for f in $SPLIT $P/paper1-p1ai-counter/counter.pt $P1BV/picks.json $P1BV/summary.json; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
  for j in 0 1 2 3 4; do
    for k in 1 2 3; do [ -d $F04/try-$j/count-$k ] || { echo "ABORT: missing $F04/try-$j/count-$k"; exit 3; }; done
  done
  [ ! -e $P/$PK ] || { echo "ABORT: $P/$PK exists; never overwrite"; exit 3; }
  log "D24 pick (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  CUDA_VISIBLE_DEVICES="" $PY $HERE/paper1_d9_pick.py pick --run $PK --tries-dir "$F04/try-{j}" --max-tries 5 \
    --old-picks $P1BV/picks.json $EVAL --counts 1,2,3
  log "D24 pick done ($PK; identity with P1-bv's picks held, or the pick would have exited 1)"
  ;;
sheet)
  for k in 1 2 3; do
    for d in $P/$PK/both/best-of-5 $P/paper1-d15-pick/both/best-of-4; do
      n=$(ls $d/count-$k/ | grep -c png)
      m=$($PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))['evaluation'][f'count-{sys.argv[2]}']['touching']))" $SPLIT $k)
      [ "$n" = "$m" ] || { echo "ABORT: count $k: $d holds $n pictures, the split $m"; exit 3; }
    done
  done
  for f in $P/$PK/summary.json $P/paper1-d15-quality/d15-quality.json $P/paper1-d15-blind-626/items.json; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
  [ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
  log "D24 blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  export CUDA_VISIBLE_DEVICES=""
  $PY $HERE/$X items --run $BR
  $PY $HERE/$X build --run $BR
  $PY $HERE/$X lists --run $BR
  $PY $HERE/$X recheck --run $BR
  csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
  [ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
  log "D24 blind sheet built ($BR; no CSV in calls/)"
  ;;
on-node)
  what=${2:?pick or sheet}
  case "$what" in pick|sheet) ;; *) echo "on-node runs pick or sheet"; exit 2 ;; esac
  job=$(sbatch --parsable --no-requeue --partition=batch --exclude=$EXCLUDE --time=01:00:00 --cpus-per-task=4 \
        --job-name=paper1-d24-$what --output=$P/logs/paper1-d24-$what-%j.log --wrap "bash $HERE/launch_d24.sh $what")
  log "D24 $what on a batch node: $job (log $P/logs/paper1-d24-$what-$job.log)"
  ;;
*)
  echo "usage: bash launch_d24.sh pick | sheet | on-node <pick|sheet>"; exit 2 ;;
esac
