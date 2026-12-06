#!/bin/bash
# Paper 1, D25: layouts moved 2 to 3 pixels apart (artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D25:
# layouts moved 2 to 3 pixels apart (review step 3)'; design commit 30e73c11). Code: paper1_d25_moved.py (what is drawn, the
# identities, the automatic read, the 150-case blind sheet and its reader). Run from a worktree pinned at the committed code.
#
#   bash launch_d25.sh layouts   CPU here: the moved layouts of the 626 checked (rim gap 2.5, other centres unchanged) and drawn
#                                beside the unmoved ones, into paper1-d25-layouts. Before any sampling.
#   bash launch_d25.sh sample    two batch jobs (RTX 3060), each stopping at its first failure; every run folder created first:
#                                  ours  (paper1-d25-tries-626): per count, the identity (unmoved, removal restored, first 128, one
#                                        batch) then its check against D15's try 0 (first 32 byte for byte); then per count unmoved
#                                        and moved with the removal step off, the 626 in batches of 128; then the automatic read
#                                  joint (paper1-d25-g06-626): per count, the identity (training layouts, first 128 seeds) against
#                                        EXP-G-06's try 0; then unmoved and moved per count; then the automatic read
#   bash launch_d25.sh after     one CPU batch job after both: side (paper1-d25-read/side-by-side.json), then the blind sheet
#                                (items, build, lists with the leak check, recheck) into paper1-d25-blind-150, then a check that
#                                calls/ holds no CSV
#   bash launch_d25.sh after-here   the same, run in place (what the 'after' job runs)
# Reader, committed before any picture or reviewer: python paper1_d25_moved.py read --run paper1-d25-blind-150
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
X=paper1_d25_moved.py
MODE="--mode b442-look-undo-both"
LY=paper1-d25-layouts
O=paper1-d25-tries-626
J=paper1-d25-g06-626
SD=paper1-d25-read
BR=paper1-d25-blind-150
OUTF=$P/launch/d25.submitted.txt
STAGE=${1:?layouts, sample, after or after-here}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $X launch_d25.sh paper1_d15_rule.py paper1_d13_layout_best.py paper1_look_undo.py paper1_g06_joint_layout.py; do
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$f >/dev/null || { echo "ABORT: $f is not committed"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
# count k's evaluation touching seeds in seed order (the first $2 of them when given), comma-separated: try 0's seeds
seeds_of() { $PY -c "import json,sys; k=int(sys.argv[2]); n=int(sys.argv[3]); s=sorted(json.load(open(sys.argv[1]))['evaluation'][f'count-{k}']['touching']); print(','.join(str(v) for v in (s[:n] if n else s)))" $SPLIT $1 ${2:-0}; }
fresh() { for d in "$@"; do [ ! -e $P/$d ] || { echo "ABORT: $P/$d exists; never overwrite"; exit 3; }; done; }

case "$STAGE" in
layouts)
  fresh $LY
  mkdir -p $P/$LY
  log "D25 layouts (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  CUDA_VISIBLE_DEVICES="" $PY $HERE/$X layouts --run $LY
  log "D25 layouts done ($LY/unmoved-beside-moved.png, layouts.json)"
  ;;
sample)
  for f in $P/$LY/layouts.json $P/paper1-g06-layout/ema-004000.pt $P/paper1-g06-layout/train.json $P/paper1-p1ai-counter/counter.pt; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
  for k in 1 2 3; do
    for f in $P/paper1-d15-tries-626/rule-try0-c$k/count-$k $P/paper1-d15-tries-626/rule-try0-c$k/removal-log.json \
             $P/paper1-g06-tries-626/given-try0-c$k/count-$k; do
      [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
    done
  done
  fresh $O $J
  for b in $O $J; do
    for k in 1 2 3; do mkdir -p $P/$b/identity-c$k $P/$b/identity-c$k-same $P/$b/unmoved-c$k $P/$b/moved-c$k; done
    mkdir -p $P/$b/auto-read
  done
  log "D25 sample from $(git -C "$WT" rev-parse --short HEAD) in $WT (run folders created: $O $(ls $P/$O | wc -l), $J $(ls $P/$J | wc -l))"
  CMD=()
  for k in 1 2 3; do
    [ ${#CMD[@]} -eq 0 ] || CMD+=(+)
    CMD+=($X sample --model ours --layout unmoved --removal on --run $O/identity-c$k $MODE $EVAL --counts $k --limit 128
          + $X identity --model ours --run $O/identity-c$k-same --count $k)
  done
  for k in 1 2 3; do
    CMD+=(+ $X sample --model ours --layout unmoved --removal off --run $O/unmoved-c$k $MODE $EVAL --counts $k
          + $X sample --model ours --layout moved --removal off --run $O/moved-c$k $MODE $EVAL --counts $k)
  done
  CMD+=(+ $X auto --model ours --run $O/auto-read)
  a=$(sbatch --parsable $BATCH --time=03:30:00 --job-name=$O $S $O "${CMD[@]}")
  log "D25 ours: identities (unmoved, removal restored, first 128 per count, against D15's try 0) then unmoved and moved with the removal step off on the 626, then the automatic read: $a ($O)"
  CMD=()
  for k in 1 2 3; do
    [ ${#CMD[@]} -eq 0 ] || CMD+=(+)
    CMD+=($X sample --model joint --layout training --run $J/identity-c$k --seeds $(seeds_of $k 128) --counts $k
          + $X identity --model joint --run $J/identity-c$k-same --count $k)
  done
  for k in 1 2 3; do
    CMD+=(+ $X sample --model joint --layout unmoved --run $J/unmoved-c$k --seeds $(seeds_of $k) --counts $k
          + $X sample --model joint --layout moved --run $J/moved-c$k --seeds $(seeds_of $k) --counts $k)
  done
  CMD+=(+ $X auto --model joint --run $J/auto-read)
  b=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$J $S $J "${CMD[@]}")
  log "D25 joint (EXP-G-06's kept snapshot): identities (training layouts, first 128 per count, against EXP-G-06's try 0) then unmoved and moved on the 626, then the automatic read: $b ($J)"
  ;;
after)
  c=$(sbatch --parsable --no-requeue --partition=batch --exclude=$EXCLUDE --time=01:00:00 --cpus-per-task=4 \
      --job-name=paper1-d25-after --output=$P/logs/paper1-d25-after-%j.log --wrap "bash $HERE/launch_d25.sh after-here")
  log "D25 after (side-by-side and the blind sheet) on a batch node: $c (log $P/logs/paper1-d25-after-$c.log)"
  ;;
after-here)
  for f in $P/$O/auto-read/auto-read.json $P/$J/auto-read/auto-read.json; do [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
  fresh $SD $BR
  mkdir -p $P/$SD $P/$BR
  log "D25 side-by-side and blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  export CUDA_VISIBLE_DEVICES=""
  $PY $HERE/$X side --run $SD
  $PY $HERE/$X items --run $BR
  $PY $HERE/$X build --run $BR
  $PY $HERE/$X lists --run $BR
  $PY $HERE/$X recheck --run $BR
  csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
  [ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
  log "D25 side-by-side ($SD) and blind sheet ($BR; no CSV in calls/) done"
  ;;
*)
  echo "usage: bash launch_d25.sh layouts | sample | after | after-here"; exit 2 ;;
esac
