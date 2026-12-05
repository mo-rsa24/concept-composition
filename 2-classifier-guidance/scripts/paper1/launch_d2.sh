#!/bin/bash
# Paper 1, D2 (artifacts/notes/paper-1-investigation/review-experiment-designs.md, "D2: the late weight under P1-ct, read blind";
# kept 2026-12-05 05:19 UTC, commit 95dee0cd). Code and choices: paper1_d2_late_weight.py. Batch partition (RTX 3060), from a worktree
# pinned at the committed code, into paper1-d2-late-weight/.
#
#   bash launch_d2.sh arms      job 1: late weight 0, then 0.25; job 2: late weight 0.5 (the reference), its byte check against
#                               P1-cz's screen rows, then 0.75. All on the 384 tuning touching cases.
#   bash launch_d2.sh quality [<fifth arm rows folder under the root>]
#                               the screen reads of every arm and of P1-cz's own rows in one run, then the screen rule
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
TUNE="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 128"
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141,mscluster135 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
X=paper1_d2_late_weight.py
R=paper1-d2-late-weight
CZ=$P/paper1-p1cz-screen/rows
OUTF=$P/launch/d2.submitted.txt
STAGE=${1:?arms or quality}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }

if [ "$STAGE" = arms ]; then
  for f in $CZ/count-3 $SPLIT $P/paper1-p1ai-counter/counter.pt; do [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; D2 writes a new folder only"; exit 3; }
  log "D2 arms submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  a=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R-w0-w0.25 $S $R \
    $X sample --late-weight 0 sample --run $R/rows-w0 --mode b442-look-undo-both $TUNE \
    + $X sample --late-weight 0.25 sample --run $R/rows-w0.25 --mode b442-look-undo-both $TUNE)
  log "D2 late weight 0 and 0.25: $a ($R/rows-w0, $R/rows-w0.25)"
  b=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R-w0.5-w0.75 $S $R \
    $X sample --late-weight 0.5 sample --run $R/rows-w0.5 --mode b442-look-undo-both $TUNE \
    + paper1_look_undo.py same-bytes --run $R/identity-w0.5-same --a $P/$R/rows-w0.5 --b $CZ \
    + $X sample --late-weight 0.75 sample --run $R/rows-w0.75 --mode b442-look-undo-both $TUNE)
  log "D2 late weight 0.5 (identity against P1-cz) and 0.75: $b ($R/rows-w0.5, $R/identity-w0.5-same, $R/rows-w0.75)"
elif [ "$STAGE" = quality ]; then
  SETS="d2_w0=$R/rows-w0,d2_w0.25=$R/rows-w0.25,d2_w0.5=$R/rows-w0.5,d2_w0.75=$R/rows-w0.75,p1cz_original=paper1-p1cz-screen/rows"
  [ -z "${2:-}" ] || SETS="$SETS,d2_fifth=$2"
  for f in $P/$R/identity-w0.5-same/same-bytes.json; do [ -e $f ] || { echo "ABORT: missing $f (the identity must pass first)"; exit 3; }; done
  log "D2 quality submit from $(git -C "$WT" rev-parse --short HEAD); sets $SETS"
  c=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R-quality $S $R \
    $X quality --run $R/quality --sets "$SETS" \
    + $X screen --run $R/screen --quality $R/quality/d2-quality.json)
  log "D2 screen reads and rule: $c ($R/quality, $R/screen)"
else
  echo "usage: bash launch_d2.sh arms | quality [<fifth arm rows>]"; exit 2
fi
