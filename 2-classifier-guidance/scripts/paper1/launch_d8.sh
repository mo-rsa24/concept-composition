#!/bin/bash
# Paper 1, D8 (artifacts/notes/paper-1-investigation/review-experiment-designs.md, "D8: fresh noise late, and a corrector in place of
# the second application"; kept 2026-12-05 05:33 UTC, commit 80ba6539). Code and choices: paper1_d8_samplers.py,
# paper1_sampler_options.py. Batch partition (RTX 3060), from a worktree pinned at the committed code, into paper1-d8-samplers/.
# The 384 tuning touching cases with P1-cz's flags and batch of 128.
#
#   bash launch_d8.sh arms      three jobs, each starting with one identity run and its byte check against P1-cz's 384 screen rows
#                               (the job stops on any difference): noise 0 then arms 1 and 2; zero restarts then arms 3 and 4; zero
#                               corrector steps then arms 5 and 6
#   bash launch_d8.sh quality   the screen reads of the reference and the six arms in one run, then the rules (needs D4's base A)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
TUNE="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 128"
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141,mscluster129,mscluster135 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
X=paper1_sampler_options.py
M="--mode b442-look-undo-both"
R=paper1-d8-samplers
CZ=$P/paper1-p1cz-screen/rows
BASEA=paper1-d4-single-steps/base-a
OUTF=$P/launch/d8.submitted.txt
STAGE=${1:?arms or quality}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
run() { echo "$X $2 sample --run $R/$1 $M $TUNE"; }                     # run <folder> "<options>"
same() { echo "paper1_look_undo.py same-bytes --run $R/$1-same --a $P/$R/$1 --b $CZ"; }

if [ "$STAGE" = arms ]; then
  for f in $CZ/count-3 $SPLIT $P/paper1-p1ai-counter/counter.pt; do [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
  [ -e $P/$BASEA/count-3 ] || { echo "ABORT: D4's base A ($P/$BASEA) does not exist yet; D8 runs after it"; exit 3; }
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; D8 writes a new folder only"; exit 3; }
  log "D8 arms submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  a=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-noise $S $R \
    $(run id-noise0 "--churn 0 --churn-exercise") + $(same id-noise0) + $(run arm1 "--churn 0.1") + $(run arm2 "--churn 0.3"))
  log "D8 identity noise 0, arms 1 and 2: $a"
  b=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-restart $S $R \
    $(run id-restarts0 "--restarts 0") + $(same id-restarts0) + $(run arm3 "--restarts 1") + $(run arm4 "--restarts 3"))
  log "D8 identity zero restarts, arms 3 and 4: $b"
  c=$(sbatch --parsable $BATCH --time=03:30:00 --job-name=$R-corrector $S $R \
    $(run id-corrector0 "--corrector-steps 0") + $(same id-corrector0) \
    + $(run arm5 "--second-weights 0-31:0 --corrector-steps 2 --corrector-size 0.05") \
    + $(run arm6 "--second-weights 0-31:0 --corrector-steps 2 --corrector-size 0.01"))
  log "D8 identity zero corrector steps, arms 5 and 6: $c"
elif [ "$STAGE" = quality ]; then
  for n in arm1 arm2 arm3 arm4 arm5 arm6; do [ -e $P/$R/$n/count-3 ] || { echo "ABORT: missing $P/$R/$n"; exit 3; }; done
  [ -e $P/$BASEA/count-3 ] || { echo "ABORT: missing $P/$BASEA"; exit 3; }
  log "D8 quality submit from $(git -C "$WT" rev-parse --short HEAD)"
  d=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R-quality $S $R \
    paper1_d8_samplers.py quality --run $R/quality --rows $R \
    + paper1_d8_samplers.py screen --run $R/screen --quality $R/quality/d8-quality.json --rows $R --base-a $BASEA)
  log "D8 screen reads and rules: $d ($R/quality, $R/screen)"
else
  echo "usage: bash launch_d8.sh arms | quality"; exit 2
fi
