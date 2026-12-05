#!/bin/bash
# Paper 1, D6 (artifacts/notes/paper-1-investigation/review-experiment-designs.md, "D6: when each property of the picture is fixed";
# kept 2026-12-05 05:33 UTC, commit 80ba6539). Code and choices: paper1_d6_forks.py, paper1_sampler_options.py. Batch partition
# (RTX 3060), from a worktree pinned at the committed code, into paper1-d6-forks/. 96 cases (the 384 screen's first 32 per count).
#
#   bash launch_d6.sh ref     one job: per row (P1-cz, then the joint model), the reference with its saved states, the six identity
#                             forks each checked byte for byte against the reference (the job stops at the first difference), and
#                             the reference against the row's 384 screen rows (reported, not judged)
#   bash launch_d6.sh forks   three jobs: P1-cz's continuations, draws 0 and 1; draws 2 and 3; the joint model's continuations
#   bash launch_d6.sh reads   the agreement per property and fork step, and the rule
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
T32="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 32"
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141,mscluster129,mscluster135 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
X=paper1_sampler_options.py
M="--mode b442-look-undo-both"
R=paper1-d6-forks
CZ=$P/paper1-p1cz-screen/rows
JD=$P/paper1-exp-f05-rival-tuning/screen/ema0.100-0001003-gnone-r14
FORKS="5 10 14 18 21 25"
OUTF=$P/launch/d6.submitted.txt
STAGE=${1:?ref, forks or reads}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
p1cz() { echo "$X $1 sample --run $R/p1cz/$2 $M $T32"; }               # p1cz "<options>" <folder>
joint() { echo "$X joint --run $R/joint/$2 $1 --limit 32 --batch 32"; }  # joint "<options>" <folder>

if [ "$STAGE" = ref ]; then
  for f in $CZ/count-3 $JD/count-3 $SPLIT $P/paper1-p1ai-counter/counter.pt; do [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; D6 writes a new folder only"; exit 3; }
  cmd="$(p1cz "--snapshot-steps 5,10,14,18,21,25" ref)"
  for K in $FORKS; do
    cmd="$cmd + $(p1cz "--fork-from $R/p1cz/ref --fork-step $K --fork-noise 0" identity-k$K)"
    cmd="$cmd + paper1_look_undo.py same-bytes --run $R/p1cz/identity-k$K-same --a $P/$R/p1cz/identity-k$K --b $P/$R/p1cz/ref"
  done
  cmd="$cmd + $(joint "--snapshot-steps 5,10,14,18,21,25" ref)"
  for K in $FORKS; do
    cmd="$cmd + $(joint "--fork-from $R/joint/ref --fork-step $K --fork-noise 0" identity-k$K)"
    cmd="$cmd + paper1_look_undo.py same-bytes --run $R/joint/identity-k$K-same --a $P/$R/joint/identity-k$K --b $P/$R/joint/ref"
  done
  cmd="$cmd + paper1_d6_forks.py extra-same --run $R/p1cz/ref-vs-p1cz-screen-same --a $P/$R/p1cz/ref --b $CZ"
  cmd="$cmd + paper1_d6_forks.py extra-same --run $R/joint/ref-vs-f05-default-same --a $P/$R/joint/ref --b $JD"
  log "D6 ref submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  a=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-ref $S $R $cmd)
  log "D6 references, identity forks and checks: $a"
elif [ "$STAGE" = forks ]; then
  for row in p1cz joint; do
    for K in $FORKS; do
      f=$P/$R/$row/identity-k$K-same/same-bytes.json
      grep -q '"identical": true' $f 2>/dev/null || { echo "ABORT: $f missing or not identical (the identities must pass first)"; exit 3; }
    done
  done
  conts() {   # conts <row> <draws...>
    local row=$1 c="" K D one; shift
    for D in "$@"; do
      for K in 0 $FORKS; do
        if [ $K = 0 ]; then o="--fork-step 0 --fork-draw $D"; else o="--fork-from $R/$row/ref --fork-step $K --fork-draw $D"; fi
        one=$($row "$o" fork-k$K-d$D)
        c="${c:+$c + }$one"
      done
    done
    echo "$c"
  }
  log "D6 forks submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  a=$(sbatch --parsable $BATCH --time=04:00:00 --job-name=$R-p1cz-d01 $S $R $(conts p1cz 0 1))
  log "D6 P1-cz continuations, draws 0 and 1: $a"
  b=$(sbatch --parsable $BATCH --time=04:00:00 --job-name=$R-p1cz-d23 $S $R $(conts p1cz 2 3))
  log "D6 P1-cz continuations, draws 2 and 3: $b"
  c=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-joint $S $R $(conts joint 0 1 2 3))
  log "D6 joint model continuations, draws 0 to 3: $c"
elif [ "$STAGE" = reads ]; then
  log "D6 reads submit from $(git -C "$WT" rev-parse --short HEAD)"
  d=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R-reads $S $R paper1_d6_forks.py reads --run $R/reads --rows $R)
  log "D6 reads: $d ($R/reads)"
else
  echo "usage: bash launch_d6.sh ref | forks | reads"; exit 2
fi
