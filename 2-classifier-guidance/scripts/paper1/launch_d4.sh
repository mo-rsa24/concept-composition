#!/bin/bash
# Paper 1, D4 (artifacts/notes/paper-1-investigation/review-experiment-designs.md, "D4: which single steps make contact and which
# make the colour damage", with its third family; kept 2026-12-05 05:33 UTC, commit 80ba6539). Code and choices:
# paper1_d4_single_steps.py, paper1_sampler_options.py. Batch partition (RTX 3060), from a worktree pinned at the committed code, into
# paper1-d4-single-steps/. 96 cases (the 384 screen's first 32 per count).
#
#   bash launch_d4.sh arms    three jobs over the 2 bases and 26 arms; job 1 starts with base A, then base B and base B's check
#                             against P1-ct's screen rows on the 96 (reported, not judged)
#   bash launch_d4.sh reads   the per-picture reads of every arm against its base
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
SPLIT=$P/paper1-first-lone-red/split.json
T32="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 32"
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141,mscluster129,mscluster135 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
X=paper1_sampler_options.py
R=paper1-d4-single-steps
CT=$P/paper1-p1ct-screen/rows
OUTF=$P/launch/d4.submitted.txt
STAGE=${1:?arms or reads}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
declare -A SPEC
while read -r n s; do SPEC[$n]=$s; done < <($PY $HERE/paper1_d4_single_steps.py arms)
chain() {   # chain <arm>...: the sampling commands of those arms, joined by +
  local out=() n
  for n in "$@"; do
    [ -n "${SPEC[$n]:-}" ] || { echo "ABORT: no arm $n" >&2; exit 3; }
    [ ${#out[@]} -gt 0 ] && out+=(+)
    out+=($X --second-weights ${SPEC[$n]} sample --run $R/$n --mode b442-look-undo-both $T32)
  done
  echo "${out[@]}"
}

if [ "$STAGE" = arms ]; then
  for f in $CT/count-3 $SPLIT $P/paper1-p1ai-counter/counter.pt; do [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; D4 writes a new folder only"; exit 3; }
  [ ${#SPEC[@]} -eq 28 ] || { echo "ABORT: expected 28 runs, got ${#SPEC[@]}"; exit 3; }
  log "D4 arms submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  a=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-1 $S $R \
    $(chain base-a base-b) + paper1_d6_forks.py extra-same --run $R/base-b-vs-p1ct-same --a $P/$R/base-b --b $CT \
    + $(chain a-plus-0 a-plus-5 a-plus-10 a-plus-14 a-plus-16 a-plus-18 a-plus-19 a-plus-21))
  log "D4 job 1 (base-a, base-b, its check against P1-ct, a-plus-0 to a-plus-21): $a"
  b=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-2 $S $R \
    $(chain a-plus-25 a-plus-29 a-plus-31 b-minus-0 b-minus-5 b-minus-10 b-minus-14 b-minus-16 b-minus-18))
  log "D4 job 2 (a-plus-25 to 31, b-minus-0 to 18): $b"
  c=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-3 $S $R \
    $(chain b-minus-19 b-minus-21 b-minus-25 b-minus-29 b-minus-31 a-late-16-18 a-late-16-21 a-late-16-25 a-late-16-31))
  log "D4 job 3 (b-minus-19 to 31, a-late-16-18 to 31): $c"
elif [ "$STAGE" = reads ]; then
  for n in "${!SPEC[@]}"; do [ -e $P/$R/$n/count-3 ] || { echo "ABORT: missing $P/$R/$n"; exit 3; }; done
  log "D4 reads submit from $(git -C "$WT" rev-parse --short HEAD)"
  d=$(sbatch --parsable $BATCH --time=01:00:00 --job-name=$R-reads $S $R \
    paper1_d4_single_steps.py reads --run $R/reads --rows $R)
  log "D4 reads: $d ($R/reads)"
else
  echo "usage: bash launch_d4.sh arms | reads"; exit 2
fi
