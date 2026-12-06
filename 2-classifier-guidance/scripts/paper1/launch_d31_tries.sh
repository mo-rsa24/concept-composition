#!/bin/bash
# Paper 1, D31: sampling, the picks, the reads and the blind sheet (paper1_d31_tries.py's docstring holds every choice; the bar is in its
# constants). Started by the supervisor after the trainings (launch_d31.sh) have finished. Run from a worktree pinned at the committed code.
#
#   bash launch_d31_tries.sh sample   one batch job of identities (the two-count builder identity; the correction wrapper against
#                                     D15's try 0 and the joint wrapper against EXP-G-06's try 0, first 32 byte for byte), then two
#                                     chains that wait on it with afterok: the correction's four tries, the joint model's four tries
#   bash launch_d31_tries.sh pick     CPU here: links and paper1_d9_pick.py over each side's four tries with the D31 counter
#   bash launch_d31_tries.sh quality  one batch job: KID, automatic reads and network calls (deciding nothing)
#   bash launch_d31_tries.sh sheet    CPU here: items, build, lists, recheck, then a check that calls/ holds no CSV
# Reader, committed before any try: python paper1_d31_tries.py read --run paper1-d31-blind-256
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
EX=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
BATCH="--parsable --no-requeue --partition=batch --exclude=$EX --export=ALL,FREE_MIN_MIB=9000,REPO=$WT"
G=$HERE/paper1_gpu.sbatch
T=paper1_d31_tries.py
SPLIT=$P/paper1-first-lone-red/split.json
EVAL="--split $SPLIT --set evaluation --side touching"
MODE="--mode b442-look-undo-both"
R=paper1-d31-tries-256
Q=paper1-d31-quality
BR=paper1-d31-blind-256
OUTF=$P/launch/d31.submitted.txt
seeds_of() { $PY -c "import json,sys; j=int(sys.argv[2]); s=sorted(json.load(open(sys.argv[1]))['evaluation']['count-3']['touching']); print(','.join(str(v+1000000*j) for v in s))" $SPLIT $1; }

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$T >/dev/null || { echo "ABORT: $T is not committed"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }

case "${1:-}" in
sample)
  for f in $P/paper1-d31-corr-layout/train.json $P/paper1-d31-corr-layout/interaction-final.pt $P/paper1-d31-joint-layout/train.json \
           $P/paper1-d31-joint/validation.json $P/paper1-d31-counter/counter.pt $P/paper1-d15-tries-626/rule-try0-c3/summary.json \
           $P/paper1-g06-tries-626/given-try0-c3/summary.json; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; never overwrite"; exit 3; }
  for d in identity-corr identity-corr-same identity-joint identity-joint-same twocount-identity; do mkdir -p $P/$R/$d; done
  for j in 0 1 2 3; do mkdir -p $P/$R/corr-try$j-c3 $P/$R/joint-try$j-c3; done
  log "D31 sample from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  a=$(sbatch $BATCH --time=03:00:00 --job-name=$R-identity $G $R \
    $T twocount-identity --run $R/twocount-identity \
    + $T sample-corr --identity --run $R/identity-corr $MODE $EVAL --counts 3 --limit 128 \
    + $T identity --run $R/identity-corr-same --a $R/identity-corr --side corr \
    + $T sample-joint --identity --run $R/identity-joint --seeds $(seeds_of 0 | cut -d, -f1-128) --counts 3 \
    + $T identity --run $R/identity-joint-same --a $R/identity-joint --side joint)
  log "D31 identities (two-count builder; correction wrapper against D15's try 0; joint wrapper against EXP-G-06's try 0): $a ($R)"
  CMD=($T sample-corr --d31 --run $R/corr-try0-c3 $MODE $EVAL --counts 3)
  for j in 1 2 3; do CMD+=(+ $T sample-corr --d31 --run $R/corr-try$j-c3 $MODE --seeds $(seeds_of $j) --counts 3); done
  b=$(sbatch $BATCH --dependency=afterok:$a --time=12:00:00 --job-name=$R-corr $G $R "${CMD[@]}")
  log "D31 correction tries 0-3 on the 256 (D13's sampler, D31 network and counter, D15's rule): $b ($R/corr-try<j>-c3, after afterok:$a)"
  CMD=()
  for j in 0 1 2 3; do
    [ ${#CMD[@]} -eq 0 ] || CMD+=(+)
    CMD+=($T sample-joint --d31 --run $R/joint-try$j-c3 --seeds $(seeds_of $j) --counts 3)
  done
  c=$(sbatch $BATCH --dependency=afterok:$a --time=06:00:00 --job-name=$R-joint $G $R "${CMD[@]}")
  log "D31 joint tries 0-3 on the 256 (EXP-G-06's sampler, D31 kept snapshot and 256-kimg guide, D15's rule): $c ($R/joint-try<j>-c3, after afterok:$a)"
  ;;
pick)
  for j in 0 1 2 3; do for s in corr joint; do
    [ -e $P/$R/$s-try$j-c3/summary.json ] || { echo "ABORT: missing $P/$R/$s-try$j-c3/summary.json"; exit 3; }
  done; done
  cd "$WT"
  CUDA_VISIBLE_DEVICES="" $PY $HERE/$T pick --run paper1-d31-pick-corr --side corr
  CUDA_VISIBLE_DEVICES="" $PY $HERE/$T pick --run paper1-d31-pick-joint --side joint
  log "D31 picks done (paper1-d31-pick-corr, paper1-d31-pick-joint)"
  ;;
quality)
  [ ! -e $P/$Q/d31-quality.json ] || { echo "ABORT: $P/$Q/d31-quality.json exists"; exit 3; }
  mkdir -p $P/$Q
  q=$(sbatch $BATCH --time=02:00:00 --job-name=$Q $G $Q $T quality --run $Q)
  log "D31 quality (KID, automatic reads, network calls; deciding nothing): $q ($Q)"
  ;;
sheet)
  [ -e $P/$Q/d31-quality.json ] || { echo "ABORT: run quality first"; exit 3; }
  [ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
  cd "$WT"
  export CUDA_VISIBLE_DEVICES=""
  for s in items build lists recheck; do $PY $HERE/$T $s --run $BR; done
  csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
  [ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
  log "D31 blind sheet built ($BR; no CSV in calls/)"
  ;;
*) echo "usage: bash launch_d31_tries.sh sample | pick | quality | sheet"; exit 2;;
esac
