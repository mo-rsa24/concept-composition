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
D12R=$P/paper1-d12-tries-626
OUTF=$P/launch/d13.submitted.txt
IDENTITY_CASES=128
STAGE=${1:?smoke or sample}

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
*)
  echo "usage: bash launch_d13.sh smoke | sample"; exit 2 ;;
esac
