#!/bin/bash
# Paper 1, D35: where and when the correction acts (artifacts/notes/paper-1-investigation/review-experiment-designs.md, section
# 'D35: where and when the correction acts'; design commit 0592079f). D13's recipe, one try (paper1_d13_layout_best.py --arm d13, as
# D13's try 0), with paper1_d35_where.py record around it. Run from a worktree pinned at the committed code.
#
#   bash launch_d35.sh smoke    one batch job: the recorder on the first 8 cases of count 3 (one batch of 8) into paper1-d35-smoke/c3;
#                               a wiring check of the recording, deciding nothing
#   bash launch_d35.sh sample   one batch job (RTX 3060), stopping at its first failure: for k = 1, 2, 3, record (one batch of 128,
#                               D13's try 0's first batch; the first 32 rows recorded) then identity (seeds 0 to 7 byte for byte
#                               against paper1-d13-tries-626/d13-try0-c<k>); then read (CPU) into paper1-d35-where.
#                               Prints the free space on /datasets and the expected recording size before submitting.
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
X=paper1_d35_where.py
MODE="--mode b442-look-undo-both"
R=paper1-d35-where
SM=paper1-d35-smoke
OUTF=$P/launch/d35.submitted.txt
STAGE=${1:?smoke or sample}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$X >/dev/null \
  || { echo "ABORT: $X is not committed"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
inputs() {
  for f in $SPLIT $P/paper1-p1ai-counter/counter.pt $P/paper1-d11-layout/interaction-final.pt \
           $P/paper1-pack-joint4-touching/centre-maps.pt $P/paper1-p1di-guide-{red,blue,empty}/network-snapshot-0000250-0.100.pkl \
           $P/paper1-first-lone-red/mean-empty.pt; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
  for k in 1 2 3; do [ -e $P/paper1-d13-tries-626/d13-try0-c$k/count-$k ] || { echo "ABORT: missing D13 try 0 count $k"; exit 3; }; done
}
space() {
  # 96 cases x (plain, corrected, correction 32 x 3 x 64 x 64 + hidden 32 x 192 x 64 x 64) x 2 bytes (float16)
  EXP=$(( 96 * (3 * 32 * 3 * 4096 + 32 * 192 * 4096) * 2 ))
  AVAIL=$(df --output=avail -B1 $P | tail -1 | tr -dc '0-9')
  USE=$(df --output=pcent $P | tail -1 | tr -dc '0-9')
  log "D35 space: /datasets $USE% used, $((AVAIL / 1000000000)) GB free; expected recordings $EXP bytes ($((EXP / 1000000)) MB)"
  [ "$USE" -lt 90 ] && [ "$AVAIL" -gt $((EXP * 10)) ] || { echo "ABORT: not enough space on /datasets"; exit 3; }
}

case "$STAGE" in
smoke)
  inputs
  [ ! -e $P/$SM ] || { echo "ABORT: $P/$SM exists; never overwrite"; exit 3; }
  mkdir -p $P/$SM/c3
  log "D35 smoke from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  job=$(sbatch --parsable $BATCH --time=00:30:00 --job-name=$SM $S $SM \
        $X record --rows 8 --arm d13 sample --run $SM/c3 $MODE $EVAL --counts 3 --limit 8)
  log "D35 smoke (recorder wiring on the first 8 cases of count 3, deciding nothing): $job ($SM)"
  ;;
sample)
  inputs
  space
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; never overwrite"; exit 3; }
  for k in 1 2 3; do mkdir -p $P/$R/c$k; done
  log "D35 sample from $(git -C "$WT" rev-parse --short HEAD) in $WT (run folders created: $(ls $P/$R | wc -l))"
  CMD=()
  for k in 1 2 3; do
    [ ${#CMD[@]} -eq 0 ] || CMD+=(+)
    CMD+=($X record --rows 32 --arm d13 sample --run $R/c$k $MODE $EVAL --counts $k --limit 128
          + $X identity --run $R/c$k --count $k)
  done
  CMD+=(+ $X read --run $R)
  job=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R $S $R "${CMD[@]}")
  log "D35 sample (D13's try 0 first batch per count, recording the first 32; identity at seeds 0-7; then the CPU read): $job ($R)"
  ;;
readb)
  # D35b (design commit 62070bcc): CPU on D35's saved recordings, as a batch job (the host's view of /datasets lags)
  [ -e $P/$R/d35-read.json ] || { echo "ABORT: D35's read is missing"; exit 3; }
  [ ! -e $P/$R/d35b-read.json ] || { echo "ABORT: $P/$R/d35b-read.json exists; never overwrite"; exit 3; }
  log "D35b read from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  job=$(sbatch --parsable --no-requeue --partition=batch \
        --exclude=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142 \
        --time=00:30:00 --job-name=paper1-d35b-read --output=$P/logs/%x-%j.log \
        --wrap "cd $WT && CUDA_VISIBLE_DEVICES= $PY $HERE/$X read-b --run $R")
  log "D35b read (seam band against far object-edge band, CPU): $job ($R)"
  ;;
*)
  echo "usage: bash launch_d35.sh smoke | sample | readb"; exit 2 ;;
esac
