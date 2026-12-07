#!/bin/bash
# Paper 1, D40: does an expert know which objects are its own (linear probes) (artifacts/notes/paper-1-investigation/
# review-experiment-designs.md, section 'D40: does an expert know which objects are its own (linear probes)', design commit 465652b1).
# Run from a worktree pinned at the committed code. One batch job on an RTX 3060 (partition batch): feature extraction on D37's 800
# renders at three noise levels, then the probes, the correspondence read and the figure, into paper1-d40-probes.
#
#   bash launch_d40.sh run        GPU: investigation/d40_probes.py extract, then probe
#   bash launch_d40.sh probe      the probe stage alone, on features an earlier run extracted
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
R=paper1-d40-probes
EXCLUDE=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
GPU="--no-requeue --partition=batch --exclude=$EXCLUDE --export=ALL,REPO=$WT,FREE_MIN_MIB=6000,TRAIN_MONITOR=0"
OUTF=$P/launch/d40.submitted.txt
STAGE=${1:?run or probe}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in investigation/d40_probes.py launch_d40.sh paper1_gpu.sbatch paper1_d32_lift.py paper1_d11_layout.py; do
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$f >/dev/null || { echo "ABORT: $f is not committed"; exit 3; }
done
mkdir -p $P/launch $P/logs $P/$R
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
at=$(git -C "$WT" rev-parse --short HEAD)

case "$STAGE" in
run)
  for f in extract.json read.json features; do [ ! -e $P/$R/$f ] || { echo "ABORT: $R/$f exists; never overwrite"; exit 3; }; done
  job=$(sbatch --parsable $GPU --time=04:00:00 --job-name=paper1-d40-probes $HERE/paper1_gpu.sbatch $R \
        investigation/d40_probes.py extract --run $R + investigation/d40_probes.py probe --run $R) ;;
probe)
  [ -f $P/$R/extract.json ] && [ ! -e $P/$R/read.json ] || { echo "ABORT: needs extract.json and no read.json"; exit 3; }
  job=$(sbatch --parsable $GPU --time=03:00:00 --job-name=paper1-d40-probe $HERE/paper1_gpu.sbatch $R \
        investigation/d40_probes.py probe --run $R) ;;
*) echo "unknown stage $STAGE"; exit 2 ;;
esac
log "D40 $* job $job from $at"
