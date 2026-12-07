#!/bin/bash
# Paper 1, D41: put a colour owner back in one place only (activation patching) (artifacts/notes/paper-1-investigation/
# review-experiment-designs.md, section 'D41: put a colour owner back in one place only (activation patching)').
# paper1_d41_patch.py holds every rule. Run from a worktree pinned at the committed code.
#
#   bash launch_d41.sh run    creates every run folder, then one batch job (RTX 3060), commands in order, stopping at the first
#                             failure: the disks check (the rebuilt red maps equal the given layouts); the whole region and the empty
#                             region (arm (a)); the identity against D36's unperturbed and feature-125-off pictures; only then the
#                             first-red region (arm (b)); then the read with its lines.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
EVAL="--split $SPLIT --set evaluation --side touching"
BATCH="--no-requeue --partition=batch --exclude=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
X=paper1_d41_patch.py
MODE="--mode b442-look-undo-both"
R=paper1-d41-patch
OUTF=$P/launch/d41.submitted.txt
STAGE=${1:?run}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$X >/dev/null \
  || { echo "ABORT: $X is not committed"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }

case "$STAGE" in
run)
  for f in $P/paper1-d36-discovery/sae.pt $P/paper1-d36-discovery/features.json $P/paper1-d36-perturb/identity.json $SPLIT; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
  n0=$(ls $P/paper1-d36-perturb/none/c2/count-2/*.png | wc -l); n2=$(ls $P/paper1-d36-perturb/f2-zero/c2/count-2/*.png | wc -l)
  [ "$n0" = 128 ] && [ "$n2" = 128 ] || { echo "ABORT: D36's count-2 pictures: none $n0, f2-zero $n2, not 128 each"; exit 3; }
  USE=$(df --output=pcent $P | tail -1 | tr -dc '0-9')
  [ "$USE" -lt 90 ] || { echo "ABORT: /datasets is $USE% full"; exit 3; }
  [ ! -e $P/$R ] || [ -z "$(find $P/$R -type f | head -1)" ] || { echo "ABORT: $P/$R holds files; never overwrite"; exit 3; }
  for g in whole empty first-red; do mkdir -p $P/$R/$g/c2; done
  CMD=($X disks --run $R)
  for g in whole empty; do CMD+=(+ $X patch --region $g --arm d13 sample --run $R/$g/c2 $MODE $EVAL --counts 2 --limit 128); done
  CMD+=(+ $X identity --run $R)
  CMD+=(+ $X patch --region first-red --arm d13 sample --run $R/first-red/c2 $MODE $EVAL --counts 2 --limit 128)
  CMD+=(+ $X read --run $R)
  log "D41 from $(git -C "$WT" rev-parse --short HEAD) in $WT (run folders created: $(ls $P/$R | tr '\n' ' '))"
  job=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R $S $R "${CMD[@]}")
  log "D41 (disks, whole and empty regions, identity against D36, then first-red, then the read): $job ($R)"
  ;;
*)
  echo "usage: bash launch_d41.sh run"; exit 2 ;;
esac
