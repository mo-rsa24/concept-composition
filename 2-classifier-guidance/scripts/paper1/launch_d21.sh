#!/bin/bash
# Paper 1, D21: how often objects of one colour touch or hide each other in the single-colour renders
# (artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D21: how often objects of one colour touch or hide
# each other in the single-colour renders'; design commit 5c51dcfb). CPU only, batch partition. Run from a worktree pinned at the
# committed code.
#
#   bash launch_d21.sh smoke   one batch job: lists, then the rebuild of the first 20 lone and first 20 joint scenes into
#                              paper1-d21-contact-smoke (its own folder), so the checks are read before the full run
#   bash launch_d21.sh all     lists (one job), then the rebuild (lone 20,000 in four jobs of 5,000, joint 6,546 in two) after it, then
#                              read and sheet after every rebuild job
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
OUT=$P/paper1-d21-contact
EXCLUDE=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
BATCH="--parsable --no-requeue --partition=batch --exclude=$EXCLUDE --export=ALL,REPO=$WT"
S=$HERE/investigation/d21_contact.sbatch
OUTF=$P/launch/d21.submitted.txt
STAGE=${1:?smoke or all}
[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in paper1/investigation/d21_contact.py paper1/investigation/d21_rebuild_masks.py paper1/investigation/d21_contact.sbatch; do
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/$f >/dev/null || { echo "ABORT: $f is not committed"; exit 3; }
done
mkdir -p $P/launch $P/logs $OUT
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
case "$STAGE" in
  smoke)
    mkdir -p $P/paper1-d21-contact-smoke
    J=$(sbatch $BATCH,D21_OUT=$P/paper1-d21-contact-smoke --job-name=paper1-d21-smoke $S smoke)
    log "d21 smoke job=$J commit=$(git -C "$WT" rev-parse --short HEAD)" ;;
  all)
    L=$(sbatch $BATCH --job-name=paper1-d21-lists $S lists)
    log "d21 lists job=$L commit=$(git -C "$WT" rev-parse --short HEAD)"
    DEPS=""
    for start in 0 5000 10000 15000; do
      J=$(sbatch $BATCH --dependency=afterok:$L --job-name=paper1-d21-lone-$start $S rebuild lone $start 5000)
      DEPS="$DEPS:$J"; log "d21 rebuild lone start=$start job=$J"
    done
    for start in 0 3273; do
      J=$(sbatch $BATCH --dependency=afterok:$L --job-name=paper1-d21-joint-$start $S rebuild joint $start 3273)
      DEPS="$DEPS:$J"; log "d21 rebuild joint start=$start job=$J"
    done
    R=$(sbatch $BATCH --dependency=afterok$DEPS --job-name=paper1-d21-read $S read)
    log "d21 read job=$R" ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
