#!/bin/bash
# Paper 1, design D48: a Langevin corrector on Coloured MNIST with D44's networks, sampling only (paper1_d48.py's docstring holds the
# design, the owner's trim and the bars). Registered in artifacts/notes/paper-1-investigation/review-experiment-designs.md (commits
# 27cf0fe6, 3eb04a5c); the owner's yes at a57122ae. Batch partition (RTX 3060, 12 GB), at most 3 D48 jobs at once.
#
#   bash launch_d48.sh identity  one job: K = 0 reproduces D44's pictures at the 8 identity seeds per system, and a 4-seed K = 20
#                                smoke per sampled system (deciding nothing)
#   bash launch_d48.sh arms      after identity.json passes, two jobs, the correction's first (the supervisor's order):
#                                  corr   the correction at K = 20, unseen (5,000) then seen (1,000); then waits for the plain sum's
#                                         two npz files and runs the read
#                                  plain  the plain sum at K = 20 (the control), unseen then seen
#                                Every sample line carries --resume, so the same line continues a job that its time limit cut off.
#   bash launch_d48.sh read      one job: the read alone (if the corr job's wait ran out)
#
# Run from a worktree pinned at the committed code; that worktree is REPO for the jobs. Ids go to
# /datasets/mmolefe/poe_repair_min/paper1/launch/d48.submitted.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
EX=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
BATCH="--parsable --no-requeue --partition=batch --exclude=$EX --export=ALL,REPO=$WT,FREE_MIN_MIB=9000"
G=$HERE/paper1_d48.sbatch
D=paper1_d48.py
S=paper1-d48-samples
OUTF=$P/launch/d48.submitted.txt
TIME_CORR=${TIME_CORR:-16:00:00}
TIME_PLAIN=${TIME_PLAIN:-10:00:00}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
COMMIT=$(git -C "$WT" rev-parse --short HEAD)
running() { squeue -u "$USER" -h -o "%j" | grep -c '^paper1-d48' || true; }

case "${1:-}" in
identity)
  [ "$(running)" -eq 0 ] || { echo "ABORT: D48 jobs are already queued"; exit 3; }
  mkdir -p $P/$S/identity
  J=$(sbatch $BATCH --time=01:30:00 --job-name=paper1-d48-identity $G identity $D identity --run $S/identity)
  log "D48 identity from $COMMIT in $WT: $J"
  ;;
arms)
  python3 -c "import json,sys; sys.exit(0 if json.load(open('$P/$S/identity/identity.json'))['identity_passes'] else 1)" \
    || { echo "ABORT: the identity has not passed"; exit 3; }
  [ "$(running)" -eq 0 ] || { echo "ABORT: D48 jobs are already queued"; exit 3; }
  mkdir -p $P/$S/corr-k20 $P/$S/plain-k20 $P/paper1-d48-read
  A=$(sbatch $BATCH --time=$TIME_CORR --job-name=paper1-d48-corr-k20 $G corr-k20 \
      $D sample --run $S/corr-k20 --system corr --set unseen --k 20 --resume \
      + $D sample --run $S/corr-k20 --system corr --set seen --k 20 --resume \
      + $D wait --run $S/corr-k20 --files $S/plain-k20/unseen.npz,$S/plain-k20/seen.npz --hours 6 \
      + $D read --run paper1-d48-read)
  log "D48 corr (the correction at K = 20, unseen then seen, then the read) from $COMMIT in $WT: $A"
  B=$(sbatch $BATCH --time=$TIME_PLAIN --job-name=paper1-d48-plain-k20 $G plain-k20 \
      $D sample --run $S/plain-k20 --system plain --set unseen --k 20 --resume \
      + $D sample --run $S/plain-k20 --system plain --set seen --k 20 --resume)
  log "D48 plain (the plain sum at K = 20, unseen then seen) from $COMMIT in $WT: $B"
  ;;
read)
  [ "$(running)" -lt 3 ] || { echo "ABORT: three D48 jobs are queued"; exit 3; }
  mkdir -p $P/paper1-d48-read
  R=$(sbatch $BATCH --time=02:00:00 --job-name=paper1-d48-read $G read $D read --run paper1-d48-read)
  log "D48 read from $COMMIT in $WT: $R"
  ;;
*) echo "usage: launch_d48.sh identity | arms | read"; exit 2 ;;
esac
