#!/bin/bash
# Paper 1, design D44: Colored MNIST, the correction against a joint model on the same seen half (paper1_d44.py's docstring holds the
# design, every choice and the bars). Registered in artifacts/notes/paper-1-investigation/review-experiment-designs.md (commit
# dbeffc68); the owner's yes at 497c21d7. Batch partition (RTX 3060, 12 GB), at most 3 D44 jobs at once.
#
#   bash launch_d44.sh checks    one job: the data (after the committed split files are rebuilt and compared), the scorer and its
#                                check, then every check before training (paper1_d44.py checks)
#   bash launch_d44.sh train     three jobs, after checks.json says every check passed:
#                                  A  digit expert, then the joint model, its quarter snapshots' validation, the joint model's
#                                     pictures (unseen and seen), and the lowest-validation snapshot's if it is not the final one
#                                  B  colour expert, then (once the digit and unconditioned experts' final snapshots exist) the
#                                     correction, the identity, the plain sum's and the correction's pictures
#                                  C  the unconditioned model
#                                Every command skips what is already finished, so the same line resumes a chain whose part ended
#                                (exit 75) or whose job died.
#   bash launch_d44.sh fid-check one job: the FID network (D46's loader, FID_WEIGHTS) on the two real held-out halves; no generated
#                                picture is read
#   bash launch_d44.sh read      one job: fid-check (skipped if already passed), then the full read with FID
#
# Run from a worktree pinned at the committed code; that worktree is REPO for the jobs. Ids go to
# /datasets/mmolefe/poe_repair_min/paper1/launch/d44.submitted.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
EX=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
BATCH="--parsable --no-requeue --partition=batch --exclude=$EX --export=ALL,REPO=$WT"
G=$HERE/paper1_d44.sbatch
D=paper1_d44.py
OUTF=$P/launch/d44.submitted.txt
TIME_A=${TIME_A:-12:00:00}
TIME_B=${TIME_B:-12:00:00}
TIME_C=${TIME_C:-08:00:00}
PART=${PART:-10}              # hours per EDM2 or correction part before it stops cleanly and the same line resumes it

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
COMMIT=$(git -C "$WT" rev-parse --short HEAD)
running() { squeue -u "$USER" -h -o "%j" | grep -c '^paper1-d44' || true; }

case "${1:-}" in
checks)
  [ ! -e $P/paper1-d44-data/checks/checks.json ] || { echo "ABORT: checks.json exists"; exit 3; }
  mkdir -p $P/paper1-d44-data/scorer $P/paper1-d44-data/checks
  J=$(sbatch $BATCH --time=02:00:00 --job-name=paper1-d44-checks $G checks \
      $D data --run paper1-d44-data + $D scorer --run paper1-d44-data/scorer + $D checks --run paper1-d44-data/checks)
  log "D44 data, scorer and checks from $COMMIT in $WT: $J"
  ;;
train)
  python3 -c "import json,sys; c=json.load(open('$P/paper1-d44-data/checks/checks.json')); s=json.load(open('$P/paper1-d44-data/scorer/scorer-check.json')); sys.exit(0 if c['all_passed'] and s['scorer_check_passes'] else 1)" \
    || { echo "ABORT: the checks or the scorer check have not passed"; exit 3; }
  [ "$(running)" -eq 0 ] || { echo "ABORT: D44 jobs are already queued"; exit 3; }
  for r in digit colour uncond joint corr; do mkdir -p $P/paper1-d44-train/$r; done
  for r in identity plain corr joint joint-lowest-val; do mkdir -p $P/paper1-d44-samples/$r; done
  T=paper1-d44-train
  S=paper1-d44-samples
  A=$(sbatch $BATCH --time=$TIME_A --job-name=paper1-d44-digit-joint $G digit-joint \
      $D edm2-train --run $T/digit --model digit --part-hours $PART \
      + $D edm2-train --run $T/joint --model joint --part-hours $PART \
      + $D joint-validate --run $T/joint \
      + $D sample --run $S/joint --system joint --set unseen + $D sample --run $S/joint --system joint --set seen \
      + $D sample --run $S/joint-lowest-val --system joint --set unseen --net lowest \
      + $D sample --run $S/joint-lowest-val --system joint --set seen --net lowest)
  log "D44 A (digit expert, joint model, its pictures) from $COMMIT in $WT: $A"
  B=$(sbatch $BATCH --time=$TIME_B --job-name=paper1-d44-colour-corr $G colour-corr \
      $D edm2-train --run $T/colour --model colour --part-hours $PART \
      + $D wait --run $T/corr --models digit,uncond --hours 12 \
      + $D corr-train --run $T/corr --resume --part-hours $PART \
      + $D identity --run $S/identity \
      + $D sample --run $S/plain --system plain --set unseen + $D sample --run $S/plain --system plain --set seen \
      + $D sample --run $S/corr --system corr --set unseen + $D sample --run $S/corr --system corr --set seen)
  log "D44 B (colour expert, correction, identity, plain sum's and correction's pictures) from $COMMIT in $WT: $B"
  C=$(sbatch $BATCH --time=$TIME_C --job-name=paper1-d44-uncond $G uncond \
      $D edm2-train --run $T/uncond --model uncond --part-hours $PART)
  log "D44 C (unconditioned model) from $COMMIT in $WT: $C"
  ;;
fid-check)
  [ "$(running)" -lt 3 ] || { echo "ABORT: three D44 jobs are queued"; exit 3; }
  mkdir -p $P/paper1-d44-data/fid-check
  J=$(sbatch $BATCH --time=01:00:00 --job-name=paper1-d44-fid-check $G fid-check $D fid-check --run paper1-d44-data/fid-check)
  log "D44 fid-check from $COMMIT in $WT: $J"
  ;;
read)
  [ "$(running)" -lt 3 ] || { echo "ABORT: three D44 jobs are queued"; exit 3; }
  mkdir -p $P/paper1-d44-read $P/paper1-d44-data/fid-check
  R=$(sbatch $BATCH --time=02:00:00 --job-name=paper1-d44-read $G read \
      $D fid-check --run paper1-d44-data/fid-check + $D read --run paper1-d44-read)
  log "D44 fid-check then read from $COMMIT in $WT: $R"
  ;;
*) echo "usage: launch_d44.sh checks | train | fid-check | read"; exit 2 ;;
esac
