#!/bin/bash
# Paper 1, design D53 study 4 (paper1_d53v.py's docstring holds the design's bars, the choices fixed before anything trains and the
# seeds). Registered in artifacts/notes/paper-1-investigation/review-experiment-designs.md: "2026-12-10 03:08 UTC: D53", study 4
# (commit 75ec9423), amended at 03:18 (57e3af36) and 03:25 (b64244e5); the owner's "build and launch once the design is sound",
# 10 December. Batch partition (RTX 3060, 12 GB), at most four D53V jobs at once, never biggpu.
#
#   bash launch_d53v.sh smoke   one job: every stage of all three arms with shrunk sizes into paper1-d53v-smoke (a check of the code)
#   bash launch_d53v.sh run     three jobs in parallel, one per VAE:
#     split    the ideal code's probe check (exits 1 if its gain exceeds 0.01), the split VAE, its scores and swap gate, the latent
#              experts and sampling (both skipped with a recorded stop if the swap gate is below 0.80), then waits for the other two
#              arms' scores and writes the read
#     beta     the beta-VAE and its scores (its scores wait for the ideal code's check)
#     factor   the FactorVAE and its scores
#   bash launch_d53v.sh read    one job: the read alone (if the split job's wait ran out)
#
# Run from a worktree pinned at the committed code; that worktree is REPO for the jobs. Ids go to
# /datasets/mmolefe/poe_repair_min/paper1/launch/d53v.submitted.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
EX=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142,mscluster136
BATCH="--parsable --no-requeue --partition=batch --exclude=$EX --export=ALL,REPO=$WT,FREE_MIN_MIB=9000"
G=$HERE/paper1_d53v.sbatch
D=paper1_d53v.py
R=paper1-d53v
OUTF=$P/launch/d53v.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
COMMIT=$(git -C "$WT" rev-parse --short HEAD)
running() { squeue -u "$USER" -h -o "%j" | grep -c '^paper1-d53v' || true; }

case "${1:-}" in
smoke)
  [ "$(running)" -eq 0 ] || { echo "ABORT: D53V jobs are already queued"; exit 3; }
  S=paper1-d53v-smoke
  J=$(sbatch $BATCH --time=01:00:00 --job-name=paper1-d53v-smoke $G smoke \
      $D --smoke ideal --run $S + $D --smoke vae-train --run $S --arm split + $D --smoke vae-train --run $S --arm beta \
      + $D --smoke vae-train --run $S --arm factor + $D --smoke scores --run $S --arm split + $D --smoke scores --run $S --arm beta \
      + $D --smoke scores --run $S --arm factor + $D --smoke experts --run $S + $D --smoke sample --run $S --set unseen --k 20 \
      + $D --smoke sample --run $S --set unseen --k 0 + $D --smoke sample --run $S --set seen --k 20 + $D --smoke read --run $S)
  log "D53V smoke (every stage, shrunk) from $COMMIT in $WT: $J"
  ;;
run)
  [ "$(running)" -eq 0 ] || { echo "ABORT: D53V jobs are already queued"; exit 3; }
  J1=$(sbatch $BATCH --time=08:00:00 --job-name=paper1-d53v-split $G split \
      $D ideal --run $R + $D vae-train --run $R --arm split + $D scores --run $R --arm split + $D experts --run $R \
      + $D sample --run $R --set unseen --k 20 + $D sample --run $R --set unseen --k 0 + $D sample --run $R --set seen --k 20 \
      + $D wait --run $R --files vae-beta/scores.json,vae-factor/scores.json --hours 5 + $D read --run $R)
  log "D53V split VAE, ideal check, scores, experts, sampling and the read from $COMMIT in $WT: $J1"
  J2=$(sbatch $BATCH --time=05:00:00 --job-name=paper1-d53v-beta $G beta $D vae-train --run $R --arm beta + $D scores --run $R --arm beta)
  log "D53V beta-VAE and its scores from $COMMIT in $WT: $J2"
  J3=$(sbatch $BATCH --time=05:00:00 --job-name=paper1-d53v-factor $G factor $D vae-train --run $R --arm factor + $D scores --run $R --arm factor)
  log "D53V FactorVAE and its scores from $COMMIT in $WT: $J3"
  ;;
read)
  [ "$(running)" -lt 4 ] || { echo "ABORT: four D53V jobs are queued"; exit 3; }
  J=$(sbatch $BATCH --time=01:00:00 --job-name=paper1-d53v-read $G read $D read --run $R)
  log "D53V read from $COMMIT in $WT: $J"
  ;;
*) echo "usage: launch_d53v.sh smoke | run | read"; exit 2 ;;
esac
