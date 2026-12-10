#!/bin/bash
# Paper 1, design D53 study 4b and the stronger-adversary VAE (paper1_d53v2.py's docstring holds the choices; its constants hold the
# bars and the predictions). Registered in artifacts/notes/paper-1-investigation/review-experiment-designs.md, "2026-12-10 03:49 UTC:
# D53 rulings ... and study 4b" (commit 627de900); the owner's yes relayed by the supervisor, 10 December. Batch partition, at most
# two jobs at once (another builder shares the partition), never biggpu.
#
#   bash launch_d53v2.sh smoke   one job: every stage with shrunk sizes into paper1-d53v2-smoke (a check of the code)
#   bash launch_d53v2.sh run     one job: 4b on study 4's VAE, the ideal-code check, the stronger-adversary VAE, its scores and swap
#                                gate, both expert sets on it (recorded stop if the gate is below 0.80), and the read
#
# Run from a worktree pinned at the committed code. Ids go to /datasets/mmolefe/poe_repair_min/paper1/launch/d53v2.submitted.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
EX=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142,mscluster136
BATCH="--parsable --no-requeue --partition=batch --exclude=$EX --export=ALL,REPO=$WT,FREE_MIN_MIB=9000"
G=$HERE/paper1_d53v2.sbatch
D=paper1_d53v2.py
OUTF=$P/launch/d53v2.submitted.txt
[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
COMMIT=$(git -C "$WT" rev-parse --short HEAD)
[ "$(squeue -u "$USER" -h -o "%j" | grep -c '^paper1-d53v' || true)" -eq 0 ] || { echo "ABORT: D53V jobs are already queued"; exit 3; }
case "${1:-}" in
smoke) R=paper1-d53v2-smoke; F="--smoke"; T=01:00:00 ;;
run)   R=paper1-d53v2; F=""; T=04:00:00 ;;
*) echo "usage: launch_d53v2.sh smoke | run"; exit 2 ;;
esac
J=$(sbatch $BATCH --time=$T --job-name=paper1-d53v2-$1 $G $1 \
    $D $F leaky-block --run $R + $D $F ideal --run $R + $D $F strong-train --run $R + $D $F strong-scores --run $R \
    + $D $F strong-experts --run $R + $D $F read --run $R)
log "D53V2 $1 (4b on study 4's VAE, the stronger-adversary VAE and the read) from $COMMIT in $WT: $J"
