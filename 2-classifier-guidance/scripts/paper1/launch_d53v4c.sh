#!/bin/bash
# Paper 1, design D53 study 4c, the leakage dose (paper1_d53v4c.py's docstring holds the doses, the choices and the seeds; its
# constants hold the readings' bars and the prediction). Registered in artifacts/notes/paper-1-investigation/review-experiment-designs.md,
# "2026-12-10 04:26 UTC: D53 study 4c, a leakage dose (does independence itself matter?)" (commit 61a99bfd); the owner's yes relayed
# by the supervisor, 10 December. Batch partition, at most two jobs at once (another builder shares the partition), never biggpu.
#
#   bash launch_d53v4c.sh smoke   one job: every stage with shrunk sizes into paper1-d53v4c-smoke (a check of the code)
#   bash launch_d53v4c.sh run     one job: the doses (calibration first, then each dose's codes, measured gain and swap gate, a
#                                 fine-tuned decoder where the gate is below 0.80), both designs' experts and samples, the read
#
# Run from a worktree pinned at the committed code. Ids go to /datasets/mmolefe/poe_repair_min/paper1/launch/d53v4c.submitted.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
EX=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142,mscluster136
BATCH="--parsable --no-requeue --partition=batch --exclude=$EX --export=ALL,REPO=$WT,FREE_MIN_MIB=9000"
G=$HERE/paper1_d53v4c.sbatch
D=paper1_d53v4c.py
OUTF=$P/launch/d53v4c.submitted.txt
[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
COMMIT=$(git -C "$WT" rev-parse --short HEAD)
[ "$(squeue -u "$USER" -h -o "%j" | grep -c '^paper1-d53v4c' || true)" -eq 0 ] || { echo "ABORT: D53V4C jobs are already queued"; exit 3; }
case "${1:-}" in
smoke) R=paper1-d53v4c-smoke; F="--smoke"; T=01:00:00 ;;
run)   R=paper1-d53v4c; F=""; T=04:00:00 ;;
*) echo "usage: launch_d53v4c.sh smoke | run"; exit 2 ;;
esac
J=$(sbatch $BATCH --time=$T --job-name=paper1-d53v4c-$1 $G $1 $D $F doses --run $R + $D $F experts --run $R + $D $F read --run $R)
log "D53V4C $1 (the leakage dose: doses, both designs at each, the read) from $COMMIT in $WT: $J"
