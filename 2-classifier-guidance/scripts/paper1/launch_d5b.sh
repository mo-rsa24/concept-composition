#!/bin/bash
# Paper 1, design D5b: does D5's 100-scene result survive the joint model's best snapshot (paper1_d5b.py's docstring holds the design,
# the bars and every choice). Registered in artifacts/notes/paper-1-investigation/review-experiment-designs.md (commit 14fdf3e3); the
# owner's yes at e632a953. D5's sampling commands, unchanged (launch_d5.sh, commit 891cc8db), on the snapshots D5 did not sample.
#
#   bash launch_d5b.sh launch   three sampling jobs at once, then the read:
#     A  the joint model at 100 scenes: the kept snapshot (64 thousand images) on the 626, the identity check against D5's pictures
#        (the job stops here if any of the 626 differ), then that snapshot on the 384, then 128, 256, 512, 1,024 and 1,984 on both sets
#     B  the same at 500 scenes, kept snapshot 128 thousand images, then 64, 256, 512, 1,024 and 1,984
#     C  the corrections' final checkpoints (interaction-final.pt) at 100 and 500 scenes on the 626 and the 384
#     R  the read, after A, B and C all succeed
#
# Run from a worktree pinned at the committed code; that worktree is REPO for the jobs. Batch partition (RTX 3060, 12 GB).
# Ids are appended to /datasets/mmolefe/poe_repair_min/paper1/launch/d5b.submitted.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
EX=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
BATCH="--parsable --no-requeue --partition=batch --exclude=$EX --export=ALL,FREE_MIN_MIB=10000,REPO=$WT"
G=$HERE/paper1_gpu.sbatch
D=paper1_d5b.py
R=paper1-d5b-snapshots
OUTF=$P/launch/d5b.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
COMMIT=$(git -C "$WT" rev-parse --short HEAD)
SEEDS384="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 128"
SEEDS626="--split $SPLIT --set evaluation --side touching --counts 1,2,3"
snap() { printf "%s/paper1-d5-joint-%s/edm2/network-snapshot-%07d-0.100.pkl" "$P" "$1" "$2"; }
rows() { printf "%s/joint-%s/k%04d/rows-%s" "$R" "$1" "$2" "$3"; }

case "${1:-}" in
launch)
  [ ! -e $P/$R/d5b-read.json ] || { echo "ABORT: $P/$R/d5b-read.json exists"; exit 3; }
  FOLDERS=()
  for size in n100 n500; do
    for k in 64 128 256 512 1024 1984; do
      [ -f "$(snap $size $k)" ] || { echo "ABORT: no snapshot $(snap $size $k)"; exit 3; }
      for c in 626 384; do FOLDERS+=("$P/$(rows $size $k $c)"); done
    done
    [ -f $P/paper1-d5-corr-$size/interaction-final.pt ] || { echo "ABORT: no $P/paper1-d5-corr-$size/interaction-final.pt"; exit 3; }
    for c in 626 384; do FOLDERS+=("$P/$R/corr-$size-final/rows-$c"); done
  done
  for f in "${FOLDERS[@]}"; do
    [ -z "$(ls -A "$f" 2>/dev/null)" ] || { echo "ABORT: $f already holds files; nothing is overwritten"; exit 3; }
  done
  for f in "${FOLDERS[@]}"; do mkdir -p "$f"; done
  joint_job() {  # joint_job <size> <kept kimg> <other kimg...>
    local size=$1 kept=$2; shift 2
    local CMD=(paper1_joint_model.py sample --run "$(rows $size $kept 626)" --net "$(snap $size $kept)" $SEEDS626
               + $D identity --run $R --size $size
               + paper1_joint_model.py sample --run "$(rows $size $kept 384)" --net "$(snap $size $kept)" $SEEDS384)
    for k in "$@"; do
      CMD+=(+ paper1_joint_model.py sample --run "$(rows $size $k 626)" --net "$(snap $size $k)" $SEEDS626
            + paper1_joint_model.py sample --run "$(rows $size $k 384)" --net "$(snap $size $k)" $SEEDS384)
    done
    sbatch $BATCH --time=03:00:00 --job-name=$R-joint-$size $G $R "${CMD[@]}"
  }
  A=$(joint_job n100 64 128 256 512 1024 1984)
  log "D5b joint n100 snapshots (identity at 64 first) from $COMMIT in $WT: $A"
  B=$(joint_job n500 128 64 256 512 1024 1984)
  log "D5b joint n500 snapshots (identity at 128 first) from $COMMIT in $WT: $B"
  CCMD=()
  for size in n100 n500; do
    for c in 626 384; do
      S=$SEEDS626; [ $c = 384 ] && S=$SEEDS384
      [ ${#CCMD[@]} -gt 0 ] && CCMD+=(+)
      CCMD+=(paper1_interaction.py sample --run $R/corr-$size-final/rows-$c --checkpoint $P/paper1-d5-corr-$size/interaction-final.pt
             --delta-applications 2 $S)
    done
  done
  C=$(sbatch $BATCH --time=03:30:00 --job-name=$R-corr-final $G $R "${CCMD[@]}")
  log "D5b corrections' final checkpoints from $COMMIT in $WT: $C"
  RD=$(sbatch $BATCH --dependency=afterok:$A:$B:$C --time=03:00:00 --job-name=$R-read $G $R $D read --run $R)
  log "D5b read: $RD (after $A, $B and $C)"
  ;;
read)
  RD=$(sbatch $BATCH --time=03:00:00 --job-name=$R-read $G $R $D read --run $R)
  log "D5b read alone from $COMMIT in $WT: $RD"
  ;;
*) echo "usage: launch_d5b.sh launch | read"; exit 2;;
esac
