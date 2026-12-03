#!/bin/bash
#SBATCH --job-name=paper1-exp-a04-masks
#SBATCH --partition=stampede
#SBATCH --nodes=1
#SBATCH --time=06:00:00
#SBATCH --output=/datasets/mmolefe/poe_repair_min/paper1/logs/%x-%j.log
# EXP-A-04 step 1: replay one chunk of a lone expert render set with the mask pass (a04_lone_masks.py), CPU only, no GPU.
#   sbatch --export=ALL,REPO=<pinned worktree> a04_masks.sbatch <set: r1..r3, b1..b3> <start> <count>
# Writes /datasets/mmolefe/poe_repair_min/loop-6/m7/s2/lone-masks/<set>/{masks,scenes,check-<start>.jsonl}; the renders are only read.
set -uo pipefail
SET=${1:?set}; START=${2:?start}; COUNT=${3:?count}
: "${REPO:?REPO must name the pinned worktree}"
RENDERS=/datasets/mmolefe/poe_repair_min/loop-6/m7/s2/renders
OUT=/datasets/mmolefe/poe_repair_min/loop-6/m7/s2/lone-masks
BL=/datasets/mmolefe/poe_repair_min/loop-5/third_party/blender-2.78c/blender-2.78c-linux-glibc219-x86_64/blender
export CLEVR_GEN=/datasets/mmolefe/poe_repair_min/loop-5/third_party/clevr-dataset-gen/image_generation
S=$REPO/2-classifier-guidance/scripts/paper1/investigation/a04_lone_masks.py
[ -x "$BL" ] && [ -f "$S" ] && [ -d "$RENDERS/$SET/scenes" ] || { echo "ABORT: blender, script or renders missing on $(hostname -s)"; exit 3; }
USE=$(df --output=pcent /datasets/mmolefe/poe_repair_min | tail -1 | tr -dc '0-9')
[ -n "$USE" ] && [ "$USE" -lt 90 ] || { echo "ABORT: /datasets is ${USE:-unknown}% full"; exit 3; }
for _ in 1 2 3 4 5 6; do mkdir -p "$OUT/$SET" 2>/dev/null; [ -d "$OUT/$SET" ] && break; sleep 5; done
echo "[$(date -u +%H:%M:%S)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) set=$SET start=$START count=$COUNT commit=$(git -C "$REPO" rev-parse --short HEAD)"
"$BL" --background --python-exit-code 7 --threads "$(nproc)" --python "$S" -- --set "$SET" --start "$START" --count "$COUNT" \
  --renders "$RENDERS" --out "$OUT" 2>&1 | grep --line-buffered -E 'A04MASK finished|same=False|Traceback|Error:|error:'
rc=${PIPESTATUS[0]}
echo "[$(date -u +%H:%M:%S)] DONE set=$SET start=$START exit=$rc masks=$(ls "$OUT/$SET/masks" | wc -l)"
exit $rc
