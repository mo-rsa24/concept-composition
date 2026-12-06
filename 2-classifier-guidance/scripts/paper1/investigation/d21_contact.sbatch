#!/bin/bash
#SBATCH --job-name=paper1-d21
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --time=08:00:00
#SBATCH --output=/datasets/mmolefe/poe_repair_min/paper1/logs/%x-%j.log
# Paper 1, D21, one CPU stage (d21_contact.py and d21_rebuild_masks.py; launcher: ../launch_d21.sh). No GPU is used.
#   sbatch --export=ALL,REPO=<pinned worktree> d21_contact.sbatch lists
#   sbatch --export=ALL,REPO=<pinned worktree> d21_contact.sbatch rebuild <lone|joint> <start> <count>
#   sbatch --export=ALL,REPO=<pinned worktree> d21_contact.sbatch read        (read, then sheet)
#   sbatch --export=ALL,REPO=<pinned worktree>,D21_OUT=<smoke folder> d21_contact.sbatch smoke   (lists, then 20 lone and 20 joint)
# Writes only under /datasets/mmolefe/poe_repair_min/paper1/paper1-d21-contact/ (or D21_OUT); the renders, scene files and masks are only read.
set -uo pipefail
STAGE=${1:?lists, rebuild or read}
: "${REPO:?REPO must name the pinned worktree}"
OUT=${D21_OUT:-/datasets/mmolefe/poe_repair_min/paper1/paper1-d21-contact}
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
BL=/datasets/mmolefe/poe_repair_min/loop-5/third_party/blender-2.78c/blender-2.78c-linux-glibc219-x86_64/blender
export CLEVR_GEN=/datasets/mmolefe/poe_repair_min/loop-5/third_party/clevr-dataset-gen/image_generation
export CUDA_VISIBLE_DEVICES=""
H=$REPO/2-classifier-guidance/scripts/paper1/investigation
[ -d "$OUT" ] || { echo "ABORT: $OUT not visible from $(hostname -s)"; exit 3; }
USE=$(df --output=pcent "$OUT" | tail -1 | tr -dc '0-9')
[ -n "$USE" ] && [ "$USE" -lt 90 ] || { echo "ABORT: $OUT is ${USE:-unknown}% full"; exit 3; }
[ -x "$PY" ] && [ -f "$H/d21_contact.py" ] || { echo "ABORT: python or script missing on $(hostname -s)"; exit 3; }
echo "[$(date -u +%H:%M:%S)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) stage=$* commit=$(git -C "$REPO" rev-parse --short HEAD)"
case "$STAGE" in
  lists) "$PY" "$H/d21_contact.py" lists --out "$OUT"; rc=$? ;;
  rebuild)
    LIST=${2:?lone or joint}; START=${3:?start}; COUNT=${4:?count}
    [ -x "$BL" ] && [ -f "$OUT/lists/$LIST.jsonl" ] || { echo "ABORT: blender or list missing"; exit 3; }
    "$BL" --background --python-exit-code 7 --threads "$(nproc)" --python "$H/d21_rebuild_masks.py" -- --list "$OUT/lists/$LIST.jsonl" \
      --start "$START" --count "$COUNT" --out "$OUT/rebuild" 2>&1 | grep --line-buffered -E 'D21REBUILD|Traceback|Error|error'
    rc=${PIPESTATUS[0]} ;;
  smoke)
    "$PY" "$H/d21_contact.py" lists --out "$OUT" || exit 1
    for L in lone joint; do
      "$BL" --background --python-exit-code 7 --threads "$(nproc)" --python "$H/d21_rebuild_masks.py" -- --list "$OUT/lists/$L.jsonl" \
        --start 0 --count 20 --out "$OUT/rebuild" 2>&1 | grep --line-buffered -E 'D21REBUILD|Traceback|Error|error'
      rc=${PIPESTATUS[0]}; [ "$rc" -eq 0 ] || break
    done ;;
  read) "$PY" "$H/d21_contact.py" read --out "$OUT" && "$PY" "$H/d21_contact.py" sheet --out "$OUT"; rc=$? ;;
  *) echo "ABORT: unknown stage $STAGE"; rc=2 ;;
esac
echo "[$(date -u +%H:%M:%S)] DONE stage=$* exit=$rc"
exit $rc
