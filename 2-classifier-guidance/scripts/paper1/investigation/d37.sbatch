#!/bin/bash
#SBATCH --job-name=paper1-d37
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output=/datasets/mmolefe/poe_repair_min/paper1/logs/%x-%j.log
# Paper 1, D37, one CPU stage (d37_colour_counts.py and d37_recolour_render.py; launcher: ../launch_d37.sh). No GPU is used.
#   sbatch --export=ALL,REPO=<pinned worktree> d37.sbatch step1              (list, render scene 0's four versions, check it)
#   sbatch --export=ALL,REPO=<pinned worktree> d37.sbatch render <start> <count>
#   sbatch --export=ALL,REPO=<pinned worktree> d37.sbatch check <start:end> <name>
#   sbatch --export=ALL,REPO=<pinned worktree> d37.sbatch sheet
# Writes only under /datasets/mmolefe/poe_repair_min/paper1/paper1-d37-renders/ (and paper1-d37-reads/ for the sheet); the saved
# renders, scene files and masks are only read.
set -uo pipefail
STAGE=${1:?step1, render, check or sheet}
: "${REPO:?REPO must name the pinned worktree}"
P=/datasets/mmolefe/poe_repair_min/paper1
R=paper1-d37-renders
OUT=$P/$R
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
BL=/datasets/mmolefe/poe_repair_min/loop-5/third_party/blender-2.78c/blender-2.78c-linux-glibc219-x86_64/blender
export CLEVR_GEN=/datasets/mmolefe/poe_repair_min/loop-5/third_party/clevr-dataset-gen/image_generation
export CUDA_VISIBLE_DEVICES=""
H=$REPO/2-classifier-guidance/scripts/paper1/investigation
[ -d "$OUT" ] || { echo "ABORT: $OUT not visible from $(hostname -s)"; exit 3; }
USE=$(df --output=pcent "$OUT" | tail -1 | tr -dc '0-9')
[ -n "$USE" ] && [ "$USE" -lt 90 ] || { echo "ABORT: $OUT is ${USE:-unknown}% full"; exit 3; }
[ -x "$PY" ] && [ -f "$H/d37_colour_counts.py" ] && [ -f "$H/d37_recolour_render.py" ] || { echo "ABORT: python or script missing on $(hostname -s)"; exit 3; }
echo "[$(date -u +%H:%M:%S)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) threads=$(nproc) disk=${USE}% stage=$* commit=$(git -C "$REPO" rev-parse --short HEAD)"
render() {
  [ -x "$BL" ] && [ -f "$OUT/lists/scenes.jsonl" ] || { echo "ABORT: blender or list missing"; return 3; }
  "$BL" --background --python-exit-code 7 --threads "$(nproc)" --python "$H/d37_recolour_render.py" -- --list "$OUT/lists/scenes.jsonl" \
    --start "$1" --count "$2" --out "$OUT/renders" 2>&1 | grep --line-buffered -E 'D37RENDER|Traceback|Error|error|refusing|expected'
  return "${PIPESTATUS[0]}"
}
case "$STAGE" in
  step1)
    if [ ! -f "$OUT/lists/scenes.jsonl" ]; then "$PY" "$H/d37_colour_counts.py" lists --run $R || exit 1; fi
    render 0 1 && "$PY" "$H/d37_colour_counts.py" check --run $R --scenes 0:1 --name step1; rc=$? ;;
  render) render "${2:?start}" "${3:?count}"; rc=$? ;;
  check) "$PY" "$H/d37_colour_counts.py" check --run $R --scenes "${2:?start:end}" --name "${3:?name}"; rc=$? ;;
  sheet) "$PY" "$H/d37_colour_counts.py" sheet --run paper1-d37-reads --renders $R; rc=$? ;;
  *) echo "ABORT: unknown stage $STAGE"; rc=2 ;;
esac
echo "[$(date -u +%H:%M:%S)] DONE stage=$* exit=$rc"
exit $rc
