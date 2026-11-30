#!/bin/bash
#SBATCH --job-name=paper1-render-until
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --time=14:00:00
#SBATCH --no-requeue
#SBATCH --output=/datasets/mmolefe/poe_repair_min/paper1/logs/%x-%j.log
#
# Paper 1, queue item P1-s: render joint scenes with fixed counts (r red, b blue) in chunks until the set holds a target number of
# touching scenes. Each chunk is one paper1_render.sbatch render command (its checks run before every chunk); after each chunk
# paper1_mixed_pack.py touching counts the touching scenes rendered so far (the pack's own rule). Scene i is seeded with
# <seed base> + i, so a restarted job resumes where the last one stopped (the renderer skips finished indices).
# Submit from the cluster repo root, with the whole exclude list on the sbatch line:
#
#   sbatch --job-name=<run> --exclude=$(cat 2-classifier-guidance/scripts/paper1/bigbatch-exclude.txt) \
#       2-classifier-guidance/scripts/paper1/paper1_render_until.sbatch <run> <set> <red> <blue> <seed base> <touching target> <chunk> <max renders>
set -uo pipefail
RUN=${1:?run}; SET=${2:?set}; NRED=${3:?red}; NBLUE=${4:?blue}; BASE=${5:?seed base}; TARGET=${6:?touching target}
CHUNK=${7:?chunk}; MAX=${8:?max renders}
REPO=${REPO:-/home-mscluster/mmolefe/Playground/PhD/concept-composition}
S=$REPO/2-classifier-guidance/scripts/paper1
ROOT=/datasets/mmolefe/poe_repair_min/paper1
case "$(hostname -s)" in
  mscluster11[0-2]) PY=/home-mscluster/mmolefe/miniforge3/envs/co3_bw/bin/python ;;
  *)                PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python ;;
esac
[ -x "$PY" ] || { echo "ABORT: python $PY missing on $(hostname -s)"; exit 3; }
[ -d "$ROOT" ] || { echo "ABORT: $ROOT not visible from $(hostname -s)"; exit 3; }
echo "[$(date -u +%H:%M:%S)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) run=$RUN set=$SET red=$NRED blue=$NBLUE base=$BASE target=$TARGET chunk=$CHUNK max=$MAX"
start=0
while :; do
  read -r RENDERED TOUCHING < <("$PY" "$S/paper1_mixed_pack.py" touching --renders "$ROOT/$RUN/renders/$SET" | tail -1)
  case "$RENDERED$TOUCHING" in ''|*[!0-9]*) echo "ABORT: touching count unreadable: '$RENDERED' '$TOUCHING'"; exit 5;; esac
  echo "[$(date -u +%H:%M:%S)] P1RENDERUNTIL rendered=$RENDERED touching=$TOUCHING target=$TARGET"
  [ "$TOUCHING" -ge "$TARGET" ] && { echo "[$(date -u +%H:%M:%S)] TARGET REACHED"; exit 0; }
  start=$RENDERED
  [ "$start" -ge "$MAX" ] && { echo "[$(date -u +%H:%M:%S)] STOPPED: $MAX renders without reaching $TARGET touching"; exit 9; }
  n=$CHUNK; [ $((start + n)) -gt "$MAX" ] && n=$((MAX - start))
  bash "$S/paper1_render.sbatch" "$RUN" render "$SET" "$NRED" "$NBLUE" "$BASE" "$start" "$n" || { rc=$?; echo "STOPPED: render exit $rc"; exit "$rc"; }
done
