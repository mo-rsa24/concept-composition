#!/bin/bash
#SBATCH --job-name=p2-identity-lock
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --time=05:00:00
#SBATCH --output=/datasets/mmolefe/poe_repair_min/paper2/logs/%x-%j.log
#
# When identity locks during CO3 sampling: one part of the pair list through paper2_identity_lock.py draw on one
# bigbatch RTX 3090 (CO3 alone, no adapter attached; the reference trajectory, then two fresh-noise branches from each
# branch step). A pair and seed whose draw.json exists is skipped, so a resubmitted part resumes. Submit from the
# cluster repo root with the exclude list read fresh:
#
#   sbatch --exclude=$(cat 2-classifier-guidance/scripts/paper1/bigbatch-exclude.txt),mscluster110 \
#       2-classifier-guidance/scripts/paper2/paper2_identity_lock.sbatch <pairs part file>
#
# paper2_launch.sh runs the guards (disk, python, the card, the CUDA probe, HF offline, CO3's path).
set -uo pipefail
PART=${1:?pairs part file}
REPO=/home-mscluster/mmolefe/Playground/PhD/concept-composition
cd "$REPO" || { echo "ABORT: no checkout at $REPO"; exit 7; }
[ -s "$PART" ] || { echo "ABORT: no pairs file $PART"; exit 7; }
echo "[$(date -u +%FT%TZ)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) commit=$(git rev-parse --short HEAD) part=$PART"
bash 2-classifier-guidance/scripts/paper2/paper2_launch.sh "paper2-identity-lock" co3 16000 paper2_identity_lock.py \
    draw --pairs-file "$PART" --seeds 13001 13002 --steps 0 5 10 15 20 30 40 --branches 2 \
    --out /datasets/mmolefe/poe_repair_min/paper2/paper2-identity-lock/draw < /dev/null
