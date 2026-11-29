#!/bin/bash
#SBATCH --job-name=p2-pref-pilot
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --time=06:00:00
#SBATCH --output=/datasets/mmolefe/poe_repair_min/paper2/logs/%x-%j.log
#
# The preference route's pilot comparisons (supervisor page, 2026-11-29 17:55 UTC entry): one part of the pair list
# through paper2_identity_lock.py draw on one bigbatch RTX 3090. CO3 alone (no adapter attached) runs each pair and seed
# once, then two fresh-noise branches from step 6 finish the picture, each saved with its finished latent
# (--save-latents). A pair and seed whose draw.json exists is skipped, so a resubmitted part resumes. Submit from the
# cluster repo root with the exclude list read fresh:
#
#   sbatch --exclude=$(cat 2-classifier-guidance/scripts/paper1/bigbatch-exclude.txt),mscluster110 \
#       2-classifier-guidance/scripts/paper2/paper2_preference_pilot.sbatch <pairs part file> <seed> [<seed> ...]
#
# paper2_launch.sh runs the guards (disk, python, the card, the CUDA probe, HF offline, CO3's path).
set -uo pipefail
PART=${1:?pairs part file}; shift
[ $# -ge 1 ] || { echo "ABORT: no seeds"; exit 2; }
REPO=/home-mscluster/mmolefe/Playground/PhD/concept-composition
cd "$REPO" || { echo "ABORT: no checkout at $REPO"; exit 7; }
[ -s "$PART" ] || { echo "ABORT: no pairs file $PART"; exit 7; }
echo "[$(date -u +%FT%TZ)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) commit=$(git rev-parse --short HEAD) part=$PART seeds=$*"
bash 2-classifier-guidance/scripts/paper2/paper2_launch.sh "paper2-preference-pilot" co3 16000 paper2_identity_lock.py \
    draw --pairs-file "$PART" --seeds "$@" --steps 6 --branches 2 --save-latents \
    --out /datasets/mmolefe/poe_repair_min/paper2/paper2-preference-pilot/draw < /dev/null
