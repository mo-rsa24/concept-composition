#!/bin/bash
#SBATCH --job-name=p2-vqascore
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --time=02:00:00
#SBATCH --output=/datasets/mmolefe/poe_repair_min/paper2/logs/%x-%j.log
#
# VQAScore and the atomic questions (paper2_vqascore.py, CLIP-FlanT5-XL) on one bigbatch RTX 3090: the 192 choosing
# pictures, the 240 test pictures, then the gradient check. Scoring resumes from its JSON lines, so a resubmitted job
# picks up where the last stopped. Submit from the cluster repo root with the exclude list read fresh:
#
#   sbatch --exclude=$(cat 2-classifier-guidance/scripts/paper1/bigbatch-exclude.txt),mscluster110 \
#       2-classifier-guidance/scripts/paper2/paper2_vqascore.sbatch
#
# The lists (choosing.csv, test.csv) are written first, without a card: python3 paper2_vqascore.py lists --out <dir>.
# paper2_launch.sh runs the guards (disk, python, the card, the CUDA probe, HF offline).
set -uo pipefail
REPO=/home-mscluster/mmolefe/Playground/PhD/concept-composition
V=/datasets/mmolefe/poe_repair_min/paper2/paper2-vqascore
cd "$REPO" || { echo "ABORT: no checkout at $REPO"; exit 7; }
for f in choosing test; do [ -s "$V/$f.csv" ] || { echo "ABORT: no list $V/$f.csv"; exit 7; }; done
echo "[$(date -u +%FT%TZ)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) commit=$(git rev-parse --short HEAD)"
L=2-classifier-guidance/scripts/paper2/paper2_launch.sh
bash $L paper2-vqascore co3 14000 paper2_vqascore.py score --list "$V/choosing.csv" --out "$V/scores-choosing.jsonl" \
  < /dev/null || exit $?
bash $L paper2-vqascore co3 14000 paper2_vqascore.py score --list "$V/test.csv" --out "$V/scores-test.jsonl" \
  < /dev/null || exit $?
bash $L paper2-vqascore co3 14000 paper2_vqascore.py grad --list "$V/test.csv" --out "$V/grad.json" < /dev/null
