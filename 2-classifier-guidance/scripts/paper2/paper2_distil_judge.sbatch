#!/bin/bash
#SBATCH --job-name=p2-distil-judge
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --time=01:00:00
#SBATCH --output=/datasets/mmolefe/poe_repair_min/paper2/logs/%x-%j.log
#
# Distilled judge stage 1, feature step: CLIP ViT-L/14 and DINOv2 embeddings of every page and numbered body box of
# the broadened distillation pool (2,020 pictures), for paper2_distil_judge.py curve. Submit from the cluster root:
#
#   sbatch --exclude=mscluster171 --export=ALL,FREE_MIN_MIB=9000 2-classifier-guidance/scripts/paper2/paper2_distil_judge.sbatch
set -uo pipefail
REPO=/home-mscluster/mmolefe/Playground/PhD/concept-composition
OUT=/datasets/mmolefe/poe_repair_min/paper2/paper2-distil-judge-stage1
cd "$REPO" || { echo "ABORT: no checkout at $REPO"; exit 7; }
echo "[$(date -u +%FT%TZ)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) commit=$(git rev-parse --short HEAD)"
bash 2-classifier-guidance/scripts/paper2/paper2_launch.sh paper2-distil-judge-stage1 co3 "${FREE_MIN_MIB:-9000}" \
  paper2_distil_judge.py features --out "$OUT" < /dev/null
