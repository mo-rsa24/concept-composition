#!/bin/bash
#SBATCH --job-name=p2-distil-curve
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --time=02:00:00
#SBATCH --output=/datasets/mmolefe/poe_repair_min/paper2/logs/%x-%j.log
#
# Distilled judge stage 1, learning curve (CPU only): reads features.pt from paper2_distil_judge.sbatch and the stage-1
# reviewer calls, writes report.json. Submit from the cluster root:
#
#   sbatch --exclude=mscluster171 2-classifier-guidance/scripts/paper2/paper2_distil_judge_curve.sbatch
set -uo pipefail
REPO=/home-mscluster/mmolefe/Playground/PhD/concept-composition
OUT=/datasets/mmolefe/poe_repair_min/paper2/paper2-distil-judge-stage1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
cd "$REPO" || { echo "ABORT: no checkout at $REPO"; exit 7; }
[ -x "$PY" ] || { echo "ABORT: no co3 python at $PY"; exit 5; }
[ -s "$OUT/features.pt" ] || { echo "ABORT: no $OUT/features.pt"; exit 7; }
echo "[$(date -u +%FT%TZ)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) cpus=$(nproc) commit=$(git rev-parse --short HEAD)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
"$PY" 2-classifier-guidance/scripts/paper2/paper2_distil_judge.py curve --features "$OUT/features.pt" \
  --labels 2-classifier-guidance/data/paper2/distil-labels/stage1-calls.csv --out "$OUT" --repeats ${REPEATS:-6} --workers $(nproc)
echo "[$(date -u +%FT%TZ)] done exit=$?"
