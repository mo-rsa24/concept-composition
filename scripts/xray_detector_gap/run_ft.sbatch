#!/bin/bash
#SBATCH --job-name=xray-detector-ft
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=20:00:00
#SBATCH --exclude=mscluster171
#SBATCH --output=/datasets/mmolefe/poe_repair_min/xray-paper1/logs/%x-%j.log
#
# Fine-tunes two nodule detectors end to end (CheXpert- and MIMIC-started) on NIH official-train patients, then runs the unchanged gap test.
# Submit from the cluster repo root:
#   sbatch --export=ALL,FREE_MIN_MIB=9000 scripts/xray_detector_gap/run_ft.sbatch [smoke]
# "smoke" trains the CheXpert-started detector for one epoch on a few hundred films to measure memory and speed.
set -uo pipefail
REPO=${REPO:-/home-mscluster/mmolefe/Playground/PhD/concept-composition}
ROOT=/datasets/mmolefe/poe_repair_min/xray-paper1
MODE=${1:-full}
OUT=$ROOT/detector-ft
[ "$MODE" = smoke ] && OUT=$ROOT/detector-ft-smoke
FREE_MIN_MIB=${FREE_MIN_MIB:-9000}
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python

[ -d /datasets/mmolefe ] || { echo "ABORT: /datasets/mmolefe not visible from $(hostname -s)"; exit 3; }
for _ in 1 2 3 4 5 6; do mkdir -p "$OUT" 2>/dev/null; [ -d "$OUT" ] && break; sleep 5; done
[ -d "$OUT" ] || { echo "ABORT: could not create $OUT"; exit 3; }
USE=$(df --output=pcent "$OUT" | tail -1 | tr -dc '0-9')
[ -n "$USE" ] && [ "$USE" -lt 90 ] || { echo "ABORT: $OUT is ${USE:-unknown}% full"; exit 3; }
[ -x "$PY" ] || { echo "ABORT: python $PY missing"; exit 3; }
[ -d /datasets/mmolefe/data/nih/images ] || { echo "ABORT: NIH images not visible from $(hostname -s)"; exit 3; }
read -r USED FREE UTIL TOTAL < <(nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu,memory.total --format=csv,noheader,nounits -i 0 2>/dev/null | tr -d ',')
case "$USED" in ''|*[!0-9]*) echo "ABORT: no GPU visible, reading '$USED'"; exit 4;; esac
case "$UTIL" in ''|*[!0-9]*) echo "ABORT: gpu faulted, utilisation '$UTIL'"; exit 4;; esac
echo "gpu: used ${USED} MiB, free ${FREE} MiB, needs ${FREE_MIN_MIB}"
[ "$FREE" -ge "$FREE_MIN_MIB" ] || { echo "ABORT: ${FREE} MiB free, need ${FREE_MIN_MIB}"; exit 4; }
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
"$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 6)" || { echo "ABORT: CUDA probe failed"; exit 6; }
cd "$REPO" || exit 3
echo "[$(date -u +%H:%M:%S)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0) disk=${USE}% commit=$(git rev-parse --short HEAD) mode=$MODE"

if [ "$MODE" = smoke ]; then
  "$PY" scripts/xray_detector_gap/finetune.py --model chex --out "$OUT/chex" --limit 80 --epochs 1 --workers 5; rc=$?
else
  "$PY" scripts/xray_detector_gap/finetune.py --model chex --out "$OUT/chex" \
  && "$PY" scripts/xray_detector_gap/finetune.py --model mimic --out "$OUT/mimic" \
  && "$PY" scripts/xray_detector_gap/score_ft.py --root "$OUT"; rc=$?
fi
echo "[$(date -u +%H:%M:%S)] DONE exit=$rc out=$OUT"
exit $rc
