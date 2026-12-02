#!/bin/bash
# Paper 1, P1-y on RunPod (relaunch.sh item p1y; supervisor page, 2026-12-02 02:20 UTC, speed-up (b)). The object-slots training
# (launch_p1y_slots.sh, run paper1-p1y-slots) moves from mscluster106's shared card to an RTX 4090, continuing from its resume.pt.
#
#   bash launch_p1y_slots_pod.sh pod     on the pod: resume training to 48,000 updates (the same train line as launch_p1y_slots.sh),
#                                        then sample the 384 tuning touching cases (128 per count) twice per step
#   bash launch_p1y_slots_pod.sh read    on the cluster, once the rows are copied back: one batch-partition job, the count read beside
#                                        the P1-u uniform run on the same cases (launch_p1y_slots.sh's read, unchanged)
#
# The trainer and sampler run from a worktree pinned at f1260395, the commit that wrote resume.pt: paper1_interaction.py, which
# paper1_slots.py imports, changed after it. W&B goes offline on the pod into the run folder (WANDB_DIR), under the same run id
# (552c5wfz, kept in resume.pt); relaunch.sh's watcher syncs it with --append once it is back.
set -uo pipefail
CODE=/home-mscluster/mmolefe/Playground/PhD/.worktrees/p1y-f1260395/2-classifier-guidance/scripts/paper1
P=/datasets/mmolefe/poe_repair_min/paper1
R=paper1-p1y-slots
F="--split $P/paper1-first-lone-red/split.json --set tuning --side touching --counts 1,2,3 --limit 128"

pod() {   # on the pod, co3 active, W&B offline (scripts/runpod/batch2_pod.sh run); every input at its cluster path
  local GPU; GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0)
  case "$GPU" in *"RTX 4090"*) ;; *) echo "ABORT: card is $GPU; this item runs on RTX 4090 only"; exit 4 ;; esac
  python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 4)" || { echo "ABORT: torch sees no CUDA"; exit 4; }
  [ -s $P/$R/resume.pt ] || [ -s $P/$R/train.json ] || { echo "ABORT: no $P/$R/resume.pt to continue from"; exit 3; }
  [ -s $CODE/paper1_slots.py ] || { echo "ABORT: no code at $CODE"; exit 3; }
  export TRAIN_MONITOR=1 HF_HUB_OFFLINE=1 WANDB_DIR=$P/$R
  cd $CODE || exit 3
  if [ -s $P/$R/train.json ]; then echo "$R already trained"; else
    echo "[$(date -u +%H:%M:%S)] RUN train $R, continuing from resume.pt"
    python -W ignore $CODE/paper1_slots.py train --run $R --positives $P/paper1-pack-joint4-touching/s1 --seed 0 --updates 48000 \
      --width 192 --gpu-hours-stop 36 || { echo "FAILED: training"; exit 1; }
  fi
  echo "[$(date -u +%H:%M:%S)] RUN sample $R/rows"
  python -W ignore $CODE/paper1_slots.py sample --run $R/rows --checkpoint $P/$R/interaction.pt --delta-applications 2 $F \
    || { echo "FAILED: sampling"; exit 1; }
  echo "[$(date -u +%H:%M:%S)] P1-y DONE"
}

read_job() {   # on the cluster: the count read beside paper1-p1u-schedule-uniform, as a batch-partition job
  local k n J
  for k in 1 2 3; do
    for d in $P/$R/rows $P/paper1-p1u-schedule-uniform/rows; do
      n=$(ls $d/count-$k 2>/dev/null | wc -l)
      [ "$n" -ge 128 ] || { echo "REFUSED: $d/count-$k holds $n of 128 pictures"; return 5; }
    done
  done
  J=$(env -u CUDA_VISIBLE_DEVICES REPO=$(cd $CODE/../../.. && pwd) sbatch --parsable --no-requeue --partition=batch \
      --exclude=mscluster171,mscluster121 --export=ALL,FREE_MIN_MIB=9000 --time=01:00:00 --job-name=$R-read $CODE/paper1_gpu.sbatch $R \
      paper1_count_read.py read --run $R/read --folders "$P/$R/rows,$P/paper1-p1u-schedule-uniform/rows" \
      --mean-empty $P/paper1-first-lone-red/mean-empty.pt $F) || { echo "sbatch failed"; return 1; }
  echo "[$(date -u +%FT%TZ)] $R: count read job $J (log $P/logs/$R-read-$J.log)"
}

case "${1:-}" in
  pod)  pod ;;
  read) read_job ;;
  *) echo "usage: launch_p1y_slots_pod.sh pod | read"; exit 2 ;;
esac
