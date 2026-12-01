#!/bin/bash
# RunPod batch two (supervisor page, 2026-11-30 13:35 UTC), the Paper 1 work that runs on a pod. Started on the pod by
# scripts/runpod/batch2_pod.sh run, with the co3 environment active and W&B offline (the offline runs are copied back and synced
# from the cluster). Every input sits on the pod at its cluster path; every output goes under /datasets/mmolefe/poe_repair_min/.
#   bash batch2_pod_jobs.sh f <N>        P1-f: Method A, the candidate recipe, on the N-scene subset; then the 626 evaluation seeds
#                                        sampled with the correction applied twice per step (read on the cluster)
#   bash batch2_pod_jobs.sh t            P1-t: the centred-experts squares toy
#   bash batch2_pod_jobs.sh r            P1-r: count adapters on both experts, drawn, trained, picked and drawn on the evaluation seeds
#   bash batch2_pod_jobs.sh n            P1-n: the object-centre head, trained, then the evaluation seeds twice per step
#   bash batch2_pod_jobs.sh m            P1-m: the two count fine-tunes, each picked on tuning seeds, then the evaluation seeds
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
EVAL="--split $SPLIT --set evaluation --side touching --counts 1,2,3"
step() { echo "[$(date -u +%H:%M:%S)] $*"; "$@" || { echo "FAILED: $*"; exit 1; }; }
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0)
case "$GPU" in *"RTX 4090"*) ;; *) echo "ABORT: card is $GPU; batch two runs on RTX 4090 only"; exit 4 ;; esac
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 4)" || { echo "ABORT: torch sees no CUDA"; exit 4; }
I="python $HERE/paper1_interaction.py"
# the in-training evaluation every 1,000 updates (paper1_monitor.py), as the coordinator set for batch two
MON="--eval-every 1000 --eval-seeds 48 --eval-reference $P/paper1-methodA-joint4-w192-u48k/interaction.pt --eval-split $SPLIT"

f() {  # P1-f: one change from the candidate (width 192, seed 0, 48,000 updates asked): the joint scenes, a nested subset of N
  # PATIENCE (default 8000; 0 trains every update) and RUNSUFFIX (default none) are set by the relaunch script: the full-length
  # scaling-curve runs use PATIENCE=0 and RUNSUFFIX=-u48k, so they never overwrite the 11,750-update run of the same scenes
  local N=${1:?N} R=paper1-methodA-joint4-w192-n$1${RUNSUFFIX:-}
  export WANDB_DIR=$P/$R
  mkdir -p $P/$R
  [ -s $P/$R/train.json ] || step $I train --run $R --positives $P/paper1-pack-joint4-subsets/n$N --seed 0 --updates 48000 \
      --width 192 --patience ${PATIENCE-8000} --gpu-hours-stop 14 $MON
  step $I sample --run $R-twice/rows --checkpoint $P/$R/interaction.pt --delta-applications 2 $EVAL
  echo "[$(date -u +%H:%M:%S)] P1-f N=$N DONE"
}

t() {  # P1-t: the centred-experts toy (toy/centred_experts.py)
  export SQUARES_TOY_OUT=/datasets/mmolefe/poe_repair_min/toys/paper1 WANDB_DIR=/datasets/mmolefe/poe_repair_min/toys/paper1/centred
  mkdir -p $WANDB_DIR
  step python $HERE/toy/centred_experts.py
  echo "[$(date -u +%H:%M:%S)] P1-t DONE"
}

r() {  # P1-r: count adapters on the red and blue experts (paper1_count_adapter.py); the joint read runs on the cluster's CPU
  local A="python $HERE/paper1_count_adapter.py"
  # the setting that learned in the short checks (2026-11-30, check.jsonl in the -diag- runs): rank 16, rate 3e-3, the experts'
  # own noise draw kept to sigma >= 0.189, drawings only (rank 4 at 1e-4, and 1e-3, barely moved; 1e-2 destroyed the pictures)
  local RTRAIN="--rank 16 --lr 3e-3 --sigma-draw lognormal --real-share 0"
  for c in red blue; do
    export WANDB_DIR=$P/paper1-count-adapter-$c
    mkdir -p $WANDB_DIR
    [ -s $P/paper1-count-adapter-$c/draw/x0-count-3.pt ] || step $A draw --colour $c
    [ -s $P/paper1-count-adapter-$c/keep.json ] || step $A filter --colour $c
    [ -s $P/paper1-count-adapter-$c/train.json ] || step $A train --colour $c $RTRAIN
    [ -s $P/paper1-count-adapter-$c/pick.json ] || step $A pick --colour $c
    step $A read --colour $c
  done
  echo "[$(date -u +%H:%M:%S)] P1-r DONE"
}

n() {  # P1-n: the candidate's training line with one change, the object-centre head (--centre-weight 10, maps from the renders)
  local R=paper1-methodA-joint4-w192-u48k-centre
  export WANDB_DIR=$P/$R
  mkdir -p $P/$R
  [ -s $P/$R/train.json ] || step $I train --run $R --positives $P/paper1-pack-joint4-touching/s1 --seed 0 --updates 48000 \
      --width 192 --centre-weight 10 --patience 8000 --gpu-hours-stop 14 $MON
  step $I sample --run $R-twice/rows --checkpoint $P/$R/interaction.pt --delta-applications 2 $EVAL
  echo "[$(date -u +%H:%M:%S)] P1-n DONE"
}

m() {  # P1-m: preference fine-tune (dpo) and fine-tune on count-right pictures (winners), each from the candidate
  local C=$P/paper1-methodA-joint4-w192-u48k/interaction.pt D=$P/paper1-count-pref-draws Q="python $HERE/paper1_count_preference.py"
  local TUNE_SEL="--split $SPLIT --side touching --counts 1,2,3 --set tuning" CR="python $HERE/paper1_count_read.py"
  [ -s $D/count-3/741023.png ] || step $I sample --run paper1-count-pref-draws --checkpoint $C --delta-applications 2 \
      --seeds 740000-741023 --counts 1,2,3
  [ -s $D/labels.json ] || step $Q label --draws $D
  for v in dpo winners; do
    local R=paper1-count-pref-$v
    export WANDB_DIR=$P/$R
    mkdir -p $P/$R
    [ -s $P/$R/train.json ] || step $Q train --variant $v --draws $D --run $R
    local F=""
    for u in 500 1000 1500 2000; do
      local U=$(printf u%06d $u)
      [ -s $P/$R/tune/$U/count-3/010255.png ] || step $I sample --run $R/tune/$U --checkpoint $P/$R/ckpt-$(printf %06d $u).pt \
          --delta-applications 2 $TUNE_SEL
      F="$F${F:+,}$P/$R/tune/$U"
    done
    step $CR read --run $R/tune --folders $F --mean-empty $P/paper1-first-lone-red/mean-empty.pt $TUNE_SEL
    step $CR pick --run $R --count-read $P/$R/tune/count-read.json --train-run $P/$R
    step $I sample --run $R-twice/rows --checkpoint $P/$R/picked.pt --delta-applications 2 $EVAL
  done
  echo "[$(date -u +%H:%M:%S)] P1-m DONE"
}

case "${1:?f|t|r|n|m}" in
  n) n ;;
  m) m ;;
  f) f "${2:?N}" ;;
  t) t ;;
  r) r ;;
  *) echo "unknown job $1"; exit 2 ;;
esac
