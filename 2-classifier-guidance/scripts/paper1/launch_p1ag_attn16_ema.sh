#!/bin/bash
# Paper 1, P1-ag: self-attention with weight averaging, three times longer (supervisor page, 2026-12-02 02:20 UTC, speed-up (a)).
# Training line: P1-k's (paper1-methodA-joint4-w192-u48k-attn16, job 97753: seed 0, width 192, the 7,274-scene pack, --attention16)
# with P1-l's averaging and length (paper1-methodA-joint4-w192-u144k-ema, job 97816: --updates 144000 --ema-decay 0.999
# --save-every 12000). Monitor every 1,000 updates on 48 tuning touching seeds per count. Cost stop 60 GPU-hours (the held node's
# hours cost nothing). Then the 626 evaluation touching cases twice per step and the count read, as one batch-partition job.
#
#   bash launch_p1ag_attn16_ema.sh wait    inside held job 98040 on mscluster106: every 300 s, check that the 3,000-scene scaling
#                                          training (paper1-methodA-joint4-w192-n3000-u48k) has exited and card 1 has at least 16 GB
#                                          free; then train on card 1; when training exits 0, submit the evaluation job (eval)
#   bash launch_p1ag_attn16_ema.sh eval    submit the evaluation job alone (once interaction.pt and train.json exist)
#
# Started from the login node, so the process belongs to the job rather than to an ssh session:
#   nohup setsid srun --jobid=98040 --overlap --ntasks=1 bash <this file> wait \
#     > /datasets/mmolefe/poe_repair_min/paper1/logs/paper1-p1ag-attn16-ema-u144k.log 2>&1 < /dev/null &
#
# No resume: paper1_interaction.py train cannot continue a stopped training. What a stop keeps: interaction.pt (the averaged
# weights at the lowest validation loss so far, rewritten as training goes) and ckpt-<update>.pt every 12,000 updates.
# The hold job 98040 ends 2026-12-04 12:46 UTC; at about 1.3 s an update on this card, training takes about 53 hours.
# Code runs from the directory this file sits in (a worktree pinned at the commit that added it).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
SPLIT=$P/paper1-first-lone-red/split.json
R=paper1-p1ag-attn16-ema-u144k
N3000=paper1-methodA-joint4-w192-n3000-u48k
CARD=1
FREE_NEED=16384          # MiB free on card 1 before training starts; a width-192 training uses about 10 to 14 GB
GROUP="count fixes"
TITLE="Self-attention with weight averaging, three times longer (144,000 updates)"
NOTES="P1-ag: the self-attention correction (P1-k: a 16 by 16 self-attention block, width 192, the 7,274-scene pack, seed 0) trained with the averaging-only run's settings (P1-l): weights averaged at decay 0.999, 144,000 updates (three times the candidate's 48,000), averaged weights saved every 12,000 updates. Read afterwards on the 626 evaluation touching cases, twice per step."

eval_job() {   # the 626 evaluation touching cases twice per step, then the count read beside P1-k and the candidate (twice per step)
  [ -s $P/$R/interaction.pt ] && [ -s $P/$R/train.json ] || { echo "REFUSED: $P/$R has no finished training (interaction.pt and train.json)"; return 3; }
  local S="--split $SPLIT --set evaluation --side touching --counts 1,2,3" J
  J=$(env -u CUDA_VISIBLE_DEVICES -u TRAIN_MONITOR -u WANDB_DIR $(env | sed -n 's/^\(SLURM_[A-Z_0-9]*\)=.*/-u \1/p') REPO=$WT \
    sbatch --parsable --no-requeue --partition=batch --exclude=mscluster171,mscluster121 --export=ALL,FREE_MIN_MIB=9000 \
      --time=03:00:00 --job-name=$R-eval $HERE/paper1_gpu.sbatch $R \
      paper1_interaction.py sample --run $R/rows --checkpoint $P/$R/interaction.pt --delta-applications 2 $S \
      + paper1_count_read.py read --run $R/read \
        --folders $P/$R/rows,$P/paper1-methodA-joint4-w192-u48k-attn16/rows,$P/paper1-methodA-joint4-w192-u48k-twice/rows \
        --mean-empty $P/paper1-first-lone-red/mean-empty.pt $S) || { echo "sbatch failed"; return 1; }
  echo "[$(date -u +%FT%TZ)] $R: evaluation job $J (log $P/logs/$R-eval-$J.log)"
}

wait_and_train() {
  [ -s $P/$R/train.json ] && { echo "$R already trained; submitting the evaluation"; eval_job; return; }
  [ -e $P/$R/interaction.pt ] && { echo "ABORT: $P/$R holds interaction.pt but no train.json (a stopped training); not overwriting it"; return 3; }
  echo "[$(date -u +%H:%M:%S)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) code=$(git -C $WT rev-parse --short HEAD) run=$R; waiting for $N3000 to exit and card $CARD to have $FREE_NEED MiB free"
  local free running
  while true; do
    running=$(pgrep -fc "paper1_interaction.py train --run $N3000 " || true)
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $CARD 2>/dev/null | tr -dc '0-9')
    echo "[$(date -u +%H:%M:%S)] $N3000 training processes: ${running:-0}; card $CARD free ${free:-unknown} MiB"
    [ "${running:-0}" = 0 ] && [ -n "$free" ] && [ "$free" -ge $FREE_NEED ] && break
    sleep 300
  done
  USE=$(df --output=pcent "$P" | tail -1 | tr -dc '0-9')
  [ -n "$USE" ] && [ "$USE" -lt 90 ] || { echo "ABORT: $P is ${USE:-unknown}% full"; return 3; }
  mkdir -p $P/$R
  export CUDA_VISIBLE_DEVICES=$CARD HF_HUB_OFFLINE=1 TRAIN_MONITOR=1 WANDB_DIR=$P/$R
  cd $HERE || return 3
  echo "[$(date -u +%H:%M:%S)] RUN train on card $CARD"
  $PY -W ignore paper1_interaction.py train --run $R --positives $P/paper1-pack-joint4-touching/s1 --seed 0 --updates 144000 \
    --width 192 --gpu-hours-stop 60 --attention16 --ema-decay 0.999 --save-every 12000 \
    --eval-every 1000 --eval-seeds 48 --eval-reference $P/paper1-methodA-joint4-w192-u48k/interaction.pt --eval-split $SPLIT \
    --wandb-title "$TITLE" --wandb-notes "$NOTES" --wandb-tags "P1-ag,paper1" --wandb-group "$GROUP"
  rc=$?
  echo "[$(date -u +%H:%M:%S)] EXIT $rc train"
  [ $rc -eq 0 ] || return $rc
  eval_job
}

case "${1:-}" in
  wait) wait_and_train ;;
  eval) eval_job ;;
  *) echo "usage: launch_p1ag_attn16_ema.sh wait | eval"; exit 2 ;;
esac
