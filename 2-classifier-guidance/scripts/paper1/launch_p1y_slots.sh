#!/bin/bash
# Paper 1, P1-y: one slot per asked object inside the correction (paper1_slots.py; supervisor page 2026-12-01 13:15 UTC, row P1-y).
# Training copies the candidate's line (paper1-methodA-joint4-w192-u48k: seed 0, width 192, 48,000 updates, the same pack) with the
# slot block and slot term as the one change. Then the correction twice per step on the 384 tuning touching cases (128 per count)
# and the count read beside Method A twice per step on the same cases (the P1-u uniform run's rows).
# Bar (written before any result): counts right +20 or more with contact down by at most 10 against paper1-p1u-schedule-uniform;
# a rise of 10 to 19 is inconclusive, under 10 a null. The 626 evaluation cases are not read here.
#
# Where it runs: inside the held biggpu job 98040 on mscluster106 (two Quadro RTX 8000, 49 GB each), on the card with more free
# memory, started from the login node so the process belongs to the job, not to an ssh session:
#   nohup setsid srun --jobid=98040 --overlap --ntasks=1 bash \
#     /home-mscluster/mmolefe/Playground/PhD/concept-composition/2-classifier-guidance/scripts/paper1/launch_p1y_slots.sh \
#     > /datasets/mmolefe/poe_repair_min/paper1/logs/paper1-p1y-slots.log 2>&1 < /dev/null &
# The cost stop is 36 GPU-hours: the first start measured 2.30 s per update on a card shared with another training (30.7 projected).
# It runs the committed code in the cluster checkout. Resuming: the trainer writes resume.pt every 1,000 updates; after a failure,
# start this script again the same way and training continues from resume.pt (interaction.pt from before stays).
set -uo pipefail
REPO=/home-mscluster/mmolefe/Playground/PhD/concept-composition
P=/datasets/mmolefe/poe_repair_min/paper1
CODE=$REPO/2-classifier-guidance/scripts/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
R=paper1-p1y-slots
F="--split $P/paper1-first-lone-red/split.json --set tuning --side touching --counts 1,2,3 --limit 128"

USE=$(df --output=pcent "$P" | tail -1 | tr -dc '0-9')
[ -n "$USE" ] && [ "$USE" -lt 90 ] || { echo "ABORT: $P is ${USE:-unknown}% full"; exit 3; }
CARD=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$CARD")
[ "$FREE" -ge 20000 ] || { echo "ABORT: best card $CARD has $FREE MiB free, training needs about 20,000"; exit 4; }
export CUDA_VISIBLE_DEVICES=$CARD HF_HUB_OFFLINE=1 TRAIN_MONITOR=1
cd "$REPO" || exit 3
echo "[$(date -u +%H:%M:%S)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) card=$CARD free=${FREE}MiB commit=$(git rev-parse --short HEAD) run=$R"

step() { echo "[$(date -u +%H:%M:%S)] RUN $*"; "$PY" -W ignore "$@"; rc=$?; echo "[$(date -u +%H:%M:%S)] EXIT $rc $2"; [ $rc -eq 0 ] || exit $rc; }

step "$CODE/paper1_slots.py" train --run $R --positives $P/paper1-pack-joint4-touching/s1 --seed 0 --updates 48000 --width 192 \
  --gpu-hours-stop 36
step "$CODE/paper1_slots.py" sample --run $R/rows --checkpoint $P/$R/interaction.pt --delta-applications 2 $F
# the reference rows must be complete before they are read beside this run's
for k in 1 2 3; do
  n=$(ls $P/paper1-p1u-schedule-uniform/rows/count-$k 2>/dev/null | wc -l)
  [ "$n" -ge 128 ] || { echo "ABORT: paper1-p1u-schedule-uniform/rows/count-$k holds $n of 128 pictures"; exit 5; }
done
step "$CODE/paper1_count_read.py" read --run $R/read --folders "$P/$R/rows,$P/paper1-p1u-schedule-uniform/rows" \
  --mean-empty $P/paper1-first-lone-red/mean-empty.pt $F
echo "[$(date -u +%H:%M:%S)] DONE run=$R"
