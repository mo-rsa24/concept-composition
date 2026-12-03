#!/bin/bash
#SBATCH --job-name=paper1-p1bb-expert
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --time=22:00:00
#SBATCH --no-requeue
#SBATCH --output=/datasets/mmolefe/poe_repair_min/paper1/logs/%x-%j.log
#
# Paper 1, stage 1 of the staged big run (P1-bb, supervisor page 2026-12-03 06:17 UTC): one bigger expert. The red, blue or
# empty-scene EDM2 expert at the next size up, edm2-img64-s (192 channels) in place of edm2-img64-xs (128), on exactly the data and
# settings the current experts were trained with:
#   red, blue   loop-6/m10/data/r-full.zip and b-full.zip (15,000 lone renders each, 5,000 per count, labels 0 to 2 for counts 1 to 3),
#               count labels on (--cond=True), as method_search/m10_pod/run_ladder.sh trained r-full and b-full on a RunPod RTX 4090
#   empty       loop-6/m7/full/data/empty.zip (5,000 empty-scene renders), no labels (--cond=False), as m7_train.sbatch trained it
#               (job 94084, mscluster110)
#   all three   2,000,896 images seen, batch 256, seed 20261124, the preset's learning rate with its ramp scaled to the run's length
#               (method_search/edm2_scaled_ramp.py), the final 0.050 and 0.100 averaged snapshots. The preset's own learning rate
#               changes with size (0.0100 for s against 0.0120 for xs); nothing else differs from the current experts' recipe.
#
# Resumable. EDM2 itself resumes from the newest training-state-<kimg>.pt in the output folder (training_loop.py, load_latest), with
# the data order continued from the image count. This script saves that state every CHECKPOINT images, and stops cleanly at the
# first status tick past STOP_AFTER seconds (edm2_scaled_ramp.py's M10_STOP_AFTER_SECONDS), saving the state, so a 22-hour limit or
# the end of a held node loses at most one status interval of work. A node loss loses at most CHECKPOINT images.
#
# Two ways to run it:
#   sbatch --exclude=$(cat .../bigbatch-exclude.txt) [--dependency=...] [--begin=...] --export=ALL,REPO=<worktree>,MUST_FINISH=0|1 \
#       p1bb_expert.sbatch <red|blue|empty>
#   CARD=<0|1> STOP_AFTER=<seconds> REPO=<worktree> bash p1bb_expert.sbatch <red|blue|empty>     (inside held job 98040, by srun)
#
# MUST_FINISH=1 (a continuation job): exit 1 if the final snapshot is still missing when training returns, so a job depending on
# it with afterok does not start on a half-trained expert. MUST_FINISH=0 (a first part that may be cut short): exit 0 after a clean
# stop. RELEASE_JOB=<job id>: when training returns (finished or not), set that pending job's start time to now, so a continuation
# job held back with --begin starts at once instead of waiting for its begin time.
#
# Another process training into the same folder is detected by OUT/heartbeat (rewritten every 60 s while training): while it is
# younger than 10 minutes this script waits rather than training beside it.
set -uo pipefail
WHICH=${1:?red, blue or empty}
REPO=${REPO:-/home-mscluster/mmolefe/Playground/PhD/concept-composition}
CARD=${CARD:-0}
STOP_AFTER=${STOP_AFTER:-75600}          # 21 hours: a clean stop before the 22-hour bigbatch limit
MUST_FINISH=${MUST_FINISH:-0}
RELEASE_JOB=${RELEASE_JOB:-}
P=/datasets/mmolefe/poe_repair_min/paper1
L6=/datasets/mmolefe/poe_repair_min/loop-6
E=/home-mscluster/mmolefe/Playground/PhD/projective-composition/reference/edm2
RAMP=$REPO/2-classifier-guidance/scripts/method_search/edm2_scaled_ramp.py
LOGW=$REPO/2-classifier-guidance/scripts/method_search/edm2_log_wandb.py
PRESET=edm2-img64-s
NIMG=2000896                              # the current experts' length (EDM2 log.txt of r-full, b-full and empty)
BATCH=256
STATUS=50176                              # 196 batches: a status tick, and so a possible clean stop, about every 15 to 20 minutes
CHECKPOINT=250880                         # 245 x 1,024 images (EDM2 needs multiples of 1,024 and of the batch): 8 saves per run
SEED=20261124
case "$WHICH" in
  red)   DATA=$L6/m10/data/r-full.zip;    COND=True ;;
  blue)  DATA=$L6/m10/data/b-full.zip;    COND=True ;;
  empty) DATA=$L6/m7/full/data/empty.zip; COND=False ;;
  *) echo "ABORT: unknown expert $WHICH"; exit 2 ;;
esac
OUT=$P/paper1-p1bb-expert-$WHICH
FINAL=$OUT/network-snapshot-$(printf %07d $((NIMG / 1000)))-0.100.pkl

release() {
  [ -n "$RELEASE_JOB" ] || return 0
  if scontrol update JobId="$RELEASE_JOB" StartTime=now; then
    echo "[$(date -u +%FT%TZ)] released continuation job $RELEASE_JOB (start time now)"
  else
    echo "[$(date -u +%FT%TZ)] could not release job $RELEASE_JOB; it starts at its own begin time"
  fi
}

finish() {   # rc: what this run ends with
  if [ -s "$FINAL" ]; then
    echo "[$(date -u +%FT%TZ)] DONE $WHICH: $FINAL"
    return 0
  fi
  if [ "$MUST_FINISH" = 1 ]; then
    echo "[$(date -u +%FT%TZ)] NOT FINISHED $WHICH and this is a continuation job: exit 1"
    return 1
  fi
  echo "[$(date -u +%FT%TZ)] STOPPED $WHICH before the end (state saved); the continuation job resumes it"
  return 0
}

[ -d "$P" ] || { echo "ABORT: $P not visible from $(hostname -s)"; release; exit 3; }
mkdir -p "$OUT" "$P/logs"
echo "[$(date -u +%FT%TZ)] job=${SLURM_JOB_ID:-none} step=${SLURM_STEP_ID:-none} node=$(hostname -s) card=$CARD expert=$WHICH preset=$PRESET" \
     "code=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null) must_finish=$MUST_FINISH stop_after=${STOP_AFTER}s release=${RELEASE_JOB:-none}"

if [ -s "$FINAL" ]; then
  echo "[$(date -u +%FT%TZ)] $WHICH already trained ($FINAL); nothing to do"
  release; exit 0
fi

# Wait while another process trains into this folder.
while [ -f "$OUT/heartbeat" ] && [ $(( $(date +%s) - $(stat -c %Y "$OUT/heartbeat") )) -lt 600 ]; do
  echo "[$(date -u +%FT%TZ)] another process is training $WHICH ($(cat "$OUT/heartbeat")); waiting"
  sleep 120
  [ -s "$FINAL" ] && { echo "[$(date -u +%FT%TZ)] $WHICH finished elsewhere"; release; exit 0; }
done

USE=$(df --output=pcent "$OUT" | tail -1 | tr -dc '0-9')
[ -n "$USE" ] && [ "$USE" -lt 90 ] || { echo "ABORT: $OUT is ${USE:-unknown}% full"; release; exit 3; }
case "$(hostname -s)" in
  mscluster11[0-2]) PY=/home-mscluster/mmolefe/miniforge3/envs/co3_bw/bin/python ;;
  *)                PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python ;;
esac
[ -f "$E/train_edm2.py" ] && [ -f "$DATA" ] && [ -x "$PY" ] && [ -f "$RAMP" ] || { echo "ABORT: EDM2, $DATA, $RAMP or python missing"; release; exit 3; }
read -r USED UTIL TOTAL < <(nvidia-smi --query-gpu=memory.used,utilization.gpu,memory.total --format=csv,noheader,nounits -i "$CARD" | tr -d ',')
case "$USED" in ''|*[!0-9]*) echo "ABORT: gpu memory reading '$USED'"; release; exit 4;; esac
case "$UTIL" in ''|*[!0-9]*) echo "ABORT: gpu faulted, utilisation '$UTIL'"; release; exit 4;; esac
APPS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$CARD" | wc -l)
[ "$USED" -lt 1024 ] && [ "$APPS" -eq 0 ] || { echo "ABORT: card $CARD in use: ${USED} MiB, ${APPS} processes"; release; exit 4; }
# Images per pass on the card; the batch of 256 is reached by accumulation, which EDM2 sums exactly.
BATCH_GPU=64
[ "$TOTAL" -ge 40000 ] && BATCH_GPU=128
[ "$TOTAL" -ge 90000 ] && BATCH_GPU=256
export CUDA_VISIBLE_DEVICES=$CARD HF_HUB_OFFLINE=1
"$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() and (torch.ones(100,100,device='cuda')@torch.ones(100,100,device='cuda')).sum().item()==1e6 else 6)" \
  || { echo "ABORT: CUDA probe failed"; release; exit 6; }
echo "[$(date -u +%FT%TZ)] gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$CARD") memory=${TOTAL}MiB batch_gpu=$BATCH_GPU python=$PY" \
     "resume_from=$(ls "$OUT"/training-state-*.pt 2>/dev/null | sort | tail -1 || true)"

( while true; do echo "$(hostname -s) pid $$ job ${SLURM_JOB_ID:-none} $(date -u +%FT%TZ)" > "$OUT/heartbeat"; sleep 60; done ) &
BEAT=$!
trap 'kill $BEAT 2>/dev/null' EXIT

cd "$E" || exit 3
M7_NIMG=$NIMG M10_STOP_AFTER_SECONDS=$STOP_AFTER "$PY" "$RAMP" --outdir="$OUT" --data="$DATA" --cond="$COND" --preset="$PRESET" \
  --duration="$NIMG" --batch="$BATCH" --batch-gpu="$BATCH_GPU" --status="$STATUS" --snapshot="$NIMG" --checkpoint="$CHECKPOINT" \
  --seed="$SEED" >> "$OUT/train.log" 2>&1
rc=$?
kill $BEAT 2>/dev/null; rm -f "$OUT/heartbeat"
echo "[$(date -u +%FT%TZ)] TRAIN exit=$rc (log $OUT/train.log)"
tail -3 "$OUT/train.log"
if [ "$rc" -ne 0 ]; then release; exit "$rc"; fi

if [ -s "$FINAL" ]; then
  WANDB__SERVICE_WAIT=300 "$PY" "$LOGW" "$OUT" "paper1-p1bb-expert-$WHICH" || echo "W&B logging failed; the stats stay in $OUT/stats.jsonl"
  if [ "$COND" = True ]; then
    for K in 0 1 2; do
      "$PY" generate_images.py --net="$FINAL" --outdir="$OUT/samples/count-$((K + 1))" --seeds=0-15 --class=$K --steps=32 --batch=16 \
        || echo "sample count-$((K + 1)) failed"
    done
  else
    "$PY" generate_images.py --net="$FINAL" --outdir="$OUT/samples" --seeds=0-15 --steps=32 --batch=16 || echo "sample failed"
  fi
fi
release
finish
