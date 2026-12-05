#!/bin/bash
#SBATCH --job-name=paper1-p1di-guide
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --time=04:40:00
#SBATCH --no-requeue
#SBATCH --output=/datasets/mmolefe/poe_repair_min/paper1/logs/%x-%j.log
#
# Paper 1, P1-di step 1 (supervisor page, 2026-12-05 03:55 UTC, entry 'P1-di registered (owner's choice): autoguidance for our
# experts under P1-cz'): one autoguidance guide. The red, blue or empty-scene xs expert retrained with its exact recipe and data and
# stopped at 250 kimg (one eighth of its 2,000,896-image run, as the joint model's guide was one eighth of its own), the 0.100 EMA
# exported as a snapshot, then a sample grid of the guide beside the full expert at the same seeds.
#
# The recipe, read from the experts' own logs (EDM2 log.txt / train.log beside the snapshots, and the training job log of the
# empty-scene model, loop-6/logs/l6-m7-train-94084.log):
#   red, blue   loop-6/m10/data/r-full.zip and b-full.zip, count labels on (--cond=True), as method_search/m10_pod/run_ladder.sh
#               trained r-full and b-full on a RunPod RTX 4090 (batch 256, 128 per pass)
#   empty       loop-6/m7/full/data/empty.zip, no labels (--cond=False), as method_search/m7_train.sbatch trained it (job 94084,
#               mscluster110, batch 256, 256 per pass)
#   all three   EDM2 at projective-composition/reference/edm2 (the checkout m7_train.sbatch names), preset edm2-img64-xs (128
#               channels, lr 0.012, decay 35,000 batches, dropout 0, P_mean -0.8, P_std 1.6, fp16), batch 256, seed 20261124,
#               launched through method_search/edm2_scaled_ramp.py with M7_NIMG=2000896, so the learning-rate ramp is the full
#               run's 18,635 images. EDM2's learning rate and its power-function EMA depend only on images seen and the batch,
#               not on the run's length, so a run of 250,112 images (977 batches; the full run's first status tick) is the full
#               run's first eighth.
#   the one difference   the batch partition's RTX 3060 (12 GB) cannot hold 128 or 256 pictures per pass (128 took 22 GB on the
#               4090), so each batch of 256 is accumulated from 8 passes of 32, which EDM2 sums exactly (training_loop.py,
#               num_accumulation_rounds); the effective batch stays 256. A card with 24 GB or more uses the recipe's own 128.
#
# Budget: at most 4 GPU-hours of training. edm2_scaled_ramp.py's M10_STOP_AFTER_SECONDS stops EDM2 cleanly at the first status tick
# past 14,400 seconds; a guide stopped that way has no 250-kimg snapshot and this script exits 1 and says so.
#
#   sbatch --partition=batch --exclude=mscluster135,mscluster171,mscluster121,mscluster141 --export=ALL,REPO=<worktree> \
#       p1di_guide.sbatch <red|blue|empty>
set -uo pipefail
WHICH=${1:?red, blue or empty}
REPO=${REPO:-/home-mscluster/mmolefe/Playground/PhD/concept-composition}
STOP_AFTER=${STOP_AFTER:-14400}
P=/datasets/mmolefe/poe_repair_min/paper1
L6=/datasets/mmolefe/poe_repair_min/loop-6
E=/home-mscluster/mmolefe/Playground/PhD/projective-composition/reference/edm2
RAMP=$REPO/2-classifier-guidance/scripts/method_search/edm2_scaled_ramp.py
GRID=$REPO/2-classifier-guidance/scripts/paper1/paper1_p1di_guides.py
PRESET=edm2-img64-xs
RAMP_NIMG=2000896                         # the full run's length: sets the ramp to 18,635 images, as in the experts' runs
NIMG=250112                               # stop here: 977 batches of 256, the full runs' first status tick (250.1 kimg)
BATCH=256
STATUS=31232                              # 122 batches: 8 status ticks, each a chance for the clean 4-hour stop
SAVE_EVERY=250880                         # 245 x 1,024: EDM2 needs snapshot and state intervals in multiples of 1,024, which 250,112 is
                                          # not; M10_SNAPSHOT_AT puts the snapshot at exactly 250,112, and EDM2 saves the state at the end
SEED=20261124
case "$WHICH" in
  red)   DATA=$L6/m10/data/r-full.zip;    COND=True;  MAIN=$L6/m10/full/models/r-full/network-snapshot-0002000-0.100.pkl; RECIPE_GPU=128 ;;
  blue)  DATA=$L6/m10/data/b-full.zip;    COND=True;  MAIN=$L6/m10/full/models/b-full/network-snapshot-0002000-0.100.pkl; RECIPE_GPU=128 ;;
  empty) DATA=$L6/m7/full/data/empty.zip; COND=False; MAIN=$L6/m7/full/models/empty/network-snapshot-0002000-0.100.pkl;  RECIPE_GPU=256 ;;
  *) echo "ABORT: unknown expert $WHICH"; exit 2 ;;
esac
RUN=paper1-p1di-guide-$WHICH
OUT=$P/$RUN
FINAL=$OUT/network-snapshot-0000250-0.100.pkl

[ -d "$P" ] || { echo "ABORT: $P not visible from $(hostname -s)"; exit 3; }
mkdir -p "$OUT" "$P/logs"
USE=$(df --output=pcent "$OUT" | tail -1 | tr -dc '0-9')
[ -n "$USE" ] && [ "$USE" -lt 90 ] || { echo "ABORT: $OUT is ${USE:-unknown}% full"; exit 3; }
case "$(hostname -s)" in
  mscluster11[0-2]) PY=/home-mscluster/mmolefe/miniforge3/envs/co3_bw/bin/python ;;
  *)                PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python ;;
esac
[ -f "$E/train_edm2.py" ] && [ -f "$DATA" ] && [ -f "$MAIN" ] && [ -x "$PY" ] && [ -f "$RAMP" ] && [ -f "$GRID" ] \
  || { echo "ABORT: EDM2, $DATA, $MAIN, $RAMP, $GRID or python missing"; exit 3; }
read -r USED UTIL TOTAL < <(nvidia-smi --query-gpu=memory.used,utilization.gpu,memory.total --format=csv,noheader,nounits -i 0 | tr -d ',')
case "$USED" in ''|*[!0-9]*) echo "ABORT: gpu memory reading '$USED'"; exit 4;; esac
case "$UTIL" in ''|*[!0-9]*) echo "ABORT: gpu faulted, utilisation '$UTIL'"; exit 4;; esac
APPS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 0 | wc -l)
[ "$USED" -lt 1024 ] && [ "$APPS" -eq 0 ] || { echo "ABORT: device 0 in use: ${USED} MiB, ${APPS} processes"; exit 4; }
BATCH_GPU=32
[ "$TOTAL" -ge 20000 ] && BATCH_GPU=128
[ "$TOTAL" -ge 40000 ] && BATCH_GPU=$RECIPE_GPU
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
"$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() and (torch.ones(100,100,device='cuda')@torch.ones(100,100,device='cuda')).sum().item()==1e6 else 6)" \
  || { echo "ABORT: CUDA probe failed"; exit 6; }
echo "[$(date -u +%FT%TZ)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0)" \
     "memory=${TOTAL}MiB expert=$WHICH preset=$PRESET batch=$BATCH batch_gpu=$BATCH_GPU (recipe $RECIPE_GPU) nimg=$NIMG ramp_nimg=$RAMP_NIMG" \
     "code=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null) python=$PY stop_after=${STOP_AFTER}s" \
     "resume_from=$(ls "$OUT"/training-state-*.pt 2>/dev/null | sort | tail -1 || true)"

if [ -s "$FINAL" ]; then
  echo "[$(date -u +%FT%TZ)] $WHICH guide already trained ($FINAL); training skipped"
else
  START=$(date +%s)
  ( cd "$E" && M7_NIMG=$RAMP_NIMG M10_SNAPSHOT_AT=$NIMG M10_STOP_AFTER_SECONDS=$STOP_AFTER "$PY" "$RAMP" --outdir="$OUT" --data="$DATA" \
      --cond="$COND" --preset="$PRESET" --duration="$NIMG" --batch="$BATCH" --batch-gpu="$BATCH_GPU" --status="$STATUS" \
      --snapshot="$SAVE_EVERY" --checkpoint="$SAVE_EVERY" --seed="$SEED" ) >> "$OUT/train.log" 2>&1
  rc=$?
  echo "[$(date -u +%FT%TZ)] TRAIN exit=$rc seconds=$(( $(date +%s) - START )) (log $OUT/train.log)"
  tail -4 "$OUT/train.log"
  [ "$rc" -eq 0 ] || exit "$rc"
  [ -s "$FINAL" ] || { echo "NOT FINISHED: $FINAL missing (stopped at the 4-hour budget?)"; exit 1; }
fi
sha256sum "$FINAL" | tee "$OUT/guide.sha256"
cd "$REPO" || exit 3
"$PY" "$GRID" grid --which "$WHICH" --guide "$FINAL" --main "$MAIN" --run "$RUN" || { echo "grid failed"; exit 5; }
echo "[$(date -u +%FT%TZ)] DONE $WHICH: $FINAL"
