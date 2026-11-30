#!/bin/bash
#SBATCH --job-name=p2-oracle-test
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --output=/datasets/mmolefe/poe_repair_min/paper2/logs/%x-%j.log
#
# Paper 2's oracle test (queue item P2-i, supervisor page 2026-11-30 05:00 UTC; design in paper2_oracle_test.py):
#   1. prepare: VAE-encode the identity-lock branches, write train.jsonl (16 pairs) and heldout.jsonl (16 pairs);
#   2. the dial trained by Diffusion-DPO on train.jsonl only: as the pilot (window 6 to 16, beta 5000, lr 1e-4,
#      1,000 updates, checkpoints 250, 500, 1,000) except the closeness weight, 10 times the pilot's (13,874.13);
#   3. measure: preference accuracy on both files for the untrained dial and every checkpoint;
#   4. the style check: CO3 and the dial at 1,000 updates on 8 test pairs at seed 13001, and pixel_change.py.
# Bar: accuracy at least 0.9 on training pairs (it can learn them), at least 0.7 on held-out pairs (it generalises).
# A step whose output exists is skipped. Submit from the cluster repo root:
#   sbatch 2-classifier-guidance/scripts/paper2/paper2_oracle_test.sbatch
set -uo pipefail
REPO=/home-mscluster/mmolefe/Playground/PhD/concept-composition
cd "$REPO" || { echo "ABORT: no checkout at $REPO"; exit 7; }
P=/datasets/mmolefe/poe_repair_min/paper2
L=2-classifier-guidance/scripts/paper2/paper2_launch.sh
RUN=paper2-oracle-test
D=$P/$RUN
TRAIN=$D/train
CACHE=$P/paper2-early-window-closeness-cache/closeness-cache.pt
WEIGHT=13874.134604052408   # 10 x the pilot's 1387.41: the pilot's closeness gradient was a seventh of the DPO gradient by update 1,000
ENVN=${P2_ENV:-co3}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}   # the pilot peaked at 22.5 GB; on a 24 GB 3090 (TRAIN_MIN_MIB=22000) fragmentation matters
PY=/home-mscluster/mmolefe/miniforge3/envs/$ENVN/bin/python
fail() { echo "[$(date -u +%FT%TZ)] STOPPED: $1"; exit "${2:-7}"; }
echo "[$(date -u +%FT%TZ)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) commit=$(git rev-parse --short HEAD)"
case "$(hostname -s)" in mscluster11[0-2]) [ "$ENVN" = co3_bw ] || fail "Blackwell node needs P2_ENV=co3_bw";; esac
for f in "$D/pairs.json" "$CACHE" "$D/style-check-pairs.txt"; do [ -s "$f" ] || fail "missing $f"; done

if [ ! -s "$D/heldout.jsonl" ]; then
  bash "$L" "$RUN" co3 16000 paper2_oracle_test.py prepare --pairs "$D/pairs.json" --out "$D" < /dev/null || fail "prepare"
fi
echo "train $(wc -l < "$D/train.jsonl"), heldout $(wc -l < "$D/heldout.jsonl")"
if [ ! -s "$TRAIN/ckpt-1000/dial.pt" ]; then
  [ -e "$TRAIN" ] && mv "$TRAIN" "$TRAIN.part-$(date -u +%Y%m%dT%H%M%S)"
  bash "$L" "$RUN" co3 "${TRAIN_MIN_MIB:-40000}" paper2_identity_dial.py train --objective dpo --preferences "$D/train.jsonl" --window 6 16 \
    --dpo-beta 5000 --lr 1e-4 --closeness-cache "$CACHE" --closeness-weight "$WEIGHT" \
    --steps 1000 --ckpt-steps 250 500 1000 --out "$TRAIN" < /dev/null || fail "training"
fi
if [ ! -s "$D/accuracy.json" ]; then
  bash "$L" "$RUN" co3 16000 paper2_oracle_test.py measure --train "$D/train.jsonl" --heldout "$D/heldout.jsonl" \
    --ckpts "$TRAIN/ckpt-250/dial.pt" "$TRAIN/ckpt-500/dial.pt" "$TRAIN/ckpt-1000/dial.pt" \
    --out "$D/accuracy.json" < /dev/null || fail "measure"
fi
drawn() { [ -s "$1/draw.json" ]; }
if ! drawn "$D/style-co3"; then
  [ -e "$D/style-co3" ] && mv "$D/style-co3" "$D/style-co3.part-$(date -u +%Y%m%dT%H%M%S)"
  bash "$L" "$RUN" co3 16000 paper2_identity_dial.py draw-co3 --pairs-file "$D/style-check-pairs.txt" --seeds 13001:13002 \
    --out "$D/style-co3" < /dev/null || fail "the CO3 row"
fi
if ! drawn "$D/style-dial-1000"; then
  [ -e "$D/style-dial-1000" ] && mv "$D/style-dial-1000" "$D/style-dial-1000.part-$(date -u +%Y%m%dT%H%M%S)"
  bash "$L" "$RUN" co3 16000 paper2_identity_dial.py draw --ckpt "$TRAIN/ckpt-1000/dial.pt" --strength 1 \
    --pairs-file "$D/style-check-pairs.txt" --seeds 13001:13002 --out "$D/style-dial-1000" < /dev/null || fail "the dial row"
fi
"$PY" -I "$P/paper2-early-window-test/pixel_change.py" "$D/style-co3/pictures.csv" \
  "$D/style-dial-1000/pictures.csv" "$D/pixel-change-1000.json" || fail "pixel_change"
echo "[$(date -u +%FT%TZ)] FINISHED: $D/accuracy.json, $D/pixel-change-1000.json"
