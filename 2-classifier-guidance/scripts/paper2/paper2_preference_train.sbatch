#!/bin/bash
#SBATCH --job-name=p2-pref-train
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --output=/datasets/mmolefe/poe_repair_min/paper2/logs/%x-%j.log
#
# The preference route's pilot training and its pixel read (supervisor page, 2026-11-29 17:55 UTC entry), once the
# picks are settled into preferences.jsonl by paper2_pick_sheets.py settle. On one biggpu card (not mscluster110; the
# closeness batch alone peaked at 25 GB, so not a 3090):
#   1. the dial trained by Diffusion-DPO: window steps 6 to 16, beta 5000, learning rate 1e-4, 1,000 updates,
#      checkpoints 250, 500, 1,000; closeness on with the early-window cache at the early-window weight;
#   2. the dial at 1,000 updates and CO3 alone drawn on the 48 test pictures (16 test pairs, seeds 13001 to 13003) on
#      this card, each row in its own process;
#   3. pixel_change.py: the pilot bar is a median per-picture change above 10 grey levels.
# A step whose output exists is skipped, so a resubmitted job resumes. Submit from the cluster repo root:
#
#   sbatch --exclude=mscluster110 2-classifier-guidance/scripts/paper2/paper2_preference_train.sbatch <preferences.jsonl>
set -uo pipefail
PREFS=${1:?preferences.jsonl}
REPO=/home-mscluster/mmolefe/Playground/PhD/concept-composition
cd "$REPO" || { echo "ABORT: no checkout at $REPO"; exit 7; }
P=/datasets/mmolefe/poe_repair_min/paper2
L=2-classifier-guidance/scripts/paper2/paper2_launch.sh
RUN=paper2-preference-pilot
PILOT=$P/$RUN
TRAIN=$PILOT/train
CACHE=$P/paper2-early-window-closeness-cache/closeness-cache.pt
WEIGHT=1387.4134604052408
TEST_PAIRS=$P/paper2-first-checks/test-pairs.txt
ENVN=${P2_ENV:-co3}   # co3 by default; co3_bw on the Blackwell node mscluster110
PY=/home-mscluster/mmolefe/miniforge3/envs/$ENVN/bin/python
fail() { echo "[$(date -u +%FT%TZ)] STOPPED: $1"; exit "${2:-7}"; }
echo "[$(date -u +%FT%TZ)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) commit=$(git rev-parse --short HEAD) prefs=$PREFS"
[ "$(hostname -s)" = mscluster110 ] && [ "$ENVN" != co3_bw ] && fail "mscluster110 needs P2_ENV=co3_bw (co3 cannot drive a Blackwell card)"
for f in "$PREFS" "$CACHE" "$TEST_PAIRS" "$P/paper2-early-window-test/pixel_change.py"; do [ -s "$f" ] || fail "missing $f"; done
echo "preferences: $(wc -l < "$PREFS")"

if [ ! -s "$TRAIN/ckpt-1000/dial.pt" ]; then
  [ -e "$TRAIN" ] && mv "$TRAIN" "$TRAIN.part-$(date -u +%Y%m%dT%H%M%S)"
  bash "$L" "$RUN" "$ENVN" 40000 paper2_identity_dial.py train --objective dpo --preferences "$PREFS" --window 6 16 \
    --dpo-beta 5000 --lr 1e-4 --closeness-cache "$CACHE" --closeness-weight "$WEIGHT" \
    --steps 1000 --ckpt-steps 250 500 1000 --out "$TRAIN" < /dev/null || fail "training"
fi
drawn() { [ -s "$1/draw.json" ]; }
if ! drawn "$PILOT/test-co3"; then
  [ -e "$PILOT/test-co3" ] && mv "$PILOT/test-co3" "$PILOT/test-co3.part-$(date -u +%Y%m%dT%H%M%S)"
  bash "$L" "$RUN" "$ENVN" 16000 paper2_identity_dial.py draw-co3 --pairs-file "$TEST_PAIRS" --seeds 13001:13004 \
    --out "$PILOT/test-co3" < /dev/null || fail "the CO3 row"
fi
if ! drawn "$PILOT/test-dial-1000"; then
  [ -e "$PILOT/test-dial-1000" ] && mv "$PILOT/test-dial-1000" "$PILOT/test-dial-1000.part-$(date -u +%Y%m%dT%H%M%S)"
  bash "$L" "$RUN" "$ENVN" 16000 paper2_identity_dial.py draw --ckpt "$TRAIN/ckpt-1000/dial.pt" --strength 1 \
    --pairs-file "$TEST_PAIRS" --seeds 13001:13004 --out "$PILOT/test-dial-1000" < /dev/null || fail "the dial row"
fi
"$PY" -I "$P/paper2-early-window-test/pixel_change.py" "$PILOT/test-co3/pictures.csv" \
  "$PILOT/test-dial-1000/pictures.csv" "$PILOT/pixel-change-1000.json" || fail "pixel_change"
echo "[$(date -u +%FT%TZ)] FINISHED: pilot bar is median_mean_abs_grey > 10 in $PILOT/pixel-change-1000.json"
