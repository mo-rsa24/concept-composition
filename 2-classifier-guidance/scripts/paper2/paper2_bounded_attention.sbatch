#!/bin/bash
#SBATCH --job-name=p2l-bounded-attention
#SBATCH --nodes=1
#SBATCH --time=20:00:00
#SBATCH --output=/datasets/mmolefe/poe_repair_min/paper2/logs/%x-%j.log
#
# P2-l: Bounded Attention alone and inside CO3 on SDXL (paper2_bounded_attention.py), each mode in its own process,
# then the comparison sheet beside CO3's own pictures. A picture that exists is skipped, so a resubmitted job resumes.
#
#   OUT    output folder under /datasets/mmolefe/poe_repair_min/paper2/paper2-bounded-attention/
#   PAIRS  pairs file (default: the 16 test pairs of CO3's 26 of 48)
#   SEEDS  seed range (default 13001:13004, the test seeds 13001 to 13003)
#   MODES  modes in order (default "co3plain co3ba ba"); co3plain is CO3 alone through this file's processor, on this card
#   BOXES  optional, eight numbers x0:y0:x1:y1:x0:y0:x1:y1 (colons: sbatch --export splits on commas) (default: the script's side-by-side halves with a margin)
#   CHECKPOINT  optional, on or off: recompute activations in the guidance's backward pass (default: on under 20 GB)
#   BLIND  1 builds the blind sheet and reviewer lists once the modes are drawn
#   MIN    free MiB the GPU guard asks for (default 10000, an RTX 3060 shows about 11,900 when idle)
#
# Smoke (2 pairs by 2 seeds, both modes and the processor check), from the cluster repo root:
#   sbatch -p batch --exclude=mscluster171 --export=ALL,OUT=smoke,PAIRS=/datasets/mmolefe/poe_repair_min/paper2/paper2-bounded-attention/smoke-pairs.txt,SEEDS=13001:13003,MODES="co3plain ba co3ba" \
#       2-classifier-guidance/scripts/paper2/paper2_bounded_attention.sbatch
# Full run (48 test pictures per mode, all three modes, then the blind sheet), on an RTX 3090 like CO3's reference row:
#   sbatch -p bigbatch --no-requeue --exclude=$(cat 2-classifier-guidance/scripts/paper1/bigbatch-exclude.txt) \
#       --export=ALL,OUT=full,BLIND=1 2-classifier-guidance/scripts/paper2/paper2_bounded_attention.sbatch
set -uo pipefail
REPO=/home-mscluster/mmolefe/Playground/PhD/concept-composition
cd "$REPO" || { echo "ABORT: no checkout at $REPO"; exit 7; }
P=/datasets/mmolefe/poe_repair_min/paper2
S=2-classifier-guidance/scripts/paper2
ROOT=$P/paper2-bounded-attention
OUT=$ROOT/${OUT:?set OUT}
PAIRS=${PAIRS:-$P/paper2-first-checks/test-pairs.txt}
SEEDS=${SEEDS:-13001:13004}
MODES=${MODES:-co3plain co3ba ba}
MIN=${MIN:-10000}
CO3=$P/paper2-early-window-identity-test/co3
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
echo "[$(date -u +%FT%TZ)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) commit=$(git rev-parse --short HEAD) out=$OUT modes=$MODES"
for f in "$PAIRS" "$CO3/pictures.csv"; do [ -s "$f" ] || { echo "STOPPED: missing $f"; exit 7; }; done
mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmentation in the guidance pass; no change to numerics
for m in $MODES; do
  bash $S/paper2_launch.sh paper2-bounded-attention co3 "$MIN" paper2_bounded_attention.py draw --mode "$m" \
      --pairs-file "$PAIRS" --seeds $SEEDS --out "$OUT/$m" ${BOXES:+--boxes $BOXES} ${CHECKPOINT:+--checkpoint $CHECKPOINT} < /dev/null || { echo "STOPPED: mode $m"; exit 1; }
done
if [ -d "$OUT/co3plain" ]; then
  "$PY" $S/paper2_bounded_attention.py compare --ref "$CO3" --row "$OUT/co3plain" --out "$OUT/co3plain/compare-to-co3.json"
fi
rows=("$CO3"); names=("CO3 alone")
[ -d "$OUT/ba" ] && { rows+=("$OUT/ba"); names+=("Bounded Attention"); }
[ -d "$OUT/co3ba" ] && { rows+=("$OUT/co3ba"); names+=("CO3 + Bounded Attn"); }
"$PY" $S/paper2_bounded_attention.py sheet --rows "${rows[@]}" --names "${names[@]}" --out "$OUT/sheet.png"
if [ "${BLIND:-0}" = 1 ]; then   # the blind sheet, its leak check and the reviewer lists (stops if a row is short)
  "$PY" $S/paper2_bounded_attention.py blind --run "$OUT" || { echo "STOPPED: blind sheet"; exit 1; }
fi
echo "[$(date -u +%FT%TZ)] FINISHED: $OUT"
