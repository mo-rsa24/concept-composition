#!/bin/bash
#SBATCH --job-name=p2-distil-pool
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --time=14:00:00
#SBATCH --output=/datasets/mmolefe/poe_repair_min/paper2/logs/%x-%j.log
#
# The distillation pool's pictures: CO3 alone (no adapter attached) on one bigbatch RTX 3090, through the same rollout
# and decode as the identity dial's training pictures (paper2_identity_dial.py draw-co3), one pair per process, so a job
# that stops resumes pair by pair. Submit from the cluster repo root with the exclude list read fresh:
#
#   sbatch --exclude=$(cat 2-classifier-guidance/scripts/paper1/bigbatch-exclude.txt) \
#       2-classifier-guidance/scripts/paper2/paper2_distil_pool.sbatch <pool folder> <pairs file> [seeds]
#
# The pairs file has one "slug seeds" per line (paper2_distil_pairs.py writes it); a line with no seeds takes [seeds],
# such as 40001:40021. Each pair is drawn into <pool folder>/draw/<pair slug>/. A pair whose draw.json exists is
# skipped; a pair folder holding pictures but no draw.json (a process that stopped part-way) is moved aside under a
# timestamped name, never deleted,
# and drawn again. paper2_launch.sh runs the guards (disk, python, the card, the CUDA probe, HF offline, CO3's path).
set -uo pipefail
POOL=${1:?pool folder}; PAIRS=${2:?pairs file}; SEEDS=${3:-}
REPO=/home-mscluster/mmolefe/Playground/PhD/concept-composition
S=2-classifier-guidance/scripts/paper2
cd "$REPO" || { echo "ABORT: no checkout at $REPO"; exit 7; }
[ -s "$PAIRS" ] || { echo "ABORT: no pairs file $PAIRS"; exit 7; }
echo "[$(date -u +%FT%TZ)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) commit=$(git rev-parse --short HEAD) pairs=$PAIRS seeds=$SEEDS"
failed=0
while read -r slug seeds _; do
  case "$slug" in ''|\#*) continue ;; esac
  seeds=${seeds:-$SEEDS}
  [ -n "$seeds" ] || { echo "ABORT: no seeds for $slug"; exit 2; }
  out=$POOL/draw/$slug
  if [ -s "$out/draw.json" ]; then echo "[$(date -u +%H:%M:%S)] $slug: drawn, skipped"; continue; fi
  if [ -d "$out" ]; then mv "$out" "$out.part-$(date -u +%Y%m%dT%H%M%S)" && echo "moved aside a part-drawn $out"; fi
  tmp=$(mktemp); echo "$slug" > "$tmp"
  t0=$(date +%s)
  bash "$S/paper2_launch.sh" "paper2-distil-pool-${SLURM_JOB_ID:-local}" co3 16000 paper2_identity_dial.py draw-co3 \
      --pairs-file "$tmp" --seeds "$seeds" --out "$out" < /dev/null
  rc=$?
  rm -f "$tmp"
  echo "[$(date -u +%H:%M:%S)] $slug: exit $rc after $(( $(date +%s) - t0 )) s"
  [ "$rc" -eq 0 ] || failed=$((failed + 1))
  # A guard failure (disk, card, CUDA, python) will fail every pair the same way, so the job stops on it.
  case "$rc" in 3|4|5|6|7) echo "STOPPED: guard exit $rc"; exit "$rc" ;; esac
done < "$PAIRS"
echo "[$(date -u +%FT%TZ)] finished: $failed pairs failed"
[ "$failed" -eq 0 ]
