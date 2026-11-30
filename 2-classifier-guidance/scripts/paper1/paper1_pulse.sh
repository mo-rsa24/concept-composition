#!/bin/bash
# paper1_pulse.sh: a progress pulse on Paper 1's running Method A trainings, read while they train.
#
#   bash 2-classifier-guidance/scripts/paper1/paper1_pulse.sh <run> [<run> ...]
#
# Each round copies every listed run's current interaction.pt (the best-so-far checkpoint the trainer overwrites;
# EMA weights where the run averages) into /datasets/mmolefe/poe_repair_min/paper1/paper1-pulse-<time>/, then submits one
# `batch` job (RTX 3060; sampling fits 12 GB, training does not) that samples each copy with the correction applied twice
# per step on 43 tuning touching seeds per count (129 seeds, never the evaluation seeds) and reads contact and counts with
# paper1_count_read.py. When the job ends, one row per run is appended to
# /datasets/mmolefe/poe_repair_min/paper1/pulse/pulse.csv. These are trend numbers on tuning seeds, never a verdict.
# Rounds repeat every PULSE_EVERY seconds (default 7200) while any listed run's training job is still in squeue.
set -uo pipefail
REPO=/home-mscluster/mmolefe/Playground/PhD/concept-composition
D=/datasets/mmolefe/poe_repair_min/paper1
S=$D/paper1-first-lone-red
EVERY=${PULSE_EVERY:-7200}
OUT=$D/pulse; mkdir -p "$OUT"; CSV=$OUT/pulse.csv
[ -s "$CSV" ] || echo "time,run,checkpoint_time,contact,counts_right,both_right,mostly_purple,seeds" > "$CSV"
cd "$REPO" || exit 1
SPLIT="--split $S/split.json --set tuning --side touching --counts 1,2,3 --limit 43"
while true; do
  TS=$(date -u +%m%d-%H%M); RUN=paper1-pulse-$TS; mkdir -p "$D/$RUN"; CMD=(); NAMES=()
  for r in "$@"; do
    [ -s "$D/$r/interaction.pt" ] || continue
    short=${r#paper1-methodA-}; cp "$D/$r/interaction.pt" "$D/$RUN/$short.pt"
    stat -c %y "$D/$r/interaction.pt" | cut -c1-16 > "$D/$RUN/$short.time"
    [ ${#CMD[@]} -gt 0 ] && CMD+=(+)
    CMD+=(paper1_interaction.py sample --run "$RUN/$short-rows" --checkpoint "$D/$RUN/$short.pt" --delta-applications 2 $SPLIT
          + paper1_count_read.py read --run "$RUN/$short-read" --mean-empty "$S/mean-empty.pt" --folders "$D/$RUN/$short-rows" $SPLIT)
    NAMES+=("$short")
  done
  [ ${#NAMES[@]} -gt 0 ] || { echo "no checkpoints"; exit 0; }
  JOB=$(sbatch --parsable --partition=${PULSE_PARTITION:-batch} --exclude=${PULSE_EXCLUDE:-mscluster171} --export=ALL,FREE_MIN_MIB=9000 --time=06:00:00 \
        --job-name="$RUN" 2-classifier-guidance/scripts/paper1/paper1_gpu.sbatch "$RUN" "${CMD[@]}")
  echo "[$(date -u +%FT%TZ)] round $RUN job $JOB runs ${NAMES[*]}"
  while squeue -j "$JOB" -h 2>/dev/null | grep -q .; do sleep 120; done
  for short in "${NAMES[@]}"; do
    f=$D/$RUN/$short-read/count-read.json
    [ -s "$f" ] || { echo "$TS,$short,,,,,,missing" >> "$CSV"; continue; }
    python3 - "$f" "$TS" "$short" "$(cat "$D/$RUN/$short.time")" >> "$CSV" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
p = [v["pooled"] for v in d.values() if isinstance(v, dict) and "pooled" in v][0]
print(",".join(str(x) for x in (sys.argv[2], sys.argv[3], sys.argv[4], p["contact"], p["counts_right"], p["right"], p["mostly_purple"], p["seeds"])))
PY
  done
  alive=0; for r in "$@"; do squeue -u mmolefe -h -o %j | grep -qx "$r" && alive=1; done
  [ $alive = 1 ] || { echo "[$(date -u +%FT%TZ)] no listed run still training; pulse stops"; exit 0; }
  sleep "$EVERY"
done
