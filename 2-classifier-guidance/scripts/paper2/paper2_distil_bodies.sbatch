#!/bin/bash
#SBATCH --job-name=p2-distil-bodies
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --time=04:00:00
#SBATCH --output=/datasets/mmolefe/poe_repair_min/paper2/logs/%x-%j.log
#
# The distillation pool's second half, after paper2_distil_pool.sbatch has drawn every pair: one picture list, the body
# counter's boxes on every picture, and the blind sheet with each body's box numbered on its page. Submit from the
# cluster repo root once the draws finish (or with --dependency=afterok on the draw jobs):
#
#   sbatch --exclude=$(cat 2-classifier-guidance/scripts/paper1/bigbatch-exclude.txt) \
#       2-classifier-guidance/scripts/paper2/paper2_distil_bodies.sbatch <expected picture count> <sheet seed>
#
# Writes under $POOL: pictures.csv (picture, a, b, pair, seed); trained/bodies.json and trained/trained-calls.json from
# paper2_first_checks.py judge (the boxes are the kept judge's own, count_instances asked "animal", the counter the
# dial's reward sees; trained-calls.json is that judge's call on each picture, for comparison with the reviewers);
# blind/sheet/ and blind/key/ from paper2_sheets.py build --bodies, then its leak check. Stops if the list is not the
# expected count. Anything already written is kept and skipped.
set -uo pipefail
EXPECT=${1:?expected picture count}; SHEET_SEED=${2:?sheet seed}
REPO=/home-mscluster/mmolefe/Playground/PhD/concept-composition
POOL=/datasets/mmolefe/poe_repair_min/paper2/paper2-distil-pool
HEAD=/datasets/mmolefe/poe_repair_min/paper2/paper2-judge-trained-seenpairs/head.pt
S=2-classifier-guidance/scripts/paper2
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
cd "$REPO" || { echo "ABORT: no checkout at $REPO"; exit 7; }
echo "[$(date -u +%FT%TZ)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) commit=$(git rev-parse --short HEAD)"
"$PY" - "$POOL" "$EXPECT" <<'PYEOF' || { echo "STOPPED: the picture list"; exit 8; }
import csv, sys
from collections import Counter
from pathlib import Path
pool, expect = Path(sys.argv[1]), int(sys.argv[2])
pairs = [ln.split("#")[0].split()[0] for ln in (pool / "pairs.txt").read_text().splitlines() if ln.split("#")[0].strip()]
rows = []
for slug in pairs:
    f = pool / "draw" / slug / "pictures.csv"
    if not (pool / "draw" / slug / "draw.json").is_file() or not f.is_file():
        sys.exit(f"{slug} has no finished draw (draw.json and pictures.csv)")
    rows += list(csv.DictReader(open(f)))
missing = [r["picture"] for r in rows if not Path(r["picture"]).is_file()]
if missing:
    sys.exit(f"{len(missing)} listed pictures are not on disk, for example {missing[:2]}")
per_pair = Counter(r["pair"] for r in rows)
print(f"{len(rows)} pictures over {len(per_pair)} pairs; per pair from {min(per_pair.values())} to {max(per_pair.values())}")
if len(rows) != expect:
    sys.exit(f"the list holds {len(rows)} pictures, not {expect}")
out = pool / "pictures.csv"
if out.exists():
    print(f"{out} exists, kept")
else:
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["picture", "a", "b", "pair", "seed"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")
PYEOF
if [ -s "$POOL/trained/bodies.json" ]; then
  echo "[$(date -u +%H:%M:%S)] $POOL/trained/bodies.json exists, skipped"
else
  bash "$S/paper2_launch.sh" "paper2-distil-bodies-${SLURM_JOB_ID:-local}" co3 8000 paper2_first_checks.py judge \
      --pictures "$POOL/pictures.csv" --judge-head "$HEAD" --out "$POOL/trained" < /dev/null \
    || { echo "STOPPED: the body counter"; exit 9; }
fi
[ -d "$POOL/blind/key" ] || "$PY" "$S/paper2_sheets.py" build --pictures "$POOL/pictures.csv" --seed "$SHEET_SEED" \
    --bodies "$POOL/trained/bodies.json" --out "$POOL/blind" || { echo "STOPPED: the sheet did not build"; exit 10; }
"$PY" "$S/paper2_sheets.py" check --out "$POOL/blind" || { echo "STOPPED: the sheet holds something that unblinds it"; exit 1; }
echo "[$(date -u +%FT%TZ)] finished: reviewers get $POOL/blind/sheet/ only"
