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
#       2-classifier-guidance/scripts/paper2/paper2_distil_bodies.sbatch <pool folder> <expected picture count> <sheet seed>
#
# Writes under the pool folder: pictures.csv (picture, a, b, pair, seed, pair_kind, query), from pairs.csv
# (paper2_distil_pairs.py) and each pair's draw; bodies/bodies.json from paper2_bodies.py, the project's body counter
# (GroundingDINO tiny through count_instances), asked "animal" on the animal pairs, as the dial's reward asks it, and
# the two asked nouns without their colours ("cup . bench") on every other pair, since "animal" does not find objects;
# blind/sheet/ and blind/key/ from paper2_sheets.py build --bodies --colours, then its leak check. Stops if the list is
# not the expected count. Anything already written is kept and skipped.
set -uo pipefail
POOL=${1:?pool folder}; EXPECT=${2:?expected picture count}; SHEET_SEED=${3:?sheet seed}
REPO=/home-mscluster/mmolefe/Playground/PhD/concept-composition
S=2-classifier-guidance/scripts/paper2
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
cd "$REPO" || { echo "ABORT: no checkout at $REPO"; exit 7; }
echo "[$(date -u +%FT%TZ)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) commit=$(git rev-parse --short HEAD) pool=$POOL"
"$PY" - "$POOL" "$EXPECT" <<'PYEOF' || { echo "STOPPED: the picture list"; exit 8; }
import csv, sys
from collections import Counter
from pathlib import Path
pool, expect = Path(sys.argv[1]), int(sys.argv[2])
pairs = list(csv.DictReader(open(pool / "pairs.csv")))


def query(p):
    if p["kind"] == "animal":
        return "animal"
    return f"{p['a'].split()[-1]} . {p['b'].split()[-1]}"   # the noun without its colour


rows = []
for p in pairs:
    d = pool / "draw" / p["slug"]
    if not (d / "draw.json").is_file() or not (d / "pictures.csv").is_file():
        sys.exit(f"{p['slug']} has no finished draw (draw.json and pictures.csv)")
    for r in csv.DictReader(open(d / "pictures.csv")):
        if (r["a"], r["b"]) != (p["a"], p["b"]):
            sys.exit(f"{r['picture']} was drawn for {r['a']} and {r['b']}, pairs.csv says {p['a']} and {p['b']}")
        rows.append({**r, "pair_kind": p["kind"], "query": query(p)})
missing = [r["picture"] for r in rows if not Path(r["picture"]).is_file()]
if missing:
    sys.exit(f"{len(missing)} listed pictures are not on disk, for example {missing[:2]}")
kinds = Counter(r["pair_kind"] for r in rows)
print(f"{len(rows)} pictures over {len(pairs)} pairs; per kind {dict(kinds)}")
if len(rows) != expect:
    sys.exit(f"the list holds {len(rows)} pictures, not {expect}")
out = pool / "pictures.csv"
if out.exists():
    print(f"{out} exists, kept")
else:
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["picture", "a", "b", "pair", "seed", "pair_kind", "query"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")
PYEOF
if [ -s "$POOL/bodies/bodies.json" ]; then
  echo "[$(date -u +%H:%M:%S)] $POOL/bodies/bodies.json exists, skipped"
else
  bash "$S/paper2_launch.sh" "paper2-distil-bodies-${SLURM_JOB_ID:-local}" co3 6000 paper2_bodies.py \
      --pictures "$POOL/pictures.csv" --out "$POOL/bodies" --no-crops < /dev/null \
    || { echo "STOPPED: the body counter"; exit 9; }
fi
[ -d "$POOL/blind/key" ] || "$PY" "$S/paper2_sheets.py" build --pictures "$POOL/pictures.csv" --seed "$SHEET_SEED" \
    --bodies "$POOL/bodies/bodies.json" --colours --out "$POOL/blind" || { echo "STOPPED: the sheet did not build"; exit 10; }
"$PY" "$S/paper2_sheets.py" check --out "$POOL/blind" || { echo "STOPPED: the sheet holds something that unblinds it"; exit 1; }
echo "[$(date -u +%FT%TZ)] finished: reviewers get $POOL/blind/sheet/ only"
