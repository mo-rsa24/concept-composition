#!/bin/bash
#SBATCH --job-name=p2-ew-identity-test
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --time=14:00:00
#SBATCH --output=/datasets/mmolefe/poe_repair_min/paper2/logs/%x-%j.log
#
# Paper 2's second identity-dial blind test: step 6 of /datasets/mmolefe/poe_repair_min/paper2/p2-dial-first-commands.sh
# with one change, the dial loaded. The dial is the early-window dial at 1,000 updates
# (paper2-early-window-train-u1000/ckpt-500/dial.pt, steps 6 to 16, rank 4); the random dial of equal norm and window
# was built from it with `paper2_identity_dial.py random --like <dial> --seed 0`, as step 6 built the first one.
# Same pairs (paper2-first-checks test-pairs.txt and ceiling-pairs.txt), seeds 13001 to 13003, sampler and strength 1.
# Rows, each in its own process: CO3, the dial and the random dial on the test pairs; CO3 and the dial on the ceiling
# pairs (240 pictures). Then the kept judge on all 240, and the blind sheet with the first test's shuffle seed 3102
# and rules version 4, its check, and a byte comparison of rules.txt with the first test's.
# Runs on one bigbatch RTX 3090 (the first test drew on the Blackwell card on mscluster110). A row whose draw.json
# exists is skipped, so a resubmitted job resumes. Submit from the cluster repo root:
#
#   sbatch --exclude=$(cat 2-classifier-guidance/scripts/paper1/bigbatch-exclude.txt),mscluster110 \
#       2-classifier-guidance/scripts/paper2/paper2_early_window_identity_test.sbatch
set -uo pipefail
REPO=/home-mscluster/mmolefe/Playground/PhD/concept-composition
cd "$REPO" || { echo "ABORT: no checkout at $REPO"; exit 7; }
P=/datasets/mmolefe/poe_repair_min/paper2
S=2-classifier-guidance/scripts/paper2
L=$S/paper2_launch.sh
RUN=paper2-early-window-identity-test
CHECKS=$P/paper2-first-checks
TEST=$P/$RUN
FIRST=$P/paper2-first-identity-test
CKPT=$P/paper2-early-window-train-u1000/ckpt-500/dial.pt
RANDOM_DIAL=$TEST/random-dial/dial.pt
HEAD=$P/paper2-judge-trained-seenpairs/head.pt
SEEDS=13001:13004
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
echo "[$(date -u +%FT%TZ)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) commit=$(git rev-parse --short HEAD)"
fail() { echo "[$(date -u +%FT%TZ)] STOPPED: $1"; exit "${2:-7}"; }
for f in "$CKPT" "$RANDOM_DIAL" "$HEAD" "$CHECKS/test-pairs.txt" "$CHECKS/ceiling-pairs.txt" "$FIRST/blind/sheet/rules.txt"; do
  [ -s "$f" ] || fail "missing $f"
done
"$PY" -c "import torch,sys; a=torch.load(sys.argv[1],weights_only=False); b=torch.load(sys.argv[2],weights_only=False); print(f'dial norm {a[\"norm\"]:.6f}, random dial norm {b[\"norm\"]:.6f}, from step {a[\"dial_from_step\"]} and {b[\"dial_from_step\"]}'); sys.exit(0 if round(a['norm'],4)==round(b['norm'],4) and a['dial_from_step']==b['dial_from_step'] else 1)" "$CKPT" "$RANDOM_DIAL" \
  || fail "the random dial's norm or first step differs from the dial's"

drawn() { [ -s "$1/draw.json" ] && "$PY" -c "import json,sys; sys.exit(0 if 'finish' in json.load(open(sys.argv[1])) else 1)" "$1/draw.json"; }
row() {   # out ckpt-or-co3 pairs
  local out=$1 ckpt=$2 pairs=$3
  if drawn "$out"; then echo "[$(date -u +%FT%TZ)] $out/draw.json exists, skipped"; return; fi
  [ -e "$out" ] && mv "$out" "$out.part-$(date -u +%Y%m%dT%H%M%S)"
  if [ "$ckpt" = co3 ]; then
    bash "$L" "$RUN" co3 16000 paper2_identity_dial.py draw-co3 --pairs-file "$pairs" --seeds $SEEDS --out "$out" < /dev/null
  else
    bash "$L" "$RUN" co3 16000 paper2_identity_dial.py draw --ckpt "$ckpt" --strength 1 --pairs-file "$pairs" \
      --seeds $SEEDS --out "$out" < /dev/null
  fi || fail "the row $out"
}
row "$TEST/co3" co3 "$CHECKS/test-pairs.txt"
row "$TEST/dial" "$CKPT" "$CHECKS/test-pairs.txt"
row "$TEST/random" "$RANDOM_DIAL" "$CHECKS/test-pairs.txt"
row "$TEST/ceiling-co3" co3 "$CHECKS/ceiling-pairs.txt"
row "$TEST/ceiling-dial" "$CKPT" "$CHECKS/ceiling-pairs.txt"

"$PY" - "$TEST/pictures.csv" co3=test="$TEST/co3/pictures.csv" dial=test="$TEST/dial/pictures.csv" \
    random=test="$TEST/random/pictures.csv" co3=ceiling="$TEST/ceiling-co3/pictures.csv" \
    dial=ceiling="$TEST/ceiling-dial/pictures.csv" <<'PYEOF' || fail "the picture list"
import csv, sys
out, specs = sys.argv[1], sys.argv[2:]
rows = []
for spec in specs:
    row, set_, src = spec.split("=", 2)
    n = 0
    for r in csv.DictReader(open(src)):
        rows.append({"picture": r["picture"], "a": r["a"], "b": r["b"], "row": row, "set": set_,
                     "pair": r.get("pair") or f"{r['a']}|{r['b']}", "seed": r["seed"]})
        n += 1
    print(f"  {row} on {set_}: {n} pictures from {src}")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["picture", "a", "b", "row", "set", "pair", "seed"])
    w.writeheader()
    w.writerows(rows)
print(f"wrote {out}: {len(rows)} pictures")
sys.exit(0 if len(rows) == 240 else 1)
PYEOF

[ -s "$TEST/trained/trained-calls.json" ] || bash "$L" "$RUN" co3 8000 paper2_first_checks.py judge \
    --pictures "$TEST/pictures.csv" --judge-head "$HEAD" --out "$TEST/trained" < /dev/null || fail "the kept judge"

[ -d "$TEST/blind/key" ] || "$PY" "$S/paper2_sheets.py" build --pictures "$TEST/pictures.csv" --seed 3102 \
    --rules-version 4 --out "$TEST/blind" || fail "the sheet did not build"
"$PY" "$S/paper2_sheets.py" check --out "$TEST/blind" || fail "the sheet holds something that unblinds it" 1
cmp "$TEST/blind/sheet/rules.txt" "$FIRST/blind/sheet/rules.txt" && echo "rules.txt byte-identical to the first test's" \
  || fail "rules.txt differs from the first test's" 1
cp "$TEST/blind/key/key.json" "$TEST/key.json"
echo "[$(date -u +%FT%TZ)] FINISHED: 240 pictures; reviewers get $TEST/blind/sheet/ only"
