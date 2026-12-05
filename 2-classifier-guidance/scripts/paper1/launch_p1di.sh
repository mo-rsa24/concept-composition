#!/bin/bash
# Paper 1, P1-di (supervisor page, 2026-12-05 03:55 UTC, entry 'P1-di registered (owner's choice): autoguidance for our experts
# under P1-cz'; bar and prediction there): P1-cz's sampler with EDM2's autoguidance on each expert (paper1_autoguide_look_undo.py),
# the guides from p1di_guide.sbatch. Batch partition (RTX 3060), from a worktree pinned at the committed code, into
# paper1-p1di-screen/. Run this file from inside that worktree.
#
#   bash launch_p1di.sh tune      three jobs:
#        1. identity, placement a: w 1 on the 384 tuning touching cases; must equal P1-cz's screen rows byte for byte
#        2. identity, placement b: the same
#        3. after 1 and 2 pass: P1-cz and the four guided settings (a and b at w 1.5 and 2) on the 33 check cases (check set,
#           touching, first 11 per count), the learned read of all five, and the registered rule: tune/choice.json
#   bash launch_p1di.sh screen    after tune/choice.json is committed as investigation/p1di_choice.json: three jobs:
#        1. the chosen setting on the 384 tuning touching cases (rows-<placement>-w<w>)
#        2. the other placement at its own chosen w on the 384 (rows-<placement>-w<w>-extra)
#        3. after 1 and 2: the learned read, the blob read (extra) and the table of P1-cz's rows and both P1-di sets, then the quality
#           reads (ghosts, colour, KID with intervals) and the guarded classifier (investigation/p1di_measure.py)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
TUNE="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 128"
CHECK="--split $SPLIT --set check --side touching --counts 1,2,3 --limit 11"
BATCH="--no-requeue --partition=batch --exclude=mscluster135,mscluster171,mscluster121,mscluster141 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
X=paper1_autoguide_look_undo.py
H=paper1_halved_look_undo.py
I=paper1_improved_sampler.py
CZ=$P/paper1-p1cz-screen/rows
R=paper1-p1di-screen
OUTF=$P/launch/p1di.submitted.txt
LU="--mode b442-look-undo-both"
STAGE=${1:?tune or screen}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $CZ/count-3 $CZ/summary.json $P/paper1-p1ai-counter/counter.pt $SPLIT \
         $P/paper1-p1di-guide-{red,blue,empty}/network-snapshot-0000250-0.100.pkl; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
CODE=$(git -C "$WT" rev-parse --short HEAD)

case "$STAGE" in
tune)
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; P1-di writes a new folder only"; exit 3; }
  a=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R-identity-a $S $R \
    $X --placement a --guide-weight 1 --late-weight 0.5 sample --run $R/identity-a $LU $TUNE \
    + paper1_look_undo.py same-bytes --run $R/identity-a-same --a $P/$R/identity-a --b $CZ)
  log "P1-di identity, placement a, w 1, against P1-cz's screen rows, from $CODE in $WT: $a ($R/identity-a)"
  b=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R-identity-b $S $R \
    $X --placement b --guide-weight 1 --late-weight 0.5 sample --run $R/identity-b $LU $TUNE \
    + paper1_look_undo.py same-bytes --run $R/identity-b-same --a $P/$R/identity-b --b $CZ)
  log "P1-di identity, placement b, w 1, against P1-cz's screen rows, from $CODE in $WT: $b ($R/identity-b)"
  CHAIN="$H --late-weight 0.5 sample --run $R/tune/p1cz $LU $CHECK"; FOLDERS="$P/$R/tune/p1cz"
  for p in a b; do for w in 1.5 2; do
    CHAIN="$CHAIN + $X --placement $p --guide-weight $w --late-weight 0.5 sample --run $R/tune/$p-w$w $LU $CHECK"
    FOLDERS="$FOLDERS,$P/$R/tune/$p-w$w"
  done; done
  c=$(sbatch --parsable $BATCH --dependency=afterok:$a:$b --time=02:00:00 --job-name=$R-tune $S $R \
    $CHAIN \
    + $I read-learned --run $R/tune/read-learned --folders $FOLDERS $CHECK \
    + $X choose --run $R/tune --learned-read $P/$R/tune/read-learned/count-read.json --grid-root $P/$R/tune --p1cz $P/$R/tune/p1cz)
  log "P1-di tune after $a and $b: P1-cz and a, b at w 1.5, 2 on the 33 check cases, learned read, choice: $c ($R/tune/choice.json)"
  ;;
screen)
  C=$P/$R/tune/choice.json
  [ -e $C ] || { echo "ABORT: no $C"; exit 3; }
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/investigation/p1di_choice.json >/dev/null 2>&1 \
    || { echo "ABORT: the choice is not committed"; exit 3; }
  cmp -s $C "$WT/2-classifier-guidance/scripts/paper1/investigation/p1di_choice.json" \
    || { echo "ABORT: committed choice differs from $C"; exit 3; }
  read -r CP CW EP EW < <(/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python -c \
    "import json;c=json.load(open('$C'));print(c['chosen']['placement'],c['chosen']['w'],c['extra']['placement'],c['extra']['w'])")
  CW=$(printf %g "$CW"); EW=$(printf %g "$EW")
  ROWS=$R/rows-$CP-w$CW; EXTRA=$R/rows-$EP-w$EW-extra
  for d in $ROWS $EXTRA $R/read-learned $R/read-blob-extra $R/table $R/quality; do
    [ ! -e $P/$d ] || { echo "ABORT: $P/$d exists; never overwrite"; exit 3; }
  done
  d1=$(sbatch --parsable $BATCH --time=02:30:00 --job-name=$R-rows $S $R \
    $X --placement $CP --guide-weight $CW --late-weight 0.5 sample --run $ROWS $LU $TUNE)
  log "P1-di screen, chosen setting (placement $CP, w $CW), from $CODE in $WT: $d1 ($ROWS)"
  d2=$(sbatch --parsable $BATCH --time=02:30:00 --job-name=$R-rows-extra $S $R \
    $X --placement $EP --guide-weight $EW --late-weight 0.5 sample --run $EXTRA $LU $TUNE)
  log "P1-di screen, extra (placement $EP at its chosen w $EW), from $CODE in $WT: $d2 ($EXTRA)"
  SETS="p1cz_screen=paper1-p1cz-screen/rows,p1di_chosen=$ROWS,p1di_extra=$EXTRA"
  d3=$(sbatch --parsable $BATCH --dependency=afterok:$d1:$d2 --time=03:30:00 --job-name=$R-read $S $R \
    $I read-learned --run $R/read-learned --folders $CZ,$P/$ROWS,$P/$EXTRA $TUNE \
    + paper1_count_read.py read --run $R/read-blob-extra --folders $CZ,$P/$ROWS,$P/$EXTRA $TUNE \
    + $I table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
        --methods "P1-cz=$CZ;P1-di chosen (placement $CP, w $CW)=$P/$ROWS;P1-di extra (placement $EP, w $EW)=$P/$EXTRA" \
    + investigation/p1di_measure.py quality --run $R/quality --sets $SETS \
    + investigation/p1di_measure.py classifier --run $R/quality --sets $SETS)
  log "P1-di screen reads after $d1 and $d2: learned, blob (extra), table, quality, guarded classifier: $d3 ($R/quality)"
  ;;
*) echo "usage: bash launch_p1di.sh {tune|screen}"; exit 2 ;;
esac
