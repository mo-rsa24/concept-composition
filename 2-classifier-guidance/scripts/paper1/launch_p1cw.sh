#!/bin/bash
# Paper 1, P1-cw: P1-ct best of 3 against P1-bt best of 4 on the 626 evaluation touching cases (supervisor page, entry 'P1-cv PASSES';
# P1-cw registered there before any P1-cw pick existed; bar there, read blind by paper1_cw_blind.py). Nothing new is sampled: the
# learned-counter pick exactly as P1-bt (paper1_improved_sampler.py pick-saved, the code that reproduced P1-bt on 626 of 626 in
# P1-cv) over P1-ct's tries 0, 1, 2 only, read from P1-cv's try folders (paper1-p1cv-626/tries/try-<j>), into
# /datasets/mmolefe/poe_repair_min/paper1/paper1-p1cw-626/.
# CPU only, no Slurm. Run from a checkout whose 2-classifier-guidance/scripts/paper1 matches the commit.
#   bash launch_p1cw.sh pick    pick-saved --max-tries 3 over P1-cv's tries (pick-ct-3: best-of-1..3, picks.json); pick-saved
#                               --max-tries 4 over the same tries (pick-ct-4, for the check only); the picker check
#                               (investigation/p1cw_measure.py picker: the 0-to-3 run reproduces P1-cv's picks and pictures on
#                               626 of 626, the 0-to-2 run's best of 3 equals the 0-to-3 run's; stops on failure); rows/count-<k>
#                               links to pick-ct-3/best-of-3 (P1-cw's picked pictures) and rows/picks.json; the learned read and
#                               the blob read (a labelled extra) of P1-cw, P1-bt and P1-cv; the table; paired one-sided exact
#                               McNemar of P1-cw against P1-bt on counts right and contact; compute.json; W&B. The learned read
#                               decides nothing (QI12); the blind read decides.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
EVAL="--split $SPLIT --set evaluation --side touching"
I=paper1_improved_sampler.py
M=investigation/p1cw_measure.py
R=paper1-p1cw-626
CVR=$P/paper1-p1cv-626
BT=$P/paper1-p1bt-learned-pick-626/rows
CV=$CVR/rows
CW=$P/$R/rows
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
OUTF=$P/launch/p1cw.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; the pick must come from committed code"; exit 3; }

case "${1:-}" in
pick)
  for f in $CVR/checks/picker-identity.json $CVR/checks/compute.json $CVR/pick-ct/picks.json $BT/picks.json $SPLIT \
           $P/paper1-p1ai-counter/counter.pt; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
  for k in 1 2 3; do for j in 0 1 2 3; do
    [ -d $CVR/tries/try-$j/count-$k ] || { echo "ABORT: missing $CVR/tries/try-$j/count-$k"; exit 3; }
  done; done
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; never overwrite"; exit 3; }
  mkdir -p $P/launch
  log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
  log "P1-cw pick (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  cd "$WT"
  export CUDA_VISIBLE_DEVICES=""
  $PY $HERE/$I pick-saved --run $R/pick-ct-3 --tries-dir "$CVR/tries/try-{j}" --max-tries 3 $EVAL --counts 1,2,3
  $PY $HERE/$I pick-saved --run $R/pick-ct-4 --tries-dir "$CVR/tries/try-{j}" --max-tries 4 $EVAL --counts 1,2,3
  $PY $HERE/$M picker --run $R/checks
  log "P1-cw picker check passed ($R/checks/picker-identity.json)"
  mkdir -p $CW
  for k in 1 2 3; do ln -s $P/$R/pick-ct-3/best-of-3/count-$k $CW/count-$k; done
  cp $P/$R/pick-ct-3/picks.json $CW/picks.json
  FOLDERS=$CW,$BT,$CV
  $PY $HERE/$I read-learned --run $R/read-learned --folders $FOLDERS $EVAL --counts 1,2,3
  $PY $HERE/paper1_count_read.py read --run $R/read-blob-extra --folders $FOLDERS $EVAL --counts 1,2,3
  $PY $HERE/$I table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
    --methods "P1-bt, B442 best of 4, learned pick (626)=$BT;P1-cw, P1-ct best of 3, learned pick (626)=$CW;P1-cv, P1-ct best of 4, learned pick (626)=$CV"
  for field in counts_right contact; do
    $PY $HERE/$I paired --run $R/paired-$field-vs-bt --read $P/$R/read-learned/count-read.json --a $CW --b $BT --field $field
  done
  $PY $HERE/$M compute --run $R/checks
  $PY $HERE/paper1_wandb_read.py --group "method improvements" --run $R/wandb-learned --read $P/$R/read-learned/count-read.json --pictures $CW \
    --reference $P/$R/read-learned/count-read.json --reference-pictures $BT \
    --title "P1-cw: P1-ct best of 3 (learned pick), 626 evaluation cases (learned read)" \
    --notes "paper1_improved_sampler.py pick-saved over P1-cv's P1-ct tries 0 to 2 only (P1-bt's rule); against P1-bt (B442 best of 4). Bar, blind: counts right not below P1-bt's minus 10, contact not below P1-bt's minus 16. This learned read decides nothing." \
    --tags P1-cw,evaluation,learned-read
  log "P1-cw pick done ($R)"
  ;;
*)
  echo "usage: launch_p1cw.sh pick"; exit 2 ;;
esac
