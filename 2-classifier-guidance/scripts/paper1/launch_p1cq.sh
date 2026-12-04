#!/bin/bash
# Paper 1, P1-cq and its blind sheet (supervisor page, entry 'P1-cm (QI10): BOTH arms PASS'; bars there).
#   P1-cq: the halved schedule (paper1_late_band.py mode 'halved': B442's two applications on steps 0-15, the second application at
#          0.5 on steps 16-31) drawn as the best version: 4 tries per case from P1-aj's seeds (try j starts from seed + 1,000,000 j),
#          the learned-counter pick on the finished picture exactly as P1-bt (paper1_improved_sampler.py pick-finished, on the CPU),
#          on the 626 evaluation touching cases, into /datasets/mmolefe/poe_repair_min/paper1/paper1-p1cq-626/.
#   blind: the halved single try (paper1-p1cm-screen/rows-halved) against B442's single try (paper1-p1ah-screen-b442/rows) on the
#          384 tuning touching cases, built as P1-br and P1-bu were (paper1_tuning_blind.py and paper1_sheets.py, unchanged).
# Code: paper1_late_band.py, paper1_improved_sampler.py, investigation/p1cq_measure.py. Run from inside a worktree pinned at the
# committed code. Modes, in order:
#   bash launch_p1cq.sh draw     three batch jobs, one per asked count k, each stopping at its first failure:
#                                  1. mode 'ones' on the first 128 cases of count k, 4 tries (paper1-p1cq-626/identity-ones-c<k>)
#                                  2. each of the 4 tries against P1-aj's saved try, pixel for pixel (exits 1 on any difference)
#                                  3. mode 'halved' on every case of count k, 4 tries (paper1-p1cq-626/c<k>)
#   bash launch_p1cq.sh reads    CPU, here (as P1-bt): the identity picks and identity.json (byte checks against P1-aj's tries and
#                                P1-bt's picks and pictures, 384 cases; stops on failure); the P1-cq pick (rows/); try 0 linked as
#                                the halved single try on the 626 (halved-try0-626/); the learned read and the blob read (a
#                                labelled extra) of P1-cq, P1-bt, B442's 626 and the halved single try; the table; paired one-sided
#                                exact McNemar on counts right and contact; W&B
#   bash launch_p1cq.sh quality  one batch job: ghosts, colour, KID with intervals, then the guarded classifier on the 626
#   bash launch_p1cq.sh blind    CPU, here: the blind sheet paper1-p1cq-blind-halved-384 (items, build with shuffle seed 1230, pages
#                                of 128 with a 10 percent overlap from seed 1231, leak check, lists and the reviewer brief)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
EVAL="--split $SPLIT --set evaluation --side touching"
BATCH="--no-requeue --partition=batch --exclude=mscluster135,mscluster171,mscluster121,mscluster141 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
F=paper1_late_band.py
I=paper1_improved_sampler.py
R=paper1-p1cq-626
AJ=$P/paper1-p1aj-n4-626
BT=$P/paper1-p1bt-learned-pick-626/rows
B6=$P/paper1-p1bt-learned-pick-626/b442-626
CQ=$P/$R/rows
T0=$P/$R/halved-try0-626
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
OUTF=$P/launch/p1cq.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }

case "${1:-}" in
draw)
  for f in $AJ/c1/tries/try-3/count-1 $AJ/c3/tries/try-3/count-3 $BT/picks.json $P/paper1-methodA-joint4-w192-u48k-centre/interaction.pt \
           $P/paper1-p1ai-counter/counter.pt $SPLIT; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; never overwrite"; exit 3; }
  log "P1-cq draw submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  for k in 1 2 3; do
    ID=$R/identity-ones-c$k
    CMD=($F --mode ones sample --run $ID $EVAL --counts $k --limit 128 --tries 4)
    for j in 0 1 2 3; do
      CMD+=(+ $F identical --a $P/$ID/tries/try-$j --b $AJ/c$k/tries/try-$j --run $R/identity-ones-c$k-same-try$j --expect 128)
    done
    CMD+=(+ $F --mode halved sample --run $R/c$k $EVAL --counts $k --tries 4)
    job=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-c$k $S $R "${CMD[@]}")
    log "P1-cq count $k: identity (mode ones, first 128 cases, 4 tries against P1-aj's) then the halved draw: $job ($R/c$k)"
  done
  ;;
reads)
  for k in 1 2 3; do
    for f in $P/$R/c$k/summary.json $P/$R/identity-ones-c$k/summary.json $P/$R/identity-ones-c$k-same-try3/same.json; do
      [ -e $f ] || { echo "ABORT: missing $f (the draw job for count $k has not finished)"; exit 3; }
    done
  done
  [ ! -e $CQ ] || { echo "ABORT: $CQ exists; never overwrite"; exit 3; }
  log "P1-cq reads (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  export CUDA_VISIBLE_DEVICES=""
  for k in 1 2 3; do
    $PY $HERE/$I pick-finished --run $R/identity-pick-c$k --tries-run $P/$R/identity-ones-c$k --tries 4 $EVAL --counts $k --limit 128
  done
  $PY $HERE/investigation/p1cq_measure.py identity --run $R/identity
  $PY $HERE/$I pick-finished --run $R/rows --tries-run "$P/$R/c{k}" --tries 4 $EVAL --counts 1,2,3
  mkdir -p $T0
  for k in 1 2 3; do ln -s $P/$R/c$k/tries/try-0/count-$k $T0/count-$k; done
  $PY $HERE/$I read-learned --run $R/read-learned --folders $CQ,$BT,$B6,$T0 $EVAL --counts 1,2,3
  $PY $HERE/paper1_count_read.py read --run $R/read-blob-extra --folders $CQ,$BT,$B6,$T0 $EVAL --counts 1,2,3
  $PY $HERE/$I table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
    --methods "B442 single try (626)=$B6;P1-cm halved single try, P1-cq's try 0 (626)=$T0;P1-bt best of 4, learned pick (626)=$BT;P1-cq halved best of 4, learned pick (626)=$CQ"
  for field in counts_right contact; do
    $PY $HERE/$I paired --run $R/paired-$field-vs-bt --read $P/$R/read-learned/count-read.json --a $CQ --b $BT --field $field
    $PY $HERE/$I paired --run $R/paired-$field-vs-b442 --read $P/$R/read-learned/count-read.json --a $CQ,$T0,$BT --b $B6 --field $field
  done
  $PY $HERE/paper1_wandb_read.py --group "method improvements" --run $R/wandb-learned --read $P/$R/read-learned/count-read.json --pictures $CQ \
    --reference $P/$R/read-learned/count-read.json --reference-pictures $BT \
    --title "P1-cq: the halved schedule as the best version (best of 4, learned pick), 626 evaluation cases (learned read)" \
    --notes "paper1_late_band.py mode halved, 4 tries per case from P1-aj's seeds, the learned counter's pick on the finished picture (P1-bt's rule); against P1-bt. Bar: counts right at least 606, contact at least 566, KID at least 25 percent below B442 single try with intervals apart, ghost share at least 0.02 lower." \
    --tags P1-cq,evaluation,learned-read
  log "P1-cq reads done ($R)"
  ;;
quality)
  [ -e $CQ/picks.json ] || { echo "ABORT: missing $CQ/picks.json (run reads first)"; exit 3; }
  [ ! -e $P/$R/quality ] || { echo "ABORT: $P/$R/quality exists; never overwrite"; exit 3; }
  job=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R-quality $S $R/quality \
    investigation/p1cq_measure.py quality --run $R/quality \
    + investigation/p1cq_measure.py classifier --run $R/quality)
  log "P1-cq quality reads and guarded classifier: $job ($R/quality)"
  ;;
blind)
  BR=paper1-p1cq-blind-halved-384
  [ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
  log "P1-cq blind sheet (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  $PY $HERE/paper1_tuning_blind.py items --run $BR --sets b442=paper1-p1ah-screen-b442/rows,p1cm_halved=paper1-p1cm-screen/rows-halved
  $PY $HERE/paper1_sheets.py build --run $BR --items $BR/items.json --rubric without-shadows --shuffle-seed 1230
  $PY $HERE/paper1_sheets.py pages --run $BR --per-page 128 --overlap-percent 10 --overlap-seed 1231
  $PY $HERE/paper1_sheets.py check --run $BR
  $PY $HERE/paper1_tuning_blind.py lists --run $BR
  log "P1-cq blind sheet built ($BR)"
  ;;
*)
  echo "usage: launch_p1cq.sh draw | reads | quality | blind"; exit 2 ;;
esac
