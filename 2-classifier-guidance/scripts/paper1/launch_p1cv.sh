#!/bin/bash
# Paper 1, P1-cv: P1-ct inside the best version on the 626 evaluation touching cases (supervisor page, entry 'P1-cu PASSES'; P1-cv
# registered there before any picture existed; bar there, read blind by paper1_cv_blind.py). 4 P1-ct tries per case with the seeds
# P1-bt used (try j starts from seed + 1,000,000 j, P1-aj's rule), the learned-counter pick on the finished picture exactly as P1-bt,
# into /datasets/mmolefe/poe_repair_min/paper1/paper1-p1cv-626/.
# P1-ct is paper1_look_undo.py --mode b442-look-undo-both (code unchanged since commit c2a4ffff), a single-try driver: each try j is
# one run of it with --seeds set to count k's base seeds plus 1,000,000 j, in seed order, so it starts from P1-bt's noise for that
# try, in P1-aj's batches of 128, and saves the picture under P1-aj's file name. Try 0 is P1-cu's P1-ct single try
# (paper1-p1cu-626/rows-c<k>): its seeds are P1-bt's try-0 seeds, which 'draw' checks first (investigation/p1cv_measure.py try0).
# Run from inside a worktree pinned at the committed code. Modes, in order:
#   bash launch_p1cv.sh draw    CPU here: the try-0 seed check (checks/try0-check.json; stops on failure). Then three batch jobs
#                               (RTX 3060), one per asked count k, each stopping at its first failure:
#                                 1. for j = 1, 2, 3: mode b442-undo-all (every step-18 removal undone) on the first 128 cases of
#                                    count k from seeds s + 1,000,000 j (identity-try<j>-c<k>), then same-bytes against P1-aj's
#                                    try j (identity-try<j>-c<k>-same; exits 1 on any difference)
#                                 2. for j = 1, 2, 3: P1-ct on every case of count k from seeds s + 1,000,000 j (try<j>-c<k>)
#   bash launch_p1cv.sh reads   CPU here (as P1-cq's reads): identity.json; link folders tries/try-<j>/count-<k> (P1-ct: try 0 from
#                               P1-cu, tries 1 to 3 drawn here) and b442-tries/try-<j>/count-<k> (P1-aj's tries); pick-saved over
#                               P1-aj's tries (pick-b442/best-of-1..4) and the picker check (picker-identity.json: best of 4 equals
#                               P1-bt's pictures and tries on all 626, best of 1 equals B442's 626; stops on failure); pick-saved
#                               over P1-ct's tries (pick-ct/best-of-1..4); rows/count-<k> links to pick-ct/best-of-4 (P1-cv's
#                               picked pictures); the learned read and the blob read (a labelled extra) of P1-cv, P1-bt and best of
#                               1, 2, 3 for both samplers' tries; the table; paired one-sided exact McNemar against P1-bt on counts
#                               right and contact; compute.json; W&B. The learned read decides nothing (QI12); the blind read decides.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
EVAL="--split $SPLIT --set evaluation --side touching"
BATCH="--no-requeue --partition=batch --exclude=mscluster135,mscluster171,mscluster121,mscluster141 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
X=paper1_look_undo.py
I=paper1_improved_sampler.py
M=investigation/p1cv_measure.py
R=paper1-p1cv-626
AJ=$P/paper1-p1aj-n4-626
BT=$P/paper1-p1bt-learned-pick-626/rows
CU=$P/paper1-p1cu-626
CV=$P/$R/rows
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
OUTF=$P/launch/p1cv.submitted.txt
IDENTITY_CASES=128

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
# count k's evaluation touching seeds plus 1,000,000 j, in seed order, the first $3 of them (all when $3 is 0), comma-separated
seeds_of() { $PY -c "import json,sys; k,j,n=map(int,sys.argv[2:5]); s=sorted(json.load(open(sys.argv[1]))['evaluation'][f'count-{k}']['touching']); s=s[:n] if n else s; print(','.join(str(v+1000000*j) for v in s))" $SPLIT $1 $2 $3; }

case "${1:-}" in
draw)
  for f in $AJ/c1/tries/try-3/count-1 $AJ/c3/tries/try-3/count-3 $BT/picks.json $CU/rows-c3/count-3 $CU/rows-c3/repairs.jsonl \
           $P/paper1-methodA-joint4-w192-u48k-centre/interaction.pt $P/paper1-p1ai-counter/counter.pt $SPLIT; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; never overwrite"; exit 3; }
  log "P1-cv draw from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  (cd "$WT" && CUDA_VISIBLE_DEVICES="" $PY $HERE/$M try0 --run $R/checks)
  log "P1-cv try-0 check passed: P1-cu's rows-c<k> are P1-ct from P1-bt's try-0 seeds ($R/checks/try0-check.json)"
  for k in 1 2 3; do
    CMD=()
    for j in 1 2 3; do
      [ ${#CMD[@]} -eq 0 ] || CMD+=(+)
      CMD+=($X sample --run $R/identity-try$j-c$k --mode b442-undo-all --seeds $(seeds_of $k $j $IDENTITY_CASES) --counts $k
            + $X same-bytes --run $R/identity-try$j-c$k-same --a $P/$R/identity-try$j-c$k --b $AJ/c$k/tries/try-$j --counts $k)
    done
    for j in 1 2 3; do
      CMD+=(+ $X sample --run $R/try$j-c$k --mode b442-look-undo-both --seeds $(seeds_of $k $j 0) --counts $k)
    done
    job=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-c$k $S $R "${CMD[@]}")
    log "P1-cv count $k: identity (tries 1-3, every removal undone, first $IDENTITY_CASES cases, against P1-aj's) then P1-ct tries 1-3: $job ($R/try<j>-c$k)"
  done
  ;;
reads)
  for k in 1 2 3; do
    for j in 1 2 3; do
      for f in $P/$R/try$j-c$k/summary.json $P/$R/identity-try$j-c$k-same/same-bytes.json; do
        [ -e $f ] || { echo "ABORT: missing $f (the draw job for count $k has not finished)"; exit 3; }
      done
    done
  done
  [ ! -e $CV ] || { echo "ABORT: $CV exists; never overwrite"; exit 3; }
  log "P1-cv reads (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
  cd "$WT"
  export CUDA_VISIBLE_DEVICES=""
  $PY $HERE/$M identity --run $R/checks
  for k in 1 2 3; do
    for j in 0 1 2 3; do
      mkdir -p $P/$R/tries/try-$j $P/$R/b442-tries/try-$j
      if [ $j = 0 ]; then src=$CU/rows-c$k/count-$k; else src=$P/$R/try$j-c$k/count-$k; fi
      ln -s $src $P/$R/tries/try-$j/count-$k
      ln -s $AJ/c$k/tries/try-$j/count-$k $P/$R/b442-tries/try-$j/count-$k
    done
  done
  $PY $HERE/$I pick-saved --run $R/pick-b442 --tries-dir "$P/$R/b442-tries/try-{j}" --max-tries 4 $EVAL --counts 1,2,3
  $PY $HERE/$M picker --run $R/checks
  $PY $HERE/$I pick-saved --run $R/pick-ct --tries-dir "$P/$R/tries/try-{j}" --max-tries 4 $EVAL --counts 1,2,3
  mkdir -p $CV
  for k in 1 2 3; do ln -s $P/$R/pick-ct/best-of-4/count-$k $CV/count-$k; done
  cp $P/$R/pick-ct/picks.json $CV/picks.json
  CT1=$P/$R/pick-ct/best-of-1; CT2=$P/$R/pick-ct/best-of-2; CT3=$P/$R/pick-ct/best-of-3
  BB1=$P/$R/pick-b442/best-of-1; BB2=$P/$R/pick-b442/best-of-2; BB3=$P/$R/pick-b442/best-of-3
  FOLDERS=$CV,$BT,$CT1,$CT2,$CT3,$BB1,$BB2,$BB3
  $PY $HERE/$I read-learned --run $R/read-learned --folders $FOLDERS $EVAL --counts 1,2,3
  $PY $HERE/paper1_count_read.py read --run $R/read-blob-extra --folders $FOLDERS $EVAL --counts 1,2,3
  $PY $HERE/$I table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
    --methods "B442 single try, best of 1 (626)=$BB1;B442 best of 2, learned pick (626)=$BB2;B442 best of 3, learned pick (626)=$BB3;P1-bt, B442 best of 4, learned pick (626)=$BT;P1-ct single try, best of 1 (626)=$CT1;P1-ct best of 2, learned pick (626)=$CT2;P1-ct best of 3, learned pick (626)=$CT3;P1-cv, P1-ct best of 4, learned pick (626)=$CV"
  for field in counts_right contact; do
    $PY $HERE/$I paired --run $R/paired-$field-vs-bt --read $P/$R/read-learned/count-read.json --a $CV,$CT1,$CT2,$CT3 --b $BT --field $field
  done
  $PY $HERE/$M compute --run $R/checks
  $PY $HERE/paper1_wandb_read.py --group "method improvements" --run $R/wandb-learned --read $P/$R/read-learned/count-read.json --pictures $CV \
    --reference $P/$R/read-learned/count-read.json --reference-pictures $BT \
    --title "P1-cv: P1-ct as the best version (best of 4, learned pick), 626 evaluation cases (learned read)" \
    --notes "paper1_look_undo.py mode b442-look-undo-both, 4 tries per case from P1-bt's seeds (try 0 is P1-cu's), the learned counter's pick on the finished picture (P1-bt's rule); against P1-bt. Bar, blind: counts right not below P1-bt's minus 10, contact not below P1-bt's minus 16. This learned read decides nothing." \
    --tags P1-cv,evaluation,learned-read
  log "P1-cv reads done ($R)"
  ;;
*)
  echo "usage: launch_p1cv.sh draw | reads"; exit 2 ;;
esac
