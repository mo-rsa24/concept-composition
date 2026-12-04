#!/bin/bash
# Paper 1, P1-co (CT5c) and P1-cp (CT1b) (supervisor page, entry 'three new angles on the closed count ideas'; bars, w grid and
# selection rule there): B442's sampler with each colour expert's count term amplified inside a mask (paper1_expert_count_push.py).
# Runs on the batch partition (RTX 3060) from a worktree pinned at the committed code (run this file from inside that worktree).
#
#   bash launch_p1co_p1cp.sh tune <co|cp>     one job into paper1-p1<x>-screen/:
#        1. identity: w = 0 on the 384 tuning touching cases; must equal B442's screen rows byte for byte (the job stops otherwise)
#        2. w = 0.5, 1, 2, 4 on the 33 check cases P1-cl used (check set, touching, first 11 per count)
#        3. the learned counter's read of B442 there (P1-cl's tune/b442) and of the four w values
#        4. the registered rule: tune/choice.json (chosen_w null when no w is allowed)
#   bash launch_p1co_p1cp.sh screen <co|cp>   after tune/choice.json is committed: the chosen w on the 384 tuning cases into
#        paper1-p1<x>-screen/rows, the learned read and the blob read (a labelled extra) of B442 and rows, the table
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
F=paper1_expert_count_push.py
I=paper1_improved_sampler.py
B442=$P/paper1-p1ah-screen-b442/rows
B442CHECK=$P/paper1-p1cl-screen/tune/b442
GRID="0.5 1 2 4"
STAGE=${1:?tune or screen}; X=${2:?co or cp}
case "$X" in co|cp) ;; *) echo "usage: bash launch_p1co_p1cp.sh {tune|screen} {co|cp}"; exit 2 ;; esac
R=paper1-p1$X-screen
OUTF=$P/launch/p1co-p1cp.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $B442/count-3 $B442CHECK/count-3 $P/paper1-methodA-joint4-w192-u48k-centre/interaction.pt $P/paper1-p1ai-counter/counter.pt \
         $SPLIT; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }

case "$STAGE" in
tune)
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; never overwrite"; exit 3; }
  CHAIN=""; FOLDERS="$B442CHECK"
  for v in $GRID; do
    CHAIN="$CHAIN + $F --experiment $X --w $v sample --run $R/tune/w-$v $CHECK"; FOLDERS="$FOLDERS,$P/$R/tune/w-$v"
  done
  job=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-tune $S $R \
    $F --experiment $X --w 0 sample --run $R/identity-w0 $TUNE \
    + $F identical --a $P/$R/identity-w0 --b $B442 --run $R/identity-same --expect 384 \
    $CHAIN \
    + $I read-learned --run $R/tune/read-learned --folders $FOLDERS $CHECK \
    + $F choose --experiment $X --run $R/tune --learned-read $P/$R/tune/read-learned/count-read.json --grid ${GRID// /,} \
        --grid-root $P/$R/tune --b442 $B442CHECK)
  log "P1-$X tune from $(git -C "$WT" rev-parse --short HEAD) in $WT: identity w 0, w grid on the 33 check cases, read, choice: $job ($R)"
  ;;
screen)
  C=$P/$R/tune/choice.json
  [ -e $C ] || { echo "ABORT: no $C"; exit 3; }
  git -C "$WT" ls-files --error-unmatch "2-classifier-guidance/scripts/paper1/investigation/p1co_p1cp_choices/p1$X-choice.json" \
    >/dev/null 2>&1 || { echo "ABORT: the choice is not committed"; exit 3; }
  cmp -s $C "$WT/2-classifier-guidance/scripts/paper1/investigation/p1co_p1cp_choices/p1$X-choice.json" \
    || { echo "ABORT: committed choice differs from $C"; exit 3; }
  [ ! -e $P/$R/rows ] || { echo "ABORT: $P/$R/rows exists; never overwrite"; exit 3; }
  W=$(/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python -c "import json;print(json.load(open('$C'))['chosen_w'])")
  [ "$W" != "None" ] || { echo "ABORT: no w chosen; the screen does not run"; exit 3; }
  ROWS=$P/$R/rows
  job=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R $S $R \
    $F --experiment $X --w-from $C sample --run $R/rows $TUNE \
    + $I read-learned --run $R/read-learned --folders $B442,$ROWS $TUNE \
    + paper1_count_read.py read --run $R/read-blob-extra --folders $B442,$ROWS $TUNE \
    + $I table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
        --methods "B442=$B442;P1-$X at w $W=$ROWS")
  log "P1-$X screen at w $W from $(git -C "$WT" rev-parse --short HEAD) in $WT: rows, reads, table: $job ($R)"
  ;;
*) echo "usage: bash launch_p1co_p1cp.sh {tune|screen} {co|cp}"; exit 2 ;;
esac
