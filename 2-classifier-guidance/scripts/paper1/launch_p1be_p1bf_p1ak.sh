#!/bin/bash
# Paper 1, P1-be, P1-bf and P1-ak's owed mixed-count read (supervisor page, 2026-12-03 08:41 UTC entry, items 1 to 3; bars there).
#
# P1-be (sampling only): P1-r's count adapters (paper1-count-adapter-red and -blue, rank 16, 5,000 updates) inside B442 (centre-head
#   correction twice per step, layout repair at step 14 held 8) through paper1_adapted_best.py, on the 384 tuning touching cases:
#     identity   adapters attached at strength 0, compared pixel by pixel with B442's screen (paper1-p1ah-screen-b442/rows)
#     single     adapters at strength 1, one try
#     best4      adapters at strength 1, best of 4 picked at step 22 (P1-aj's recipe)
#     read       paper1_count_read.py read over single, best4 (blob pick and learned pick), B442's screen rows and P1-aj's best of 4
#                on the same cases (blob pick and learned pick)
# P1-bf: count adapters retrained with three gaps fixed (paper1_count_adapter_p1bf.py): per expert, draw 1,500 seeds per count from
#   seeds 740,000 (red) and 742,000 (blue) and keep by the learned counter; train rank 16 for 15,000 updates at sigma >= 2.17 (steps 0
#   to 16); pick on the tuning seeds; draw the 626 evaluation seeds; then both experts' read against the bar (560) and, only if it is
#   reached, the 384 screen as in P1-be.
# P1-ak: the two-count centre-head correction's unequal-count pictures (drawn by job 98477 into
#   paper1-p1ak-twocount-centre/mixed/methodA-twice, a folder name it shares with Method A's) read again by paper1_mixed_counts.py
#   read beside the paste, Method A twice per step and P1-s's plain two-count run, through folder links whose names say which is
#   which. Layout repair is not read: it asks one count k of both colours (paper1_layout_repair.plan_repair), so it has no two-count
#   form.
#
#   bash launch_p1be_p1bf_p1ak.sh smoke     every stage at a few seeds, into paper1-p1bf-smoke/ (one batch job)
#   bash launch_p1be_p1bf_p1ak.sh smoke-tail  only its both and screen steps
#   bash launch_p1be_p1bf_p1ak.sh submit    the real jobs
# Run from a worktree pinned at the committed code; that worktree is REPO for every job.
# Ids are appended to /datasets/mmolefe/poe_repair_min/paper1/launch/p1be-p1bf-p1ak.submitted.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
ME="--mean-empty $P/paper1-first-lone-red/mean-empty.pt"
TUNE="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 128"
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
A=paper1_count_adapter_p1bf.py
B442=$P/paper1-p1ah-screen-b442/rows
P1AJ=$P/paper1-p1aj-screen-n4/rows
Q=$P/paper1-mixed-counts
MIX="--seeds 40000-40255 --pairs 1:2,1:3,2:1,2:3,3:1,3:2,1:1,2:2,3:3"
OUTF=$P/launch/p1be-p1bf-p1ak.submitted.txt
# P1-bf training on a 12 GB RTX 3060: batch 64 in one pass ran out of memory (smoke job 99236); two micro-batches of 32 give
# the same gradient per update and peak at 10.0 GiB, about 2.5 seconds an update (smoke job 99237)
MICRO=${MICRO:---micro-batch 32}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $B442/count-3 $P1AJ/count-3 $P/paper1-count-adapter-red/adapter.pt $P/paper1-count-adapter-blue/adapter.pt \
         $P/paper1-p1ai-counter/counter.pt $P/paper1-p1ak-twocount-centre/mixed/methodA-twice/red3-blue2; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }

case "${1:-}" in
smoke)
  SM=paper1-p1bf-smoke
  mkdir -p $P/$SM
  # a stand-in both.json that says the bar was reached, so the screen's sampling path runs in the smoke (smoke folder only)
  echo '{"p1bf_both_right": 999, "count_bar_reached": true, "note": "smoke stand-in, not a result"}' > $P/$SM/fake-both.json
  id=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$SM $S $SM \
    paper1_adapted_best.py --adapters off --run $SM/be-off --split $SPLIT --set tuning --side touching --counts 1 --limit 8 \
    + paper1_best_sampler.py same --a $P/$SM/be-off --b $B442 --counts 1 --run $SM/be-off-same \
    + paper1_adapted_best.py --adapters on --run $SM/be-on --split $SPLIT --set tuning --side touching --counts 3 --limit 4 --tries 2 \
    + $A draw --colour red --run $SM/adapter-red --seeds 740000-740063 \
    + $A filter --colour red --run $SM/adapter-red --keep-per-count 20 \
    + $A train --colour red --run $SM/adapter-red --updates 30 --ckpt-every 10 $MICRO \
    + $A pick --colour red --run $SM/adapter-red --limit 4 \
    + $A read --colour red --run $SM/adapter-red --limit 8 \
    + $A draw --colour blue --run $SM/adapter-blue --seeds 742000-742063 \
    + $A filter --colour blue --run $SM/adapter-blue --keep-per-count 20 \
    + $A train --colour blue --run $SM/adapter-blue --updates 10 --ckpt-every 10 $MICRO \
    + $A pick --colour blue --run $SM/adapter-blue --limit 4 \
    + $A read --colour blue --run $SM/adapter-blue --limit 8 \
    + $A both --run $SM/read --adapter-prefix $SM/adapter --limit 8 \
    + $A screen --run $SM/screen --adapter-prefix $SM/adapter --both-json $P/$SM/fake-both.json --screen-limit 2)
  log "smoke: $id ($SM, batch)"
  ;;
submit)
  log "submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  # ---- P1-be ----
  I=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=paper1-p1be-identity $S paper1-p1be-identity \
    paper1_adapted_best.py --adapters off --run paper1-p1be-identity/rows $TUNE \
    + paper1_best_sampler.py same --a $P/paper1-p1be-identity/rows --b $B442 --run paper1-p1be-identity)
  log "P1-be identity (adapters at strength 0 against B442's screen): $I"
  S1=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=paper1-p1be-single $S paper1-p1be-single \
    paper1_adapted_best.py --adapters on --run paper1-p1be-single/rows $TUNE)
  log "P1-be single try: $S1"
  S4=$(sbatch --parsable $BATCH --time=06:00:00 --job-name=paper1-p1be-best4 $S paper1-p1be-best4 \
    paper1_adapted_best.py --adapters on --run paper1-p1be-best4/rows $TUNE --tries 4 --pick-step 22)
  log "P1-be best of 4: $S4"
  R=$(sbatch --parsable $BATCH --dependency=afterok:$S1:$S4 --time=01:00:00 --job-name=paper1-p1be-read $S paper1-p1be-read \
    paper1_count_read.py read --run paper1-p1be-read $ME \
      --folders $P/paper1-p1be-single/rows,$P/paper1-p1be-best4/rows,$P/paper1-p1be-best4/rows/pick-learned,$B442,$P1AJ,$P1AJ/pick-learned \
      $TUNE)
  log "P1-be read: $R (after $S1 $S4)"

  # ---- P1-ak mixed read, labelled ----
  L=$P/paper1-p1ak-twocount-centre/mixed-labelled
  mkdir -p $L
  ln -sfn $Q/paste $L/paste
  ln -sfn $Q/methodA-twice $L/methodA-twice
  ln -sfn $P/paper1-methodA-joint4-w192-u48k-twocount/mixed/methodA-twice $L/twocount-p1s
  ln -sfn $P/paper1-p1ak-twocount-centre/mixed/methodA-twice $L/twocount-centre-p1ak
  K=$(sbatch --parsable $BATCH --time=01:00:00 --job-name=paper1-p1ak-mixed-read $S paper1-p1ak-twocount-centre \
    paper1_mixed_counts.py read --run paper1-p1ak-twocount-centre/mixed-read-beside-p1s \
      --folders $L/paste,$L/methodA-twice,$L/twocount-p1s,$L/twocount-centre-p1ak --red-dir $Q/lone-red --blue-dir $Q/lone-blue $MIX)
  log "P1-ak mixed read beside P1-s: $K"

  # ---- P1-bf ----
  PICKS=""
  for c in red blue; do
    R=paper1-p1bf-adapter-$c
    D=$(sbatch --parsable $BATCH --time=04:00:00 --job-name=$R-draw $S $R \
      $A draw --colour $c --run $R + $A filter --colour $c --run $R)
    T=$(sbatch --parsable $BATCH --dependency=afterok:$D --time=23:00:00 --job-name=$R-train $S $R \
      $A train --colour $c --run $R $MICRO)
    K=$(sbatch --parsable $BATCH --dependency=afterok:$T --time=08:00:00 --job-name=$R-pick $S $R \
      $A pick --colour $c --run $R + $A read --colour $c --run $R)
    PICKS="$PICKS:$K"
    log "P1-bf $c: draw and filter $D, train $T (after $D), pick and 626 read $K (after $T)"
  done
  F=$(sbatch --parsable $BATCH --dependency=afterok$PICKS:$S1:$S4 --time=06:00:00 --job-name=paper1-p1bf-read $S paper1-p1bf-read \
    $A both --run paper1-p1bf-read + $A screen --run paper1-p1bf-read/screen)
  log "P1-bf both experts' read, then the 384 screen only if both-right reaches 560: $F (after ${PICKS#:} $S1 $S4)"
  ;;
smoke-tail)
  # the smoke's last two steps again, on its existing adapter folders
  SM=paper1-p1bf-smoke
  id=$(sbatch --parsable $BATCH --time=01:00:00 --job-name=$SM-tail $S $SM \
    $A both --run $SM/read --adapter-prefix $SM/adapter --limit 8 \
    + $A screen --run $SM/screen --adapter-prefix $SM/adapter --both-json $P/$SM/fake-both.json --screen-limit 2)
  log "smoke tail: $id ($SM, batch)"
  ;;
*) echo "usage: launch_p1be_p1bf_p1ak.sh smoke|smoke-tail|submit"; exit 2 ;;
esac
