#!/bin/bash
# Paper 1, P1-bh (supervisor page, 2026-12-03 08:53 UTC; bar there): experts that count right alone, the joint model with the same
# fix, and the decomposition read. Code: paper1_p1bh.py (its docstring holds the fix and the pick rules).
#
#   lone red, lone blue   P1-r's adapters on, tries 0 to 7 at seeds s + 1,000,000 j, 626 touching evaluation seeds; identity checks:
#                         adapters off at try 0 against the original lone folders, adapters on at try 0 against P1-r's eval-s1
#   joint                 the joint model alone, tries 0 to 7; identity: try 0 against paper1-joint-rival/rows
#   decomp (after all three)
#                         pick (learned counter on finished lone pictures, N = 1, 2, 4, 8); compose from the N = 8 pick and from try
#                         0 (adapters only) with the centre-head correction twice per step, no repair; identity: adapters off at try
#                         0 against paper1-methodA-joint4-w192-u48k-centre-twice/rows; the count read; the table; W&B (group
#                         "confounds")
#
#   bash launch_p1bh.sh smoke     every stage at 4 seeds per count and 2 tries, into paper1-p1bh-smoke/ (one batch job)
#   bash launch_p1bh.sh submit    the real jobs
# Run from a worktree pinned at the committed code; that worktree is REPO for every job.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
EVAL="--split $SPLIT --set evaluation --side touching"
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
A=paper1_p1bh.py
CT=$P/paper1-methodA-joint4-w192-u48k-centre-twice/rows
JR=$P/paper1-joint-rival/rows
OUTF=$P/launch/p1bh.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $P/paper1-count-adapter-red/adapter.pt $P/paper1-count-adapter-blue/adapter.pt $P/paper1-count-adapter-red/eval-s1/count-3 \
         $P/paper1-count-adapter-blue/eval-s1/count-3 $P/paper1-p1ai-counter/counter.pt $CT/count-3 $JR/count-3 \
         $P/paper1-methodA-joint4-w192-u48k-centre/interaction.pt $P/paper1-first-lone-red/count-3 $P/paper1-first-lone-blue/count-3; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }

decomp_chain() {   # $1 run, $2 lone-red run, $3 lone-blue run, $4 joint run, $5 extra seed flags, $6 ns, $7 n
  local R=$1 LR=$P/$2 LB=$P/$3 JT=$P/$4 X=$5 NS=$6 N=$7
  echo $A pick --run $R/pick --lone-red $LR --lone-blue $LB --joint $JT --ns $NS $EVAL $X \
    + $A compose --run $R/composed-n$N --adapters on --picks $P/$R/pick/pick.json --n $N $EVAL $X \
    + $A compose --run $R/composed-try0 --adapters on --picks none $EVAL $X \
    + $A compose --run $R/identity-off --adapters off --picks none $EVAL --limit 4 \
    + paper1_best_sampler.py same --a $P/$R/identity-off --b $CT --run $R/identity-off-same \
    + paper1_count_read.py read --run $R/read $EVAL $X \
      --folders $P/$R/composed-n$N,$P/$R/composed-try0,$P/$R/pick/joint-n$N,$P/$R/pick/joint-at-expert-pick-n$N,$CT,$JR \
    + $A table --run $R/table --pick $P/$R/pick/pick.json --read $P/$R/read/count-read.json --n $N \
      --lone-red $LR --lone-blue $LB --joint $JT --composed $P/$R/composed-n$N --composed-try0 $P/$R/composed-try0 $EVAL $X
}

case "${1:-}" in
smoke)
  SM=paper1-p1bh-smoke
  X="--limit 4"
  CH=$(decomp_chain $SM $SM/lone-red $SM/lone-blue $SM/joint "$X" 1,2 2)
  id=$(sbatch --parsable $BATCH --time=01:00:00 --job-name=$SM $S $SM \
    $A lone --colour red --adapters on --tries 0-1 --run $SM/lone-red $EVAL $X \
    + $A lone --colour blue --adapters on --tries 0-1 --run $SM/lone-blue $EVAL $X \
    + $A lone --colour red --adapters off --tries 0 --run $SM/lone-red-s0 $EVAL $X \
    + paper1_best_sampler.py same --a $P/$SM/lone-red-s0/tries/try-0 --b $P/paper1-first-lone-red --run $SM/lone-red-s0-same \
    + paper1_best_sampler.py same --a $P/$SM/lone-red/tries/try-0 --b $P/paper1-count-adapter-red/eval-s1 --run $SM/lone-red-s1-same \
    + $A joint --tries 0-1 --run $SM/joint $EVAL $X \
    + paper1_best_sampler.py same --a $P/$SM/joint/tries/try-0 --b $JR --run $SM/joint-same \
    + $CH)
  log "smoke: $id ($SM, batch)"
  ;;
submit)
  log "submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"
  IDS=""
  for c in red blue; do
    R=paper1-p1bh-lone-$c
    id=$(sbatch --parsable $BATCH --time=04:00:00 --job-name=$R $S $R \
      $A lone --colour $c --adapters on --tries 0-7 --run $R $EVAL \
      + paper1_best_sampler.py same --a $P/$R/tries/try-0 --b $P/paper1-count-adapter-$c/eval-s1 --run $R/same-adapters-on-try0 \
      + $A lone --colour $c --adapters off --tries 0 --run $R/identity-off $EVAL --limit 16 \
      + paper1_best_sampler.py same --a $P/$R/identity-off/tries/try-0 --b $P/paper1-first-lone-$c --run $R/identity-off-same)
    IDS="$IDS:$id"
    log "P1-bh lone $c (adapters on, tries 0-7, 626 seeds): $id"
  done
  R=paper1-p1bh-joint
  id=$(sbatch --parsable $BATCH --time=04:00:00 --job-name=$R $S $R \
    $A joint --tries 0-7 --run $R $EVAL \
    + paper1_best_sampler.py same --a $P/$R/tries/try-0 --b $JR --run $R/same-try0)
  IDS="$IDS:$id"
  log "P1-bh joint model (tries 0-7): $id"
  R=paper1-p1bh-decomp
  CH=$(decomp_chain $R paper1-p1bh-lone-red paper1-p1bh-lone-blue paper1-p1bh-joint "" 1,2,4,8 8)
  id=$(sbatch --parsable $BATCH --dependency=afterok$IDS --time=05:00:00 --job-name=$R $S $R $CH \
    + paper1_wandb_read.py --run $R/wandb-composed --read $P/$R/read/count-read.json --pictures $P/$R/composed-n8 \
      --reference $P/$R/read/count-read.json --reference-pictures $CT --group confounds --tags P1-bh \
      --title "P1-bh: composed from experts that count right alone (adapters, best of 8 lone pick), centre head twice, no repair" \
      --notes "against the centre-head correction twice per step with plain experts on the same 626 seeds" \
    + paper1_wandb_read.py --run $R/wandb-joint --read $P/$R/read/count-read.json --pictures $P/$R/pick/joint-n8 \
      --reference $P/$R/read/count-read.json --reference-pictures $JR --group confounds --tags P1-bh \
      --title "P1-bh: joint model alone with best of 8 picked by the learned counter" \
      --notes "against the joint model alone, single try, on the same 626 seeds")
  log "P1-bh decomposition (after${IDS//:/ }): $id"
  ;;
*) echo "usage: launch_p1bh.sh smoke|submit"; exit 2 ;;
esac
