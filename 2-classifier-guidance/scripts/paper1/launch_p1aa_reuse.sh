#!/bin/bash
# Paper 1, P1-aa: is the learned interaction a reusable rule? Three two-count corrections on N = 756 touching scenes each, read on
# all nine (red, blue) count pairs. Packs and pool rule: paper1_reuse_packs.py. Bar and prediction: the supervisor's log, 2026-12-01
# 13:58 UTC entry.
#   regime A  756 scenes of (1,1)
#   regime B  189 each of (1,1), (1,2), (2,1), (2,2)
#   regime C  84 each of all nine pairs
# Every training: seed 0, width 192, 12,000 updates, batch 64, two-count, in-training monitor every 1,000 updates; checkpoint kept
# by the trainer's own validation loss (a tenth of the pack, so each regime validates on its own pairs only).
#
#   bash launch_p1aa_reuse.sh pack <A|B|C>     on the cluster (CPU): build paper1-p1aa-reuse-<x>/pack (C needs render 98025 done)
#   bash launch_p1aa_reuse.sh pod <A|B|C>      on a RunPod 4090 (relaunch.sh items aa-a, aa-b, aa-c): the training only
#   bash launch_p1aa_reuse.sh eval <A|B|C>     on the cluster, once interaction.pt is back: three batch jobs (equal pairs on the
#                                              626 evaluation cases, unequal pairs on seeds 40,000 to 40,255, then the summary)
#   bash launch_p1aa_reuse.sh smoke            on the cluster: one batch job, a partial regime C pack, 300 updates at batch 16
#                                              (a 12 GB batch card cannot hold batch 64 at width 192), tiny reads
# Code runs from the directory this file sits in (a worktree pinned at the committed code, on the cluster and on the pod alike).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)                       # the checkout this file belongs to
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
ME="--mean-empty $P/paper1-first-lone-red/mean-empty.pt"
Q=$P/paper1-mixed-counts                                # P1-q: lone red and lone blue on seeds 40,000 to 40,255
N=756
UPDATES=12000
OUTF=$P/launch/p1-aa-interaction-reuse.submitted.txt
REF_READ=$P/paper1-methodA-joint4-w192-u48k-twice/read/count-read.json
REF_PICS=$P/paper1-methodA-joint4-w192-u48k-twice/rows
GROUP="interaction reuse"
BAR="Bar (P1-aa): the contact rule is reusable if regime A's red-meets-blue share on the eight pairs it never saw is at least 0.9 of regime C's on those pairs; below 0.7 it is not; between is inconclusive. Counts are reported per pair against regime C, with no bar."

run_of()   { echo "paper1-p1aa-reuse-$(echo "$1" | tr 'ABC' 'abc')"; }
title_of() {
  case $1 in
    A) echo "Interaction reuse, regime A: trained on 1 red and 1 blue only (756 scenes)" ;;
    B) echo "Interaction reuse, regime B: trained on 1 or 2 objects per colour (756 scenes over 4 count pairs)" ;;
    C) echo "Interaction reuse, regime C: trained on all nine count pairs (756 scenes, 84 each)" ;;
  esac
}
notes_of() {
  local what
  case $1 in
    A) what="every training scene holds 1 red and 1 blue object" ;;
    B) what="training scenes split evenly over (1 red, 1 blue), (1,2), (2,1) and (2,2)" ;;
    C) what="training scenes split evenly over all nine (red, blue) count pairs, 1 to 3 each" ;;
  esac
  echo "A two-count correction (told red's and blue's counts separately), width 192, seed 0, $UPDATES updates, on $N touching scenes in which $what. The three regimes share seed, updates and total scenes, and their scenes are nested (each regime's scenes of a pair are among the next's). Why: to test whether what the correction learns from simple pairings is a rule that carries over to count pairs it never saw. $BAR"
}
regime_ok() { case "${1:-}" in A|B|C) ;; *) echo "regime must be A, B or C"; exit 2 ;; esac; }

pack() {
  local X=$1 R; R=$(run_of $1)
  [ -s $P/$R/pack/pack.json ] && { echo "$R/pack already built"; return 0; }
  /home-mscluster/mmolefe/miniforge3/envs/co3/bin/python $HERE/paper1_reuse_packs.py pack --run $R/pack --regime $X --n $N
}

pod() {   # on the pod, co3 active, W&B offline (scripts/runpod/batch2_pod.sh run); every input at its cluster path
  local X=$1 R; R=$(run_of $1)
  local GPU; GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0)
  case "$GPU" in *"RTX 4090"*) ;; *) echo "ABORT: card is $GPU; these items run on RTX 4090 only"; exit 4 ;; esac
  python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 4)" || { echo "ABORT: torch sees no CUDA"; exit 4; }
  [ -s $P/$R/pack/pack.json ] || { echo "ABORT: no pack at $P/$R/pack"; exit 3; }
  export WANDB_DIR=$P/$R
  mkdir -p $P/$R
  [ -s $P/$R/train.json ] && { echo "$R already trained"; exit 0; }
  echo "[$(date -u +%H:%M:%S)] training $R from $(git -C $WT rev-parse --short HEAD 2>/dev/null || echo "code in $HERE")"
  python $HERE/paper1_interaction.py train --run $R --positives $P/$R/pack --seed 0 --updates $UPDATES --width 192 --two-count \
    --gpu-hours-stop 4 --eval-every 1000 --eval-seeds 48 --eval-reference $P/paper1-methodA-joint4-w192-u48k/interaction.pt \
    --eval-split $SPLIT --wandb-title "$(title_of $X)" --wandb-notes "$(notes_of $X)" \
    --wandb-tags "P1-aa,two-count,interaction-reuse,regime-$X,paper1" --wandb-group "$GROUP" || { echo "FAILED: training"; exit 1; }
  echo "[$(date -u +%H:%M:%S)] P1-aa regime $X DONE"
}

# The nine-pair read of one trained regime. LIMIT and MIXSEEDS shrink it for the smoke test; EXTRA adds sbatch options.
eval_jobs() {
  local X=$1 R=$2 CK=$3 DEP=${4:-}
  local EVAL="--split $SPLIT --set evaluation --side touching --counts 1,2,3${LIMIT:+ --limit $LIMIT}"
  local SEEDS=${MIXSEEDS:-40000-40255} PAIRS=1:2,1:3,2:1,2:3,3:1,3:2
  local BATCH="--parsable --no-requeue --partition=batch --exclude=mscluster171 --export=ALL,FREE_MIN_MIB=9000${WB_OFFLINE:+,WANDB_MODE=offline}"
  local D=""; [ -n "$DEP" ] && D="--dependency=afterok:$DEP"
  [ -n "$DEP" ] || [ -s "$CK" ] || { echo "REFUSED: no checkpoint at $CK"; exit 3; }
  local EQ MX SM
  EQ=$(sbatch $BATCH $D --time=02:00:00 --job-name=$R-equal $HERE/paper1_gpu.sbatch $R \
    paper1_interaction.py sample --run $R/rows --checkpoint $CK --delta-applications 2 $EVAL \
    + paper1_count_read.py read --run $R/read --folders $P/$R/rows $ME $EVAL \
    + paper1_wandb_read.py --run $R/wandb-read --read $P/$R/read/count-read.json --pictures $P/$R/rows \
        --reference $REF_READ --reference-pictures $REF_PICS \
        --title "$(title_of $X | sed 's/:.*//'): read on the 626 equal-count test cases" \
        --notes "The equal-count pairs (1,1), (2,2), (3,3) of P1-aa regime $X, twice per step, beside the best version (Method A twice per step). $BAR" \
        --tags "P1-aa,interaction-reuse,regime-$X,paper1,read" --group "$GROUP") || { echo "sbatch failed (equal)"; exit 1; }
  MX=$(sbatch $BATCH $D --time=03:00:00 --job-name=$R-unequal $HERE/paper1_gpu.sbatch $R \
    paper1_mixed_counts.py methoda --run $R/mixed/methodA-twice --checkpoint $CK --delta-applications 2 --seeds $SEEDS --pairs $PAIRS \
    + paper1_mixed_counts.py read --run $R/mixed/read --folders $P/$R/mixed/methodA-twice \
        --red-dir $Q/lone-red --blue-dir $Q/lone-blue --seeds $SEEDS --pairs $PAIRS) || { echo "sbatch failed (unequal)"; exit 1; }
  SM=$(sbatch $BATCH --dependency=afterok:$EQ:$MX --time=00:30:00 --job-name=$R-summary \
    --export=ALL,FREE_MIN_MIB=1000${WB_OFFLINE:+,WANDB_MODE=offline} $HERE/paper1_gpu.sbatch $R \
    paper1_reuse_packs.py summary --run $R/summary --regime $X \
        --equal-read $P/$R/read/count-read.json --equal-pictures $P/$R/rows \
        --mixed-read $P/$R/mixed/read/mixed-read.json --mixed-pictures $P/$R/mixed/methodA-twice \
        --title "$(title_of $X | sed 's/:.*//'): read on all nine count pairs" \
        --notes "Per count pair: red meets blue and counts right on touching cases, equal pairs on the 626 evaluation cases and unequal pairs on seeds 40,000 to 40,255, with the pairs regime $X never trained on marked. $BAR" \
        --tags "P1-aa,interaction-reuse,regime-$X,paper1,read,per-pair" --group "$GROUP") || { echo "sbatch failed (summary)"; exit 1; }
  echo "$(date -u +%FT%TZ) $R: equal $EQ, unequal $MX, summary $SM (after $EQ and $MX)${DEP:+, all after $DEP}" | tee -a $OUTF
}

case "${1:-}" in
  pack) regime_ok "${2:-}"; pack $2 ;;
  pod)  regime_ok "${2:-}"; pod $2 ;;
  eval) regime_ok "${2:-}"; R=$(run_of $2); REPO=$WT; export REPO; eval_jobs $2 $R $P/$R/interaction.pt ;;
  smoke)
    R=paper1-p1aa-smoke-$(date -u +%m%d%H%M); export REPO=$WT
    T=$(sbatch --parsable --no-requeue --partition=batch --exclude=mscluster171 --export=ALL,FREE_MIN_MIB=9000,WANDB_MODE=offline \
      --time=01:30:00 --job-name=$R-train $HERE/paper1_gpu.sbatch $R \
      paper1_reuse_packs.py pack --run $R/pack --regime C --n $N --partial-pool \
      + paper1_interaction.py train --run $R --positives $P/$R/pack --seed 0 --updates 300 --width 192 --two-count --val-every 100 --batch 16 \
        --eval-every 150 --eval-seeds 3 --eval-reference $P/paper1-methodA-joint4-w192-u48k/interaction.pt --eval-split $SPLIT \
        --wandb-title "P1-aa smoke test (300 updates)" --wandb-notes "smoke test, not a result" --wandb-tags "P1-aa,smoke" \
        --wandb-group "$GROUP") || exit 1
    echo "$(date -u +%FT%TZ) smoke training $T" | tee -a $OUTF
    LIMIT=4 MIXSEEDS=40000-40003 WB_OFFLINE=1 OUTF=$OUTF eval_jobs C $R $P/$R/interaction.pt $T ;;
  *) echo "usage: launch_p1aa_reuse.sh pack|pod|eval <A|B|C>  |  smoke"; exit 2 ;;
esac
