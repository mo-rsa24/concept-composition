#!/bin/bash
# Paper 1, P1-ac: Method A's correction retrained with the count-adapted experts as its inputs (supervisor page, 2026-12-01 16:41
# UTC entry). One change from the best version (paper1-methodA-joint4-w192-u48k): the red and blue experts carry their P1-r count
# adapters (paper1_adapted_compose.py, strength 1 on examples at sigma 0.189 and above) while the correction trains and samples.
# Training: the 7,274 joint scenes of paper1-pack-joint4-touching/s1, seed 0, width 192, 48,000 updates, batch 64, rate 2e-4,
# monitor every 1,000 updates on 48 tuning touching seeds per count (its sampling also uses the adapted experts, and its reference
# line is the old correction drawn with the adapted experts).
#
#   bash launch_p1ac_adapted_correction.sh pod      on a RunPod 4090 (relaunch.sh item ac): the training only
#   bash launch_p1ac_adapted_correction.sh eval     on the cluster, once interaction.pt is back: two batch jobs, the new correction
#                                                   twice per step and with layout repair r14 h8, adapted experts, on the 384 tuning
#                                                   touching cases, each read and logged against P1-ab's run with the old correction
#   bash launch_p1ac_adapted_correction.sh smoke    on the cluster: one batch job (the inputs check, then 300 updates at batch 16,
#                                                   since a 12 GB batch card cannot hold batch 64 at width 192), then the two eval
#                                                   jobs on 4 seeds per count, all W&B offline
# Code runs from the directory this file sits in (a worktree pinned at the committed code, on the cluster and on the pod alike).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)                       # the checkout this file belongs to
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
R=paper1-p1ac-adapted-correction
OUTF=$P/launch/p1-ac-adapted-correction.submitted.txt
GROUP="count fixes"
BAR="Bar (P1-ac), written before any result: evidence if counts right rise by at least 20 of the 384 tuning touching cases against the same sampler with the adapted experts and the old correction (216 twice per step, 274 with layout repair), with contact down by at most 10 cases; a rise of 10 to 19 is inconclusive; under 10 is a null."
NOTES="Method A's correction retrained with one change from the best version: the red and blue experts carry their count adapters (rank 16; alone they raise both experts right from 411 to 527 of 626) while it trains, so the correction learns from the experts it will be sampled with. Same 7,274 joint scenes, seed 0, width 192, 48,000 updates. Why: inside the old correction the adapters raised counts right by 13 and 18 of 384, short of 20, and the correction had never seen the adapted experts. $BAR"

pod() {   # on the pod, co3 active, W&B offline (scripts/runpod/batch2_pod.sh run); every input at its cluster path
  local GPU; GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0)
  case "$GPU" in *"RTX 4090"*) ;; *) echo "ABORT: card is $GPU; this item runs on RTX 4090 only"; exit 4 ;; esac
  python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 4)" || { echo "ABORT: torch sees no CUDA"; exit 4; }
  for c in red blue; do [ -s $P/paper1-count-adapter-$c/adapter.pt ] && [ -s $P/paper1-count-adapter-$c/pick.json ] \
    || { echo "ABORT: no adapter at $P/paper1-count-adapter-$c"; exit 3; }; done
  export WANDB_DIR=$P/$R
  mkdir -p $P/$R
  [ -s $P/$R/train.json ] && { echo "$R already trained"; exit 0; }
  echo "[$(date -u +%H:%M:%S)] training $R from $(git -C $WT rev-parse --short HEAD 2>/dev/null || echo "code in $HERE")"
  python $HERE/paper1_adapted_compose.py train --adapters on --run $R --gpu-hours-stop 14 \
    --wandb-title "Correction retrained on the count-adapted experts (48,000 updates)" --wandb-notes "$NOTES" \
    --wandb-tags "P1-ac,count-adapters,paper1" --wandb-group "$GROUP" || { echo "FAILED: training"; exit 1; }
  echo "[$(date -u +%H:%M:%S)] P1-ac DONE"
}

# The two reads of a trained correction. LIMIT shrinks them for the smoke test; WB_OFFLINE keeps W&B offline.
eval_jobs() {
  local RUN=$1 CK=$2 DEP=${3:-}
  local S="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit ${LIMIT:-128}"
  local BATCH="--parsable --no-requeue --partition=batch --exclude=mscluster171 --export=ALL,FREE_MIN_MIB=9000${WB_OFFLINE:+,WANDB_MODE=offline}"
  local D=""; [ -n "$DEP" ] && D="--dependency=afterok:$DEP"
  [ -n "$DEP" ] || [ -s "$CK" ] || { echo "REFUSED: no checkpoint at $CK"; exit 3; }
  local M X
  M=$(sbatch $BATCH $D --time=01:30:00 --job-name=$RUN-methodA $HERE/paper1_gpu.sbatch $RUN \
    paper1_adapted_compose.py methodA --adapters on --checkpoint $CK --run $RUN/methodA-rows $S \
    + paper1_count_read.py read --run $RUN/methodA-read --folders $P/$RUN/methodA-rows $S \
    + paper1_wandb_read.py --run $RUN/methodA-wandb --read $P/$RUN/methodA-read/count-read.json \
        --reference $P/paper1-p1ab-methodA/read/count-read.json \
        --title "Retrained correction with count adapters inside Method A (384 tuning cases)" \
        --notes "The correction retrained on the count-adapted experts, sampled twice per step with the adapted experts, beside the old correction with the same adapted experts (counts right 216, contact 348 of 384). $BAR" \
        --tags "P1-ac,screen,paper1,code:$RUN" --group "$GROUP") || { echo "sbatch failed (methodA)"; exit 1; }
  X=$(sbatch $BATCH $D --time=01:30:00 --job-name=$RUN-repair $HERE/paper1_gpu.sbatch $RUN \
    paper1_adapted_compose.py repair --adapters on --checkpoint $CK --run $RUN/repair-rows $S \
    + paper1_count_read.py read --run $RUN/repair-read --folders $P/$RUN/repair-rows $S \
    + paper1_wandb_read.py --run $RUN/repair-wandb --read $P/$RUN/repair-read/count-read.json \
        --reference $P/paper1-p1ab-repair/read/count-read.json \
        --title "Retrained correction with count adapters inside layout repair (384 tuning cases)" \
        --notes "The correction retrained on the count-adapted experts, with layout repair at step 14 held 8 steps and the adapted experts, beside the old correction with the same repair and adapted experts (counts right 274, contact 346 of 384). $BAR" \
        --tags "P1-ac,screen,paper1,code:$RUN" --group "$GROUP") || { echo "sbatch failed (repair)"; exit 1; }
  echo "$(date -u +%FT%TZ) $RUN: methodA $M, repair $X${DEP:+, both after $DEP}" | tee -a $OUTF
}

case "${1:-}" in
  pod)  pod ;;
  eval) export REPO=$WT; eval_jobs $R $P/$R/interaction.pt ;;
  smoke)
    S=paper1-p1ac-smoke-$(date -u +%m%d%H%M); export REPO=$WT; mkdir -p $P/launch
    T=$(sbatch --parsable --no-requeue --partition=batch --exclude=mscluster171 --export=ALL,FREE_MIN_MIB=9000,WANDB_MODE=offline \
      --time=01:30:00 --job-name=$S-train $HERE/paper1_gpu.sbatch $S \
      paper1_adapted_compose.py inputs-check --adapters on --run $S/inputs-check \
      + paper1_adapted_compose.py train --adapters on --run $S --updates 300 --batch 16 --val-every 100 \
        --eval-every 150 --eval-seeds 3 --wandb-title "P1-ac smoke test (300 updates)" --wandb-notes "smoke test, not a result" \
        --wandb-tags "P1-ac,smoke" --wandb-group "$GROUP") || exit 1
    echo "$(date -u +%FT%TZ) smoke training $T" | tee -a $OUTF
    LIMIT=4 WB_OFFLINE=1 eval_jobs $S $P/$S/interaction.pt $T ;;
  *) echo "usage: launch_p1ac_adapted_correction.sh pod | eval | smoke"; exit 2 ;;
esac
