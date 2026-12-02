#!/bin/bash
# Paper 1, P1-ae: a small whole-picture branch G trained beside Method A's frozen correction (paper1_global_branch.py; supervisor page,
# 2026-12-02 01:15 UTC entry, "Global branch (P1-ae)"). Method A's correction (paper1-methodA-joint4-w192-u48k/interaction.pt) is
# loaded and never changed; G (1,663,427 weights, 16 by 16 self-attention over the whole frame, output starting at zero, a fixed noise
# window on sigma 0.28 to 6.5) is added after the correction in each of the two passes per step, and trained through that chain on
# the same 7,274 joint scenes (seed 0, batch 64, rate 2e-4, 48,000 updates, kept checkpoint by validation loss), monitor on.
# Then the 384 tuning touching cases (128 per count) twice per step, read in one call beside Method A twice per step on the same
# cases (paper1-p1u-schedule-uniform/rows: 203 counts right, 356 contact) and logged to W&B against that read.
# Bar (written before the build): counts right at least 20 above Method A twice per step (203) with contact down at most 10; a pass
# goes to the 626 evaluation cases and a blind count, which this script does not run.
#
#   bash launch_p1ae_global_branch.sh submit    training on bigbatch (22 hours, no requeue), then the screen on batch after it
#   bash launch_p1ae_global_branch.sh resume    the same two jobs again; training continues from resume.pt (written every
#                                               1,000 updates) after a time limit or node failure
# Code runs from the checkout this file sits in (a worktree pinned at the committed code), passed to the jobs as REPO.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
R=paper1-p1ae-global-branch
EX=$(cat $HERE/bigbatch-exclude.txt)
SPLIT=$P/paper1-first-lone-red/split.json
F="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 128"
ME="--mean-empty $P/paper1-first-lone-red/mean-empty.pt"
REF=$P/paper1-p1u-schedule-uniform
BATCH="--no-requeue --partition=batch --exclude=mscluster171 --export=ALL,FREE_MIN_MIB=9000"
OUTF=$P/launch/p1-ae-global-branch.submitted.txt
GROUP="count fixes"
TITLE="Small whole-picture branch beside the frozen correction"
BAR="Bar (P1-ae), written before the build: on the 384 tuning touching cases, counts right at least 20 above Method A twice per step (203) with contact down at most 10 (356); a pass goes to the 626 evaluation cases and a blind count."
NOTES="Method A's correction is frozen. A small branch (1.66 million weights) sees the whole picture through self-attention at 16 by 16 and adds its output after the correction in each of the two passes per step, trained through that chain on the same 7,274 joint scenes (seed 0, batch 64, rate 2e-4, 48,000 updates). Its last layer starts at zero, so at the start the model is Method A exactly; its output is weighted by a fixed window on sigma 0.28 to 6.5 (sampler steps 12 to 22, where counts become readable). Why: the correction sees a 38 by 38 window and fixes contact but not counts. $BAR"

[ -d "$REF/rows/count-3" ] && [ -s "$REF/read/count-read.json" ] || { echo "ABORT: no Method A reference at $REF"; exit 3; }
[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
mkdir -p $P/launch $P/logs

case "${1:-}" in
  submit|resume) ;;
  *) echo "usage: launch_p1ae_global_branch.sh submit | resume"; exit 2 ;;
esac

T=$(sbatch --parsable --no-requeue --job-name=$R --time=22:00:00 --exclude=$EX $HERE/paper1_gpu.sbatch $R \
  paper1_global_branch.py train --run $R --positives $P/paper1-pack-joint4-touching/s1 --seed 0 --updates 48000 \
    --resume-every 1000 --gpu-hours-stop 20 --eval-every 1000 --eval-seeds 48 --eval-split $SPLIT \
    --wandb-title "$TITLE" --wandb-notes "$NOTES" --wandb-tags "P1-ae,global-branch,paper1" --wandb-group "$GROUP")
S=$(sbatch --parsable $BATCH --dependency=afterok:$T --time=03:00:00 --job-name=$R-screen $HERE/paper1_gpu.sbatch $R \
  paper1_global_branch.py sample --run $R/rows --checkpoint $P/$R/g.pt $F \
  + paper1_count_read.py read --run $R/read $ME --folders $P/$R/rows,$REF/rows $F \
  + paper1_wandb_read.py --run $R/wandb-read --read $P/$R/read/count-read.json --reference $REF/read/count-read.json \
    --title "$TITLE: 384 tuning cases, twice per step" \
    --notes "$NOTES Read on the 384 tuning touching cases beside Method A twice per step on the same cases (203 counts right, 356 contact)." \
    --tags "P1-ae,global-branch,screen,paper1" --group "$GROUP")
echo "$(date -u +%FT%TZ) $1 from $(git -C "$WT" rev-parse --short HEAD) in $WT: train $T (bigbatch, 22 h), screen $S (batch, after $T)" | tee -a $OUTF
