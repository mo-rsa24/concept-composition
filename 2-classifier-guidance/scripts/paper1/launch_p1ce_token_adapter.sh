#!/bin/bash
# Paper 1, P1-ce stage 1: per-object token adapters beside each frozen lone expert (supervisor page, 2026-12-04 03:02 UTC, "the count
# programme"; bars there). Code: paper1_token_adapter.py. Every job runs the committed code from the worktree this file sits in (run it
# from inside a worktree pinned at the commit).
#
#   bash launch_p1ce_token_adapter.sh all   per colour (red, blue), three jobs chained by afterok:
#     (1) batch (RTX 3060), paper1-p1ce-prep-<colour>/: the data cache and its pairing checks (data/), identity at zero
#         initialisation and one update moving only adapter weights (checks/), a 100-update smoke straight and stopped at 50 then
#         resumed, compared (smoke-straight/, smoke-resume/, compare/), the attention-weight check runs (w0.1/, w1/, w10/, 1,500
#         updates each) and the pick (weight/weight.json);
#     (2) bigbatch (RTX 3090), paper1-p1ce-adapter-<colour>/: the training at the picked weight, its update count set from the step
#         time measured over its own first 200 updates to fit 20 GPU-hours (plan.json), stopped at 21.5 GPU-hours whatever happens;
#         resumable (resubmitting the same line continues from state.pt);
#     (3) batch, paper1-p1ce-stage1-<colour>/: the stage 1 read (stage1.json, iou.json, token-maps-step15.png).
#   The two colours' jobs never share data: each reads only its own expert's cache.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141 --export=ALL,FREE_MIN_MIB=9000"
BIG="--no-requeue --partition=bigbatch --exclude=$(cat "$HERE/bigbatch-exclude.txt")"
S=$HERE/paper1_gpu.sbatch
T=paper1_token_adapter.py
OUTF=$P/launch/p1ce.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $P/paper1-methodA-joint4-w192-u48k-centre/train.json $P/paper1-p1ai-counter/counter.pt $P/paper1-first-lone-red/split.json \
         $P/paper1-first-lone-red/mean-empty.pt /datasets/mmolefe/poe_repair_min/loop-6/m10/data/r-full.zip \
         /datasets/mmolefe/poe_repair_min/loop-6/m10/data/b-full.zip; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-ce submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"

case "${1:-}" in
all)
for c in red blue; do
  PREP=paper1-p1ce-prep-$c
  D=$P/$PREP/data/data.pt
  SM="--colour $c --data $D --updates 100 --ckpt-every 50 --log-every 1 --val-every 0 --no-wandb"
  WC=""
  for w in 0.1 1 10; do
    WC="$WC + $T train --run $PREP/w$w --colour $c --data $D --updates 1500 --att-weight $w --val-every 1500 --ckpt-every 1500 --no-wandb"
  done
  pr=$(sbatch --parsable $BATCH --time=04:00:00 --job-name=$PREP $S $PREP \
    $T data --run $PREP/data --colour $c \
    + $T check --run $PREP/checks --colour $c --data $D \
    + $T train --run $PREP/smoke-straight $SM \
    + $T train --run $PREP/smoke-resume $SM --stop-at 50 \
    + $T train --run $PREP/smoke-resume $SM --resume \
    + $T compare --run $PREP/compare --a $PREP/smoke-straight --b $PREP/smoke-resume \
    $WC \
    + $T pick --run $PREP/weight --checks 0.1=$PREP/w0.1,1.0=$PREP/w1,10.0=$PREP/w10)
  log "prep $c (data, checks, smoke and resume, weight check, pick): $pr ($PREP)"
  R=paper1-p1ce-adapter-$c
  tr=$(sbatch --parsable $BIG --time=23:00:00 --dependency=afterok:$pr --job-name=$R $S $R \
    $T train --run $R --colour $c --data $D --budget-hours 20 --gpu-hours-stop 21.5 --resume \
      --att-weight-from $P/$PREP/weight/weight.json \
      --wandb-group "method improvements" --wandb-tags P1-ce,training \
      --wandb-title "P1-ce: per-object token adapter beside the frozen $c expert (stage 1 training)" \
      --wandb-notes "P1-ce: 15 cross-attention layers after the $c expert's self-attention blocks at 16x16 and 8x8, reading 3 object tokens (token i on for i up to the count) and a background token; output maps start at zero; expert frozen; trained on its own 14,500 lone renders with EDM2's denoising loss plus a Hungarian-matched soft-Dice loss pulling each on-token's averaged map onto one object's mask. Stage 1 bar: counts right not below the bare expert's minus 5 (learned counter, 626 cases) and held-out token-to-object IoU at least 0.5.")
  log "training $c: $tr ($R), after $pr"
  Q=paper1-p1ce-stage1-$c
  rd=$(sbatch --parsable $BATCH --time=01:30:00 --dependency=afterok:$tr --job-name=$Q $S $Q \
    $T stage1 --run $Q --colour $c --data $D --adapter $P/$R/adapter-final.pt)
  log "stage 1 read $c: $rd ($Q), after $tr"
done
  ;;
r1)
# CT7 revision 1 (supervisor, 2026-12-04): the stable optimiser (learning rate 5e-5, gradient-norm clipping at 1.0, non-finite updates
# skipped and counted). Everything on batch (RTX 3060), mscluster135 excluded. Reuses each colour's data cache and picked weight from
# paper1-p1ce-prep-<colour>/ (red 0.1, blue 1); new folders end in -r1, the first trainings' folders are kept as they are. Per colour:
# checks on this commit (identity, one update, 100-update smoke and resume) into paper1-p1ce-prep-<colour>-r1/, then the training
# into paper1-p1ce-adapter-<colour>-r1/ (20 GPU-hours by the measured update count, stop at 21.5), then the stage 1 read into
# paper1-p1ce-stage1-<colour>-r1/. At most two of these jobs run at once.
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141,mscluster135 --export=ALL,FREE_MIN_MIB=9000"
for c in red blue; do
  PREP0=paper1-p1ce-prep-$c
  PREP=paper1-p1ce-prep-$c-r1
  D=$P/$PREP0/data/data.pt
  [ -f $D ] && [ -f $P/$PREP0/weight/weight.json ] || { echo "ABORT: missing $D or the picked weight"; exit 3; }
  SM="--colour $c --data $D --updates 100 --ckpt-every 50 --log-every 1 --val-every 0 --no-wandb"
  pr=$(sbatch --parsable $BATCH --time=01:00:00 --job-name=$PREP $S $PREP \
    $T check --run $PREP/checks --colour $c --data $D \
    + $T train --run $PREP/smoke-straight $SM \
    + $T train --run $PREP/smoke-resume $SM --stop-at 50 \
    + $T train --run $PREP/smoke-resume $SM --resume \
    + $T compare --run $PREP/compare --a $PREP/smoke-straight --b $PREP/smoke-resume)
  log "r1 checks $c (identity, one update, smoke and resume): $pr ($PREP)"
  R=paper1-p1ce-adapter-$c-r1
  tr=$(sbatch --parsable $BATCH --time=1-00:00:00 --dependency=afterok:$pr --job-name=$R $S $R \
    $T train --run $R --colour $c --data $D --budget-hours 20 --gpu-hours-stop 21.5 --resume \
      --att-weight-from $P/$PREP0/weight/weight.json \
      --wandb-group "method improvements" --wandb-tags P1-ce,training,CT7-r1 \
      --wandb-title "P1-ce r1: per-object token adapter beside the frozen $c expert, stable optimiser (stage 1 training)" \
      --wandb-notes "P1-ce, CT7 revision 1: as the first training (15 cross-attention layers at 16x16 and 8x8, 3 object tokens and a background token, zero-initialised outputs, expert frozen, own 14,500 lone renders, denoising loss plus Hungarian-matched soft-Dice attention loss) with one change, a stable optimiser: learning rate 5e-5, gradient-norm clipping at 1.0, non-finite updates skipped and counted. Stage 1 bars unchanged.")
  log "r1 training $c: $tr ($R), after $pr"
  Q=paper1-p1ce-stage1-$c-r1
  rd=$(sbatch --parsable $BATCH --time=01:30:00 --dependency=afterok:$tr --job-name=$Q $S $Q \
    $T stage1 --run $Q --colour $c --data $D --adapter $P/$R/adapter-final.pt)
  log "r1 stage 1 read $c: $rd ($Q), after $tr"
done
  ;;
*) echo "usage: bash launch_p1ce_token_adapter.sh all | r1"; exit 2 ;;
esac
