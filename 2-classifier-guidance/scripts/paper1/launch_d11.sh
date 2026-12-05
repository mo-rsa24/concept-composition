#!/bin/bash
# Paper 1, D11: an object layout as an input to the correction (registration: artifacts/notes/paper-1-investigation/
# review-experiment-designs.md, section 'D11: an object layout as an input to the correction'; bars and predictions there).
# Code: paper1_d11_layout.py (network, trainer, layout chooser, checks, distance read) and paper1_best_sampler.py --correction layout.
# Every job runs the committed code from the worktree this file sits in (run it from inside a worktree pinned at the commit).
# Batch partition (RTX 3060, 12 GB, one-day limit), as P1-cb's fine-tune ran there: the same plan.json (13,000 updates, the control's
# 2 micro-batches of 32, the converted stop of 32.43 hours), the same draws, the same in-training monitor.
#
#   bash launch_d11.sh checks      (A) identities 1 to 3 of the registration: a zero-update D11 run (validation loss at update 0
#                                      against 0.025149), the start as a LayoutNet against the start (no layout, and a layout through
#                                      the zero layout input), update 1 against P1-cb's with every layout left out;
#                                  (B) the fine-tune, paper1-d11-layout, after A succeeds, one part of at most 23 hours (resumable);
#                                  (D) the sampler identities on the 384: P1-cb's interaction-final.pt through --correction layout
#                                      --layout given, and through the unchanged default mode, each against P1-cb's screen rows.
#   bash launch_d11.sh part2 <id>  a second one-day part of the fine-tune after job <id> (afterany), if one part does not finish it.
#   bash launch_d11.sh screen <id> (E) after training job <id> (afterok): refuses unless both sampler identities read 384 of 384
#                                      identical; then the screen's two arms on the 384 with B442's sampler (layout given; no layout),
#                                      the learned and blob reads of B442, P1-cb and both arms, the table, McNemar against P1-cb
#                                      (reported), the distance read, and W&B.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
TUNE="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 128"
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141,mscluster129,mscluster135 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
D=paper1_d11_layout.py
B=paper1_best_sampler.py
PLAN=paper1-p1bz-ca-cb-prep/plan/plan.json
CK=paper1-d11-checks
R=paper1-d11-layout
Q=paper1-d11-screen
CB_FINAL=$P/paper1-p1cb-control/interaction-final.pt
CB=$P/paper1-p1cb-screen/rows
B442=$P/paper1-p1ah-screen-b442/rows
OUTF=$P/launch/d11.submitted.txt
TITLE="D11: the centre-head correction given an object layout (P1-cb's fine-tune plus a layout input)"
NOTES="D11: P1-cb's control fine-tune of paper1-methodA-joint4-w192-u48k-centre (same start, 6,546 scenes, draws, 13,000 updates, loss and centre term) plus a two-channel layout input (red and blue centre maps) through a zero-initialised convolution; 3 in 10 scenes trained without the layout. Screen bar on the 384, B442's sampler, one try, layout given: counts right (learned) at least 302 and contact at least 325; null within 15 of 272; fail contact below 315. Second arm, no layout: within 10 of P1-cb on both."

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $P/$PLAN $CB_FINAL $CB/count-3 $B442/count-3 $P/paper1-p1ai-counter/counter.pt $SPLIT \
         $P/paper1-p1bz-ca-cb-prep/split-control/gpu/update.pt $P/paper1-pack-joint4-touching/centre-maps.pt; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "D11 submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"

train_line() {   # $1: sbatch dependency
  sbatch --parsable $BATCH --time=1-00:00:00 --dependency=$1 --job-name=$R $S $R \
    $D train --run $R --updates-from $PLAN --resume --part-hours 23 \
      --wandb-group "method improvements" --wandb-tags D11,training,batch-3060 --wandb-title "$TITLE" --wandb-notes "$NOTES"
}

case "${1:-}" in
checks)
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; resume it with part2, nothing is overwritten"; exit 3; }
  a=$(sbatch --parsable $BATCH --time=01:00:00 --job-name=$CK $S $CK \
    $D train --run $CK/zero --updates 0 --no-wandb --eval-every 0 \
    + $D check-start --run $CK/check-start --zero-run $CK/zero \
    + $D first-update --run $CK/first-update --plan $PLAN --saved paper1-p1bz-ca-cb-prep/split-control/gpu/update.pt)
  log "identities 1 to 3: $a ($CK/zero, $CK/check-start, $CK/first-update)"
  b=$(train_line afterok:$a)
  log "fine-tune part 1: $b ($R), after afterok:$a"
  d=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$CK-sampler $S $CK \
    $B sample --run $CK/identity-layout --correction layout --checkpoint $CB_FINAL --layout given $TUNE \
    + $B same --run $CK/identity-layout-same --a $P/$CK/identity-layout --b $CB \
    + $B sample --run $CK/identity-centre --checkpoint $CB_FINAL $TUNE \
    + $B same --run $CK/identity-centre-same --a $P/$CK/identity-centre --b $CB)
  log "sampler identities (layout mode with P1-cb's weights, and the default mode, against P1-cb's screen): $d ($CK/identity-*)"
  ;;
part2)
  prev=${2:?give the previous part job id}
  c=$(train_line afterany:$prev)
  log "fine-tune next part: $c ($R), after afterany:$prev"
  ;;
screen)
  tr=${2:?give the job id of the last training part}
  for id in identity-layout-same identity-centre-same; do
    f=$P/$CK/$id/same.json
    [ -e $f ] || { echo "ABORT: $f missing; the sampler identity has not run"; exit 3; }
    python3 -c "import json,sys; t=json.load(open('$f'))['total']; sys.exit(0 if t['pictures']==384 and t['identical']==384 else 1)" \
      || { echo "ABORT: $f is not 384 of 384 identical"; exit 3; }
  done
  GIVEN=$P/$Q/given; NONE=$P/$Q/none
  RL=$P/$Q/read-learned/count-read.json
  W=paper1_wandb_read.py
  F=paper1_improved_sampler.py
  e=$(sbatch --parsable $BATCH --time=02:00:00 --dependency=afterok:$tr --job-name=$Q $S $Q \
    $B sample --run $Q/given --correction layout --checkpoint $P/$R/interaction-final.pt --layout given $TUNE \
    + $B sample --run $Q/none --correction layout --checkpoint $P/$R/interaction-final.pt --layout none $TUNE \
    + $F read-learned --run $Q/read-learned --folders $B442,$CB,$GIVEN,$NONE $TUNE \
    + paper1_count_read.py read --run $Q/read-blob --folders $B442,$CB,$GIVEN,$NONE $TUNE \
    + $F table --run $Q/table --blob-read $P/$Q/read-blob/count-read.json --learned-read $RL \
        --methods "B442=$B442;P1-cb control, trained on=$CB;D11 layout given=$GIVEN;D11 no layout=$NONE" \
    + $F paired --run $Q/paired-counts --read $RL --a $GIVEN,$NONE --b $CB --field counts_right \
    + $F paired --run $Q/paired-contact --read $RL --a $GIVEN,$NONE --b $CB --field contact \
    + $D distances --run $Q/distances --folders "P1-cb=$CB;D11 layout given=$GIVEN;D11 no layout=$NONE" $TUNE \
    + $W --group "method improvements" --run $Q/wandb-given --read $RL --pictures $GIVEN --reference $RL --reference-pictures $CB \
        --title "D11 screen: layout given, against P1-cb (learned read)" --notes "$NOTES" --tags D11,screen,learned-read \
    + $W --group "method improvements" --run $Q/wandb-none --read $RL --pictures $NONE --reference $RL --reference-pictures $CB \
        --title "D11 screen: no layout, against P1-cb (learned read)" --notes "$NOTES" --tags D11,screen,learned-read)
  log "screen, reads, table, McNemar, distances, W&B: $e ($Q), after afterok:$tr"
  ;;
*) echo "usage: bash launch_d11.sh checks | part2 <job id> | screen <training job id>"; exit 2 ;;
esac
