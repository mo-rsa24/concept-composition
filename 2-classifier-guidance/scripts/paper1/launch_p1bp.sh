#!/bin/bash
# Paper 1, P1-bp, the CFGComposer-style baseline (supervisor page, 2026-12-03 11:35 UTC; bar there). Code: paper1_p1bp_cfgcomposer.py.
# Every job runs on the batch partition from a worktree pinned at the committed code (run this file from inside that worktree).
#
#   bash launch_p1bp.sh     two jobs:
#     paper1-p1bp-cfgcomposer   lambda 0.5, 0.7, 0.9 and 1.0 on the 384 tuning touching cases (single try, no repair); both counters
#                               and contact; the choice rule (most counts right on the learned read, ties to the higher contact) on
#                               tuning only; the chosen lambda on the 626 evaluation touching cases; both counters beside Method A twice
#                               per step (single try) and the joint model alone; the paired comparison with one-sided exact McNemar p;
#                               W&B runs in group "closest methods"
#     paper1-p1bp-identity      on the 626: lambda 0 against the plain sum's own code path (same GPU) and the existing plain-sum
#                               pictures; lambda 1 against the joint model's own code path (same GPU) and its existing pictures
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
TUNE="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 128"
EVAL="--split $SPLIT --set evaluation --side touching --counts 1,2,3"
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
F=paper1_p1bp_cfgcomposer.py
W=paper1_wandb_read.py
MA=$P/paper1-methodA-joint4-w192-u48k-twice/rows
JR=$P/paper1-joint-rival/rows
PS=$P/paper1-first-row-plainsum
OUTF=$P/launch/p1bp.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
[ -f "$HERE/$F" ] || { echo "ABORT: $F not in this worktree"; exit 3; }
for f in $MA/count-3 $JR/count-3 $PS/count-3 $P/paper1-joint-rival/validation.json $P/paper1-p1ai-counter/counter.pt $SPLIT; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-bp submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"

R=paper1-p1bp-cfgcomposer
T=$P/$R
TF=$T/tune-l0.5,$T/tune-l0.7,$T/tune-l0.9,$T/tune-l1.0
NB="the blob counter's read (colour components)"
NL="the learned counter's read (P1-ai centre maps)"
BAR="Bar for our claim: Method A twice per step is at least level with the chosen lambda on counts and contact on the 626 (no one-sided McNemar p below 0.05 in the baseline's favour on either)."
main=$(sbatch --parsable $BATCH --time=04:00:00 --job-name=$R $S $R \
  $F sample --run $R/tune-l0.5 --lam 0.5 $TUNE \
  + $F sample --run $R/tune-l0.7 --lam 0.7 $TUNE \
  + $F sample --run $R/tune-l0.9 --lam 0.9 $TUNE \
  + $F sample --run $R/tune-l1.0 --lam 1.0 $TUNE \
  + paper1_count_read.py read --run $R/tune-read --folders $TF $TUNE \
  + paper1_improved_sampler.py read-learned --run $R/tune-read-learned --folders $TF $TUNE \
  + $F table --run $R/tune-table --choose --blob-read $T/tune-read/count-read.json --learned-read $T/tune-read-learned/count-read.json \
      --methods "lambda 0.5=$T/tune-l0.5@0.5;lambda 0.7=$T/tune-l0.7@0.7;lambda 0.9=$T/tune-l0.9@0.9;lambda 1.0 (joint model alone)=$T/tune-l1.0@1.0" \
  + $F sample --run $R/eval-chosen --lam-from $T/tune-table/chosen.json $EVAL \
  + paper1_count_read.py read --run $R/eval-read --folders $T/eval-chosen,$MA,$JR $EVAL \
  + paper1_improved_sampler.py read-learned --run $R/eval-read-learned --folders $T/eval-chosen,$MA,$JR $EVAL \
  + $F table --run $R/eval-table --blob-read $T/eval-read/count-read.json --learned-read $T/eval-read-learned/count-read.json \
      --methods "Method A twice per step=$MA;CFGComposer-style baseline at the chosen lambda=$T/eval-chosen;joint model alone=$JR" \
      --pairs "Method A twice per step|CFGComposer-style baseline at the chosen lambda;CFGComposer-style baseline at the chosen lambda|joint model alone;Method A twice per step|joint model alone" \
  + $W --group "closest methods" --run $R/wandb-tune-l0.5 --read $T/tune-read-learned/count-read.json --pictures $T/tune-l0.5 \
      --reference $T/tune-read-learned/count-read.json --reference-pictures $T/tune-l1.0 \
      --title "CFGComposer-style baseline, lambda 0.5, tuning (learned read)" \
      --notes "P1-bp: D = D_sum + 0.5 (D_joint - D_sum) on the 384 tuning touching cases, single try, no repair; $NL against lambda 1.0 (the joint model alone). Lambda chosen by most counts right on the learned read, ties to contact." \
      --tags P1-bp,tuning,learned-read \
  + $W --group "closest methods" --run $R/wandb-tune-l0.7 --read $T/tune-read-learned/count-read.json --pictures $T/tune-l0.7 \
      --reference $T/tune-read-learned/count-read.json --reference-pictures $T/tune-l1.0 \
      --title "CFGComposer-style baseline, lambda 0.7, tuning (learned read)" \
      --notes "P1-bp: D = D_sum + 0.7 (D_joint - D_sum) on the 384 tuning touching cases, single try, no repair; $NL against lambda 1.0." \
      --tags P1-bp,tuning,learned-read \
  + $W --group "closest methods" --run $R/wandb-tune-l0.9 --read $T/tune-read-learned/count-read.json --pictures $T/tune-l0.9 \
      --reference $T/tune-read-learned/count-read.json --reference-pictures $T/tune-l1.0 \
      --title "CFGComposer-style baseline, lambda 0.9, tuning (learned read)" \
      --notes "P1-bp: D = D_sum + 0.9 (D_joint - D_sum) on the 384 tuning touching cases, single try, no repair; $NL against lambda 1.0." \
      --tags P1-bp,tuning,learned-read \
  + $W --group "closest methods" --run $R/wandb-tune-l1.0 --read $T/tune-read-learned/count-read.json --pictures $T/tune-l1.0 \
      --title "CFGComposer-style baseline, lambda 1.0 (the joint model alone), tuning (learned read)" \
      --notes "P1-bp: lambda 1.0 is the joint model alone through the baseline's code path, 384 tuning touching cases; $NL." \
      --tags P1-bp,tuning,learned-read \
  + $W --group "closest methods" --run $R/wandb-eval-blob --read $T/eval-read/count-read.json --pictures $T/eval-chosen \
      --reference $T/eval-read/count-read.json --reference-pictures $MA \
      --title "CFGComposer-style baseline at the chosen lambda against Method A twice per step, 626 (blob read)" \
      --notes "P1-bp on the 626 evaluation touching cases, single try, no repair, lambda from tune-table/chosen.json; $NB against Method A twice per step. $BAR" \
      --tags P1-bp,evaluation,blob-read \
  + $W --group "closest methods" --run $R/wandb-eval-learned --read $T/eval-read-learned/count-read.json --pictures $T/eval-chosen \
      --reference $T/eval-read-learned/count-read.json --reference-pictures $MA \
      --title "CFGComposer-style baseline at the chosen lambda against Method A twice per step, 626 (learned read)" \
      --notes "P1-bp on the 626, $NL against Method A twice per step. $BAR" \
      --tags P1-bp,evaluation,learned-read)
log "P1-bp tuning, choice, 626, reads, table and W&B: $main ($R)"

R=paper1-p1bp-identity
I=$P/$R
id=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R $S $R \
  $F sample --run $R/lam0 --lam 0 $EVAL \
  + $F reference --run $R/ref-plainsum --kind plainsum $EVAL \
  + $F sample --run $R/lam1 --lam 1 $EVAL \
  + $F reference --run $R/ref-joint --kind joint $EVAL \
  + paper1_rivals.py joint-compare --run $R/lam0-vs-ref-plainsum --a $I/lam0 --b $I/ref-plainsum $EVAL \
  + paper1_rivals.py joint-compare --run $R/lam0-vs-existing-plainsum --a $I/lam0 --b $PS $EVAL \
  + paper1_rivals.py joint-compare --run $R/lam1-vs-ref-joint --a $I/lam1 --b $I/ref-joint $EVAL \
  + paper1_rivals.py joint-compare --run $R/lam1-vs-existing-joint --a $I/lam1 --b $JR $EVAL)
log "P1-bp identity checks (lambda 0 and 1): $id ($R)"
