#!/bin/bash
# Paper 1, P1-bm and P1-bn (supervisor page, 2026-12-03 11:08 UTC; bars there; the intended P1-bn rule recorded there before any
# result). Code: paper1_improved_sampler.py. Every job runs on the batch partition from a worktree pinned at the committed code
# (run this file from inside that worktree).
#
#   bash launch_p1bm_p1bn.sh screens          two jobs:
#     paper1-p1bn-screen     P1-bn-agree (the labelled variant), B442 with the agreement rule, single try, 384 tuning touching cases
#     paper1-p1bn-identity   the same wrapper with the rule off, then a pixel comparison against B442's screen rows
#   bash launch_p1bm_p1bn.sh intended <job>   two jobs, the second after <job> (the P1-bn-agree screen) and the first:
#     paper1-p1bn-intended-screen   P1-bn, the intended rule, single try, the same 384 cases
#     paper1-p1bm-screen     P1-bm, the learned counter's pick of P1-aj's four finished tries; try 0 against B442; both counters'
#                            reads of B442, B442 best of 4, P1-bm, P1-bn-agree and P1-bn; the table; six W&B runs
#   bash launch_p1bm_p1bn.sh bt               P1-bt, CPU only, run here (not queued): the P1-bm pick over P1-aj's saved tries on the
#                            626 evaluation cases into paper1-p1bt-learned-pick-626/rows; try 0 against B442's 626; the learned
#                            counter's read (and the blob counter's, a labelled extra) of P1-bt, P1-aj's blob-picked 626 and B442's
#                            626 (b442-626/, links to paper1-p1af-centre-repair-c<k>/rows); the table; W&B
#   bash launch_p1bm_p1bn.sh bv               P1-bv, CPU only, run here: the P1-bt rule over EXP-F-04's saved joint-model tries (with
#                            repair) on the 626 for N = 1 to 5 into paper1-p1bv-joint-learned-pick/; best of 1 against F-04's try 0;
#                            the learned counter's read (blob as a labelled extra) of each N beside P1-bt, B442's 626 and EXP-F-05's
#                            tuned rival (single try, final/ema0.100-0001003-g2.0-r10); the table
#   bash launch_p1bm_p1bn.sh bw               P1-bw: B442's sampler with 4 tries (P1-aj's) using the seed-1 and seed-2 centre-head
#                            corrections (paper1-p1am-centre-s<s>/interaction.pt) on the 626, one batch job per seed and count into
#                            paper1-p1bw-seeds-best4/s<s>/c<k>/; then one job: try 0 against paper1-p1am-centre-s<s>-repair-c<k>/rows,
#                            the P1-bt pick per seed, the learned read (blob a labelled extra) beside P1-bt (seed 0) and the joint
#                            model's same-pick best of 4 (P1-bv), the table, and one-sided exact McNemar on pixel contact
#   bash launch_p1bm_p1bn.sh bx               P1-bx (paper1_counter_guide.py), three batch jobs into paper1-p1bx-screen/: (1) the eta
#                            grid on 33 check cases (11 per count) and the choice; (2) eta 0 on the 384 against B442's screen rows;
#                            (3) after (1), the screen at the chosen eta, both counters' reads beside B442, the table, W&B, and
#                            the blind sheet of P1-bx against B442 with the last round's anchors (no reviewers launched);
#                            "bx screen" submits (3) alone on the existing choice
#   bash launch_p1bm_p1bn.sh cc               P1-cc (paper1_expert_maps.py sample-swap) into paper1-p1cc-screen/: the swap off
#                            against B442's screen rows; the swap with B442's repair (rows-repair) and without it (rows-norepair);
#                            then both counters' reads beside B442, the table, McNemar against B442, and the blind sheet (no reviewers)
#   bash launch_p1bm_p1bn.sh cd               P1-cd (paper1_expert_maps.py sample-maps) into paper1-p1cd-screen/: maps off against
#                            P1-bs's screen rows; maps on; then the reads beside B442 and P1-bs, the table, McNemar, the blind sheet
#   bash launch_p1bm_p1bn.sh cg               P1-cg (sample-agree) into paper1-p1cg-screen/: agreement off against P1-bs's rows;
#                            agreement on; reads beside B442 and P1-bs, table, McNemar against both, blind sheet (no reviewers)
#   bash launch_p1bm_p1bn.sh ch               P1-ch (sample-once) into paper1-p1ch-screen/: B442 with the repair off drawn as the
#                            reference (ref-b442-norepair) and the swap off against it; swap on; reads beside B442 and the
#                            reference, table, McNemar against B442, blind sheet (no reviewers)
#   bash launch_p1bm_p1bn.sh cl               P1-cl (sample-confident) into paper1-p1cl-screen/: (1) B442 on the 33 check cases
#                            (checked against P1-bx's eta 0 there), t = 0.6, 0.7, 0.8, 0.9 on the same cases, the learned read and
#                            the choice (tune/choice.json); (2) t = 0 against P1-bs's rows; (3) after (1), the screen at the chosen
#                            t, reads beside B442 and P1-bs, table, McNemar against both, blind sheet (no reviewers)
#   bash launch_p1bm_p1bn.sh bs               P1-bs, one batch job into paper1-p1bs-screen/: the rule off and a pixel comparison
#                            against B442's screen rows, then removal at step 18 on the 384 tuning cases; both counters' reads of
#                            B442, P1-bn and P1-bs; the table; W&B
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
TUNE="--split $SPLIT --set tuning --side touching --counts 1,2,3 --limit 128"
BATCH="--no-requeue --partition=batch --exclude=mscluster171,mscluster121,mscluster141 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
F=paper1_improved_sampler.py
B442=$P/paper1-p1ah-screen-b442/rows
AJ=$P/paper1-p1aj-screen-n4/rows
BM=$P/paper1-p1bm-screen/rows
BN=$P/paper1-p1bn-screen/rows
BI=$P/paper1-p1bn-intended-screen/rows
OUTF=$P/launch/p1bm-p1bn.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $B442/count-3 $AJ/tries/try-3/count-3 $AJ/repairs.jsonl $P/paper1-methodA-joint4-w192-u48k-centre/interaction.pt \
         $P/paper1-p1ai-counter/counter.pt $SPLIT; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
log "P1-bm and P1-bn submit from $(git -C "$WT" rev-parse --short HEAD) in $WT"

case "${1:-}" in
screens)
R=paper1-p1bn-screen
bn=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R $S $R \
  $F sample --run $R/rows --rule agree $TUNE)
log "P1-bn screen: $bn ($R)"

R=paper1-p1bn-identity
id=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R $S $R \
  $F sample --run $R/rows --rule off $TUNE \
  + paper1_best_sampler.py same --a $P/$R/rows --b $B442 --counts 1,2,3 --run $R/same)
log "P1-bn identity check: $id ($R)"
  ;;
intended)
AGREE=${2:?the P1-bn-agree screen job id}
R=paper1-p1bn-intended-screen
bi=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R $S $R \
  $F sample --run $R/rows --rule intended $TUNE)
log "P1-bn intended screen: $bi ($R)"

R=paper1-p1bm-screen
W=paper1_wandb_read.py
NB="the blob counter's read (colour components)"
NL="the learned counter's read (P1-ai centre maps)"
bm=$(sbatch --parsable $BATCH --time=01:00:00 --dependency=afterok:$AGREE:$bi --job-name=$R $S $R \
  $F pick-finished --run $R/rows --tries-run $AJ --tries 4 $TUNE \
  + paper1_best_sampler.py same --a $AJ/tries/try-0 --b $B442 --counts 1,2,3 --run $R/try0-same \
  + paper1_count_read.py read --run $R/read --folders $B442,$AJ,$BM,$BN,$BI $TUNE \
  + $F read-learned --run $R/read-learned --folders $B442,$AJ,$BM,$BN,$BI $TUNE \
  + $F table --run $R/table --blob-read $P/$R/read/count-read.json --learned-read $P/$R/read-learned/count-read.json \
      --methods "B442=$B442;B442 best of 4 (blob pick at step 22)=$AJ;P1-bm best of 4 (learned pick on finished)=$BM;P1-bn-agree (variant, both counters agree)=$BN;P1-bn (intended rule)=$BI" \
  + $W --group "method improvements" --run $R/wandb-bm-blob --read $P/$R/read/count-read.json --pictures $BM --reference $P/$R/read/count-read.json \
      --reference-pictures $AJ --title "Best of 4 picked by the learned counter on the finished picture (blob read)" \
      --notes "P1-bm: B442's four finished tries, picked by $NL; scored by $NB against B442 best of 4 picked by the blob counter at step 22. Bar: +20 counts right on the blob read, contact down at most 10." \
      --tags P1-bm,screen,blob-read \
  + $W --group "method improvements" --run $R/wandb-bm-learned --read $P/$R/read-learned/count-read.json --pictures $BM --reference $P/$R/read-learned/count-read.json \
      --reference-pictures $AJ --title "Best of 4 picked by the learned counter on the finished picture (learned read)" \
      --notes "P1-bm scored by $NL, which also did the picking, so this read is true by construction for picked cases; reported beside the blob read." \
      --tags P1-bm,screen,learned-read \
  + $W --group "method improvements" --run $R/wandb-bn-agree-blob --read $P/$R/read/count-read.json --pictures $BN --reference $P/$R/read/count-read.json \
      --reference-pictures $B442 --title "P1-bn-agree: layout repair that acts only when both counters agree (blob read)" \
      --notes "P1-bn-agree (labelled variant): B442 single try, repair at step 14 acting per colour only when the learned and blob counters agree on missing or extra; scored by $NB against B442. Bar: +20 counts right on the learned read and not lower on the blob read, contact down at most 10, too-many failures down by a third on the learned read." \
      --tags P1-bn-agree,screen,blob-read \
  + $W --group "method improvements" --run $R/wandb-bn-agree-learned --read $P/$R/read-learned/count-read.json --pictures $BN --reference $P/$R/read-learned/count-read.json \
      --reference-pictures $B442 --title "P1-bn-agree: layout repair that acts only when both counters agree (learned read)" \
      --notes "P1-bn-agree scored by $NL against B442." --tags P1-bn-agree,screen,learned-read \
  + $W --group "method improvements" --run $R/wandb-bn-intended-blob --read $P/$R/read/count-read.json --pictures $BI --reference $P/$R/read/count-read.json \
      --reference-pictures $B442 --title "P1-bn: layout repair that pastes only when both counters agree and removes on the learned counter's extra (blob read)" \
      --notes "P1-bn (intended rule): B442 single try; at step 14 a copy is pasted only when both counters read a colour short, and the smallest of the learned counter's objects are removed whenever it reads an extra; scored by $NB against B442. Bar: +20 counts right on the learned read and not lower on the blob read, contact down at most 10, too-many failures down by a third on the learned read." \
      --tags P1-bn,screen,blob-read \
  + $W --group "method improvements" --run $R/wandb-bn-intended-learned --read $P/$R/read-learned/count-read.json --pictures $BI --reference $P/$R/read-learned/count-read.json \
      --reference-pictures $B442 --title "P1-bn: layout repair that pastes only when both counters agree and removes on the learned counter's extra (learned read)" \
      --notes "P1-bn (intended rule) scored by $NL against B442." --tags P1-bn,screen,learned-read)
log "P1-bm pick, reads, table and W&B: $bm ($R), after $AGREE and $bi"
  ;;
bt)
R=paper1-p1bt-learned-pick-626
EVAL="--split $SPLIT --set evaluation --side touching --counts 1,2,3"
AJ6=$P/paper1-p1aj-n4-626
BT=$P/$R/rows
B6=$P/$R/b442-626
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
for k in 1 2 3; do [ -e $B6/count-$k ] || { echo "ABORT: missing $B6/count-$k (links to paper1-p1af-centre-repair-c$k/rows)"; exit 3; }; done
log "P1-bt (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
cd "$WT"
export CUDA_VISIBLE_DEVICES=""
$PY $HERE/$F pick-finished --run $R/rows --tries-run "$AJ6/c{k}" --tries 4 $EVAL
for k in 1 2 3; do $PY $HERE/paper1_best_sampler.py same --a $AJ6/c$k/tries/try-0 --b $B6 --counts $k --run $R/try0-same-c$k; done
$PY $HERE/$F read-learned --run $R/read-learned --folders $BT,$AJ6/rows,$B6 $EVAL
$PY $HERE/paper1_count_read.py read --run $R/read-blob-extra --folders $BT,$AJ6/rows,$B6 $EVAL
$PY $HERE/$F table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
  --methods "B442 (626)=$B6;B442 best of 4, blob pick at step 22 (626)=$AJ6/rows;P1-bt best of 4, learned pick on finished (626)=$BT"
$PY $HERE/paper1_wandb_read.py --group "method improvements" --run $R/wandb-learned --read $P/$R/read-learned/count-read.json --pictures $BT \
  --reference $P/$R/read-learned/count-read.json --reference-pictures $AJ6/rows \
  --title "P1-bt: best of 4 picked by the learned counter on the finished picture, 626 evaluation cases (learned read)" \
  --notes "P1-aj's saved four tries on the 626, re-picked by the learned counter on the finished picture (CPU only); scored by the learned counter against the blob-picked best of 4. Claim bar (blind): above 514 with one-sided exact McNemar p below 0.05." \
  --tags P1-bt,evaluation,learned-read
$PY $HERE/paper1_wandb_read.py --group "method improvements" --run $R/wandb-blob-extra --read $P/$R/read-blob-extra/count-read.json --pictures $BT \
  --reference $P/$R/read-blob-extra/count-read.json --reference-pictures $AJ6/rows \
  --title "P1-bt: best of 4 picked by the learned counter, 626 evaluation cases (blob read, extra)" \
  --notes "The blob counter's read of P1-bt, a labelled extra; the blob counter is retired as a scorer." --tags P1-bt,evaluation,blob-read-extra
log "P1-bt done ($R)"
  ;;
bv)
R=paper1-p1bv-joint-learned-pick
EVAL="--split $SPLIT --set evaluation --side touching --counts 1,2,3"
F4=$P/paper1-exp-f04-matched-compute
F5=$P/paper1-exp-f05-rival-tuning/final/ema0.100-0001003-g2.0-r10
BT=$P/paper1-p1bt-learned-pick-626/rows
B6=$P/paper1-p1bt-learned-pick-626/b442-626
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
for f in $F4/try-4/count-3 $F5/count-3 $BT/count-3 $B6/count-3; do [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
log "P1-bv (CPU, $(hostname -s)) from $(git -C "$WT" rev-parse --short HEAD)"
cd "$WT"
export CUDA_VISIBLE_DEVICES=""
$PY $HERE/$F pick-saved --run $R --tries-dir "$F4/try-{j}" --max-tries 5 $EVAL
$PY $HERE/paper1_best_sampler.py same --a $P/$R/best-of-1 --b $F4/try-0 --counts 1,2,3 --run $R/best-of-1-same
J=$P/$R/best-of
$PY $HERE/$F read-learned --run $R/read-learned --folders $B6,$BT,${J}-1,${J}-2,${J}-3,${J}-4,${J}-5,$F5 $EVAL
$PY $HERE/paper1_count_read.py read --run $R/read-blob-extra --folders $B6,$BT,${J}-1,${J}-2,${J}-3,${J}-4,${J}-5,$F5 $EVAL
$PY $HERE/$F table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
  --methods "B442 (626)=$B6;P1-bt, B442 best of 4, learned pick=$BT;joint model with repair, learned pick, best of 1=${J}-1;best of 2=${J}-2;best of 3=${J}-3;best of 4=${J}-4;best of 5=${J}-5;tuned joint model (EXP-F-05), single try=$F5"
log "P1-bv done ($R)"
  ;;
bw)
R=paper1-p1bw-seeds-best4
EVAL="--split $SPLIT --set evaluation --side touching"
BT=$P/paper1-p1bt-learned-pick-626/rows
JB4=$P/paper1-p1bv-joint-learned-pick/best-of-4
for f in $P/paper1-p1am-centre-s1/interaction.pt $P/paper1-p1am-centre-s2/interaction.pt $BT/count-3 $JB4/count-3; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
IDS=""
for sd in 1 2; do for k in 1 2 3; do
  id=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R-s$sd-c$k $S $R \
    paper1_best_sampler.py sample --run $R/s$sd/c$k --checkpoint $P/paper1-p1am-centre-s$sd/interaction.pt $EVAL --counts $k --tries 4)
  IDS="$IDS:$id"; log "P1-bw seed $sd count $k: $id ($R/s$sd/c$k)"
done; done
CHAIN=""
for sd in 1 2; do for k in 1 2 3; do
  CHAIN="$CHAIN + paper1_best_sampler.py same --a $P/$R/s$sd/c$k/tries/try-0 --b $P/paper1-p1am-centre-s$sd-repair-c$k/rows --counts $k --run $R/s$sd/try0-same-c$k"
done; done
for sd in 1 2; do
  CHAIN="$CHAIN + $F pick-finished --run $R/s$sd/rows --tries-run $P/$R/s$sd/c{k} --tries 4 $EVAL --counts 1,2,3"
done
S1=$P/$R/s1/rows; S2=$P/$R/s2/rows
rd=$(sbatch --parsable $BATCH --time=01:00:00 --dependency=afterok$IDS --job-name=$R-read $S $R \
  ${CHAIN# + } \
  + $F read-learned --run $R/read-learned --folders $BT,$S1,$S2,$JB4 $EVAL --counts 1,2,3 \
  + paper1_count_read.py read --run $R/read-blob-extra --folders $BT,$S1,$S2,$JB4 $EVAL --counts 1,2,3 \
  + $F table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
      --methods "P1-bt, seed 0, best of 4, learned pick=$BT;seed 1, best of 4, learned pick=$S1;seed 2, best of 4, learned pick=$S2;joint model with repair, best of 4, learned pick (P1-bv)=$JB4" \
  + $F paired --run $R/paired-contact --read $P/$R/read-learned/count-read.json --a $BT,$S1,$S2 --b $JB4 --field contact)
log "P1-bw checks, picks, reads, table and McNemar: $rd ($R), after$IDS"
  ;;
bx)
R=paper1-p1bx-screen
G=paper1_counter_guide.py
GRID="0,100000,300000,1000000,3000000,10000000,30000000"
CHECK="--split $SPLIT --set check --side touching --counts 1,2,3 --limit 11"
BX=$P/$R/rows
CHAIN=""; FOLDERS=""
for v in ${GRID//,/ }; do
  CHAIN="$CHAIN + $G sample --run $R/tune/eta-$v --guide-eta $v $CHECK"; FOLDERS="$FOLDERS,$P/$R/tune/eta-$v"
done
if [ "${2:-}" = "screen" ]; then          # the screen alone, on the existing choice (tune/choice/choice.json)
  [ -f $P/$R/tune/choice/choice.json ] || { echo "ABORT: no $P/$R/tune/choice/choice.json"; exit 3; }
  AFTER=""
else
tune=$(sbatch --parsable $BATCH --time=03:00:00 --job-name=$R-tune $S $R ${CHAIN# + } \
  + $F read-learned --run $R/tune/read-learned --folders ${FOLDERS#,} $CHECK \
  + $G choose --run $R/tune/choice --learned-read $P/$R/tune/read-learned/count-read.json --grid $GRID --grid-root $P/$R/tune)
log "P1-bx eta grid on the check cases: $tune ($R/tune)"
idn=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R-identity $S $R \
  $G sample --run $R/identity-eta0 --guide-eta 0 $TUNE \
  + paper1_best_sampler.py same --a $P/$R/identity-eta0 --b $B442 --counts 1,2,3 --run $R/identity-same)
log "P1-bx identity (eta 0): $idn ($R/identity-eta0)"
AFTER="--dependency=afterok:$tune"
fi
scr=$(sbatch --parsable $BATCH --time=03:00:00 $AFTER --job-name=$R-screen $S $R \
  $G sample --run $R/rows --guide-eta-from $P/$R/tune/choice/choice.json $TUNE \
  + $F read-learned --run $R/read-learned --folders $B442,$BX $TUNE \
  + paper1_count_read.py read --run $R/read-blob-extra --folders $B442,$BX $TUNE \
  + $F table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
      --methods "B442=$B442;P1-bx (counter-guided, one try)=$BX" \
  + $F paired --run $R/paired-counts --read $P/$R/read-learned/count-read.json --a $BX --b $B442 --field counts_right \
  + $F paired --run $R/paired-contact --read $P/$R/read-learned/count-read.json --a $BX --b $B442 --field contact \
  + paper1_wandb_read.py --group "method improvements" --run $R/wandb-learned --read $P/$R/read-learned/count-read.json --pictures $BX \
      --reference $P/$R/read-learned/count-read.json --reference-pictures $B442 \
      --title "P1-bx: one try steered by the learned counter's gradient at steps 10 to 20 (learned read)" \
      --notes "P1-bx: B442 single try plus one gradient step on x per step 10 to 20 toward the asked count's centre maps, eta from the check-case grid; scored by the learned counter, which also steers (blind claim needed). Gate: +40 counts right over B442 (275), contact down at most 10, compute at most 2x." \
      --tags P1-bx,screen,learned-read \
  + paper1_tuning_blind.py items --run $R/blind --sets b442=$B442,steered=$BX \
  + paper1_sheets.py build --run $R/blind --items $P/$R/blind/items.json --rubric without-shadows --shuffle-seed 1204 \
  + paper1_sheets.py pages --run $R/blind --per-page 128 --overlap-percent 10 --overlap-seed 1205 \
  + paper1_sheets.py check --run $R/blind \
  + paper1_tuning_blind.py lists --run $R/blind)
log "P1-bx screen, reads, table, W&B and blind sheet: $scr ($R) ${AFTER:-on the existing choice}"
  ;;
cc)
R=paper1-p1cc-screen
X=paper1_expert_maps.py
CR=$P/$R/rows-repair; CN=$P/$R/rows-norepair
a=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R-identity $S $R \
  $X sample-swap --run $R/identity-off --swap off --repair on $TUNE \
  + paper1_best_sampler.py same --a $P/$R/identity-off --b $B442 --counts 1,2,3 --run $R/identity-same)
b=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R-repair $S $R $X sample-swap --run $R/rows-repair --swap on --repair on $TUNE)
c=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R-norepair $S $R $X sample-swap --run $R/rows-norepair --swap on --repair off $TUNE)
r=$(sbatch --parsable $BATCH --time=01:00:00 --dependency=afterok:$b:$c --job-name=$R-read $S $R \
  $F read-learned --run $R/read-learned --folders $B442,$CR,$CN $TUNE \
  + paper1_count_read.py read --run $R/read-blob-extra --folders $B442,$CR,$CN $TUNE \
  + $F table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
      --methods "B442=$B442;P1-cc label swap, with repair at step 14=$CR;P1-cc label swap, no repair=$CN" \
  + $F paired --run $R/paired-counts --read $P/$R/read-learned/count-read.json --a $CR,$CN --b $B442 --field counts_right \
  + $F paired --run $R/paired-contact --read $P/$R/read-learned/count-read.json --a $CR,$CN --b $B442 --field contact \
  + paper1_tuning_blind.py items --run $R/blind --sets b442=$B442,swap_repair=$CR,swap_norepair=$CN \
  + paper1_sheets.py build --run $R/blind --items $P/$R/blind/items.json --rubric without-shadows --shuffle-seed 1206 \
  + paper1_sheets.py pages --run $R/blind --per-page 128 --overlap-percent 10 --overlap-seed 1207 \
  + paper1_sheets.py check --run $R/blind \
  + paper1_tuning_blind.py lists --run $R/blind)
log "P1-cc identity $a, with repair $b, without repair $c, reads, table, McNemar and blind sheet $r ($R)"
  ;;
cd)
R=paper1-p1cd-screen
X=paper1_expert_maps.py
BSR=$P/paper1-p1bs-screen/rows
CD=$P/$R/rows
a=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R-identity $S $R \
  $X sample-maps --run $R/identity-maps-off --maps off $TUNE \
  + paper1_best_sampler.py same --a $P/$R/identity-maps-off --b $BSR --counts 1,2,3 --run $R/identity-same)
b=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R-maps $S $R $X sample-maps --run $R/rows --maps on $TUNE)
r=$(sbatch --parsable $BATCH --time=01:00:00 --dependency=afterok:$b --job-name=$R-read $S $R \
  $F read-learned --run $R/read-learned --folders $B442,$BSR,$CD $TUNE \
  + paper1_count_read.py read --run $R/read-blob-extra --folders $B442,$BSR,$CD $TUNE \
  + $F table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
      --methods "B442=$B442;P1-bs (removal at step 18)=$BSR;P1-cd repair placed by the experts' maps=$CD" \
  + $F paired --run $R/paired-counts --read $P/$R/read-learned/count-read.json --a $CD,$BSR --b $B442 --field counts_right \
  + $F paired --run $R/paired-contact --read $P/$R/read-learned/count-read.json --a $CD,$BSR --b $B442 --field contact \
  + paper1_tuning_blind.py items --run $R/blind --sets b442=$B442,mapped=$CD \
  + paper1_sheets.py build --run $R/blind --items $P/$R/blind/items.json --rubric without-shadows --shuffle-seed 1208 \
  + paper1_sheets.py pages --run $R/blind --per-page 128 --overlap-percent 10 --overlap-seed 1209 \
  + paper1_sheets.py check --run $R/blind \
  + paper1_tuning_blind.py lists --run $R/blind)
log "P1-cd identity $a, maps on $b, reads, table, McNemar and blind sheet $r ($R)"
  ;;
cg)
R=paper1-p1cg-screen
X=paper1_expert_maps.py
BSR=$P/paper1-p1bs-screen/rows
CG=$P/$R/rows
a=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R-identity $S $R \
  $X sample-agree --run $R/identity-agree-off --agree off $TUNE \
  + paper1_best_sampler.py same --a $P/$R/identity-agree-off --b $BSR --counts 1,2,3 --run $R/identity-same)
b=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R-agree $S $R $X sample-agree --run $R/rows --agree on $TUNE)
r=$(sbatch --parsable $BATCH --time=01:00:00 --dependency=afterok:$b --job-name=$R-read $S $R \
  $F read-learned --run $R/read-learned --folders $B442,$BSR,$CG $TUNE \
  + paper1_count_read.py read --run $R/read-blob-extra --folders $B442,$BSR,$CG $TUNE \
  + $F table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
      --methods "B442=$B442;P1-bs (removal at step 18)=$BSR;P1-cg (removal at step 18 only when both counters read over)=$CG" \
  + $F paired --run $R/paired-counts --read $P/$R/read-learned/count-read.json --a $CG,$BSR --b $B442 --field counts_right \
  + $F paired --run $R/paired-contact --read $P/$R/read-learned/count-read.json --a $CG,$BSR --b $B442 --field contact \
  + $F paired --run $R/paired-counts-vs-p1bs --read $P/$R/read-learned/count-read.json --a $CG --b $BSR --field counts_right \
  + $F paired --run $R/paired-contact-vs-p1bs --read $P/$R/read-learned/count-read.json --a $CG --b $BSR --field contact \
  + paper1_tuning_blind.py items --run $R/blind --sets b442=$B442,agreed=$CG \
  + paper1_sheets.py build --run $R/blind --items $P/$R/blind/items.json --rubric without-shadows --shuffle-seed 1210 \
  + paper1_sheets.py pages --run $R/blind --per-page 128 --overlap-percent 10 --overlap-seed 1211 \
  + paper1_sheets.py check --run $R/blind \
  + paper1_tuning_blind.py lists --run $R/blind)
log "P1-cg identity $a, agreement on $b, reads, table, McNemar and blind sheet $r ($R)"
  ;;
ch)
R=paper1-p1ch-screen
X=paper1_expert_maps.py
REF=$P/$R/ref-b442-norepair
CH=$P/$R/rows
a=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R-identity $S $R \
  paper1_best_sampler.py sample --run $R/ref-b442-norepair --repair-steps -1 $TUNE \
  + $X sample-once --run $R/identity-swap-off --swap off $TUNE \
  + paper1_best_sampler.py same --a $P/$R/identity-swap-off --b $REF --counts 1,2,3 --run $R/identity-same)
b=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R-swap $S $R $X sample-once --run $R/rows --swap on $TUNE)
r=$(sbatch --parsable $BATCH --time=01:00:00 --dependency=afterok:$a:$b --job-name=$R-read $S $R \
  $F read-learned --run $R/read-learned --folders $B442,$REF,$CH $TUNE \
  + paper1_count_read.py read --run $R/read-blob-extra --folders $B442,$REF,$CH $TUNE \
  + $F table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
      --methods "B442=$B442;B442 with the repair off=$REF;P1-ch (swap decided once at step 14, no repair)=$CH" \
  + $F paired --run $R/paired-counts --read $P/$R/read-learned/count-read.json --a $CH,$REF --b $B442 --field counts_right \
  + $F paired --run $R/paired-contact --read $P/$R/read-learned/count-read.json --a $CH,$REF --b $B442 --field contact \
  + paper1_tuning_blind.py items --run $R/blind --sets b442=$B442,decided=$CH \
  + paper1_sheets.py build --run $R/blind --items $P/$R/blind/items.json --rubric without-shadows --shuffle-seed 1212 \
  + paper1_sheets.py pages --run $R/blind --per-page 128 --overlap-percent 10 --overlap-seed 1213 \
  + paper1_sheets.py check --run $R/blind \
  + paper1_tuning_blind.py lists --run $R/blind)
log "P1-ch reference and identity $a, swap on $b, reads, table, McNemar and blind sheet $r ($R)"
  ;;
cl)
R=paper1-p1cl-screen
X=paper1_expert_maps.py
BSR=$P/paper1-p1bs-screen/rows
BX0=$P/paper1-p1bx-screen/tune/eta-0
CL=$P/$R/rows
GRID="0.6,0.7,0.8,0.9"
CHECK="--split $SPLIT --set check --side touching --counts 1,2,3 --limit 11"
for f in $BSR/count-3 $BX0/count-3; do [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
[ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; P1-cl writes a new folder only"; exit 3; }
CHAIN=""; FOLDERS="$P/$R/tune/b442"
for v in ${GRID//,/ }; do
  CHAIN="$CHAIN + $X sample-confident --run $R/tune/t-$v --threshold $v $CHECK"; FOLDERS="$FOLDERS,$P/$R/tune/t-$v"
done
tune=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R-tune $S $R \
  paper1_best_sampler.py sample --run $R/tune/b442 $CHECK \
  + paper1_best_sampler.py same --a $P/$R/tune/b442 --b $BX0 --counts 1,2,3 --run $R/tune/b442-same \
  $CHAIN \
  + $F read-learned --run $R/tune/read-learned --folders $FOLDERS $CHECK \
  + $X choose-confident --run $R/tune --learned-read $P/$R/tune/read-learned/count-read.json --grid $GRID --grid-root $P/$R/tune \
      --b442 $P/$R/tune/b442)
log "P1-cl t grid on the check cases and the choice: $tune ($R/tune)"
idn=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$R-identity $S $R \
  $X sample-confident --run $R/identity-t0 --threshold 0 $TUNE \
  + paper1_best_sampler.py same --a $P/$R/identity-t0 --b $BSR --counts 1,2,3 --run $R/identity-same)
log "P1-cl identity (t = 0 against P1-bs): $idn ($R/identity-t0)"
scr=$(sbatch --parsable $BATCH --time=03:00:00 --dependency=afterok:$tune --job-name=$R-screen $S $R \
  $X sample-confident --run $R/rows --threshold-from $P/$R/tune/choice.json $TUNE \
  + $F read-learned --run $R/read-learned --folders $B442,$BSR,$CL $TUNE \
  + paper1_count_read.py read --run $R/read-blob-extra --folders $B442,$BSR,$CL $TUNE \
  + $F table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
      --methods "B442=$B442;P1-bs (removal at step 18)=$BSR;P1-cl (removal at step 18 only where the counter's peak value is at least t)=$CL" \
  + $F paired --run $R/paired-counts --read $P/$R/read-learned/count-read.json --a $CL,$BSR --b $B442 --field counts_right \
  + $F paired --run $R/paired-contact --read $P/$R/read-learned/count-read.json --a $CL,$BSR --b $B442 --field contact \
  + $F paired --run $R/paired-counts-vs-p1bs --read $P/$R/read-learned/count-read.json --a $CL --b $BSR --field counts_right \
  + $F paired --run $R/paired-contact-vs-p1bs --read $P/$R/read-learned/count-read.json --a $CL --b $BSR --field contact \
  + paper1_tuning_blind.py items --run $R/blind --sets b442=$B442,confident=$CL \
  + paper1_sheets.py build --run $R/blind --items $P/$R/blind/items.json --rubric without-shadows --shuffle-seed 1214 \
  + paper1_sheets.py pages --run $R/blind --per-page 128 --overlap-percent 10 --overlap-seed 1215 \
  + paper1_sheets.py check --run $R/blind \
  + paper1_tuning_blind.py lists --run $R/blind)
log "P1-cl tune $tune, identity $idn, screen, reads, table, McNemar and blind sheet $scr ($R)"
  ;;
bs)
R=paper1-p1bs-screen
BS=$P/$R/rows
NB="the blob counter's read (colour components)"
NL="the learned counter's read (P1-ai centre maps)"
bs=$(sbatch --parsable $BATCH --time=02:00:00 --job-name=$R $S $R \
  $F sample --run $R/identity-off --rule off $TUNE \
  + paper1_best_sampler.py same --a $P/$R/identity-off --b $B442 --counts 1,2,3 --run $R/identity-same \
  + $F sample --run $R/rows --rule late-remove --remove-step 18 $TUNE \
  + $F read-learned --run $R/read-learned --folders $B442,$BI,$BS $TUNE \
  + paper1_count_read.py read --run $R/read-blob-extra --folders $B442,$BI,$BS $TUNE \
  + $F table --run $R/table --blob-read $P/$R/read-blob-extra/count-read.json --learned-read $P/$R/read-learned/count-read.json \
      --methods "B442=$B442;P1-bn (intended rule, removal at step 14)=$BI;P1-bs (removal at step 18)=$BS" \
  + paper1_wandb_read.py --group "method improvements" --run $R/wandb-learned --read $P/$R/read-learned/count-read.json --pictures $BS \
      --reference $P/$R/read-learned/count-read.json --reference-pictures $B442 \
      --title "P1-bs: paste only when both counters agree at step 14, remove on the learned counter at step 18 (learned read)" \
      --notes "P1-bs: B442 single try; at step 14 a copy is pasted only when both counters read a colour short; at step 18 the smallest of the learned counter's objects are removed whenever it reads an extra; scored by $NL against B442. Bar: +20 counts right over B442 on the learned read, too-few failures up by at most 5 (learned)." \
      --tags P1-bs,screen,learned-read \
  + paper1_wandb_read.py --group "method improvements" --run $R/wandb-blob-extra --read $P/$R/read-blob-extra/count-read.json --pictures $BS \
      --reference $P/$R/read-blob-extra/count-read.json --reference-pictures $B442 \
      --title "P1-bs: removal at step 18 (blob read, extra)" \
      --notes "The blob counter's read of P1-bs, a labelled extra ($NB); the blob counter is retired as a scorer." --tags P1-bs,screen,blob-read-extra)
log "P1-bs identity, screen, reads, table and W&B: $bs ($R)"
  ;;
*) echo "usage: bash launch_p1bm_p1bn.sh screens | intended <P1-bn-agree job id> | bt | bv | bw | bx [screen] | cc | cd | cg | ch | cl | bs"; exit 2 ;;
esac
