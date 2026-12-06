#!/bin/bash
# Paper 1, design D14: the best version trained on 500 and 1,000 joint scenes, with and without augmentation
# (artifacts/notes/paper-1-investigation/review-experiment-designs.md, section "D14: ...", commit 60d34085, and "D14's counter fixed
# before any build", commit 39156939; the owner's yes in 182effaf). paper1_d14.py's docstring holds every choice.
#
#   bash launch_d14.sh checks   one batch job, paper1-d14-checks: selftest; update 1 with augmentation split into 2 chunks against
#                               unsplit (CPU and GPU); the design's identity (update 1 with augmentation off against D5's functions,
#                               on d0-n1000 and d0-n500; the augmented network with every scene left as it is against the plain
#                               one); a 40-update augmented smoke run against one stopped at 20 and resumed; a stage-2 smoke on that
#                               smoke run (zero-update run, the start identities, 20 updates with augmentation, the sampling file);
#                               then the two subsets' counters (data, training, check). Each command stops the job on a failure.
#   bash launch_d14.sh train <checks job id>
#                               after the checks job succeeds (afterok), three chains, one job running per chain (at most three of
#                               this design's jobs at once):
#                                 chain 1: correction n1000, two one-day parts; its layout fine-tune, two parts; then cell n500's
#                                          fine-tune on D5's paper1-d5-corr-n500 (also after D5's job $D5_N500_LAST), two parts
#                                 chain 2: correction n1000-aug, two parts; its fine-tune, two parts
#                                 chain 3: correction n500-aug, two parts; its fine-tune, two parts
#                               A fine-tune's first part runs its zero-update run and the start identities first (the fine-tune
#                               refuses to start without them); its second part writes interaction-final-sampling.pt.
#
# Run from a worktree pinned at the committed code; that worktree is REPO for the jobs. Batch partition (RTX 3060, 12 GB).
# Ids are appended to /datasets/mmolefe/poe_repair_min/paper1/launch/d14.submitted.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
EX=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
BATCH="--parsable --no-requeue --partition=batch --exclude=$EX --export=ALL,FREE_MIN_MIB=10000,REPO=$WT"
G=$HERE/paper1_gpu.sbatch
D=paper1_d14.py
OUTF=$P/launch/d14.submitted.txt
MICRO=2                    # the correction's chunks per update on a 12 GB card (checked by the split check)
PART=22                    # one-day parts
PLAN=paper1-p1bz-ca-cb-prep/plan/plan.json    # D11's fine-tune: 13,000 updates, 2 micro-batches, 32.43 GPU-hours on a 3060
D5_N500=paper1-d5-corr-n500
D5_N500_LAST=${D5_N500_LAST:-100628}           # D5's corr-n500 training part 2 (launch/d5.submitted.txt)
CK=paper1-d14-checks
# sampling and the sheet (paper1_d14_tries.py)
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
X=paper1_d14_tries.py
R=paper1-d14-tries-626
BR=paper1-d14-blind-626
D13R=$P/paper1-d13-tries-626
SPLIT=$P/paper1-first-lone-red/split.json
EVAL="--split $SPLIT --set evaluation --side touching"
MODE="--mode b442-look-undo-both"
# count k's evaluation touching seeds plus 1,000,000 j, in seed order, comma-separated (launch_d15.sh's)
seeds_of() { $PY -c "import json,sys; k,j=map(int,sys.argv[2:4]); s=sorted(json.load(open(sys.argv[1]))['evaluation'][f'count-{k}']['touching']); print(','.join(str(v+1000000*j) for v in s))" $SPLIT $1 $2; }

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$D >/dev/null || { echo "ABORT: $D is not committed"; exit 3; }
for f in $P/$PLAN $P/paper1-p1ai-counter/counter.pt $P/paper1-p1ai-counter/data.pt $P/paper1-pack-joint4-touching/centre-maps.pt \
         $P/paper1-g04-subsets/subsets.json $P/paper1-g04-subsets/d0-n500.txt $P/paper1-g04-subsets/d0-n1000.txt \
         $P/paper1-g04-subsets/validation-300.txt $P/paper1-exp-g04-protocol/protocol.json; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
COMMIT=$(git -C "$WT" rev-parse --short HEAD)

BAR="Bar (fixed on the design page, blind round on the 626, strict contact rule, five sets on one sheet): per set, target met if counts right at least 607 and contact at least 605; near if both at least 600; short if either below 600. Augmentation at each size: helps if counts or contact up by at least 10 and neither down by more than 5; null if both within 5; else a trade."
WHY="Why: how far the best version falls when its correction, layout fine-tune and counter see only 1,000 or 500 joint scenes (15 and 7.6 percent), and how much flips and shifts of those scenes recover."
title() {  # title <corr|layout> <cell>
  local what=$1 cell=$2 n=${2%-aug} aug="without augmentation"
  [[ $cell == *-aug ]] && aug="with augmentation"
  n=${n#n}
  if [ $what = corr ]; then echo "D14: the correction with its centre head on $n joint scenes, $aug"
  else echo "D14: D11's layout fine-tune on the $n-scene correction, $aug"; fi
}

case "${1:-}" in
checks)
  [ ! -e $P/$CK ] || { echo "ABORT: $P/$CK exists; never overwrite"; exit 3; }
  for r in selftest split smoke-a smoke-b ft-smoke counter-n500 counter-n1000; do mkdir -p $P/$CK/$r; done
  SMOKE="--subset d0-n1000 --augment --updates 40 --val-every 20 --patience 0 --micro-batches $MICRO --no-wandb"
  FS=$CK/ft-smoke
  id=$(sbatch $BATCH --time=02:00:00 --job-name=$CK $G $CK \
    $D selftest --run $CK/selftest \
    + $D corr-split-check --run $CK/split --micro $MICRO --cpu \
    + $D corr-split-check --run $CK/split --micro $MICRO \
    + paper1_d5.py corr-split-compare --run $CK/split \
    + $D corr-first-update --run $CK/first-update --subset d0-n1000 --micro $MICRO \
    + $D corr-first-update --run $CK/first-update --subset d0-n500 --micro $MICRO \
    + $D corr-train --run $CK/smoke-a $SMOKE \
    + $D corr-train --run $CK/smoke-b $SMOKE --stop-at 20 \
    + $D corr-train --run $CK/smoke-b $SMOKE --resume \
    + paper1_d5.py corr-compare --run $CK/split --a $CK/smoke-a --b $CK/smoke-b \
    + $D ft-train --cell n1000-aug --start-run $CK/smoke-a --run $FS/zero --updates 0 --no-wandb --eval-every 0 \
    + $D ft-check-start --cell n1000-aug --start-run $CK/smoke-a --run $FS/check-start --zero-run $FS/zero \
    + $D ft-train --cell n1000-aug --start-run $CK/smoke-a --run $FS --updates 20 --val-every 10 --micro-batches $MICRO \
        --no-wandb --eval-every 0 \
    + $D sampling-checkpoint --run $FS \
    + $D counter-data --run $CK/counter-n500 --subset d0-n500 \
    + $D counter-train --run $CK/counter-n500 --subset d0-n500 \
    + $D counter-check --run $CK/counter-n500 --subset d0-n500 \
    + $D counter-data --run $CK/counter-n1000 --subset d0-n1000 \
    + $D counter-train --run $CK/counter-n1000 --subset d0-n1000 \
    + $D counter-check --run $CK/counter-n1000 --subset d0-n1000)
  log "D14 checks from $COMMIT in $WT: $id ($CK, batch)"
  ;;
train)
  CHECKS=${2:?give the checks job id}
  for c in n1000 n1000-aug n500-aug; do mkdir -p $P/paper1-d14-corr-$c; done
  for c in n1000 n1000-aug n500-aug n500; do mkdir -p $P/paper1-d14-layout-$c/zero $P/paper1-d14-layout-$c/check-start; done
  mkdir -p $P/paper1-d14-layout-n500/reuse
  corr() {  # corr <cell> <dependency>; sets LAST
    local cell=$1 dep=$2 R=paper1-d14-corr-$1 sub aug=""
    case $cell in n1000*) sub=d0-n1000;; n500*) sub=d0-n500;; esac
    [[ $cell == *-aug ]] && aug=--augment
    local TRAIN=($D corr-train --run $R --subset $sub $aug --micro-batches $MICRO --resume --part-hours $PART
                 --wandb-title "$(title corr $cell)" --wandb-notes "$(title corr $cell). $WHY $BAR"
                 --wandb-tags "D14,EXP-G-04,paper1,minimum-joint-set,stage-1" --wandb-group "D14")
    local a b
    a=$(sbatch $BATCH --dependency=$dep --time=23:50:00 --job-name=$R-part1 $G $R "${TRAIN[@]}")
    log "D14 $cell correction part 1: $a ($R, after $dep)"
    b=$(sbatch $BATCH --dependency=afterany:$a --time=23:50:00 --job-name=$R-part2 $G $R "${TRAIN[@]}")
    log "D14 $cell correction part 2: $b (after $a; exits at once if part 1 finished)"
    LAST=$b
  }
  layout() {  # layout <cell> <dependency>; sets LAST
    local cell=$1 dep=$2 L=paper1-d14-layout-$1
    local FT=($D ft-train --cell $cell --run $L --updates-from $PLAN --resume --part-hours $PART --eval-every 0
              --wandb-group "D14" --wandb-tags "D14,paper1,layout,stage-2,batch-3060" --wandb-title "$(title layout $cell)"
              --wandb-notes "$(title layout $cell): D11's fine-tune (P1-cb's control plus the layout input; 13,000 updates) on the subset's scenes and layouts only. $WHY $BAR")
    local PRE=($D ft-train --cell $cell --run $L/zero --updates 0 --no-wandb --eval-every 0
               + $D ft-check-start --cell $cell --run $L/check-start --zero-run $L/zero)
    [ $cell = n500 ] && PRE=($D corr-reuse-check --run $L/reuse + "${PRE[@]}")
    local a b
    a=$(sbatch $BATCH --dependency=$dep --time=23:50:00 --job-name=$L-part1 $G $L "${PRE[@]}" + "${FT[@]}")
    log "D14 $cell layout fine-tune part 1 (start checks, then the fine-tune): $a ($L, after $dep)"
    b=$(sbatch $BATCH --dependency=afterany:$a --time=23:50:00 --job-name=$L-part2 $G $L "${FT[@]}" + $D sampling-checkpoint --run $L)
    log "D14 $cell layout fine-tune part 2 and the sampling file: $b (after $a)"
    LAST=$b
  }
  corr n1000 afterok:$CHECKS;      layout n1000 afterany:$LAST
  layout n500 afterany:$LAST:$D5_N500_LAST
  corr n1000-aug afterok:$CHECKS;  layout n1000-aug afterany:$LAST
  corr n500-aug afterok:$CHECKS;   layout n500-aug afterany:$LAST
  ;;
source)   # after D15's blind read: the layout source and the full-data reference (paper1_d14_tries.py source)
  mkdir -p $P/$R
  cd "$WT"
  CUDA_VISIBLE_DEVICES="" $PY $HERE/$X source --run $R
  log "D14 layout source: $(cat $P/$R/layout-source.json | tr -d '\n' | cut -c1-300)"
  ;;
sample)   # three chains, one per count: the identity (afterok gates the rest), then the four cells' four tries
  [ -e $P/$R/layout-source.json ] || { echo "ABORT: run 'source' first"; exit 3; }
  for c in n1000 n1000-aug n500 n500-aug; do
    f=$P/paper1-d14-layout-$c/interaction-final-sampling.pt; [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
  for s in n500 n1000; do f=$P/$CK/counter-$s/counter.pt; [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
  for k in 1 2 3; do [ -e $D13R/d13-try0-c$k/summary.json ] || { echo "ABORT: missing D13's try 0 for count $k"; exit 3; }; done
  for k in 1 2 3; do
    for d in identity-c$k identity-c$k-same; do [ ! -e $P/$R/$d ] || { echo "ABORT: $P/$R/$d exists; never overwrite"; exit 3; }; mkdir -p $P/$R/$d; done
    for c in n1000 n1000-aug n500 n500-aug; do for j in 0 1 2 3; do
      [ ! -e $P/$R/$c-try$j-c$k ] || { echo "ABORT: $P/$R/$c-try$j-c$k exists"; exit 3; }; mkdir -p $P/$R/$c-try$j-c$k
    done; done
  done
  log "D14 sample from $COMMIT in $WT (run folders created: $(ls $P/$R | wc -l))"
  for k in 1 2 3; do
    prev=$(sbatch $BATCH --time=01:30:00 --job-name=$R-identity-c$k $G $R \
      $X sample --identity --run $R/identity-c$k $MODE $EVAL --counts $k --limit 128 \
      + $X identity --run $R/identity-c$k-same --count $k)
    log "D14 count $k identity (D13's inputs through D14's wrapper, first 128; first 32 against D13's try 0 byte for byte): $prev"
    for c in n1000 n1000-aug n500 n500-aug; do
      CMD=($X sample --cell $c --run $R/$c-try0-c$k $MODE $EVAL --counts $k)
      for j in 1 2 3; do CMD+=(+ $X sample --cell $c --run $R/$c-try$j-c$k $MODE --seeds $(seeds_of $k $j) --counts $k); done
      prev=$(sbatch $BATCH --dependency=afterok:$prev --time=03:00:00 --job-name=$R-$c-c$k $G $R "${CMD[@]}")
      log "D14 count $k cell $c tries 0-3: $prev"
    done
  done
  ;;
pick)
  for c in n1000 n1000-aug n500 n500-aug; do for k in 1 2 3; do for j in 0 1 2 3; do
    [ -e $P/$R/$c-try$j-c$k/summary.json ] || { echo "ABORT: missing $P/$R/$c-try$j-c$k/summary.json"; exit 3; }
  done; done; done
  for k in 1 2 3; do [ -e $P/$R/identity-c$k-same/identity.json ] || { echo "ABORT: identity count $k missing"; exit 3; }; done
  [ ! -e $P/$R/tries ] || { echo "ABORT: $P/$R/tries exists; never overwrite"; exit 3; }
  cd "$WT"
  for c in n1000 n1000-aug n500 n500-aug; do
    [ ! -e $P/paper1-d14-pick-$c ] || { echo "ABORT: $P/paper1-d14-pick-$c exists"; exit 3; }
    sub=$([[ $c == n1000* ]] && echo n1000 || echo n500)
    for k in 1 2 3; do for j in 0 1 2 3; do
      mkdir -p $P/$R/tries/$c/try-$j; ln -s $P/$R/$c-try$j-c$k/count-$k $P/$R/tries/$c/try-$j/count-$k
    done; done
    CUDA_VISIBLE_DEVICES="" $PY $HERE/paper1_d9_pick.py pick --run paper1-d14-pick-$c --tries-dir "$P/$R/tries/$c/try-{j}" --max-tries 4 \
      $EVAL --counts 1,2,3 --counter-checkpoint $P/$CK/counter-$sub/counter.pt
  done
  log "D14 picks done (paper1-d14-pick-<cell>)"
  ;;
copying)
  [ ! -e $P/paper1-d14-copying/distances.json ] || { echo "ABORT: copying exists; never overwrite"; exit 3; }
  mkdir -p $P/paper1-d14-copying
  cd "$WT"
  CUDA_VISIBLE_DEVICES="" $PY $HERE/$X copying --run paper1-d14-copying
  log "D14 copying and memorisation read done (paper1-d14-copying)"
  ;;
quality)
  [ ! -e $P/paper1-d14-quality/d14-quality.json ] || { echo "ABORT: quality exists; never overwrite"; exit 3; }
  mkdir -p $P/paper1-d14-quality
  job=$(sbatch $BATCH --time=03:00:00 --job-name=paper1-d14-quality $G paper1-d14-quality $X quality --run paper1-d14-quality)
  log "D14 quality (KID and side reads, five sets): $job"
  ;;
sheet)
  for f in $P/paper1-d14-quality/d14-quality.json $P/paper1-d14-copying/distances.json; do [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }; done
  [ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
  cd "$WT"
  export CUDA_VISIBLE_DEVICES=""
  $PY $HERE/$X items --run $BR
  $PY $HERE/$X build --run $BR
  $PY $HERE/$X lists --run $BR
  $PY $HERE/$X recheck --run $BR
  csv=$(find $P/$BR/calls -name '*.csv' | wc -l)
  [ "$csv" = 0 ] || { echo "ABORT: $csv CSV files in $P/$BR/calls before any reviewer ran"; exit 3; }
  log "D14 blind sheet built ($BR; no CSV in calls/)"
  ;;
on-node)
  what=${2:?source, pick, copying or sheet}
  case "$what" in source|pick|copying|sheet) ;; *) echo "on-node runs source, pick, copying or sheet"; exit 2 ;; esac
  job=$(sbatch --parsable --no-requeue --partition=batch --exclude=$EX --time=02:00:00 --cpus-per-task=4 \
        --job-name=paper1-d14-$what --output=$P/logs/paper1-d14-$what-%j.log --wrap "bash $HERE/launch_d14.sh $what")
  log "D14 $what on a batch node: $job (log $P/logs/paper1-d14-$what-$job.log)"
  ;;
*) echo "usage: bash launch_d14.sh checks | train <checks job id> | on-node <source|pick|copying|sheet> | sample | quality"; exit 2;;
esac
