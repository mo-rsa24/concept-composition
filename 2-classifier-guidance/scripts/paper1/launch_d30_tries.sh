#!/bin/bash
# Paper 1, design D30: sampling, picks, reads and the blind sheet of each D14 set against its rival
# (artifacts/notes/paper-1-investigation/review-experiment-designs.md, section "D30: the rival that D14 is read against", and the
# copying rule, commit 841306bb). paper1_d30_tries.py's docstring holds every choice; the trainings are launch_d30.sh's.
#
#   bash launch_d30_tries.sh cell <cell> [<dependency>]
#        one batch job (RTX 3060): check-cell; the identity (the wrapper on 8 seeds per count, a direct load_tuned call on the same,
#        compared byte for byte; a failure stops the job before any try); tries 0 to 3 on the 626 and on the 384 (seeds s + 1,000,000 j,
#        batches of 128); D9's pick on each with the paired D14 set's counter (paper1-d30-pick-<cell>, paper1-d30-pick384-<cell>)
#   bash launch_d30_tries.sh d14-384 <cell> [<dependency>]
#        one batch job: D14's own sampler (paper1_d14_tries.py sample, unchanged) on the 384, tries 0 to 3, and D9's pick with the same
#        counter (paper1-d30-pick384-d14-<cell>): the copying rule reads every set's copying share on the 384
#   bash launch_d30_tries.sh reads [<dependency>]
#        after D14's picks on the 626 exist: one batch job, the layouts check (D30's layouts equal D14's per case), copying (D5b's
#        measure) and quality (KID on the 384 and the 626) into paper1-d30-blind-reads
#   bash launch_d30_tries.sh sheet
#        after the layouts check passed and every pick exists: on a batch node (CPU), items, build, lists, recheck into
#        paper1-d30-blind-626; no CSV may exist in calls/
#
# Run from a worktree pinned at the committed code; that worktree is REPO for the jobs. Ids are appended to
# /datasets/mmolefe/poe_repair_min/paper1/launch/d30.submitted.txt. Run folders are created before any submit.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
EX=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
BATCH="--parsable --no-requeue --partition=batch --exclude=$EX --export=ALL,FREE_MIN_MIB=10000,REPO=$WT"
G=$HERE/paper1_gpu.sbatch
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
X=paper1_d30_tries.py
R=paper1-d30-tries-sets
RD=paper1-d30-blind-reads
BR=paper1-d30-blind-626
SPLIT=$P/paper1-first-lone-red/split.json
OUTF=$P/launch/d30.submitted.txt
MODE="--mode b442-look-undo-both"
# count k's touching seeds of a seed set (evaluation: all; tuning: first 128) plus 1,000,000 j, in seed order, comma-separated
seeds_of() { $PY -c "import json,sys; st,k,j=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); s=sorted(json.load(open(sys.argv[1]))[st][f'count-{k}']['touching']); s=s[:128] if st=='tuning' else s; print(','.join(str(v+1000000*j) for v in s))" $SPLIT $1 $2 $3; }

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$X >/dev/null || { echo "ABORT: $X is not committed"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
COMMIT=$(git -C "$WT" rev-parse --short HEAD)
dep() { [ -n "${1:-}" ] && echo "--dependency=$1" || true; }
fresh() { for d in "$@"; do [ ! -e $P/$d ] || { echo "ABORT: $P/$d exists; never overwrite"; exit 3; }; done; for d in "$@"; do mkdir -p $P/$d; done; }

case "${1:-}" in
cell)
  c=${2:?cell}; D=${3:-}
  case $c in n1000|n1000-aug|n500|n500-aug) ;; *) echo "unknown cell $c"; exit 2;; esac
  I=$R/identity/$c
  fresh $I/wrapper $I/direct $R/links/d30-$c-626 $R/links/d30-$c-384
  for cs in 626 384; do for k in 1 2 3; do for j in 0 1 2 3; do fresh $R/$cs/$c-try$j-c$k; done; done; done
  fresh paper1-d30-pick-$c paper1-d30-pick384-$c
  CMD=($X check-cell --cell $c --run $I + $X sample --cell $c --run $I/wrapper --set evaluation --limit 8 --counts 1,2,3
       + $X direct --cell $c --run $I/direct + $X identity --cell $c --run $I)
  for k in 1 2 3; do
    CMD+=(+ $X sample --cell $c --run $R/626/$c-try0-c$k --set evaluation --counts $k)
    for j in 1 2 3; do CMD+=(+ $X sample --cell $c --run $R/626/$c-try$j-c$k --seeds $(seeds_of evaluation $k $j) --counts $k); done
  done
  for k in 1 2 3; do
    CMD+=(+ $X sample --cell $c --run $R/384/$c-try0-c$k --set tuning --limit 128 --counts $k)
    for j in 1 2 3; do CMD+=(+ $X sample --cell $c --run $R/384/$c-try$j-c$k --seeds $(seeds_of tuning $k $j) --counts $k); done
  done
  CMD+=(+ $X pick --side d30 --cell $c --cases 626 --run $R/links/d30-$c-626 + $X pick --side d30 --cell $c --cases 384 --run $R/links/d30-$c-384)
  id=$(sbatch $BATCH $(dep $D) --time=04:00:00 --job-name=paper1-d30-tries-$c $G $R "${CMD[@]}")
  log "D30 $c: check-cell, identity (8 seeds per count), tries 0-3 on the 626 and the 384, picks, from $COMMIT in $WT: $id ${D:+(after $D)}"
  ;;
d14-384)
  c=${2:?cell}; D=${3:-}
  fresh $R/links/d14-$c-384
  for k in 1 2 3; do for j in 0 1 2 3; do fresh $R/384/d14-$c-try$j-c$k; done; done
  fresh paper1-d30-pick384-d14-$c
  CMD=()
  for k in 1 2 3; do
    [ ${#CMD[@]} -gt 0 ] && CMD+=(+)
    CMD+=(paper1_d14_tries.py sample --cell $c --run $R/384/d14-$c-try0-c$k $MODE --split $SPLIT --set tuning --side touching --limit 128 --counts $k)
    for j in 1 2 3; do CMD+=(+ paper1_d14_tries.py sample --cell $c --run $R/384/d14-$c-try$j-c$k $MODE --seeds $(seeds_of tuning $k $j) --counts $k); done
  done
  CMD+=(+ $X pick --side d14 --cell $c --cases 384 --run $R/links/d14-$c-384)
  id=$(sbatch $BATCH $(dep $D) --time=05:00:00 --job-name=paper1-d30-tries-d14-$c $G $R "${CMD[@]}")
  log "D30 D14's $c on the 384 (D14's sampler unchanged, tries 0-3, pick with the same counter), from $COMMIT in $WT: $id ${D:+(after $D)}"
  ;;
reads)
  D=${2:-}
  fresh $RD/layouts $RD/copying $RD/quality
  id=$(sbatch $BATCH $(dep $D) --time=03:00:00 --job-name=$RD $G $RD \
       $X layouts --run $RD/layouts + $X copying --run $RD/copying + $X quality --run $RD/quality)
  log "D30 reads (layouts against D14's, copying by D5b's measure, KID on the 384 and the 626), from $COMMIT in $WT: $id ${D:+(after $D)}"
  ;;
sheet)
  [ ! -e $P/$BR ] || { echo "ABORT: $P/$BR exists; never overwrite"; exit 3; }
  [ -e $P/$RD/layouts/layouts.json ] || { echo "ABORT: the layouts check has not run"; exit 3; }
  id=$(sbatch --parsable --no-requeue --partition=batch --exclude=$EX --time=02:00:00 --cpus-per-task=4 --job-name=$BR \
       --output=$P/logs/$BR-%j.log --wrap "set -e; cd $WT; export CUDA_VISIBLE_DEVICES=''; \
         $PY $HERE/$X items --run $BR; $PY $HERE/$X build --run $BR; $PY $HERE/$X lists --run $BR; $PY $HERE/$X recheck --run $BR; \
         n=\$(find $P/$BR/calls -name '*.csv' | wc -l); [ \"\$n\" = 0 ] || { echo \"ABORT: \$n CSV files in calls\"; exit 3; }; echo SHEET-OK")
  log "D30 blind sheet on a batch node ($BR): $id (log $P/logs/$BR-$id.log)"
  ;;
*) echo "usage: bash launch_d30_tries.sh cell <cell> [dep] | d14-384 <cell> [dep] | reads [dep] | sheet"; exit 2;;
esac
