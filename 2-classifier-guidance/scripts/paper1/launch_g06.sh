#!/bin/bash
# Paper 1, EXP-G-06: the joint model given the same layout input (registration: artifacts/notes/progress/setup/supervisor.md, entry
# 'EXP-G-06 registered (owner's yes ...)', 2026-12-06 05:11 UTC; bar, identity and prediction there). Code: paper1_g06_joint_layout.py
# (network, fine-tune, checks, sampler, screen read) and paper1_g06_tries.py (copying, quality, sheet, reader with the bar). Run from a
# worktree pinned at the committed code. Batch partition (RTX 3060, 12 GB, one-day limit); at most three of these jobs in the queue.
#
#   bash launch_g06.sh checks         (A) the network identities: a zero-update run (the update-0 identity and held-out loss), then
#                                         check-start on its saved snapshot, then a 30-update timing run; (B) the sampler identity on
#                                         the 384 before any training: the start through EXP-F-05's own code (untuned) and through this
#                                         sampler with the layout input at zero and layouts given (identity), byte for byte;
#                                     (C) the fine-tune, paper1-g06-layout, part 1, after A succeeds.
#   bash launch_g06.sh part2 <id>     a further one-day part of the fine-tune after job <id> (afterany), if one part does not finish.
#   bash launch_g06.sh screen <id>    after training job <id> (afterok) and the sampler identity: the layout given and no layout on the
#                                     384, then the screen read (table, layout-acts read, McNemar, sampler identity all 384).
#   bash launch_g06.sh tries <id>     after screen job <id> (afterok): per count, tries 0 to 11 of the layout given on the 626 from P1-cv's
#                                     try seeds (s + 1,000,000 j), batches of 128; then links tries/try-<j>/count-<k>.
#   bash launch_g06.sh picks <ids>    after the three tries jobs (afterok, ids comma-separated): D9's pick over tries 0-3 (paper1-g06-pick)
#                                     and over tries 0-11 (paper1-g06-pick12).
#   bash launch_g06.sh reads <ids>    after the two pick jobs: the copying read (paper1-g06-copying) and the quality read (paper1-g06-quality).
#   bash launch_g06.sh sheet <ids>    after the two read jobs: items, build, lists (the leak check), recheck (paper1-g06-blind-626).
# Reader, committed before any training: python paper1_g06_tries.py read --run paper1-g06-blind-626
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
SPLIT=$P/paper1-first-lone-red/split.json
EVAL="--split $SPLIT --set evaluation --side touching"
BATCH="--no-requeue --partition=batch --exclude=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142 --export=ALL,FREE_MIN_MIB=9000"
S=$HERE/paper1_gpu.sbatch
G=paper1_g06_joint_layout.py
T=paper1_g06_tries.py
CK=paper1-g06-checks
R=paper1-g06-layout
SC=paper1-g06-screen
TR=paper1-g06-tries-626
PK=paper1-g06-pick
PK12=paper1-g06-pick12
CP=paper1-g06-copying
Q=paper1-g06-quality
BR=paper1-g06-blind-626
OUTF=$P/launch/g06.submitted.txt
NTRIES=12
STAGE=${1:?checks, part2, screen, tries, picks, reads or sheet}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $G $T launch_g06.sh; do
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$f >/dev/null || { echo "ABORT: $f is not committed"; exit 3; }
done
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
seeds_of() { $PY -c "import json,sys; k,j=map(int,sys.argv[2:4]); s=sorted(json.load(open(sys.argv[1]))['evaluation'][f'count-{k}']['touching']); print(','.join(str(v+1000000*j) for v in s))" $SPLIT $1 $2; }
fresh() { for d in "$@"; do [ ! -e $P/$d ] || { echo "ABORT: $P/$d exists; never overwrite"; exit 3; }; done; }
mkrun() { for d in "$@"; do mkdir -p $P/$d; done; }

case "$STAGE" in
checks)
  for f in $SPLIT $P/paper1-joint-rival/edm2/network-snapshot-0001003-0.100.pkl $P/paper1-joint-rival/edm2/network-snapshot-0000250-0.100.pkl \
           $P/paper1-joint-rival/pack.json $P/paper1-joint-rival/validation.json $P/paper1-pack-joint4-touching/centre-maps.pt \
           $P/paper1-exp-f05-rival-tuning/screen/ema0.100-0001003-g2.0-r10/count-3 $P/paper1-p1ai-counter/counter.pt \
           $P/paper1-d11-layout/updates.jsonl; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
  fresh $CK $R $SC
  mkrun $CK/zero $CK/check-start $CK/smoke $R $SC/untuned $SC/identity $SC/identity-same $SC/given $SC/none $SC/read
  log "G-06 checks from $(git -C "$WT" rev-parse --short HEAD) in $WT (folders created: $CK, $R, $SC)"
  a=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$CK $S $CK \
    $G train --run $CK/zero --updates 0 \
    + $G check-start --run $CK/check-start --zero-run $CK/zero \
    + $G train --run $CK/smoke --updates 30)
  log "network identities (zero-update run, check-start) and a 30-update timing run: $a ($CK)"
  b=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$SC-identity $S $SC \
    $G sample --arm untuned --run $SC/untuned --set tuning --limit 128 \
    + $G sample --arm identity --run $SC/identity --set tuning --limit 128 \
    + $G same --run $SC/identity-same --a $SC/identity --b $SC/untuned)
  log "sampler identity on the 384 (untuned by EXP-F-05's code, identity by this sampler at zero): $b ($SC/untuned, $SC/identity)"
  c=$(sbatch --parsable $BATCH --time=1-00:00:00 --dependency=afterok:$a --job-name=$R $S $R \
    $G train --run $R --resume --part-hours 23)
  log "fine-tune part 1: $c ($R), after afterok:$a"
  ;;
part2)
  prev=${2:?give the previous part job id}
  c=$(sbatch --parsable $BATCH --time=1-00:00:00 --dependency=afterany:$prev --job-name=$R $S $R \
    $G train --run $R --resume --part-hours 23)
  log "fine-tune next part: $c ($R), after afterany:$prev"
  ;;
screen)
  tr=${2:?give the job id of the last training part}
  f=$P/$SC/identity-same/same.json
  [ -e $f ] || { echo "ABORT: $f missing; the sampler identity has not run"; exit 3; }
  $PY -c "import json,sys; sys.exit(0 if json.load(open('$f'))['pass'] else 1)" || { echo "ABORT: $f does not pass"; exit 3; }
  e=$(sbatch --parsable $BATCH --time=02:00:00 --dependency=afterok:$tr --job-name=$SC $S $SC \
    $G sample --arm given --run $SC/given --set tuning --limit 128 \
    + $G sample --arm none --run $SC/none --set tuning --limit 128 \
    + $G screen-read --run $SC/read --screen $SC)
  log "screen on the 384 (layout given, no layout) and its read: $e ($SC), after afterok:$tr"
  ;;
tries)
  sj=${2:?give the screen job id}
  fresh $TR
  for k in 1 2 3; do for j in $(seq 0 $((NTRIES-1))); do mkrun $TR/given-try$j-c$k $TR/tries/try-$j; done; done
  for k in 1 2 3; do for j in $(seq 0 $((NTRIES-1))); do ln -s $P/$TR/given-try$j-c$k/count-$k $P/$TR/tries/try-$j/count-$k; done; done
  log "G-06 tries from $(git -C "$WT" rev-parse --short HEAD) in $WT (folders and links created: $(ls $P/$TR | wc -l) entries)"
  for k in 1 2 3; do
    CMD=()
    for j in $(seq 0 $((NTRIES-1))); do
      [ ${#CMD[@]} -eq 0 ] || CMD+=(+)
      CMD+=($G sample --arm given --run $TR/given-try$j-c$k --seeds $(seeds_of $k $j) --counts $k)
    done
    job=$(sbatch --parsable $BATCH --time=04:00:00 --dependency=afterok:$sj --job-name=$TR-c$k $S $TR "${CMD[@]}")
    log "G-06 count $k: tries 0-$((NTRIES-1)) of the layout given (seeds s + 1,000,000 j, batches of 128): $job ($TR/given-try<j>-c$k), after afterok:$sj"
  done
  ;;
picks)
  ids=${2:?give the three tries job ids, comma-separated}
  dep=afterok:${ids//,/:}
  fresh $PK $PK12
  mkrun $PK $PK12
  a=$(sbatch --parsable $BATCH --time=01:00:00 --dependency=$dep --job-name=$PK $S $PK \
    paper1_d9_pick.py pick --run $PK --tries-dir "$P/$TR/tries/try-{j}" --max-tries 4 $EVAL --counts 1,2,3)
  b=$(sbatch --parsable $BATCH --time=01:30:00 --dependency=$dep --job-name=$PK12 $S $PK12 \
    paper1_d9_pick.py pick --run $PK12 --tries-dir "$P/$TR/tries/try-{j}" --max-tries $NTRIES $EVAL --counts 1,2,3)
  log "G-06 picks (D9's rule): best of 4 $a ($PK), best of $NTRIES $b ($PK12), after $dep"
  ;;
reads)
  ids=${2:?give the two pick job ids, comma-separated}
  dep=afterok:${ids//,/:}
  fresh $CP $Q
  mkrun $CP $Q
  a=$(sbatch --parsable $BATCH --time=01:00:00 --dependency=$dep --job-name=$CP $S $CP $T copying --run $CP)
  b=$(sbatch --parsable $BATCH --time=02:30:00 --dependency=$dep --job-name=$Q $S $Q $T quality --run $Q)
  log "G-06 copying read $a ($CP), quality read $b ($Q), after $dep"
  ;;
sheet)
  ids=${2:?give the two read job ids, comma-separated}
  dep=afterok:${ids//,/:}
  fresh $BR
  mkrun $BR
  a=$(sbatch --parsable $BATCH --time=01:00:00 --dependency=$dep --job-name=$BR $S $BR \
    $T items --run $BR + $T build --run $BR + $T lists --run $BR + $T recheck --run $BR)
  log "G-06 blind sheet (items, build, lists with the leak check, recheck): $a ($BR), after $dep"
  ;;
*)
  echo "usage: bash launch_g06.sh checks | part2 <id> | screen <id> | tries <id> | picks <ids> | reads <ids> | sheet <ids>"; exit 2 ;;
esac
