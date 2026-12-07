#!/bin/bash
# Paper 1, design D46: CelebA, smiling male held out (artifacts/notes/paper-1-investigation/review-experiment-designs.md, section
# "D46: CelebA, smiling male held out", commit db150dd2; the owner's yes in commit 497c21d7). paper1_d46.py's docstring holds every
# choice, the bars and the identity. The data is paper1_d46_data.py's (paper1-d46-data/, job 101585).
#
#   bash launch_d46.sh checks          one batch job, paper1-d46-checks: selftest; the four EDM2 packs and their check; EDM2's resume
#                                      smoke (straight against stopped and resumed); the classifier and its scorer check
#   bash launch_d46.sh train <checks job id>
#                                      everything after the checks, as dependent batch jobs, at most three of this design's jobs
#                                      running at once:
#     chain 1  smile expert, part 1 then part 2 (part 2 exits at once if part 1 finished; exits 1 if still unfinished)
#     chain 2  male expert, the same
#     chain 3  unconditioned model, two parts, then the joint model, two parts
#     after the three experts (afterok): the plain sum's 10,000 samples; the correction's checks (corr-check, resume smoke), then
#              the correction in two parts (afterok on the checks)
#     after the correction: the design's identity at 8 seeds, then the correction's 10,000 samples
#     after the joint model: the joint model's 10,000 samples
#     after the three sample jobs: the read (d46-read.json, table.md, sheets)
#
# Run from a worktree pinned at the committed code; that worktree is REPO for the jobs. Batch partition (RTX 3060, 12 GB).
# Ids are appended to /datasets/mmolefe/poe_repair_min/paper1/launch/d46.submitted.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
EX=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
BATCH="--parsable --no-requeue --partition=batch --mem=24G --exclude=$EX --export=ALL,FREE_MIN_MIB=10000,REPO=$WT"
G=$HERE/paper1_gpu.sbatch
D=paper1_d46.py
OUTF=$P/launch/d46.submitted.txt
PART=22
CK=paper1-d46-checks
CC=paper1-d46-corr-checks
CO=paper1-d46-corr

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
for f in $D paper1_d46_data.py paper1_d30_edm2_train.py paper1_gpu.sbatch launch_d46.sh; do
  git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$f >/dev/null || { echo "ABORT: $f is not committed"; exit 3; }
done
for f in $P/paper1-d46-data/seen-train.npz $P/paper1-d46-data/heldout-real.npz $P/paper1-d46-data/train.npz $P/paper1-d46-data/valid.npz; do
  [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
done
grep -q '"all_checks_passed": true' $P/paper1-d46-data/counts.json || { echo "ABORT: the data step's checks did not pass"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
COMMIT=$(git -C "$WT" rev-parse --short HEAD)

case "${1:-}" in
checks)
  [ ! -e $P/$CK ] || { echo "ABORT: $P/$CK exists; never overwrite"; exit 3; }
  mkdir -p $P/$CK/packs $P/$CK/edm2-smoke $P/$CK/classifier
  id=$(sbatch $BATCH --time=05:00:00 --job-name=$CK $G $CK \
    $D selftest --run $CK \
    + $D pack --run $CK/packs \
    + $D pack-check --run $CK \
    + $D edm2-smoke --run $CK/edm2-smoke \
    + $D classifier-train --run $CK/classifier \
    + $D scorer-check --run $CK/classifier)
  log "D46 checks from $COMMIT in $WT: $id ($CK, batch)"
  ;;
train)
  CHECKS=${2:?give the checks job id}
  grep -q "D46 smile part 1" $OUTF 2>/dev/null && { echo "ABORT: the trainings were submitted already ($OUTF)"; exit 3; }
  for d in paper1-d46-smile paper1-d46-male paper1-d46-uncond paper1-d46-joint $CC $CO paper1-d46-sample-plainsum \
           paper1-d46-sample-correction paper1-d46-sample-joint paper1-d46-read; do
    [ ! -e $P/$d ] || { echo "ABORT: $P/$d exists; never overwrite"; exit 3; }
    mkdir -p $P/$d
  done
  mkdir -p $P/$CC/smoke-a $P/$CC/smoke-b $P/paper1-d46-sample-correction/identity-check
  edm2() {   # <which> <dependency> -> part 1 and part 2 ids
    local w=$1 dep=$2 r=paper1-d46-$1
    local a b
    a=$(sbatch $BATCH --dependency=$dep --time=23:50:00 --job-name=$r-part1 $G $r $D edm2-train --which $w --run $r --part-hours $PART)
    log "D46 $w part 1: $a ($r, after $dep)"
    b=$(sbatch $BATCH --dependency=afterany:$a --time=23:50:00 --job-name=$r-part2 $G $r $D edm2-train --which $w --run $r --part-hours $PART --must-finish)
    log "D46 $w part 2: $b (after $a; exits at once if finished, 1 if still unfinished)"
    LAST=$b
  }
  edm2 smile afterok:$CHECKS; S2=$LAST
  edm2 male afterok:$CHECKS; M2=$LAST
  edm2 uncond afterok:$CHECKS; U2=$LAST
  edm2 joint afterany:$U2; J2=$LAST
  EXPERTS=afterok:$S2:$M2:$U2
  ps=$(sbatch $BATCH --dependency=$EXPERTS --time=23:50:00 --job-name=paper1-d46-sample-plainsum $G paper1-d46-sample-plainsum \
    $D sample --system plainsum --run paper1-d46-sample-plainsum)
  log "D46 plain-sum samples: $ps (after $EXPERTS)"
  SM="--updates 40 --val-every 20"
  cc=$(sbatch $BATCH --dependency=$EXPERTS --time=04:00:00 --job-name=$CC $G $CC \
    $D corr-check --run $CC \
    + $D corr-train --run $CC/smoke-a $SM \
    + $D corr-train --run $CC/smoke-b $SM --stop-at 20 \
    + $D corr-train --run $CC/smoke-b $SM --resume \
    + $D corr-compare --run $CC --a $CC/smoke-a --b $CC/smoke-b)
  log "D46 correction checks: $cc ($CC, after $EXPERTS)"
  c1=$(sbatch $BATCH --dependency=afterok:$cc --time=23:50:00 --job-name=$CO-part1 $G $CO \
    $D corr-train --run $CO --resume --part-hours $PART --wandb)
  log "D46 correction part 1: $c1 ($CO, after afterok:$cc)"
  c2=$(sbatch $BATCH --dependency=afterany:$c1 --time=23:50:00 --job-name=$CO-part2 $G $CO \
    $D corr-train --run $CO --resume --part-hours $PART --must-finish --wandb)
  log "D46 correction part 2: $c2 (after $c1; exits at once if finished, 1 if still unfinished)"
  sc=$(sbatch $BATCH --dependency=afterok:$c2 --time=23:50:00 --job-name=paper1-d46-sample-correction $G paper1-d46-sample-correction \
    $D identity --run paper1-d46-sample-correction/identity-check --correction $CO \
    + $D sample --system correction --run paper1-d46-sample-correction --correction $CO)
  log "D46 identity at 8 seeds, then the correction's samples: $sc (after afterok:$c2)"
  sj=$(sbatch $BATCH --dependency=afterok:$J2 --time=23:50:00 --job-name=paper1-d46-sample-joint $G paper1-d46-sample-joint \
    $D sample --system joint --run paper1-d46-sample-joint)
  log "D46 joint samples: $sj (after afterok:$J2)"
  rd=$(sbatch $BATCH --dependency=afterok:$ps:$sc:$sj --time=04:00:00 --job-name=paper1-d46-read $G paper1-d46-read \
    $D read --run paper1-d46-read)
  log "D46 read: $rd (after afterok:$ps:$sc:$sj)"
  ;;
*) echo "usage: bash launch_d46.sh checks | train <checks job id>"; exit 2;;
esac
