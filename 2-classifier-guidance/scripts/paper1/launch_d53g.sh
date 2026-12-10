#!/bin/bash
# Paper 1, D53 studies 1 to 3 (paper1_d53g.py's docstring holds every choice; the bars are its constants). Run from the worktree pinned
# at the committed code. At most two jobs of this launcher at once, on the batch partition (the VAE builder shares it).
#
#   bash launch_d53g.sh clevr            one batch job: the CLEVR grid (D31's joint model against the experts, touching against apart)
#                                        and its read, clevr-read.json and .md
#   bash launch_d53g.sh cmnist [jobid]   one batch job after D50 stage C's training (afterok:104896, and afterok:<jobid> when the CLEVR
#                                        job is named, so the read carries the CLEVR panel): C0's and C1's forward passes, then the
#                                        read of studies 1 to 3, d53g-read.json and .md
#   bash launch_d53g.sh contact          one batch job: study 1c, the constant's per-pixel energy on study 1's scenes and noise, and
#                                        its read, clevr-contact-read.json and .md (design section 03:49 UTC, commit 627de900)
#   bash launch_d53g.sh cputest          CPU here: the whole path on 3 CLEVR scenes per side and 8 Coloured MNIST pictures, both arm
#                                        slots reading stage C's C0 state.pt, into paper1-d53g-cputest<N>
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
export REPO=$WT
P=/datasets/mmolefe/poe_repair_min/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
EX=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142,mscluster136
BATCH="--parsable --no-requeue --partition=batch --exclude=$EX --export=ALL,FREE_MIN_MIB=9000,REPO=$WT"
G=$HERE/paper1_gpu.sbatch
T=paper1_d53g.py
R=paper1-d53g
TRAINING=104896                       # D50 stage C's training of C0 and C1 (biggpu); never cancelled or altered here
OUTF=$P/launch/d53g.submitted.txt

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$T >/dev/null || { echo "ABORT: $T is not committed"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }

case "${1:-}" in
clevr)
  [ ! -e $P/$R/clevr ] || { echo "ABORT: $P/$R/clevr exists; never overwrite"; exit 3; }
  a=$(sbatch $BATCH --time=02:00:00 --job-name=$R-clevr $G $R $T clevr --run $R/clevr + $T clevr-read --run $R)
  log "D53G CLEVR grid and read from $(git -C "$WT" rev-parse --short HEAD) in $WT: $a ($R/clevr, $R/clevr-read.json)"
  ;;
contact)
  [ ! -e $P/$R/clevr-contact ] || { echo "ABORT: $P/$R/clevr-contact exists; never overwrite"; exit 3; }
  c=$(sbatch $BATCH --time=02:00:00 --job-name=$R-contact $G $R $T clevr-contact --run $R/clevr-contact + $T clevr-contact-read --run $R)
  log "D53G study 1c contact read from $(git -C "$WT" rev-parse --short HEAD) in $WT: $c ($R/clevr-contact, $R/clevr-contact-read.json)"
  ;;
cmnist)
  for arm in C0 C1; do [ ! -e $P/$R/cmnist-$arm ] || { echo "ABORT: $P/$R/cmnist-$arm exists; never overwrite"; exit 3; }; done
  DEP=afterok:$TRAINING
  [ -z "${2:-}" ] || DEP=$DEP:$2
  b=$(sbatch $BATCH --dependency=$DEP --time=05:00:00 --job-name=$R-cmnist $G $R \
    $T cmnist --arm C0 --run $R/cmnist-C0 --chunk 10 + $T cmnist --arm C1 --run $R/cmnist-C1 --chunk 10 + $T read --run $R)
  log "D53G C0 and C1 forward passes and the read of studies 1 to 3 from $(git -C "$WT" rev-parse --short HEAD) in $WT: $b (after $DEP)"
  ;;
cputest)
  n=1; while [ -e $P/$R-cputest$n ]; do n=$((n + 1)); done
  TR=$R-cputest$n
  CK=$P/paper1-d50-c/train-C0/state.pt
  export CUDA_VISIBLE_DEVICES=""
  cd "$WT"
  $PY $HERE/$T clevr --run $TR/clevr --pictures 3 --levels 0.5,1,2,5 --chunk 3
  $PY $HERE/$T clevr-read --run $TR --boot 20
  for arm in C0 C1; do $PY $HERE/$T cmnist --arm $arm --run $TR/cmnist-$arm --checkpoint $CK --pictures 8 --levels 0.5,5 --chunk 4; done
  $PY $HERE/$T read --run $TR --boot 5
  log "D53G CPU path test done ($TR)"
  ;;
*) echo "usage: bash launch_d53g.sh clevr | contact | cmnist [clevr jobid] | cputest"; exit 2;;
esac
