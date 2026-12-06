#!/bin/bash
# Paper 1, D36: open discovery in the correction's hidden layer, then perturbation (artifacts/notes/paper-1-investigation/
# review-experiment-designs.md, section 'D36: open discovery in the correction's hidden layer, then perturbation'; design commit
# 6c3bf4f6). paper1_d36_discovery.py holds every rule. Run from a worktree pinned at the committed code.
#
#   bash launch_d36.sh discover   one batch job (RTX 3060): the dictionary by the fixed rule, the 16 principal components, per feature
#                                 the gallery, brief and step profile, the output shares and stage B's 8 features, into
#                                 paper1-d36-discovery. Stops if no dictionary reaches the keep line.
#   bash launch_d36.sh b1         one batch job: none (the hook installed, changing nothing) for counts 1 and 2, the identity against
#                                 D35 at seeds 0 to 7, then f1 to f4 zeroed and doubled; into paper1-d36-perturb/<arm>/c<k>. Creates
#                                 every run folder of stage B first.
#   bash launch_d36.sh b2         one batch job, only once identity.json passes: f5 to f8 and the random direction, zeroed and doubled.
#   bash launch_d36.sh read       one batch job: the reader (counter on the GPU) with the bar, into paper1-d36-perturb.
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
X=paper1_d36_discovery.py
MODE="--mode b442-look-undo-both"
D=paper1-d36-discovery
R=paper1-d36-perturb
OUTF=$P/launch/d36.submitted.txt
STAGE=${1:?discover, b1, b2 or read}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
git -C "$WT" ls-files --error-unmatch 2-classifier-guidance/scripts/paper1/$X >/dev/null \
  || { echo "ABORT: $X is not committed"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
space() {
  USE=$(df --output=pcent $P | tail -1 | tr -dc '0-9')
  [ "$USE" -lt 90 ] || { echo "ABORT: /datasets is $USE% full"; exit 3; }
}
arms() {   # $1 $2: feature ranks from..to; then the random direction if $3 is 1
  for r in $(seq $1 $2); do echo f$r-zero f$r-double; done
  [ "${3:-0}" = 1 ] && echo random-zero random-double || true
}
perturb_cmds() {   # arm names on stdin-less args: emits the command list for counts 1 and 2
  local first=1
  for a in "$@"; do
    for k in 1 2; do
      [ $first = 1 ] || CMD+=(+)
      first=0
      CMD+=($X perturb --perturb $a --arm d13 sample --run $R/$a/c$k $MODE $EVAL --counts $k --limit 128)
    done
  done
}

case "$STAGE" in
discover)
  n=$(ls $P/paper1-d35-where/c{1,2,3}/recordings/count-*/*.npz | wc -l)
  [ "$n" = 96 ] || { echo "ABORT: $n D35 recordings, not 96"; exit 3; }
  for f in $P/paper1-d11-layout/interaction-final.pt $P/paper1-first-lone-red/mean-empty.pt $SPLIT; do
    [ -e $f ] || { echo "ABORT: missing $f"; exit 3; }
  done
  space
  [ ! -e $P/$D ] || [ -z "$(ls -A $P/$D)" ] || { echo "ABORT: $P/$D holds files; never overwrite"; exit 3; }
  mkdir -p $P/$D
  log "D36 discover from $(git -C "$WT" rev-parse --short HEAD) in $WT (run folder created)"
  job=$(sbatch --parsable $BATCH --time=01:30:00 --job-name=$D $S $D $X discover --run $D)
  log "D36 discover (dictionary by the fixed rule, 16 components, galleries, briefs, profiles, stage B's 8 features): $job ($D)"
  ;;
b1)
  grep -q '"kept": true' $P/$D/features.json || { echo "ABORT: no kept dictionary in $P/$D/features.json (or not visible yet)"; exit 3; }
  space
  [ ! -e $P/$R ] || { echo "ABORT: $P/$R exists; never overwrite"; exit 3; }
  for a in none $(arms 1 8 1); do for k in 1 2; do mkdir -p $P/$R/$a/c$k; done; done
  CMD=()
  perturb_cmds none
  CMD+=(+ $X identity --run $R +)
  perturb_cmds $(arms 1 4 0)
  log "D36 b1 from $(git -C "$WT" rev-parse --short HEAD) in $WT (run folders created: $(ls $P/$R | wc -l) perturbations x 2 counts)"
  job=$(sbatch --parsable $BATCH --time=04:00:00 --job-name=$R-b1 $S $R "${CMD[@]}")
  log "D36 b1 (none for counts 1 and 2, identity against D35 at seeds 0-7, f1 to f4 zeroed and doubled): $job ($R)"
  ;;
b2)
  grep -q '"pass": true' $P/$R/identity.json || { echo "ABORT: $P/$R/identity.json missing, failed, or not visible yet"; exit 3; }
  space
  CMD=()
  perturb_cmds $(arms 5 8 1)
  job=$(sbatch --parsable $BATCH --time=04:00:00 --job-name=$R-b2 $S $R "${CMD[@]}")
  log "D36 b2 from $(git -C "$WT" rev-parse --short HEAD) (f5 to f8 and the random direction, zeroed and doubled): $job ($R)"
  ;;
read)
  job=$(sbatch --parsable $BATCH --time=00:30:00 --job-name=$R-read $S $R $X read --run $R)
  log "D36 read (counts right and contact by the automatic read, the bar): $job ($R)"
  ;;
*)
  echo "usage: bash launch_d36.sh discover | b1 | b2 | read"; exit 2 ;;
esac
