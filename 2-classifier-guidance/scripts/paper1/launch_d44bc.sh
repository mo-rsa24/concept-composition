#!/bin/bash
# Paper 1, designs D44b and D44c (review-experiment-designs.md, "2026-12-07 10:25 UTC: D44b ... and D44c ...", commit 0f73b4ab; the
# owner's yes for both, joint sides included). paper1_d44b.py's docstring holds D44b; paper1_d44.py's split option holds D44c.
# Batch partition (RTX 3060), the exclude list below. Jobs run in three lanes, each job waiting on the one before it in its lane
# (afterok), so at most three run at once; a training waits on its checks job with afterok.
#
#   bash launch_d44bc.sh bc   (after D44's read) eight jobs:
#     lane 1  J1  D44c checks: data (after the committed split files are rebuilt and compared), the scorer check, the checks, fid-check
#             J4  (after J1) D44c digit expert, joint model, its validation, the joint model's pictures
#             J8  (after J4, J5) D44c correction, identity, plain sum's and correction's pictures
#             J9  (after J8) D44c read
#     lane 2  J2  D44b: the pick classifier and its check, the digit and unconditioned guides with identity (b)
#             J5  (after J1, J2) D44c colour expert, then unconditioned model
#     lane 3  J3  D44b: the colour and joint guides with identity (b)
#             J6  (after J2, J3) D44b: identity (a), four tries with the pick for the correction, joint model and plain sum, the read
#                 (about 12 hours of sampling at D44's measured speed; each combination's tries are saved as drawn, so a rerun resumes)
#   bash launch_d44bc.sh bc-rest J1 J2 J3 J4   the jobs after J4, given the first four ids (used once, after the first layout's
#             later jobs were cancelled before starting because J6's time limit was too short)
#   bash launch_d44bc.sh b-sample   D44b with its guides built from the 0.100 EMA stored in D44's own training-state at 250,880
#             images (the supervisor's decision after the reruns failed identity (b)): one job, guides, identity (b) and (a), samples, read
#   bash launch_d44bc.sh cb   (after D44c's read) D44b's three parts on D44c's networks, read separately: one job, the pick, guides
#             built from D44c's stored state, identities, samples, read
#
# Every command skips what is already finished and overwrites nothing. Run from a worktree pinned at the committed code.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
P=/datasets/mmolefe/poe_repair_min/paper1
EX=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
BATCH="--parsable --no-requeue --partition=batch --exclude=$EX --export=ALL,REPO=$WT"
G=$HERE/paper1_d44.sbatch
A=paper1_d44.py
B=paper1_d44b.py
OUTF=$P/launch/d44bc.submitted.txt
PART=${PART:-10}

[ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- 2-classifier-guidance/scripts/paper1)" ] \
  || { echo "ABORT: uncommitted changes in $WT; jobs must run committed code"; exit 3; }
mkdir -p $P/launch $P/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUTF; }
COMMIT=$(git -C "$WT" rev-parse --short HEAD)
[ "${1:-}" = bc-rest ] || [ "${1:-}" = bc-fix ] || [ "${1:-}" = b-sample ] || [ "$(squeue -u "$USER" -h -o "%j" | grep -c '^paper1-d44' || true)" -eq 0 ] \
  || { echo "ABORT: D44 jobs are already queued"; exit 3; }
sub() { local name=$1 time=$2 dep=$3; shift 3; sbatch $BATCH --time=$time --job-name=$name ${dep:+--dependency=afterok:$dep} $G $name "$@"; }

rest() {  # rest J1 J2 J3 J4: the jobs after J4
  local J1=$1 J2=$2 J3=$3 J4=$4 C="--split d44c" T=paper1-d44c-train S=paper1-d44c-samples
  J5=$(sub paper1-d44c-colour-uncond 12:00:00 $J1:$J2 $A $C edm2-train --run $T/colour --model colour --part-hours $PART \
       + $A $C edm2-train --run $T/uncond --model uncond --part-hours $PART)
  log "D44c colour expert, unconditioned model (after $J1, $J2) from $COMMIT in $WT: $J5"
  J6=$(sub paper1-d44b-sample-read 23:50:00 $J2:$J3 $B identity --run paper1-d44b-samples/identity \
       + $B sample --run paper1-d44b-samples/corr --system corr --set unseen + $B sample --run paper1-d44b-samples/corr --system corr --set seen \
       + $B sample --run paper1-d44b-samples/joint --system joint --set unseen + $B sample --run paper1-d44b-samples/joint --system joint --set seen \
       + $B sample --run paper1-d44b-samples/plain --system plain --set unseen + $B sample --run paper1-d44b-samples/plain --system plain --set seen \
       + $B read --run paper1-d44b-read)
  log "D44b identity (a), four tries with the pick, read (after $J2, $J3) from $COMMIT in $WT: $J6"
  J8=$(sub paper1-d44c-corr 14:00:00 $J4:$J5 $A $C wait --run $T/corr --models digit,colour,uncond --hours 1 \
       + $A $C corr-train --run $T/corr --resume --part-hours $PART + $A $C identity --run $S/identity \
       + $A $C sample --run $S/plain --system plain --set unseen + $A $C sample --run $S/plain --system plain --set seen \
       + $A $C sample --run $S/corr --system corr --set unseen + $A $C sample --run $S/corr --system corr --set seen)
  log "D44c correction, identity, plain sum's and correction's pictures (after $J4, $J5) from $COMMIT in $WT: $J8"
  J9=$(sub paper1-d44c-read 02:00:00 $J8 $A $C read --run paper1-d44c-read)
  log "D44c read (after $J8) from $COMMIT in $WT: $J9"
}

samples_and_read() {  # samples_and_read <split flag or ""> <prefix>: four guides built from the stored state, identity (a), samples, read
  local C=$1 X=$2
  local CMD=()
  for m in digit colour uncond joint; do
    CMD+=($B $C guide-build --run $X-guides-d44state/$m --model $m +)
  done
  CMD+=($B $C identity --run $X-samples/identity)
  for sys in corr joint plain; do for set in unseen seen; do
    CMD+=(+ $B $C sample --run $X-samples/$sys --system $sys --set $set)
  done; done
  CMD+=(+ $B $C read --run $X-read)
  echo "${CMD[@]}"
}

case "${1:-}" in
b-sample)
  # D44b after the supervisor's decision: guides built from the EMA in D44's own training-state at 250,880 images
  for m in digit colour uncond joint; do mkdir -p $P/paper1-d44b-guides-d44state/$m; done
  J=$(sub paper1-d44b-sample-read 23:50:00 "" $(samples_and_read "" paper1-d44b))
  log "D44b guides from D44's stored state, identity (b) and (a), four tries with the pick, read from $COMMIT in $WT: $J"
  ;;
bc-fix)
  # after identity (b) failed: D44c continues (J1 and J4 already ran or run), and D44b's guides are finished and compared and the
  # diagnostic run; D44b's sampling is not submitted until identity (b) is settled
  shift
  [ $# -eq 1 ] || { echo "usage: launch_d44bc.sh bc-fix J4"; exit 2; }
  J4=$1 C="--split d44c" T=paper1-d44c-train S=paper1-d44c-samples
  mkdir -p $P/paper1-d44b-diagnostic
  J5=$(sub paper1-d44c-colour-uncond 12:00:00 "" $A $C edm2-train --run $T/colour --model colour --part-hours $PART \
       + $A $C edm2-train --run $T/uncond --model uncond --part-hours $PART)
  log "D44c colour expert, unconditioned model from $COMMIT in $WT: $J5"
  JG=$(sub paper1-d44b-guides 03:00:00 "" $B guide-train --run paper1-d44b-guides/digit --model digit \
      + $B guide-train --run paper1-d44b-guides/colour --model colour + $B guide-train --run paper1-d44b-guides/uncond --model uncond \
      + $B guide-train --run paper1-d44b-guides/joint --model joint + $B guide-diagnostic --run paper1-d44b-diagnostic)
  log "D44b guides finished and compared, the identity (b) diagnostic, from $COMMIT in $WT: $JG"
  J8=$(sub paper1-d44c-corr 14:00:00 $J4:$J5 $A $C wait --run $T/corr --models digit,colour,uncond --hours 1 \
       + $A $C corr-train --run $T/corr --resume --part-hours $PART + $A $C identity --run $S/identity \
       + $A $C sample --run $S/plain --system plain --set unseen + $A $C sample --run $S/plain --system plain --set seen \
       + $A $C sample --run $S/corr --system corr --set unseen + $A $C sample --run $S/corr --system corr --set seen)
  log "D44c correction, identity, plain sum's and correction's pictures (after $J4, $J5) from $COMMIT in $WT: $J8"
  J9=$(sub paper1-d44c-read 02:00:00 $J8 $A $C read --run paper1-d44c-read)
  log "D44c read (after $J8) from $COMMIT in $WT: $J9"
  ;;
bc-rest)
  shift
  [ $# -eq 4 ] || { echo "usage: launch_d44bc.sh bc-rest J1 J2 J3 J4"; exit 2; }
  rest "$@"
  ;;
bc)
  python3 -c "import json,sys; r=json.load(open('$P/paper1-d44-read/d44-read.json')); sys.exit(0 if 'fid_floor' in r else 1)" \
    || { echo "ABORT: D44's read with FID is not written"; exit 3; }
  for r in data/scorer data/checks data/fid-check train/digit train/colour train/uncond train/joint train/corr \
           samples/identity samples/plain samples/corr samples/joint samples/joint-lowest-val read; do mkdir -p $P/paper1-d44c-$r; done
  for r in guides/digit guides/colour guides/uncond guides/joint pick samples/identity samples/corr samples/joint samples/plain read; do
    mkdir -p $P/paper1-d44b-$r; done
  C="--split d44c"
  T=paper1-d44c-train
  S=paper1-d44c-samples
  J1=$(sub paper1-d44c-checks 02:00:00 "" $A $C data --run paper1-d44c-data + $A $C scorer --run paper1-d44c-data/scorer \
       + $A $C checks --run paper1-d44c-data/checks + $A $C fid-check --run paper1-d44c-data/fid-check)
  log "D44c checks from $COMMIT in $WT: $J1"
  J2=$(sub paper1-d44b-prep1 03:00:00 "" $B pick-train --run paper1-d44b-pick \
       + $B guide-train --run paper1-d44b-guides/digit --model digit + $B guide-train --run paper1-d44b-guides/uncond --model uncond)
  log "D44b pick and digit, unconditioned guides from $COMMIT in $WT: $J2"
  J3=$(sub paper1-d44b-prep2 03:00:00 "" $B guide-train --run paper1-d44b-guides/colour --model colour \
       + $B guide-train --run paper1-d44b-guides/joint --model joint)
  log "D44b colour and joint guides from $COMMIT in $WT: $J3"
  J4=$(sub paper1-d44c-digit-joint 12:00:00 $J1 $A $C edm2-train --run $T/digit --model digit --part-hours $PART \
       + $A $C edm2-train --run $T/joint --model joint --part-hours $PART + $A $C joint-validate --run $T/joint \
       + $A $C sample --run $S/joint --system joint --set unseen + $A $C sample --run $S/joint --system joint --set seen \
       + $A $C sample --run $S/joint-lowest-val --system joint --set unseen --net lowest \
       + $A $C sample --run $S/joint-lowest-val --system joint --set seen --net lowest)
  log "D44c digit expert, joint model, its pictures (after $J1) from $COMMIT in $WT: $J4"
  rest $J1 $J2 $J3 $J4
  ;;
cb)
  [ -f $P/paper1-d44c-read/d44-read.json ] || { echo "ABORT: D44c's read is not written"; exit 3; }
  for r in guides/digit guides/colour guides/uncond guides/joint pick samples/identity samples/corr samples/joint samples/plain read; do
    mkdir -p $P/paper1-d44cb-$r; done
  C="--split d44c"
  for m in digit colour uncond joint; do mkdir -p $P/paper1-d44cb-guides-d44state/$m; done
  K=$(sub paper1-d44cb-sample-read 23:50:00 "" $B --split d44c pick-train --run paper1-d44cb-pick + $(samples_and_read "--split d44c" paper1-d44cb))
  log "D44b on D44c: pick, guides from D44c's stored state, identities, four tries with the pick, read from $COMMIT in $WT: $K"
  ;;
*) echo "usage: launch_d44bc.sh bc | cb"; exit 2 ;;
esac
