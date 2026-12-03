#!/bin/bash
# The fairness rows' jobs (EXP-F-02, F-04, F-05, F-06, F-08, F-09; register commit 85829943), all on the batch partition, from a
# pinned worktree of committed code. Run on the cluster host:
#
#   bash 2-classifier-guidance/scripts/paper1/investigation/exp_f_launch.sh <worktree> [stage ...]
#
# <worktree> is a git worktree at the commit to run (git worktree add --detach <worktree> <commit>); every job runs its scripts from
# there (REPO=<worktree>). Stages, all by default: f09 f08 f04 f05 f06 sheet. Job ids are appended to
# /datasets/mmolefe/poe_repair_min/paper1/logs/exp-f-jobs.txt. F04_JOB=<id> makes the sheet wait on an F-04 job submitted earlier. No bigbatch, no training; renders are CPU work on a batch node.
set -euo pipefail
WT=${1:?worktree path}; shift
STAGES=${*:-f09 f08 f04 f05 f06 sheet}
[ -d "$WT/.git" ] || [ -f "$WT/.git" ] || { echo "not a worktree: $WT"; exit 2; }
cd "$WT"
COMMIT=$(git rev-parse --short HEAD)
GPU=2-classifier-guidance/scripts/paper1/paper1_gpu.sbatch
CPU=2-classifier-guidance/scripts/paper1/paper1_render.sbatch
P=/datasets/mmolefe/poe_repair_min/paper1
SPLIT=$P/paper1-first-lone-red/split.json
EMPTY=$P/paper1-first-lone-red/mean-empty.pt
INV=investigation
LOG=$P/logs/exp-f-jobs.txt
COMMON=(--partition=batch --exclude=mscluster171,mscluster121,mscluster141 --export=ALL,FREE_MIN_MIB=9000,REPO=$WT)
declare -A ID

sub() {   # sub <key> <time> <dependency or ""> <script> <run> <command...>
  local key=$1 time=$2 dep=$3 script=$4 run=$5; shift 5
  local extra=()
  [ -n "$dep" ] && extra+=(--dependency="afterok:$dep")
  local id
  id=$(sbatch --parsable "${COMMON[@]}" "${extra[@]}" --time="$time" --job-name="$run-$key" \
       --output="$P/logs/%x-%j.log" "$script" "$run" "$@")
  ID[$key]=$id
  echo "$(date -u +%FT%TZ) commit=$COMMIT key=$key job=$id run=$run dep=${dep:-none}" | tee -a "$LOG"
}

for stage in $STAGES; do
  case $stage in
    f09)
      sub f09-read 01:00:00 "" $GPU paper1-exp-f09-transfer-floor $INV/exp_f09_transfer_floor.py read --run paper1-exp-f09-transfer-floor ;;
    f08)
      R=paper1-exp-f08-evaluator
      sub f08-renders 06:00:00 "" $CPU $R \
        render f08touch cycle cycle 8600000 0 360 + \
        render f08x-r2b1 2 1 8600000 1000 12 + render f08x-r1b2 1 2 8600000 2000 12 + \
        render f08x-r3b2 3 2 8600000 3000 12 + render f08x-r2b3 2 3 8600000 4000 12 + \
        render f08x-r4b3 4 3 8600000 5000 12 + render f08x-r3b4 3 4 8600000 6000 12 + \
        python 2-classifier-guidance/scripts/paper1/$INV/exp_f08_evaluator.py pack-renders --run $R/renders-64 + \
        python 2-classifier-guidance/scripts/paper1/$INV/exp_f08_evaluator.py controls --run $R/controls + \
        python 2-classifier-guidance/scripts/paper1/$INV/exp_f08_evaluator.py instrument --run $R/instrument ;;
    f04)
      R=paper1-exp-f04-matched-compute
      sub f04 08:00:00 "" $GPU $R \
        $INV/exp_f04_matched_compute.py tries --run $R --tries 0-4 + \
        $INV/exp_f04_matched_compute.py timing --run $R/timing --limit 128 --batch 128 + \
        $INV/exp_f04_matched_compute.py pick --run $R + \
        $INV/exp_f04_matched_compute.py read --run $R/read --base $R ;;
    f05)
      R=paper1-exp-f05-rival-tuning
      deps=""
      for net in ema0.100-0001003 ema0.100-0002759 ema0.050-0001003 ema0.050-0002759; do
        sub f05-$net 08:00:00 "" $GPU $R $INV/exp_f05_rival_tuning.py sample --run $R/screen --nets $net --neg-control
        deps=${deps:+$deps:}${ID[f05-$net]}
      done
      sub f05-final 04:00:00 "$deps" $GPU $R \
        $INV/exp_f05_rival_tuning.py read --run $R/read --screen $R/screen + \
        $INV/exp_f05_rival_tuning.py final --run $R/final --chosen $R/read/chosen.json + \
        $INV/exp_f05_rival_tuning.py read-final --run $R/read-final --chosen $R/read/chosen.json --final $R/final ;;
    f06)
      R=paper1-exp-f06-seed-populations
      sub f06-method-a 08:00:00 "" $GPU $R \
        paper1_layout_repair.py sample --run $R/apart/method_a --repair-step -1 --split $SPLIT --set evaluation --side apart --counts 1,2 + \
        paper1_layout_repair.py sample --run $R/unfiltered/method_a --repair-step -1 --seeds 80000-80255 --counts 1,2,3
      sub f06-b442 08:00:00 "" $GPU $R \
        paper1_layout_repair.py sample --run $R/apart/b442 --checkpoint $P/paper1-methodA-joint4-w192-u48k-centre/interaction.pt --hold 8 \
          --split $SPLIT --set evaluation --side apart --counts 1,2 + \
        paper1_layout_repair.py sample --run $R/unfiltered/b442 --checkpoint $P/paper1-methodA-joint4-w192-u48k-centre/interaction.pt --hold 8 \
          --seeds 80000-80255 --counts 1,2,3
      sub f06-joint 04:00:00 "" $GPU $R \
        paper1_rivals.py joint-sample --run $R/apart/joint --repair-step -1 --split $SPLIT --set evaluation --side apart --counts 1,2 + \
        paper1_rivals.py joint-sample --run $R/apart/joint_repair --split $SPLIT --set evaluation --side apart --counts 1,2 + \
        paper1_rivals.py joint-sample --run $R/unfiltered/joint --repair-step -1 --seeds 80000-80255 --counts 1,2,3 + \
        paper1_rivals.py joint-sample --run $R/unfiltered/joint_repair --seeds 80000-80255 --counts 1,2,3 + \
        paper1_sample.py lone --run $R/unfiltered/lone-red --expert red --seeds 80000-80255 + \
        paper1_sample.py lone --run $R/unfiltered/lone-blue --expert blue --seeds 80000-80255 + \
        paper1_sample.py paste --run $R/unfiltered/paste --red-dir $P/$R/unfiltered/lone-red --blue-dir $P/$R/unfiltered/lone-blue \
          --mean-empty $EMPTY --seeds 80000-80255 --order lower-on-top + \
        paper1_sample.py paste --run $R/apart/paste --red-dir $P/paper1-first-lone-red --blue-dir $P/paper1-first-lone-blue \
          --mean-empty $EMPTY --seeds 20000-20255 --counts 1,2 --order lower-on-top
      sub f06-read 01:00:00 "${ID[f06-method-a]}:${ID[f06-b442]}:${ID[f06-joint]}" $GPU $R $INV/exp_f06_seed_populations.py read --run $R/read ;;
    f06-read)
      R=paper1-exp-f06-seed-populations
      sub f06-read 01:00:00 "" $GPU $R $INV/exp_f06_seed_populations.py read --run $R/read ;;
    sheet)
      dep=""
      [ -n "${ID[f04]:-${F04_JOB:-}}" ] && dep=${ID[f04]:-$F04_JOB}
      [ -n "${ID[f08-renders]:-}" ] && dep=${dep:+$dep:}${ID[f08-renders]}
      R=paper1-exp-f02-blind-seeds
      sub sheet 02:00:00 "$dep" $CPU $R \
        python 2-classifier-guidance/scripts/paper1/$INV/exp_f_blind.py items --run $R + \
        python 2-classifier-guidance/scripts/paper1/$INV/exp_f_blind.py build --run $R
      sub owner 00:30:00 "${ID[sheet]}" $CPU paper1-exp-f08-evaluator \
        python 2-classifier-guidance/scripts/paper1/$INV/exp_f08_evaluator.py owner-sheet --run paper1-exp-f08-evaluator ;;
    *) echo "unknown stage $stage"; exit 2 ;;
  esac
done
