#!/bin/bash
#SBATCH --job-name=paper1-d50-c-big
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --time=01:00:00
#SBATCH --output=/datasets/mmolefe/poe_repair_min/paper1/logs/%x-%j.log
#
# Paper 1, design D50 stage C on one biggpu node with two 49 GB cards (mscluster106 or 108, 2x Quadro RTX 8000; 109, 2x RTX A6000;
# never 110 to 112, which co3 cannot drive): C0 on GPU 0 and C1 on GPU 1 at the same time, two processes in this one job, because C1
# at batch 256 needs about 32 GiB (supervisor's choice, 10 December). Submit through launch_d50.sh with --nodelist:
#
#   sbatch --nodelist=<node> --export=ALL,REPO=<pinned worktree> paper1_d50c_biggpu.sbatch probe | train
#
#   probe  paper1_d50c.py probe at lambda 0 (GPU 0) and lambda 1 (GPU 1), batch 256, PROBE_STEPS steps each (default 300)
#   train  paper1_d50c.py train --arm C0 (GPU 0) and --arm C1 (GPU 1), --resume, so a resubmitted job continues from state.pt
# Each process logs to /datasets/mmolefe/poe_repair_min/paper1/logs/<job name>-<job id>-<arm>.log; the job fails if either fails.
set -uo pipefail
MODE=${1:?probe or train}
REPO=${REPO:-/home-mscluster/mmolefe/Playground/PhD/concept-composition}
ROOT=/datasets/mmolefe/poe_repair_min/paper1
SMALL=$REPO/outputs/paper1/d50
CODE=$REPO/2-classifier-guidance/scripts/paper1
LOGS=$ROOT/logs
FREE_MIN_MIB=${FREE_MIN_MIB:-45000}   # C1 at batch 256 is about 32 GiB; a 49 GB card shows about 48,600 MiB free when idle
PROBE_STEPS=${PROBE_STEPS:-300}

# --- checks before any work (environment/hpc/execution-protocol.md, step 4), for both cards ---
[ -d "$ROOT" ] || { echo "ABORT: $ROOT not visible from $(hostname -s)"; exit 3; }
USE=$(df --output=pcent "$ROOT" | tail -1 | tr -dc '0-9')
[ -n "$USE" ] && [ "$USE" -lt 90 ] || { echo "ABORT: $ROOT is ${USE:-unknown}% full"; exit 3; }
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
[ -x "$PY" ] || { echo "ABORT: python $PY missing on $(hostname -s)"; exit 3; }
case "$(hostname -s)" in mscluster110|mscluster111|mscluster112) echo "ABORT: $(hostname -s) needs co3_bw"; exit 3;; esac
for g in 0 1; do
  read -r USED FREE UTIL NAME < <(nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu,name --format=csv,noheader,nounits -i $g 2>/dev/null | tr -d ',')
  case "$USED" in ''|*[!0-9]*) echo "ABORT: GPU $g not visible or memory reading '$USED'"; exit 4;; esac
  case "$UTIL" in ''|*[!0-9]*) echo "ABORT: GPU $g faulted, utilisation '$UTIL'"; exit 4;; esac
  echo "gpu $g ($NAME): used ${USED} MiB, free ${FREE} MiB, utilisation ${UTIL}%, needs ${FREE_MIN_MIB} MiB free"
  [ "$FREE" -ge "$FREE_MIN_MIB" ] || { echo "ABORT: GPU $g has ${FREE} MiB free, this job needs ${FREE_MIN_MIB}"; exit 4; }
  CUDA_VISIBLE_DEVICES=$g "$PY" -I -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() and (torch.ones(100,100,device='cuda')@torch.ones(100,100,device='cuda')).sum().item()==1e6 else 6)" \
    || { echo "ABORT: CUDA probe failed on GPU $g"; exit 6; }
done
export HF_HUB_OFFLINE=1 MNIST_RAW=/datasets/mmolefe/raw/mnist
cd "$REPO" || { echo "ABORT: no checkout at $REPO"; exit 3; }
echo "[$(date -u +%H:%M:%S)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) disk=${USE}% python=$PY commit=$(git rev-parse --short HEAD) mode=$MODE"

run_arm() {   # gpu arm args...
  local g=$1 arm=$2; shift 2
  local log=$LOGS/${SLURM_JOB_NAME:-paper1-d50-c-big}-${SLURM_JOB_ID:-none}-$arm.log
  echo "[$(date -u +%H:%M:%S)] GPU $g $arm: $PY -I $CODE/paper1_d50c.py $* > $log"
  CUDA_VISIBLE_DEVICES=$g "$PY" -I "$CODE/paper1_d50c.py" "$@" > "$log" 2>&1 &
  PIDS+=($!)
}
PIDS=()
case "$MODE" in
probe)
  run_arm 0 C0 probe --run paper1-d50-c/probe-biggpu-C0 --probe 0:256 --steps "$PROBE_STEPS"
  run_arm 1 C1 probe --run paper1-d50-c/probe-biggpu-C1 --probe 1:256 --steps "$PROBE_STEPS" ;;
train)
  run_arm 0 C0 train --run paper1-d50-c/train-C0 --arm C0 --resume
  run_arm 1 C1 train --run paper1-d50-c/train-C1 --arm C1 --resume ;;
*) echo "ABORT: mode $MODE"; exit 2 ;;
esac
echo "pids ${PIDS[*]}"
rc=0
for p in "${PIDS[@]}"; do wait "$p" || rc=1; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

# --- small outputs to the checkout ---
mkdir -p "$SMALL"
for f in $(find "$ROOT/paper1-d50-c" -maxdepth 2 -type f \( -name '*.json' -o -name '*.md' \) -size -20M 2>/dev/null); do
  rel=${f#$ROOT/}; mkdir -p "$SMALL/$(dirname "$rel")"; cp "$f" "$SMALL/$rel"
done
echo "[$(date -u +%H:%M:%S)] DONE mode=$MODE exit=$rc"
exit $rc
