#!/bin/bash
#SBATCH --job-name=paper1-d44
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --time=02:00:00
#SBATCH --exclude=mscluster135,mscluster171,mscluster121,mscluster141,mscluster129,mscluster123,mscluster128,mscluster137,mscluster139,mscluster142
#SBATCH --output=/datasets/mmolefe/poe_repair_min/paper1/logs/%x-%j.log
#
# Paper 1, design D44: one GPU job on a batch RTX 3060 running paper1_d44.py commands in order. paper1_gpu.sbatch's checks, unchanged,
# with one difference: a command may write to any /datasets/mmolefe/poe_repair_min/paper1/paper1-d44-* folder (its --run must start
# with paper1-d44, which covers D44b's and D44c's paper1-d44b-* and paper1-d44c-*), so one job can train and then sample. Submit through launch_d44.sh, which passes the whole exclude list:
#
#   sbatch --export=ALL,REPO=<pinned worktree> paper1_d44.sbatch <label> <command...> [+ <command...>]...
#
# Every <command> is paper1_d44.py or paper1_d44b.py [--split d44c] <subcommand> --run paper1-d44<...>. Commands separated by a lone + run in order and stop at the
# first failure; an exit of 75 is a training part that ended before its run did (the same command resumes it).
set -uo pipefail
LABEL=${1:?label}; shift
[ $# -ge 1 ] || { echo "ABORT: no command given"; exit 2; }
REPO=${REPO:-/home-mscluster/mmolefe/Playground/PhD/concept-composition}
ROOT=/datasets/mmolefe/poe_repair_min/paper1
SMALL=$REPO/outputs/paper1/d44
CODE=$REPO/2-classifier-guidance/scripts/paper1
FREE_MIN_MIB=${FREE_MIN_MIB:-9000}   # a 3060 shows about 11,909 MiB free when idle (environment/hpc/nodes.md)

# --- checks before any work (environment/hpc/execution-protocol.md, step 4) ---
[ -d "$ROOT" ] || { echo "ABORT: $ROOT not visible from $(hostname -s)"; exit 3; }
USE=$(df --output=pcent "$ROOT" | tail -1 | tr -dc '0-9')
[ -n "$USE" ] && [ "$USE" -lt 90 ] || { echo "ABORT: $ROOT is ${USE:-unknown}% full"; exit 3; }
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
[ -x "$PY" ] || { echo "ABORT: python $PY missing on $(hostname -s)"; exit 3; }
read -r USED FREE UTIL TOTAL < <(nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu,memory.total --format=csv,noheader,nounits -i 0 2>/dev/null | tr -d ',')
case "$USED" in ''|*[!0-9]*) echo "ABORT: no GPU visible or memory reading '$USED'"; exit 4;; esac
case "$UTIL" in ''|*[!0-9]*) echo "ABORT: gpu faulted, utilisation '$UTIL'"; exit 4;; esac
echo "gpu device 0: used ${USED} MiB, free ${FREE} MiB, needs ${FREE_MIN_MIB} MiB free"
[ "$FREE" -ge "$FREE_MIN_MIB" ] || { echo "ABORT: device 0 has ${FREE} MiB free, this job needs ${FREE_MIN_MIB}"; exit 4; }
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 MNIST_RAW=/datasets/mmolefe/raw/mnist
"$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() and (torch.ones(100,100,device='cuda')@torch.ones(100,100,device='cuda')).sum().item()==1e6 else 6)" \
  || { echo "ABORT: CUDA probe failed"; exit 6; }
cd "$REPO" || { echo "ABORT: no checkout at $REPO"; exit 3; }
echo "[$(date -u +%H:%M:%S)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0) memory=${TOTAL}MiB disk=${USE}% python=$PY commit=$(git rev-parse --short HEAD) label=$LABEL"

# --- the commands ---
rc=0
while [ $# -gt 0 ]; do
  CMD=()
  while [ $# -gt 0 ] && [ "$1" != "+" ]; do CMD+=("$1"); shift; done
  [ $# -gt 0 ] && shift
  case "${CMD[0]}" in paper1_d44.py|paper1_d44b.py) ;; *) echo "ABORT: not a paper1_d44.py or paper1_d44b.py command: ${CMD[*]}"; rc=2; break;; esac
  [[ " ${CMD[*]} " == *" --run paper1-d44"* ]] || { echo "ABORT: command does not write under paper1-d44*: ${CMD[*]}"; rc=2; break; }
  echo "[$(date -u +%H:%M:%S)] RUN ${CMD[*]}"
  "$PY" "$CODE/${CMD[0]}" "${CMD[@]:1}"; rc=$?
  echo "[$(date -u +%H:%M:%S)] EXIT $rc ${CMD[1]}"
  [ "$rc" -eq 0 ] || break
done

# --- small outputs to the checkout (json and md at the top of each paper1-d44-* folder and one level down) ---
mkdir -p "$SMALL"
for f in $(for d in "$ROOT"/paper1-d44*; do find "$d" -maxdepth 2 -type f \( -name '*.json' -o -name '*.md' \) -size -20M; done 2>/dev/null); do
  rel=${f#$ROOT/}; mkdir -p "$SMALL/$(dirname "$rel")"; cp "$f" "$SMALL/$rel"
done
echo "[$(date -u +%H:%M:%S)] DONE label=$LABEL exit=$rc"
exit $rc
