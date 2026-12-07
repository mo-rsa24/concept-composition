#!/bin/bash
#SBATCH --job-name=paper1-d46-cpu
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=28G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/datasets/mmolefe/poe_repair_min/paper1/logs/%x-%j.log
#
# Paper 1, design D46: CPU work (the data step) as a batch job, from a worktree pinned at committed code. A batch node has 6
# CPUs and about 30 GB (sinfo -p batch, 2026-12-07), so the job asks for 6 and 28 GB; run paper1_d46_data.py prep with --workers 6.
#
#   sbatch --exclude=<list> --export=ALL,REPO=<worktree> paper1_d46_cpu.sbatch <out folder> <script> <args...> [+ <script> <args...>]...
#
# <script> is a file in 2-classifier-guidance/scripts/paper1/; commands separated by a lone + run in order and stop at the first
# failure. The disk guard reads <out folder>'s filesystem, the one the commands write to.
set -uo pipefail
OUT=${1:?out folder}; shift
[ $# -ge 1 ] || { echo "ABORT: no command given"; exit 2; }
REPO=${REPO:?REPO must name the pinned worktree}
CODE=$REPO/2-classifier-guidance/scripts/paper1
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
PARENT=$(dirname "$OUT")
[ -d "$PARENT" ] || { echo "ABORT: $PARENT not visible from $(hostname -s)"; exit 3; }
mkdir -p "$OUT"; [ -d "$OUT" ] || { echo "ABORT: could not create $OUT"; exit 3; }
USE=$(df --output=pcent "$OUT" | tail -1 | tr -dc '0-9')
[ -n "$USE" ] && [ "$USE" -lt 90 ] || { echo "ABORT: $OUT is ${USE:-unknown}% full"; exit 3; }
[ -x "$PY" ] || { echo "ABORT: python $PY missing on $(hostname -s)"; exit 3; }
echo "[$(date -u +%FT%TZ)] job=${SLURM_JOB_ID:-none} node=$(hostname -s) cpus=${SLURM_CPUS_PER_TASK:-?} disk=${USE}% python=$PY" \
     "commit=$(git -C "$REPO" rev-parse --short HEAD) out=$OUT"
rc=0
while [ $# -gt 0 ]; do
  CMD=()
  while [ $# -gt 0 ] && [ "$1" != "+" ]; do CMD+=("$1"); shift; done
  [ $# -gt 0 ] && shift
  [ -f "$CODE/${CMD[0]}" ] || { echo "ABORT: no script $CODE/${CMD[0]}"; rc=2; break; }
  echo "[$(date -u +%FT%TZ)] RUN ${CMD[*]}"
  "$PY" "$CODE/${CMD[0]}" "${CMD[@]:1}"; rc=$?
  echo "[$(date -u +%FT%TZ)] EXIT $rc ${CMD[0]}"
  [ "$rc" -eq 0 ] || break
done
echo "[$(date -u +%FT%TZ)] DONE exit=$rc"
exit $rc
