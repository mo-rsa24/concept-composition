#!/bin/bash
# Runs on a RunPod pod: a job under a self-stop. A timer started at launch stops the pod after <hours> whatever happens (the job
# hung, the watcher on the cluster is gone, the network is down); when the job ends, its exit code is written, the pod waits GRACE
# seconds (default 600) so the cluster can copy the last results, then stops itself. runpodctl takes the pod id and key from the
# container's own environment (read from PID 1, since ssh sessions do not inherit them); the account key is never on the pod.
#   bash pod_guard.sh <hours> <pod-id> <tag> <command...>          log /workspace/logs/<tag>.log, exit code <tag>.rc
set -uo pipefail
H=${1:?hours}; ID=${2:?pod id}; TAG=${3:?tag}; shift 3
while IFS= read -r -d '' kv; do case "$kv" in RUNPOD_*) export "$kv" ;; esac; done < /proc/1/environ
mkdir -p /workspace/logs
command -v runpodctl >/dev/null || { curl -fsSL -m 60 https://github.com/runpod/runpodctl/releases/latest/download/runpodctl-linux-amd64 -o /usr/local/bin/runpodctl && chmod +x /usr/local/bin/runpodctl; }
command -v runpodctl >/dev/null || { echo "ABORT: no runpodctl on this pod, so it cannot stop itself" | tee /workspace/logs/$TAG.rc; exit 9; }
stopper() { runpodctl stop pod "$ID" >> /workspace/logs/$TAG.stop.log 2>&1; }
( sleep "$(python3 -c "print(int(float('$H') * 3600))")"; echo "timer fired $(date -u +%FT%TZ)" >> /workspace/logs/$TAG.timer; stopper ) &
echo "[$(date -u +%H:%M:%S)] guard: pod $ID stops itself after $H h; job: $*"
"$@"
rc=$?
echo "$rc" > /workspace/logs/$TAG.rc
echo "[$(date -u +%H:%M:%S)] job exit $rc; stopping in ${GRACE:-600}s"
sleep "${GRACE:-600}"
stopper
