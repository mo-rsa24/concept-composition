#!/bin/bash
# RunPod batch two (supervisor page, 2026-11-30 13:35 UTC): one pod's life from the cluster side, built on pod.sh.
# Every input is copied to the pod at the same absolute path it has on the cluster, so the scripts run unchanged there; every
# output is copied back to the same path and checked file by file with sha256 before the pod is stopped. Nothing a run needs
# lives only on a pod disk. Each pod's id, address and start and stop times go to $STATE/<name>.env and $STATE/ledger.tsv,
# which give the dollars spent (hours times the pod's hourly price).
#
#   batch2_pod.sh up <name>                   create a Secure RTX 4090 pod and wait for SSH
#   batch2_pod.sh push <name> <abs path>...   copy files or folders to the same paths on the pod
#   batch2_pod.sh setup <name>                build the co3 environment (setup-co3-on-pod.sh) and copy the repo's scripts
#   batch2_pod.sh run <name> <tag> <cmd>      start <cmd> under nohup on the pod; log /workspace/logs/<tag>.log, exit code <tag>.rc
#   batch2_pod.sh sh <name> <cmd>             run a command on the pod and print its output
#   batch2_pod.sh pull <name> <abs dir>       copy a folder back and check every file's sha256 against the pod's
#   batch2_pod.sh stop <name>                 stop the pod and confirm with a GraphQL query that it is no longer running
#   batch2_pod.sh spend                       hours and dollars per pod of this batch from the ledger
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
STATE=/datasets/mmolefe/poe_repair_min/runpod-batch2/pods
mkdir -p "$STATE"
SSHO="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ServerAliveInterval=30 -o ConnectTimeout=20"
load() { [ -s "$STATE/$1.env" ] || { echo "no pod named $1"; exit 2; }; . "$STATE/$1.env"; }
ssh_pod() { ssh -i ~/.ssh/id_ed25519 -p "$PORT" $SSHO root@"$IP" "$@"; }
rsync_to() { rsync -a -e "ssh -i $HOME/.ssh/id_ed25519 -p $PORT $SSHO" "$@"; }
gql() {
  local body; body=$(python3 -c 'import json,sys; print(json.dumps({"query": sys.argv[1]}))' "$1")
  curl -sS -m 60 https://api.runpod.io/graphql -H "Content-Type: application/json" -H "Authorization: Bearer $(cat ~/.runpod/key)" -d "$body"
}
case "${1:?up|push|setup|run|sh|pull|stop|spend}" in
  up)
    NAME=${2:?name}
    [ -s "$STATE/$NAME.env" ] && { echo "pod $NAME already recorded in $STATE/$NAME.env"; exit 2; }
    OUT=$(bash "$HERE/pod.sh" create "$NAME") || { echo "create failed: $OUT"; exit 1; }
    read -r ID COST GPU <<< "$OUT"
    [ -n "$ID" ] || { echo "create gave no pod id"; exit 1; }
    START=$(date -u +%s)
    printf 'ID=%s\nCOST=%s\nSTART=%s\n' "$ID" "$COST" "$START" > "$STATE/$NAME.env"
    printf '%s\t%s\tcreated\t%s\t%s\t%s\n' "$NAME" "$ID" "$(date -u +%FT%TZ)" "$COST" "$GPU" >> "$STATE/ledger.tsv"
    echo "created $NAME $ID $COST/h $GPU"
    for i in $(seq 1 60); do
      if out=$(bash "$HERE/pod.sh" ssh "$ID" 2>/dev/null); then
        read -r IP PORT <<< "$out"; printf 'IP=%s\nPORT=%s\n' "$IP" "$PORT" >> "$STATE/$NAME.env"
        for j in $(seq 1 30); do
          ssh -i ~/.ssh/id_ed25519 -p "$PORT" $SSHO root@"$IP" true 2>/dev/null && { echo "ssh ready $IP:$PORT"; exit 0; }
          sleep 10
        done
      fi
      sleep 10
    done
    echo "pod $NAME never answered on SSH; stop it with: $0 stop $NAME"; exit 1 ;;
  push)
    NAME=${2:?name}; shift 2; load "$NAME"
    for p in "$@"; do
      case "$p" in /*) ;; *) echo "push takes absolute paths: $p"; exit 2 ;; esac
      ssh_pod "mkdir -p '$(dirname "$p")'"
      if [ -d "$p" ]; then rsync_to "$p/" root@"$IP":"$p/"; else rsync_to "$p" root@"$IP":"$p"; fi
    done ;;
  setup)
    NAME=${2:?name}; load "$NAME"
    ssh_pod "mkdir -p /workspace/logs '$REPO'"
    rsync_to "$HERE/setup-co3-on-pod.sh" "$HERE/co3-image/requirements.txt" root@"$IP":/workspace/
    ssh_pod "cd /workspace && bash setup-co3-on-pod.sh /workspace/requirements.txt" 2>&1 | tail -3
    ssh_pod "mkdir -p '$REPO/2-classifier-guidance/scripts'"
    rsync_to --exclude __pycache__ "$REPO/2-classifier-guidance/scripts/" root@"$IP":"$REPO/2-classifier-guidance/scripts/"
    echo "commit $(git -C "$REPO" rev-parse --short HEAD) copied" ;;
  run)
    NAME=${2:?name}; TAG=${3:?tag}; CMD=${4:?command}; load "$NAME"
    ssh_pod "mkdir -p /workspace/logs; cd /workspace; nohup bash -c 'source /workspace/co3/bin/activate; export WANDB_MODE=offline PYTHONUNBUFFERED=1; ( $CMD ); echo \$? > /workspace/logs/$TAG.rc' > /workspace/logs/$TAG.log 2>&1 < /dev/null & echo started $TAG" ;;
  sh)
    NAME=${2:?name}; load "$NAME"; ssh_pod "${3:?command}" ;;
  pull)
    NAME=${2:?name}; D=${3:?abs dir}; load "$NAME"
    mkdir -p "$D"
    rsync -a -e "ssh -i $HOME/.ssh/id_ed25519 -p $PORT $SSHO" root@"$IP":"$D/" "$D/"
    ssh_pod "cd '$D' && find . -type f -print0 | sort -z | xargs -0 sha256sum" > "$STATE/$NAME.pull.sha256"
    (cd "$D" && sha256sum --quiet -c "$STATE/$NAME.pull.sha256") && echo "sha256 ok: $(wc -l < "$STATE/$NAME.pull.sha256") files in $D" ;;
  stop)
    NAME=${2:?name}; load "$NAME"
    bash "$HERE/pod.sh" stop "$ID" >/dev/null
    for i in $(seq 1 30); do
      S=$(gql "query { pod(input: {podId: \"$ID\"}) { desiredStatus runtime { uptimeInSeconds } } }" | python3 -c 'import json,sys; p=json.load(sys.stdin)["data"]["pod"]; print(p["desiredStatus"], "running" if p.get("runtime") else "no-runtime")')
      case "$S" in EXITED*no-runtime|EXITED*) break ;; esac
      sleep 5
    done
    STOP=$(date -u +%s)
    grep -q '^STOP=' "$STATE/$NAME.env" || printf 'STOP=%s\n' "$STOP" >> "$STATE/$NAME.env"
    printf '%s\t%s\tstopped\t%s\t%s\n' "$NAME" "$ID" "$(date -u +%FT%TZ)" "$S" >> "$STATE/ledger.tsv"
    echo "$NAME $ID: $S" ;;
  spend)
    total=0
    for f in "$STATE"/*.env; do
      ( . "$f"; end=${STOP:-$(date -u +%s)}; python3 -c "import sys; h=($end-$START)/3600; print(f'$(basename "$f" .env)\t{h:.2f} h\t\${h*$COST:.2f}' + ('' if '${STOP:-}' else '\t(running)'))" )
    done
    python3 - "$STATE" <<'EOF'
import sys, glob, time
t = 0
for f in glob.glob(sys.argv[1] + "/*.env"):
    d = dict(l.strip().split("=", 1) for l in open(f) if "=" in l)
    t += (int(d.get("STOP", time.time())) - int(d["START"])) / 3600 * float(d["COST"])
print(f"total ${t:.2f}")
EOF
    ;;
  *) echo "unknown command $1"; exit 2 ;;
esac
