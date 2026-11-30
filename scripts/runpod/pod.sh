#!/bin/bash
# A RunPod RTX 4090 pod through the GraphQL API (environment/runpod.md: api.runpod.io answers from the cluster, rest.runpod.io
# does not). The key is read from ~/.runpod/key and sent only to RunPod's API; it is never printed.
#
#   scripts/runpod/pod.sh create <name>       a Secure-cloud RTX 4090 from RunPod's PyTorch image, SSH by this home's ed25519 key;
#                                             prints the pod id
#   scripts/runpod/pod.sh ssh <pod-id>        prints "ip port" of the pod's public SSH port once it is up
#   scripts/runpod/pod.sh stop <pod-id>       stops the pod (its record stays; nothing is deleted)
#   scripts/runpod/pod.sh status [<pod-id>]   balance, spend per hour, and each pod's name and desired status
#
# Run a command on a pod: ssh -i ~/.ssh/id_ed25519 -p <port> -o StrictHostKeyChecking=no root@<ip> '<cmd>'
set -euo pipefail
API=https://api.runpod.io/graphql
IMAGE=${POD_IMAGE:-runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04}
DISK=${POD_DISK_GB:-80}
gql() {  # $1: a JSON body {"query": ...}
  curl -sS -m 60 "$API" -H "Content-Type: application/json" -H "Authorization: Bearer $(cat ~/.runpod/key)" -d "$1"
}
q() { python3 -c 'import json,sys; print(json.dumps({"query": sys.argv[1]}))' "$1"; }
case "${1:?create|ssh|stop|status}" in
  create)
    NAME=${2:?name}; KEY=$(cat ~/.ssh/id_ed25519.pub)
    BODY=$(python3 - "$NAME" "$IMAGE" "$DISK" "$KEY" <<'EOF'
import json, sys
name, image, disk, key = sys.argv[1:5]
m = ('mutation { podFindAndDeployOnDemand(input: { cloudType: SECURE, gpuCount: 1, gpuTypeId: "NVIDIA GeForce RTX 4090", '
     f'name: "{name}", imageName: "{image}", containerDiskInGb: {disk}, volumeInGb: 0, minVcpuCount: 8, minMemoryInGb: 30, '
     f'ports: "22/tcp", supportPublicIp: true, startSsh: true, env: [{{ key: "PUBLIC_KEY", value: {json.dumps(key)} }}] }}) '
     '{ id name costPerHr machine { gpuDisplayName } } }')
print(json.dumps({"query": m}))
EOF
)
    gql "$BODY" | python3 -c 'import json,sys; d=json.load(sys.stdin); p=(d.get("data") or {}).get("podFindAndDeployOnDemand"); print(p["id"], p["costPerHr"], p["machine"]["gpuDisplayName"]) if p else sys.exit("create failed: " + json.dumps(d.get("errors")))'
    ;;
  ssh)
    ID=${2:?pod id}
    gql "$(q "query { pod(input: {podId: \"$ID\"}) { runtime { ports { ip isIpPublic privatePort publicPort } } } }")" | python3 -c '
import json, sys
d = json.load(sys.stdin)["data"]["pod"]
ports = ((d or {}).get("runtime") or {}).get("ports") or []
for p in ports:
    if p["privatePort"] == 22 and p["isIpPublic"]:
        print(p["ip"], p["publicPort"]); break
else:
    sys.exit(1)'
    ;;
  stop)
    ID=${2:?pod id}
    gql "$(q "mutation { podStop(input: {podId: \"$ID\"}) { id desiredStatus } }")"; echo
    ;;
  status)
    gql "$(q 'query { myself { clientBalance currentSpendPerHr pods { id name desiredStatus costPerHr } } }')" | python3 -c '
import json, sys
m = json.load(sys.stdin)["data"]["myself"]
print("balance", round(m["clientBalance"], 4), "spend_per_hr", m["currentSpendPerHr"])
for p in m["pods"]:
    if len(sys.argv) < 2 or p["id"] == sys.argv[1]:
        print(p["id"], p["name"], p["desiredStatus"], p["costPerHr"])' ${2:-}
    ;;
  *) echo "unknown command $1"; exit 2 ;;
esac
