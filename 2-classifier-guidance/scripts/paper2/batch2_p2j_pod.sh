#!/bin/bash
# RunPod batch two, queue item P2-j (supervisor page, 2026-11-30 13:35 UTC): the branch pairs for varied animal pairs, drawn on a
# RunPod RTX 4090 exactly as the preference pilot drew them (paper2_preference_pilot.sbatch: paper2_identity_lock.py draw --steps 6
# --branches 2 --save-latents), for the pair lists in /datasets/mmolefe/poe_repair_min/paper2/paper2-varied-pairs/
# (design.json there). Started by scripts/runpod/batch2_pod.sh run with the co3 environment active. The repo's scripts, poe_repair,
# scripts/shared, CO3's code snapshot and the stanza models arrive at their cluster paths; SDXL (fp16 files) and the fp16-fix VAE are
# fetched here at the cluster cache's revisions, into the cluster's HF_HOME path, then used offline.
#   bash batch2_p2j_pod.sh
set -uo pipefail
REPO=/home-mscluster/mmolefe/Playground/PhD/concept-composition
D=/datasets/mmolefe/poe_repair_min/paper2/paper2-varied-pairs
CO3=/datasets/mmolefe/poe_repair_min/loop-5/code/67b0bafa-b91076f/upstream/co3
export HF_HOME=/datasets/mmolefe/.cache/huggingface STANZA_RESOURCES_DIR=/home-mscluster/mmolefe/stanza_resources
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0)
case "$GPU" in *"RTX 4090"*) ;; *) echo "ABORT: card is $GPU"; exit 4 ;; esac
python - <<'PY' || { echo "FAILED: weights"; exit 1; }
from pathlib import Path
from huggingface_hub import snapshot_download
# A download at a pinned commit does not write refs/main, and the offline load below asks for main: write it, as the cluster
# cache has it (the first P2-j pod on 2026-12-01 failed with "model is not cached locally" for this reason).
for repo, rev, kw in (("stabilityai/stable-diffusion-xl-base-1.0", "462165984030d82259a11f4367a4eed129e94a7b",
                       {"allow_patterns": ["*.json", "*.txt", "*fp16.safetensors"]}),
                      ("madebyollin/sdxl-vae-fp16-fix", "207b116dae70ace3637169f1ddd2434b91b3a8cd", {})):
    snap = Path(snapshot_download(repo, revision=rev, **kw))
    (snap.parents[1] / "refs").mkdir(exist_ok=True)
    (snap.parents[1] / "refs" / "main").write_text(snap.name)
print("weights ready")
PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$CO3:$REPO/scripts/shared:$REPO"
cd "$REPO" || exit 7
for part in heldout train; do
  echo "[$(date -u +%H:%M:%S)] draw $part"
  python 2-classifier-guidance/scripts/paper2/paper2_identity_lock.py draw --pairs-file $D/pairs-$part.txt \
      --seeds 16001 16002 16003 16004 --steps 6 --branches 2 --save-latents --out $D/draw || { echo "FAILED: draw $part"; exit 1; }
done
python 2-classifier-guidance/scripts/paper2/paper2_identity_lock.py collect --draw $D/draw --out $D || { echo "FAILED: collect"; exit 1; }
echo "[$(date -u +%H:%M:%S)] P2-j DRAW DONE"
