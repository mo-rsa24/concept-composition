#!/bin/bash
# RunPod batch two, queue item P2-l (supervisor page, 2026-12-01 17:49 UTC): Bounded Attention alone and inside CO3 on the 48
# CO3 test pictures (16 test pairs, seeds 13001 to 13003), drawn on a RunPod RTX 4090 with paper2_bounded_attention.py, one
# process per mode, into /datasets/mmolefe/poe_repair_min/paper2/paper2-bounded-attention/full/{ba,co3ba}. Started by
# scripts/runpod/batch2_pod.sh run with the co3 environment active. The repo's scripts, poe_repair, scripts/shared, CO3's code
# snapshot, the stanza models, the Bounded Attention clone (with its .git, so the pinned commit is checked) and its two extra
# packages arrive at their cluster paths; SDXL (fp16 files) and the fp16-fix VAE are fetched here at the cluster cache's
# revisions, refs/main written as batch2_p2j_pod.sh does, then used offline. A picture that exists is skipped.
#   bash batch2_p2l_pod.sh
set -uo pipefail
REPO=/home-mscluster/mmolefe/Playground/PhD/concept-composition
P=/datasets/mmolefe/poe_repair_min/paper2
OUT=$P/paper2-bounded-attention/full
PAIRS=$P/paper2-first-checks/test-pairs.txt
CO3=/datasets/mmolefe/poe_repair_min/loop-5/code/67b0bafa-b91076f/upstream/co3
export HF_HOME=/datasets/mmolefe/.cache/huggingface STANZA_RESOURCES_DIR=/home-mscluster/mmolefe/stanza_resources
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0)
case "$GPU" in *"RTX 4090"*) ;; *) echo "ABORT: card is $GPU"; exit 4 ;; esac
[ -s "$PAIRS" ] || { echo "ABORT: no $PAIRS"; exit 7; }
python - <<'PY' || { echo "FAILED: weights"; exit 1; }
from pathlib import Path
from huggingface_hub import snapshot_download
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
for mode in co3plain co3ba ba; do   # co3plain: CO3 alone on this card (a 4090 does not redraw the 3090's pictures)
  echo "[$(date -u +%H:%M:%S)] draw $mode"
  python 2-classifier-guidance/scripts/paper2/paper2_bounded_attention.py draw --mode $mode --pairs-file $PAIRS \
      --seeds 13001:13004 --out $OUT/$mode || { echo "FAILED: draw $mode"; exit 1; }
done
echo "[$(date -u +%H:%M:%S)] P2-l DRAW DONE"
