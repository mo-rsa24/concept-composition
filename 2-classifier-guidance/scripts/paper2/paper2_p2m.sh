#!/bin/bash
# P2-m, DreamSync against Diffusion-DPO on the varied pairs (supervisor page, 2026-12-01 17:49 UTC): every step, in order.
# Bar for each dial (paper2_p2m_eval.py, in code): two clear at least 0.20 above CO3 on the 16 held-out pairs at seeds 16001 to
# 16004 (64 matched pictures), one-sided exact McNemar p below 0.05; the DPO dial also: held-out preference accuracy >= 0.7.
#
#   bash paper2_p2m.sh select            CPU: positives and matched pairs from the settled kind calls (paper2_varied_select.py)
#   bash paper2_p2m.sh train-dreamsync   GPU: the positive-only dial (paper2_dreamsync.py)
#   bash paper2_p2m.sh train-dpo         GPU: the Diffusion-DPO dial (paper2_identity_dial.py --objective dpo)
#   bash paper2_p2m.sh measure-<dial>    GPU: preference accuracy on train.jsonl and heldout.jsonl (paper2_oracle_test.py measure)
#   bash paper2_p2m.sh draw-co3check     GPU: two CO3 pictures redrawn on this card against the saved reference.png
#   bash paper2_p2m.sh draw-<dial>       GPU: the dial's row, 16 held-out pairs x 4 seeds, ckpt-1000 at strength 1 from step 6
#   bash paper2_p2m.sh sheet             CPU: the CO3 row (saved, or redrawn if the check failed), the blind sheet of 192 pages,
#                                        reviewer lists and reviewer-brief.md (paper2_p2m_eval.py sheet)
#   bash paper2_p2m.sh all               everything after select on one card in sequence (mscluster106, job 98040)
#   bash paper2_p2m.sh pod <dial>        on a RunPod RTX 4090: weights, then train, draw (+ the CO3 check with dreamsync) and
#                                        measure for that dial; relaunch.sh items p2m-ds and p2m-dpo
#   bash paper2_p2m.sh smoke             GPU: both trainings for 20 updates on a synthetic selection, one measure, one draw
#   <dial> is dreamsync or dpo. A step whose output exists is skipped; a part-done output folder is moved aside, never deleted.
#
# Settings shared by both dials (the oracle test's, P2-i, paper2_oracle_test.sbatch): rank-4 dial on every attention projection,
# window steps 6 to 15 (dial on from step 6), closeness on the early-window cache at weight 13,874.13 (batch 4), AdamW lr 1e-4,
# gradient clip 1, 1,000 updates, checkpoints 250, 500, 1,000, seed 0. DPO: beta 5,000, one preference (winner and loser) an
# update. DreamSync: the ordinary denoising loss (weight $DS_TASK_WEIGHT) on two two-clear positives an update.
#
# On mscluster106, from the login node, after checking free memory (srun --jobid=98040 --overlap -n1 nvidia-smi):
#   nohup setsid srun --jobid=98040 --overlap -n1 bash <repo>/2-classifier-guidance/scripts/paper2/paper2_p2m.sh all \
#       > /datasets/mmolefe/poe_repair_min/paper2/logs/paper2-p2m-106.log 2>&1 < /dev/null &
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
P2=/datasets/mmolefe/poe_repair_min/paper2
VAR=$P2/paper2-varied-pairs
SEL=${P2M_SELECT:-$P2/paper2-p2m-select}
DS=${P2M_DS:-$P2/paper2-p2m-dreamsync}
DPO=${P2M_DPO:-$P2/paper2-p2m-dpo}
EV=${P2M_EVAL:-$P2/paper2-p2m-eval}
CACHE=$P2/paper2-early-window-closeness-cache/closeness-cache.pt
WEIGHT=13874.134604052408          # the oracle test's: 10 x the pilot's 1,387.41
STEPS=${P2M_STEPS:-1000}
CKPTS=${P2M_CKPTS:-"250 500 1000"}
DS_TASK_WEIGHT=${DS_TASK_WEIGHT:-1}
SEEDS="16001 16002 16003 16004"
SHEET_SEED=6403
TRAIN_MIB=${TRAIN_MIB:-24000}      # the oracle training peaked at 22,334 MiB allocated on a 24 GB card
DRAW_MIB=${DRAW_MIB:-16000}
WB=${WANDB_MODE_ARG:-online}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
log() { echo "[$(date -u +%FT%TZ)] $*"; }
fail() { log "STOPPED: $1"; exit "${2:-7}"; }
aside() { [ -e "$1" ] && mv "$1" "$1.part-$(date -u +%Y%m%dT%H%M%S)" && log "moved a part-done $1 aside"; return 0; }

env_cluster() {
  source "$HERE/paper2_guards.sh"
  p2_python; p2_hf_env; p2_co3_path
}
env_pod() {
  PY=python
  export HF_HOME=/datasets/mmolefe/.cache/huggingface STANZA_RESOURCES_DIR=/home-mscluster/mmolefe/stanza_resources
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 WB=offline
  export PYTHONPATH="/datasets/mmolefe/poe_repair_min/loop-5/code/67b0bafa-b91076f/upstream/co3:$REPO/scripts/shared:$REPO"
}
pick_card() {   # pick_card <MiB>: the card with the most free memory, if it has at least <MiB>; skipped on a pod
  [ -n "${ON_POD:-}" ] && return 0
  local best
  best=$(nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits | tr -d ' ' |
         awk -F, '{print $2-$3, $1}' | sort -n | tail -1)
  read -r free idx <<< "$best"
  [ "${free:-0}" -ge "$1" ] || fail "no card has $1 MiB free (best: card $idx with $free MiB)" 4
  export CUDA_VISIBLE_DEVICES=$idx
  log "card $idx: $free MiB free, needs $1; $(nvidia-smi -i $idx --query-gpu=name,utilization.gpu --format=csv,noheader)"
}
need_select() {
  for f in "$SEL/positives.jsonl" "$SEL/train.jsonl" "$SEL/heldout.jsonl" "$CACHE"; do [ -s "$f" ] || fail "missing $f"; done
}
dir_of() { case $1 in dreamsync) echo "$DS" ;; dpo) echo "$DPO" ;; *) fail "dial is dreamsync or dpo, not $1" 2 ;; esac; }

train_dreamsync() {
  need_select
  [ -s "$DS/train/ckpt-$STEPS/dial.pt" ] && { log "dreamsync trained, skipped"; return 0; }
  aside "$DS/train"; mkdir -p "$DS"; pick_card $TRAIN_MIB
  log "train dreamsync: $(wc -l < "$SEL/positives.jsonl") positives"
  WANDB_DIR=$DS "$PY" "$HERE/paper2_dreamsync.py" train --positives "$SEL/positives.jsonl" --window 6 16 \
    --closeness-cache "$CACHE" --closeness-weight $WEIGHT --task-weight $DS_TASK_WEIGHT --per-update 2 --lr 1e-4 \
    --steps $STEPS --ckpt-steps $CKPTS --wandb-mode $WB --out "$DS/train" || fail "dreamsync training"
}
train_dpo() {
  need_select
  [ -s "$DPO/train/ckpt-$STEPS/dial.pt" ] && { log "dpo trained, skipped"; return 0; }
  aside "$DPO/train"; mkdir -p "$DPO"; pick_card $TRAIN_MIB
  log "train dpo: $(wc -l < "$SEL/train.jsonl") matched pairs"
  WANDB_DIR=$DPO TRAIN_MONITOR=0 "$PY" "$HERE/paper2_identity_dial.py" train --objective dpo --preferences "$SEL/train.jsonl" \
    --window 6 16 --dpo-beta 5000 --lr 1e-4 --closeness-cache "$CACHE" --closeness-weight $WEIGHT \
    --steps $STEPS --ckpt-steps $CKPTS --wandb-mode $WB --out "$DPO/train" || fail "dpo training"
}
measure() {   # measure <dial>: DPO at every checkpoint as the oracle test; DreamSync at the last only (no bar on it)
  local d; d=$(dir_of $1)
  [ -s "$d/accuracy.json" ] && { log "$1 measured, skipped"; return 0; }
  local ck=""
  if [ "$1" = dpo ]; then for s in $CKPTS; do ck="$ck $d/train/ckpt-$s/dial.pt"; done; else ck="$d/train/ckpt-$STEPS/dial.pt"; fi
  pick_card $DRAW_MIB
  "$PY" "$HERE/paper2_oracle_test.py" measure --train "$SEL/train.jsonl" --heldout "$SEL/heldout.jsonl" --ckpts $ck \
    --out "$d/accuracy.json" || fail "measure $1"
}
draw_dial() {
  local d; d=$(dir_of $1)
  [ -s "$EV/$1/draw.json" ] && { log "$1 row drawn, skipped"; return 0; }
  aside "$EV/$1"; pick_card $DRAW_MIB
  "$PY" "$HERE/paper2_identity_dial.py" draw --ckpt "$d/train/ckpt-$STEPS/dial.pt" --strength 1 \
    --pairs-file "$VAR/pairs-heldout.txt" --seeds $SEEDS --out "$EV/$1" || fail "draw $1"
}
draw_co3check() {   # two CO3 pictures redrawn on this card; the saved reference.png row is reused only if they match
  [ -s "$EV/co3-check/check.json" ] && { log "CO3 check done, skipped"; return 0; }
  mkdir -p "$EV"
  "$PY" "$HERE/paper2_p2m_eval.py" co3-row --pairs-file "$VAR/pairs-heldout.txt" --seeds $SEEDS --draw "$VAR/draw" \
    --out "$EV/co3/pictures.csv" || fail "co3-row"
  if [ ! -s "$EV/co3-check/draw.json" ]; then
    aside "$EV/co3-check"; pick_card $DRAW_MIB
    head -1 "$VAR/pairs-heldout.txt" > "$EV/co3-check-pair.txt"
    "$PY" "$HERE/paper2_identity_dial.py" draw-co3 --pairs-file "$EV/co3-check-pair.txt" --seeds 16001 16002 \
      --out "$EV/co3-check" || fail "draw-co3 check"
  fi
  "$PY" "$HERE/paper2_p2m_eval.py" co3-check --reference "$EV/co3/pictures.csv" --redrawn "$EV/co3-check/pictures.csv" \
    --out "$EV/co3-check/check.json"
  if [ $? -ne 0 ] && [ ! -s "$EV/co3-drawn/draw.json" ]; then
    log "the saved CO3 row does not match a redraw on this card: drawing the CO3 row here"
    aside "$EV/co3-drawn"; pick_card $DRAW_MIB
    "$PY" "$HERE/paper2_identity_dial.py" draw-co3 --pairs-file "$VAR/pairs-heldout.txt" --seeds $SEEDS \
      --out "$EV/co3-drawn" || fail "draw-co3 row"
  fi
}
sheet() {
  for f in "$EV/dreamsync/draw.json" "$EV/dpo/draw.json" "$EV/co3-check/check.json"; do [ -s "$f" ] || fail "missing $f"; done
  [ -s "$EV/blind/key/key.json" ] && { log "sheet built, skipped"; return 0; }
  local co3="$EV/co3/pictures.csv"
  "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$EV/co3-check/check.json'))['reuse'] else 1)" || co3="$EV/co3-drawn/pictures.csv"
  [ -s "$co3" ] || fail "no CO3 row at $co3"
  log "CO3 row: $co3"
  "$PY" "$HERE/paper2_p2m_eval.py" sheet --row co3="$co3" --row dreamsync="$EV/dreamsync/pictures.csv" \
    --row dpo="$EV/dpo/pictures.csv" --seed $SHEET_SEED --out "$EV/blind" || fail "sheet"
}

smoke() {   # 20 updates of each dial on a synthetic selection (fake calls, never used for anything else), one measure, one draw
  local S=$P2/paper2-p2m-smoke
  mkdir -p "$S"
  export P2M_SELECT=$S/select SEL=$S/select DS=$S/dreamsync DPO=$S/dpo EV=$S/eval STEPS=20 CKPTS="10 20" WB=disabled
  if [ ! -s "$SEL/positives.jsonl" ]; then
    "$PY" - "$VAR" "$S" <<'PY' || fail "synthetic calls"
import json, sys, random
var, s = sys.argv[1], sys.argv[2]
key = json.load(open(f"{var}/kind-sheet/key/key.json"))["pictures"]
rng = random.Random(0)
kinds = ["two clear", "hybrid", "two of one kind", "wrong species"]
with open(f"{s}/smoke-calls.csv", "w") as f:
    f.write("name,kind,note\n")
    for n in sorted(key):
        f.write(f"{n},{rng.choice(kinds)},synthetic smoke call\n")
print("synthetic calls written (smoke only, random kinds)")
PY
    "$PY" "$HERE/paper2_varied_select.py" --key "$VAR/kind-sheet/key/key.json" --design "$VAR/design.json" \
      --calls "$S/smoke-calls.csv" --out "$SEL" > "$S/select.log" || fail "select on synthetic calls"
    tail -3 "$S/select.log"
    # a few examples: 6 positives, 4 matched training pairs, 2 held-out pairs
    for f in positives:6 train:4 heldout:2; do head -${f#*:} "$SEL/${f%%:*}.jsonl" > "$SEL/x" && mv "$SEL/x" "$SEL/${f%%:*}.jsonl"; done
  fi
  train_dreamsync; train_dpo
  [ -s "$DS/accuracy.json" ] || { pick_card $DRAW_MIB; "$PY" "$HERE/paper2_oracle_test.py" measure --train "$SEL/train.jsonl" \
    --heldout "$SEL/heldout.jsonl" --ckpts "$DS/train/ckpt-20/dial.pt" --out "$DS/accuracy.json" || fail "smoke measure"; }
  if [ ! -s "$EV/dreamsync/draw.json" ]; then
    head -1 "$VAR/pairs-heldout.txt" > "$S/one-pair.txt"; pick_card $DRAW_MIB
    "$PY" "$HERE/paper2_identity_dial.py" draw --ckpt "$DS/train/ckpt-20/dial.pt" --strength 1 --pairs-file "$S/one-pair.txt" \
      --seeds 16001 --out "$EV/dreamsync" || fail "smoke draw"
  fi
  "$PY" - "$S" <<'PY'
import json, sys
s = sys.argv[1]
for d in ("dreamsync", "dpo"):
    m = json.load(open(f"{s}/{d}/train/summary.json"))
    print(d, "seconds a step", m["seconds_per_step"], "peak MiB", m["memory"].get("peak_mib"), "card MiB", m["memory"].get("card_mib"))
    for ln in open(f"{s}/{d}/train/train-log.jsonl"):
        r = json.loads(ln)
        if r["step"] in (1, 2, 10, 20):
            print(f"  step {r['step']}: task {r['task_loss']:.4g} grad {r['task_grad_norm']:.3g}; closeness {r['closeness_term']:.3g} "
                  f"grad {r['closeness_grad_norm']:.3g} share {r['closeness_share']:.3f}")
print("measure:", json.dumps(json.load(open(f"{s}/dreamsync/accuracy.json"))["summary"]["heldout"]))
PY
  log "SMOKE DONE: $S"
}

pod_weights() {   # SDXL (fp16 files) and the fp16-fix VAE at the cluster cache's revisions, as batch2_p2j_pod.sh fetches them
  HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python - <<'PY' || fail "weights"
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
}

cmd=${1:-}
case "$cmd" in
  select)
    shift
    K=$VAR/kind-sheet
    CALLS=${CALLS:-$(ls $K/calls/list-*.csv 2>/dev/null)}; SECOND=${SECOND:-$(ls $K/calls/overlap-*.csv 2>/dev/null)}
    SETTLED=${SETTLED:-$(ls $K/calls/settle*.csv 2>/dev/null)}
    [ -n "$CALLS" ] || fail "no calls in $K/calls (CALLS= to name them)"
    python3 "$HERE/paper2_varied_select.py" --key $K/key/key.json --design $VAR/design.json --calls $CALLS \
      ${SECOND:+--second $SECOND} ${SETTLED:+--settled $SETTLED} --unsettle-on two-clear \
      --drawable $P2/paper2-species-alone/drawable.json --style-sheets 20 --out "$SEL" "$@" ;;
  train-dreamsync) env_cluster; train_dreamsync ;;
  train-dpo) env_cluster; train_dpo ;;
  measure-dreamsync|measure-dpo) env_cluster; measure ${cmd#measure-} ;;
  draw-dreamsync|draw-dpo) env_cluster; draw_dial ${cmd#draw-} ;;
  draw-co3check) env_cluster; draw_co3check ;;
  sheet) env_cluster; sheet ;;
  all) env_cluster; log "P2-m on $(hostname -s), commit $(git -C "$REPO" rev-parse --short HEAD)"
       train_dreamsync; train_dpo; draw_co3check; draw_dial dreamsync; draw_dial dpo; sheet; measure dpo; measure dreamsync
       log "P2-m DONE: reviewer brief $EV/blind/lists/reviewer-brief.md" ;;
  smoke) env_cluster; smoke ;;
  pod)
    dial=${2:?dreamsync or dpo}; ON_POD=1; env_pod
    GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0)
    case "$GPU" in *"RTX 4090"*) ;; *) fail "card is $GPU" 4 ;; esac
    pod_weights; cd "$REPO" || exit 7
    log "P2-m $dial on the pod"
    if [ "$dial" = dreamsync ]; then train_dreamsync; else train_dpo; fi
    draw_dial $dial                        # the bar's pictures first, then the slower preference measure
    [ "$dial" = dreamsync ] && draw_co3check
    measure $dial
    log "P2-m POD $dial DONE" ;;
  *) sed -n 2,30p "$0"; exit 2 ;;
esac
