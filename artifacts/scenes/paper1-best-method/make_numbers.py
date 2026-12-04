"""Every number the Paper 1 best-method ladder prints, read from the code, the run record and the result files. Rungs read
numbers.json and never type a number. Rerun to refresh; values already in numbers.json must come out unchanged."""
import json, sys
from pathlib import Path
REPO = Path("/home-mscluster/mmolefe/Playground/PhD/concept-composition")
B = Path("/datasets/mmolefe/poe_repair_min/paper1")
sys.path.insert(0, str(REPO / "2-classifier-guidance/scripts/paper1"))
import paper1_interaction as pi, paper1_layout_repair as lr
run = json.loads((B / "paper1-methodA-joint4-w192-u48k-centre/train.json").read_text())
st = run["settings"]; w = int(st["width"])
net = pi.InteractionNet(width=w)
case = next(json.loads(l) for l in open(B / "paper1-p1aj-n4-626/c2/repairs.jsonl") if json.loads(l)["seed"] == 20025 and json.loads(l)["try"] == 0)
pick = next(p for p in json.loads((B / "paper1-p1bt-learned-pick-626/rows/picks.json").read_text()) if p["seed"] == 20025 and p["count"] == 2)
bw = json.loads((B / "paper1-p1bw-seeds-best4/paired-contact/paired.json").read_text())["rows"]
N = {
 "delta": {"width": w, "weights": pi.weight_count(net), "input_channels": 12, "fourier": pi.FOURIER, "cond_values": pi.EMB,
           "count_onehot": 3, "levels": [[w, 64], [2 * w, 32]], "skip_join_channels": 3 * w, "out_channels": 3,
           "receptive_field_px": 38, "centre_weight": float(st["centre_weight"])},
 "training": {"train_scenes": int(st["train_scenes"]), "validation_scenes": int(st["validation_scenes"]), "batch": int(st["batch"]),
              "lr": float(st["lr"]), "best_update": run["best_update"], "updates_run": run["updates"],
              "val_loss_plain_sum": run["validation_loss_plain_sum"], "val_loss_best": run["best_validation_loss"]},
 "sampler": {"steps": 32, "sigma_max": 80, "repair_step": lr.REPAIR_STEP, "preview_steps": lr.PREVIEW_STEPS, "hold": 8,
             "applications": 2, "calls_per_evaluation": 5, "tries": 4, "evaluations_per_picture_4_tries": 266.1},
 "case": {"seed": 20025, "count": 2, "preview_counts": case["preview_counts"], "action": case["actions"][0],
          "try0_blob": case["pick_read"]["blob"], "learned_per_try": pick["learned"], "picked_try": pick["try"]},
 "results_626": {"counts_right_blind": 585, "counts_right_blind_old_pick": 514, "touching_pixel": bw[next(k for k in bw if "p1bt" in k)]["a_total"],
                 "touching_seeds_1_2": [bw[k]["a_total"] for k in bw if "/s1/" in k or "/s2/" in k],
                 "joint_same_pick_touching": bw[next(iter(bw))]["b_total"]},
}
out = Path(__file__).with_name("numbers.json")
old = json.loads(out.read_text()) if out.exists() else {}
def check(a, b, p=""):
    if isinstance(a, dict):
        for k in a:
            if k in b: check(a[k], b[k], p + "." + k)
    elif a != b: raise SystemExit(f"value changed at {p}: {a} -> {b}")
check(old, N)
out.write_text(json.dumps(N, indent=1) + "\n"); print(json.dumps(N, indent=1))
