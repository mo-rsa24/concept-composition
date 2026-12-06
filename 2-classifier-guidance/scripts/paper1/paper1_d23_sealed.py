#!/usr/bin/env python3
"""Paper 1, D23: the frozen recipe, read once on the sealed set (artifacts/notes/paper-1-investigation/review-experiment-designs.md,
section 'D23: the frozen recipe, read once on the sealed set', design commit 30e73c11, and section '2026-12-06 12:56 UTC: D23's
sealed seeds, replaced', commit d76f28ad). Nothing here changes the design; this file writes down how D23's cases are chosen, how the
recipes are frozen, how the three sets are drawn, checked, shown and read, committed before any picture at a sealed seed exists and
before any reviewer exists.

The sealed seeds. D23 reads seeds 90,000 to 90,255 at counts 1 to 3 (SEALED). Seeds 91,000 to 91,255 are kept for the paper's final
read (RESERVED); nothing in 90,000 to 91,999 (FORBIDDEN) may be sampled by anything but D23 and that final read. Try j of case seed s
is drawn from s + 1,000,000 j, as D13's, D15's and EXP-F-04's tries.

The cases: the 626's rule (paper1_sample.py, unchanged). The lone red expert and the lone blue expert (paper1_sample.py's default
checkpoints, batches of 128 in seed order) draw count k at every seed; paper1_sample.py split, with the 626's mean empty scene, keeps a
seed as a case of count k when its two lone pictures are not apart (some blue object pixel within 1 pixel of a red one: 'touching').
That is how paper1-first-lone-red/split.json chose the 626 from 20,000 to 20,255.
  split-identity  before any sealed seed is drawn, the same job redraws the lone pictures at 20,000 to 20,255 on the batch partition
                  (paper1-d23-sealed-cases/identity) and splits them; the touching lists per count must equal the 626's split's exactly
                  (134, 236, 256). Any difference exits 1, and nothing at a sealed seed is drawn.
  The sealed split is written to paper1-d23-sealed-cases/split.json under the set name 'evaluation' (paper1_sample.py's set names
  are fixed; the file holds only the sealed seeds). cases writes the number of cases per count, the seed lists and the split file's
  SHA-256 into paper1-sealed-recipe.json, which is committed before any picture of a method is drawn.

The recipe file, paper1-sealed-recipe.json (beside this file), written by `recipe` and committed before any sealed picture exists:
the SHA-256 of every checkpoint (the red, blue and empty experts; the three autoguidance guides; the correction with its layout
fine-tune; the learned counter; the mean empty scene; the centre maps D13's layouts come from and the held-out list they exclude;
D15's rule constants; the joint model's network; the 626's split and the lone pictures the repair's centre prior is drawn from), the
SHA-256 of every code file the sampling and the pick run, every sampler setting, and each recipe's layout source:
  paper_recipe            D15: D13's pipeline with paper1_d15_rule.rule_layouts (paper1_d15_tries.py sample --source rule); no joint
                          scene at sampling
  training_layout_recipe  D13: the same pipeline with paper1_d11_layout.layouts_for (paper1_d15_tries.py sample --source training)
  joint_five_tries        EXP-F-04's default joint model with repair (investigation/exp_f04_matched_compute.py tries, unchanged,
                          its case list read from the sealed split), five tries
Each set is picked by D9's rule (paper1_d9_pick.py pick, unchanged): the first try whose learned count is (k, k) and whose pixel
contact holds; the counts-only pick when none. Four tries for the two recipes, five for the joint model (as D24).
  verify   every sampling and pick job starts with it: each checkpoint and code file's SHA-256 against the committed recipe file; for
           the method stages, the cases block present and the sealed split's SHA-256 equal to the one recorded. Any difference exits 1.

The sheet (paper1-d23-blind): one blind round with all three sets plus the 60 renderer-known contact controls (paper1_cy_blind.controls(),
the same 60 as P1-da's, D15's and D24's sheets). P1-da's brief word for word (counts and P1-cy's strict contact rule), 8x nearest
neighbour to 512 x 512, fresh letter-only names (SHUFFLE_SEED 1460, assignment by random.Random(1461)) checked against every earlier
sheet's key.json, N_LISTS = ceil(pictures / 94) lists dealt from LIST_SEED 1464 (controls first, then the rest, as D15's), overlap lists
o1 and o2 (10 percent of the non-control pictures and of the controls, OVERLAP_SEED 1462). 1463 draws nothing. Seeds 1460 to 1464 are
used by no earlier sheet or script. A case where two or more sets' picked pictures are byte-identical shows once (row
same_picture_two_or_more_sets), its call counting for each set it stands for. Leak check as D15's: sheet/ and calls/ searched for row
and set names, source paths, file names (each picked copy and the try it came from), case and try seeds, and source folder names; any
hit exits 1. The sheet folder's own name (paper1-d23-blind, which the brief carries) is left out of the leak words.

read (the pass marks, review-experiment-designs.md D23, fixed here before any call; per recipe, shares of the sealed cases):
  call       each picture's call is its own list's reviewer's; overlap calls only for agreement and their lists' control accuracy;
             malformed or missing calls stop the read.
  contact    touching == yes (the strict contact rule).   counts right   (red_count, blue_count) == (k, k).
  share      counts right / cases and contact / cases, over the sealed cases (all counts together).
  fall       the recipe's share on the 626 minus its share here, in percentage points; the 626 shares are the section's:
             the paper's recipe 0.981 counts, 0.992 contact (on its own sheet); the training-layout recipe 0.986 and 0.982.
  outcome, per recipe:
    measurable selection   either share more than 5 points below (fall > 5)
    survives               counts right and contact each no more than 3 points below (both falls <= 3)
    inconclusive           anything else (the larger fall above 3 and neither above 5)
  The joint model's five tries are reported beside them with no outcome.
  Deciding nothing: shares per count; too many, too few and wrong split; paired exact McNemar between every two sets on counts and on
  contact; the 95 percent exact interval of each share; network calls per picture from the runs' logs; calibration controls overall,
  by truth and per list (a list below 0.85 flagged); overlap agreement; the pixel contact rule against the calls; the automatic reads
  of each pick (best of 1 to N); the prediction. Writes blind-read.json; refuses to overwrite.

  bash launch_d23.sh cases | record-cases | sample | pick | sheet | on-node <pick|sheet>
  python paper1_d23_sealed.py read --run paper1-d23-blind
"""
import argparse
import csv
import functools
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "investigation"))
import paper1_cx_blind as cx  # noqa: E402
import paper1_cy_blind as cy  # noqa: E402
import paper1_da_blind as da  # noqa: E402
import paper1_sheets as sh  # noqa: E402

ROOT = sh.PAPER1_ROOT
RECIPE = HERE / "paper1-sealed-recipe.json"
SEALED = (90000, 90255)
RESERVED = (91000, 91255)
FORBIDDEN = (90000, 91999)
TRY_OFFSET = 1_000_000
COUNTS = cx.COUNTS
CASE_RUN = ROOT / "paper1-d23-sealed-cases"
IDENTITY_RUN = CASE_RUN / "identity"
SEALED_SPLIT = CASE_RUN / "split.json"
SPLIT_SET = "evaluation"
TRY_RUN = ROOT / "paper1-d23-tries"
PAPER, TRAIN, JOINT = "paper_recipe", "training_layout_recipe", "joint_five_tries"
SETS = (PAPER, TRAIN, JOINT)
RECIPES = (PAPER, TRAIN)
N_TRIES = {PAPER: 4, TRAIN: 4, JOINT: 5}
TRIES = {PAPER: TRY_RUN / "tries-rule" / "try-{j}", TRAIN: TRY_RUN / "tries-training" / "try-{j}", JOINT: TRY_RUN / "joint" / "try-{j}"}
PICK_RUN = {PAPER: ROOT / "paper1-d23-pick-rule", TRAIN: ROOT / "paper1-d23-pick-training", JOINT: ROOT / "paper1-d23-pick-joint"}
SOURCE_DIR = {s: PICK_RUN[s] / "both" / f"best-of-{N_TRIES[s]}" for s in SETS}
SHARED_ROW, CTL = "same_picture_two_or_more_sets", cy.CTL
ROWS = SETS + (SHARED_ROW,)
SCALE = da.SCALE
SHUFFLE_SEED, OVERLAP_SEED, LIST_SEED = 1460, 1462, 1464
PER_LIST = 94                   # N_LISTS = ceil(pictures / 94)
OVERLAP_PERCENT = da.OVERLAP_PERCENT
NUMBERS, YESNO = da.NUMBERS, da.YESNO
FIELDS = NUMBERS + YESNO
CONTROL_FLAG = da.CONTROL_FLAG
# the pass marks (review-experiment-designs.md, D23), fixed before any call
SHARES_626 = {PAPER: {"counts_right": 0.981, "contact": 0.992}, TRAIN: {"counts_right": 0.986, "contact": 0.982}}
SURVIVES_MAX_FALL = 3.0         # percentage points: survives when both falls are at most 3
SELECTION_MIN_FALL = 5.0        # measurable selection when either fall is more than 5
PREDICTION = ("Both recipes fall 1 to 3 points: survives. A surprise would be a fall past 5 points, since the recipe's choices were each "
              "a few cases wide")
SOURCE_NAMES = tuple(dict.fromkeys(
    da.SOURCE_NAMES
    + ("paper1-d23-tries", "paper1-d23-pick-rule", "paper1-d23-pick-training", "paper1-d23-pick-joint", "paper1-d23-sealed-cases",
       "tries-rule", "tries-training", "d13", "d15", "d9", "sealed", "paper_recipe",
       "training_layout", "joint_five", "best-of-4", "best-of-5")
    # not "d23": the brief names the sheet folder paper1-d23-blind, as D13's, D15's and D24's sheets left theirs out
    + tuple(f"{a}-try{j}-c{k}" for a in ("rule", "training") for j in range(4) for k in COUNTS)
    + tuple(f"try-{j}" for j in range(5))))
BRIEF = da.BRIEF
resolve = cy.resolve


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def code_files():
    names = ["paper1_sample.py", "paper1_best_sampler.py", "paper1_improved_sampler.py", "paper1_look_undo.py",
             "paper1_halved_look_undo.py", "paper1_autoguide_look_undo.py", "paper1_late_band.py", "paper1_interaction.py",
             "paper1_layout_repair.py", "paper1_d11_layout.py", "paper1_d13_layout_best.py", "paper1_d15_tries.py", "paper1_d15_rule.py",
             "paper1_d9_pick.py", "paper1_count_read.py", "paper1_joint_model.py", "paper1_d2_late_weight.py",
             "investigation/exp_f04_matched_compute.py", "investigation/exp_f_common.py"]
    return {n: HERE / n for n in names}


def checkpoints():
    import paper1_sample as ps
    import paper1_count_read as pcr
    import paper1_interaction as pi
    import paper1_autoguide_look_undo as pal
    import paper1_d11_layout as pdl
    import paper1_d13_layout_best as pdlb
    import exp_f04_matched_compute as f04
    joint = Path(json.loads((f04.JOINT_MODEL / "validation.json").read_text())["kept"])
    return {"expert_red": ps.RED_NET, "expert_blue": ps.BLUE_NET, "expert_empty": ps.EMPTY_NET,
            "guide_red": pal.GUIDES["red"], "guide_blue": pal.GUIDES["blue"], "guide_empty": pal.GUIDES["empty"],
            "correction_with_layout_fine_tune": pdlb.CHECKPOINTS["d13"], "counter": ROOT / "paper1-p1ai-counter" / "counter.pt",
            "mean_empty": pcr.MEAN_EMPTY, "centre_maps_for_training_layouts": pi.CENTRE_MAPS,
            "held_out_names_for_training_layouts": Path(pdl.START) / "train.json",
            "d15_rule_constants": ROOT / "paper1-d15-layouts" / "constants.json",
            "joint_model": joint, "joint_model_validation_json": f04.JOINT_MODEL / "validation.json",
            "split_626_and_centre_prior_check_seeds": cx.SPLIT}


def prior_pictures():
    """The lone pictures the repair's centre prior reads (paper1_layout_repair.centre_prior: the 626 split's check seeds), one hash."""
    import paper1_count_read as pcr
    split = json.loads(cx.SPLIT.read_text())["check"]
    h, n = hashlib.sha256(), 0
    for k in COUNTS:
        seeds = sorted(split[f"count-{k}"]["touching"] + split[f"count-{k}"]["apart"])
        for lone in (pcr.LONE_RED, pcr.LONE_BLUE):
            for s in seeds:
                h.update((lone / f"count-{k}" / f"{s:06d}.png").read_bytes())
                n += 1
    return {"pictures": n, "sha256": h.hexdigest(), "rule": "SHA-256 over the bytes of paper1-first-lone-red then paper1-first-lone-blue "
            "count-<k>/<s>.png for k = 1, 2, 3 and the 626 split's check seeds (touching and apart) in seed order"}


def settings():
    import paper1_sample as ps
    import paper1_d13_layout_best as pdlb
    import paper1_d15_rule as rule
    import exp_f04_matched_compute as f04
    import paper1_layout_repair as pl
    return {
        "sampler": {"steps": ps.STEPS, "sigma_min": ps.SIGMA_MIN, "sigma_max": ps.SIGMA_MAX, "rho": ps.RHO, "solver": "Heun, no added noise",
                    "starting_noise": "EDM2 StackedRandomGenerator, one generator per seed", "batch": ps.BATCH,
                    "batches": "128 per count in seed order (try 0 from the split, tries 1 to N-1 from --seeds s + 1,000,000 j)"},
        "recipes_common": {"mode": "b442-look-undo-both", "arm": "d13 (paper1_d13_layout_best.py)", "late_weight": float(pdlb.LATE_WEIGHT),
                           "late_steps": "16-31 (halved late pass at weight 0)", "correction_applications": 2,
                           "autoguidance": {"placement": pdlb.PLACEMENT, "weight": pdlb.GUIDE_WEIGHT, "steps": pdlb.GUIDE_STEPS},
                           "repair": "step 14, B442's planner, hold 8", "removal": "step 18, removal with look-ahead (P1-ct)",
                           "halved_weights_widened_to": list(pdlb.D2_WEIGHTS), "tries": 4,
                           "pick": "paper1_d9_pick.py pick, D9's rule over 4 tries"},
        PAPER: {"layout_source": "rule", "command": "paper1_d15_tries.py sample --source rule",
                "layouts": "paper1_d15_rule.rule_layouts(k, try seeds); no joint scene at sampling",
                "rule_constants": rule.constants_record()},
        TRAIN: {"layout_source": "training", "command": "paper1_d15_tries.py sample --source training",
                "layouts": "paper1_d11_layout.layouts_for(k, try seeds): a training scene of count k (the 728 held-out scenes excluded) "
                           "by a fixed shuffle (LAYOUT_SHUFFLE_SEED 11 + k), scene seed mod n"},
        JOINT: {"command": "paper1_d23_sealed.py sample-joint (exp_f04_matched_compute.py tries, unchanged, its case list read from the "
                           "sealed split)", "network": "the default joint model, the validation's kept snapshot", "label": "(k, k)",
                "repair": f"paper1_layout_repair.repaired_heun at step {pl.REPAIR_STEP}, hold {f04.B442_HOLD}", "tries": 5,
                "pick": "paper1_d9_pick.py pick, D9's rule over 5 tries (as D24)"},
        "pick_rule": {"counter": "paper1-p1ai-counter/counter.pt, threshold 0.5, on the finished picture",
                      "contact": "paper1_sample.contact with the mean empty scene (a red pixel within 1 pixel of a blue pixel)",
                      "rule": "the first try whose learned count is (k, k) and whose pixel contact holds; the counts-only pick when none"},
        "try_seeds": f"try j of case seed s is drawn from s + {TRY_OFFSET} j"}


def case_rule():
    return {"rule": "the 626's rule: paper1_sample.py lone --expert red and --expert blue (default checkpoints, batch 128) at every seed "
                    "and count 1 to 3, then paper1_sample.py split with paper1-first-lone-red/mean-empty.pt; a seed is a case of count k "
                    "when its two lone pictures are not apart (paper1_sample.apart: no blue foreground pixel within 1 pixel of a red one)",
            "seeds": f"{SEALED[0]}-{SEALED[1]}", "counts": list(COUNTS), "side": "touching",
            "identity": "paper1-d23-sealed-cases/identity: the same rule on 20,000 to 20,255 must give the 626 split's touching lists exactly",
            "split_file": str(SEALED_SPLIT), "split_set_name": SPLIT_SET}


def cmd_recipe(args):
    if RECIPE.exists():
        raise SystemExit(f"{RECIPE} exists; never overwrite")
    out = {"design": {"d23": "review-experiment-designs.md, D23 (commit 30e73c11)",
                      "sealed_range": "review-experiment-designs.md, '2026-12-06 12:56 UTC: D23's sealed seeds, replaced' (commit d76f28ad)"},
           "sealed_seeds": f"{SEALED[0]}-{SEALED[1]}", "reserved_for_final_read": f"{RESERVED[0]}-{RESERVED[1]}",
           "nothing_else_may_sample": f"{FORBIDDEN[0]}-{FORBIDDEN[1]}",
           "checkpoints": {n: {"path": str(p), "sha256": sha(p)} for n, p in checkpoints().items()},
           "centre_prior_lone_pictures": prior_pictures(),
           "code_sha256": {n: sha(p) for n, p in code_files().items()},
           "settings": settings(), "cases": None, "case_rule": case_rule(),
           "pass_marks": {"shares_on_the_626": SHARES_626, "survives_max_fall_points": SURVIVES_MAX_FALL,
                          "measurable_selection_min_fall_points": SELECTION_MIN_FALL}}
    RECIPE.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: (v if k != "checkpoints" else {n: c["sha256"][:12] for n, c in v.items()}) for k, v in out.items()
                      if k in ("checkpoints", "sealed_seeds")}), flush=True)


def cmd_verify(args):
    recipe = json.loads(RECIPE.read_text())
    bad = []
    now = checkpoints()
    if sorted(now) != sorted(recipe["checkpoints"]):
        bad.append(f"checkpoint names {sorted(now)} against {sorted(recipe['checkpoints'])}")
    for n, p in now.items():
        r = recipe["checkpoints"].get(n, {})
        if str(p) != r.get("path") or sha(p) != r.get("sha256"):
            bad.append(f"checkpoint {n}: {p}")
    for n, p in code_files().items():
        if sha(p) != recipe["code_sha256"].get(n):
            bad.append(f"code {n}")
    if prior_pictures()["sha256"] != recipe["centre_prior_lone_pictures"]["sha256"]:
        bad.append("centre prior lone pictures")
    if args.stage_name in ("methods", "pick"):
        c = recipe.get("cases")
        if not c:
            bad.append("the recipe has no cases block; run cases first")
        elif not SEALED_SPLIT.is_file() or sha(SEALED_SPLIT) != c["split_sha256"]:
            bad.append(f"{SEALED_SPLIT} differs from the recipe's")
    elif args.stage_name == "cases":
        if recipe.get("cases") is not None:
            bad.append("the recipe already holds cases")
        drawn = [str(p) for p in ROOT.glob("*/count-*/09[01][0-9][0-9][0-9].png")] + \
                [str(p) for p in ROOT.glob("*/*/count-*/09[01][0-9][0-9][0-9].png")]
        if drawn:
            bad.append(f"{len(drawn)} pictures at seeds 090000-091999 already exist, first {drawn[:2]}")
    if bad:
        raise SystemExit("VERIFY FAILED: " + "; ".join(bad))
    print(json.dumps({"verify": "pass", "stage": args.stage_name, "checkpoints": len(now), "code_files": len(code_files())}), flush=True)


def cmd_split_identity(args):
    folder = resolve(args.run)
    target = folder / "identity.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    mine = json.loads((folder / "split.json").read_text())["evaluation"]
    ref = json.loads(cx.SPLIT.read_text())["evaluation"]
    per = {}
    for k in COUNTS:
        a, b = mine[f"count-{k}"], ref[f"count-{k}"]
        per[str(k)] = {"touching_here": len(a["touching"]), "touching_626": len(b["touching"]),
                       "same_touching": a["touching"] == b["touching"], "same_apart": a["apart"] == b["apart"],
                       "only_here": sorted(set(a["touching"]) - set(b["touching"])),
                       "only_626": sorted(set(b["touching"]) - set(a["touching"]))}
    ok = all(v["same_touching"] and v["same_apart"] for v in per.values())
    out = {"rule": "the 626's rule redrawn on the batch partition at 20,000 to 20,255; the touching and apart lists per count must equal "
                   "paper1-first-lone-red/split.json's evaluation lists", "a": str(folder / "split.json"), "b": str(cx.SPLIT),
           "per_count": per, "pass": ok}
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out), flush=True)
    if not ok:
        raise SystemExit("SPLIT IDENTITY FAILED: the rule does not reproduce the 626 here; no sealed seed is drawn")


def cmd_cases(args):
    recipe = json.loads(RECIPE.read_text())
    if recipe.get("cases") is not None:
        raise SystemExit("the recipe already holds cases; never overwrite")
    if TRY_RUN.exists() or any(p.exists() for p in PICK_RUN.values()):
        raise SystemExit("a method folder exists already; the cases must be recorded before any method picture")
    ident = json.loads((IDENTITY_RUN / "identity.json").read_text())
    if not ident.get("pass"):
        raise SystemExit("the split identity did not pass")
    split = json.loads(SEALED_SPLIT.read_text())
    if sorted(split) != [SPLIT_SET]:
        raise SystemExit(f"{SEALED_SPLIT} holds sets {sorted(split)}")
    seeds = {}
    for k in COUNTS:
        e = split[SPLIT_SET][f"count-{k}"]
        both = sorted(e["touching"] + e["apart"])
        if both != list(range(SEALED[0], SEALED[1] + 1)):
            raise SystemExit(f"count {k}: the split covers {len(both)} seeds, not {SEALED[0]} to {SEALED[1]}")
        seeds[str(k)] = e["touching"]
    recipe["cases"] = {"per_count": {k: len(v) for k, v in seeds.items()}, "total": sum(len(v) for v in seeds.values()),
                       "touching_seeds": seeds, "split_sha256": sha(SEALED_SPLIT), "split_file": str(SEALED_SPLIT),
                       "identity": {"file": str(IDENTITY_RUN / "identity.json"), "pass": True},
                       "lone_pictures": {"red": str(CASE_RUN / "lone-red"), "blue": str(CASE_RUN / "lone-blue")}}
    RECIPE.write_text(json.dumps(recipe, indent=1) + "\n")
    print(json.dumps({k: v for k, v in recipe["cases"].items() if k != "touching_seeds"}), flush=True)


def cmd_sample_joint(args):
    import exp_f_common as fc
    import exp_f04_matched_compute as f04
    original = fc.split_seeds
    fc.split_seeds = functools.partial(original, split=SEALED_SPLIT)
    f04.main(["tries", "--run", args.run, "--tries", "0-4", "--counts", "1,2,3", "--batch", "128"])
    folder = resolve(args.run)
    (folder / "sealed.json").write_text(json.dumps({"cases_from": str(SEALED_SPLIT), "split_sha256": sha(SEALED_SPLIT),
                                                    "sampler": "exp_f04_matched_compute.py tries, unchanged; fc.split_seeds read the "
                                                               "sealed split"}, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------------------------
# items, build, lists, recheck


def cases():
    split = json.loads(SEALED_SPLIT.read_text())[SPLIT_SET]
    return [(k, s) for k in COUNTS for s in sorted(split[f"count-{k}"]["touching"])]


def try_path(tries, k, s, j):
    return Path(str(tries).format(j=j)) / f"count-{k}" / f"{s + TRY_OFFSET * j:06d}.png"


def read_csv(path):
    with open(path, newline="") as f:
        return [{"picture": (r.get("picture") or "").strip(), **{k: sh.normalise(r.get(k)) for k in FIELDS}} for r in csv.DictReader(f)]


def well_formed(r):
    return all(r[k] in ("yes", "no") for k in YESNO) and all(re.fullmatch(r"\d+", r[k] or "") for k in NUMBERS)


def both_rule(p, n):
    ok = [tuple(p["learned"][i]) == (p["count"], p["count"]) for i in range(n)]
    first_ok = next((i for i in range(n) if ok[i]), 0)
    return next((i for i in range(n) if ok[i] and p["pixel_contact"][i]), first_ok)


def try_summaries(s):
    a = "rule" if s == PAPER else "training"
    return {(j, k): TRY_RUN / f"{a}-try{j}-c{k}" / "summary.json" for j in range(N_TRIES[s]) for k in COUNTS}


def pick_checks(cs):
    import paper1_d13_layout_best as pdlb
    recipe = json.loads(RECIPE.read_text())
    problems = []
    want_settings = {"late_weight": 0.0, "placement": pdlb.PLACEMENT, "guide_weight": pdlb.GUIDE_WEIGHT, "guide_steps": pdlb.GUIDE_STEPS}
    for s in SETS:
        summ = json.loads((PICK_RUN[s] / "summary.json").read_text())
        if summ.get("cases") != len(cs) or summ.get("max_tries") != N_TRIES[s] or summ.get("tries_dir") != str(TRIES[s]):
            problems.append(f"{s} pick summary: cases {summ.get('cases')}, max_tries {summ.get('max_tries')}, tries {summ.get('tries_dir')}")
        if summ.get("seed_choice", {}).get("split") != str(SEALED_SPLIT):
            problems.append(f"{s} pick read cases from {summ.get('seed_choice', {}).get('split')}")
        for j in range(N_TRIES[s]):
            for k in COUNTS:
                t = Path(str(TRIES[s]).format(j=j)) / f"count-{k}"
                if s != JOINT:
                    real = TRY_RUN / f"{'rule' if s == PAPER else 'training'}-try{j}-c{k}" / f"count-{k}"
                    if t.resolve() != real.resolve():
                        problems.append(f"{t} does not resolve to {real}")
                    summ_t = json.loads(try_summaries(s)[(j, k)].read_text())
                    b = summ_t.get("d13", {})
                    got = {"late_weight": summ_t.get("late_weight"), "placement": b.get("placement"),
                           "guide_weight": b.get("guide_weight"), "guide_steps": b.get("guide_steps")}
                    have = {"arm": b.get("arm"), "checkpoint": summ_t.get("checkpoint"), "layout": b.get("layout"),
                            "mismatches": (b.get("layout_rows") or {}).get("mismatches"), "layout_in_trained": b.get("layout_in_trained"),
                            "source": (summ_t.get("d15") or {}).get("source"), "checkpoint_sha256": b.get("checkpoint_sha256")}
                    want = {"arm": "d13", "checkpoint": recipe["checkpoints"]["correction_with_layout_fine_tune"]["path"],
                            "layout": "given", "mismatches": 0, "layout_in_trained": True,
                            "source": "rule" if s == PAPER else "training",
                            "checkpoint_sha256": recipe["checkpoints"]["correction_with_layout_fine_tune"]["sha256"]}
                    if got != want_settings or have != want:
                        problems.append(f"{s} try {j} count {k}: {got} {have}")
                    if summ_t.get("cases") != sum(kk == k for kk, _ in cs):
                        problems.append(f"{s} try {j} count {k}: {summ_t.get('cases')} cases")
    if problems:
        raise SystemExit("; ".join(problems[:5]))
    out, bad = {}, []
    picks = {s: {(p["count"], p["seed"]): p for p in json.loads((PICK_RUN[s] / "picks.json").read_text())} for s in SETS}
    for s in SETS:
        if sorted(picks[s]) != sorted(cs):
            raise SystemExit(f"{s} picks.json covers {len(picks[s])} cases, the sealed split {len(cs)}")
    for k, x in cs:
        entry = {}
        for s in SETS:
            p = picks[s][(k, x)]
            j = p["try_by_n_both"][str(N_TRIES[s])]
            if both_rule(p, N_TRIES[s]) != j:
                bad.append(f"{s} count {k} seed {x}: picked {j}, rule {both_rule(p, N_TRIES[s])}")
            path = SOURCE_DIR[s] / f"count-{k}" / f"{x:06d}.png"
            tp = try_path(TRIES[s], k, x, j)
            if path.read_bytes() != tp.read_bytes():
                bad.append(f"{s} count {k} seed {x}: picked picture differs from try {j}")
            entry[s] = {"try": j, "path": str(path), "try_path": str(tp), "try_seed": x + TRY_OFFSET * j}
        groups = {}
        for s in SETS:
            groups.setdefault(Path(entry[s]["path"]).read_bytes(), []).append(s)
        entry["groups"] = list(groups.values())
        out[(k, x)] = entry
    if bad:
        raise SystemExit(f"{len(bad)} pick checks fail, first: " + "; ".join(bad[:3]))
    return out


def compute(cs):
    """Network calls per picture, deciding nothing. Recipes: each try's summary network_calls_per_picture weighted by cases, summed over
    the tries drawn (as paper1_d15_tries.compute). Joint: each try's repairs.jsonl 'evaluations' (1 network call per joint evaluation),
    summed over the five tries per case, mean over cases (as paper1_da_blind.joint_tries)."""
    out = {}
    for s in RECIPES:
        per_try = []
        for j in range(N_TRIES[s]):
            ss = [json.loads(try_summaries(s)[(j, k)].read_text()) for k in COUNTS]
            n = sum(x["cases"] for x in ss)
            per_try.append(sum(x["cases"] * x["network_calls_per_picture"] for x in ss) / n)
        out[s] = {"per_try": [round(v, 3) for v in per_try], "network_calls_per_picture": round(sum(per_try), 3)}
    ev = {}
    for j in range(N_TRIES[JOINT]):
        for line in open(Path(str(TRIES[JOINT]).format(j=j)) / "repairs.jsonl"):
            r = json.loads(line)
            ev.setdefault((r["count"], r["case_seed"]), {})[j] = r["evaluations"]
    if sorted(ev) != sorted(cs) or any(sorted(v) != list(range(N_TRIES[JOINT])) for v in ev.values()):
        raise SystemExit("joint repairs.jsonl do not cover the sealed cases and five tries")
    out[JOINT] = {"network_calls_per_picture": round(float(np.mean([sum(v.values()) for v in ev.values()])), 3)}
    return out


def cmd_items(args):
    folder = resolve(args.run)
    if (folder / "items.json").exists():
        raise SystemExit(f"{folder / 'items.json'} exists; refusing to overwrite")
    recipe = json.loads(RECIPE.read_text())
    cs = cases()
    if len(cs) != recipe["cases"]["total"] or sha(SEALED_SPLIT) != recipe["cases"]["split_sha256"]:
        raise SystemExit("the sealed split differs from the recipe's cases")
    for k in COUNTS:
        want = sorted(f"{s:06d}.png" for kk, s in cs if kk == k)
        for x in SETS:
            got = sorted(p.name for p in (SOURCE_DIR[x] / f"count-{k}").glob("*.png"))
            if got != want:
                raise SystemExit(f"count {k}: {x} holds {len(got)} pictures, the sealed split {len(want)}; names differ")
    picks = pick_checks(cs)
    folder.mkdir(parents=True, exist_ok=True)
    items = []
    for k, s in cs:
        e = picks[(k, s)]
        base = {"seed": s, "count": k, "side": "touching"}
        for group in e["groups"]:
            first = group[0]
            item = {"row": first if len(group) == 1 else SHARED_ROW, "sets": list(group), **base, "path": e[first]["path"],
                    "try": e[first]["try"], "try_seed": e[first]["try_seed"], "try_path": e[first]["try_path"]}
            if len(group) > 1:
                item["also"] = [{"set": x, "path": e[x]["path"], "try_path": e[x]["try_path"], "try_seed": e[x]["try_seed"]}
                                for x in group[1:]]
            items.append(item)
    ctl = cy.controls()
    ref_ctl = sorted(it["path"] for it in json.loads((ROOT / "paper1-d15-blind-626" / "items.json").read_text())["items"]
                     if it["row"] == CTL)
    if sorted(c["path"] for c in ctl) != ref_ctl:
        raise SystemExit("the 60 controls differ from D15's sheet's")
    items += ctl
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), **{r: sum(it["row"] == r for it in items) for r in ROWS}, CTL: len(ctl), "cases": len(cs),
               "cases_per_count": {str(k): sum(kk == k for kk, _ in cs) for k in COUNTS},
               "cases_with_a_shared_picture": sum(len(p["groups"]) < len(SETS) for p in picks.values()),
               "picked_try_histogram": {x: {str(j): sum(p[x]["try"] == j for p in picks.values()) for j in range(N_TRIES[x])}
                                        for x in SETS},
               "missing_files": len(missing), "network_calls_deciding_nothing": compute(cs),
               "recipe": {"file": str(RECIPE), "sha256": sha(RECIPE)},
               "control": {"source": str(cy.F08_TRUTH), "touching": sum(c["truth_touching"] for c in ctl),
                           "apart": sum(not c["truth_touching"] for c in ctl), "seed": cy.CONTROL_SEED,
                           "drawn_by": "paper1_cy_blind.controls()", "same_as_d15_sheet": True},
               "sources": {**{x: str(SOURCE_DIR[x]) for x in SETS}, **{f"{x}_tries": str(TRIES[x]) for x in SETS}}}
    (folder / "items.json").write_text(json.dumps({"set": "sealed", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        raise SystemExit(f"missing, first: {missing[:1]}")


def cmd_build(args):
    folder = resolve(args.run)
    sheet, key_path = folder / sh.SHEET_DIR, folder / "key.json"
    if key_path.exists() or (sheet.exists() and any(sheet.iterdir())):
        raise SystemExit(f"{folder} already holds a sheet; never overwrite")
    items = json.loads((folder / "items.json").read_text())["items"]
    names = [f"{n}.png" for n in sh.neutral_names(len(items), SHUFFLE_SEED)]
    clash = sorted(set(names) & cy.earlier_names(folder))
    if clash:
        raise SystemExit(f"{len(clash)} names repeat an earlier sheet's, first {clash[:3]}")
    order = list(range(len(items)))
    random.Random(SHUFFLE_SEED + 1).shuffle(order)
    sheet.mkdir(parents=True, exist_ok=True)
    key = []
    for name, i in zip(names, order):
        item = items[i]
        pixels = np.asarray(Image.open(item["path"]).convert("RGB"))
        if pixels.shape != (64, 64, 3):
            raise SystemExit(f"{item['path']}: shape {pixels.shape}, expected 64 x 64")
        Image.fromarray(pixels.repeat(SCALE, 0).repeat(SCALE, 1), "RGB").save(sheet / name)
        key.append({"picture": name, **item})
    key_path.write_text(json.dumps({"rule": "D23: P1-da's brief (P1-cy contact rule and P1-cx count rules); three sets; a shared "
                                            "picture's call counts for each set it stands for", "scale": SCALE,
                                    "shuffle_seed": SHUFFLE_SEED, "key": key}, indent=1) + "\n")
    print(json.dumps({"pictures": len(key), "sheet": str(sheet), "names_checked_against_earlier_sheets": True}), flush=True)


def leak_patterns(key):
    pats = da.leak_patterns(key)
    for e in key:
        for a in e.get("also", []):
            pats[f"path {a['path']}"] = re.compile(re.escape(a["path"]))
            pats[f"path {a['try_path']}"] = re.compile(re.escape(a["try_path"]))
            pats[f"file {Path(a['try_path']).name}"] = re.compile(re.escape(Path(a["try_path"]).name))
            pats[f"seed {a['try_seed']}"] = re.compile(rf"(?<!\d){a['try_seed']}(?!\d)")
    for s in SOURCE_NAMES + SETS + ROWS:
        pats[f"source {s}"] = re.compile(rf"(?<![A-Za-z0-9]){re.escape(s)}(?![A-Za-z0-9])", re.I)
    return pats


def cmd_lists(args):
    folder = resolve(args.run)
    sheet, calls = folder / sh.SHEET_DIR, folder / "calls"
    if calls.exists() and any(calls.iterdir()):
        raise SystemExit(f"{calls} is not empty; never overwrite")
    calls.mkdir(exist_ok=True)
    key = json.loads((folder / "key.json").read_text())["key"]
    n_lists = math.ceil(len(key) / PER_LIST)
    rng = random.Random(LIST_SEED)
    ctl = sorted(e["picture"] for e in key if e["row"] == CTL)
    main = sorted(e["picture"] for e in key if e["row"] != CTL)
    rng.shuffle(ctl)
    rng.shuffle(main)
    lists = [[] for _ in range(n_lists)]
    for j, name in enumerate(ctl + main):
        lists[j % n_lists].append(name)
    written = {}
    for n, names in enumerate(lists, 1):
        (calls / f"list-{n:02d}.txt").write_text("\n".join(sorted(names)) + "\n")
        written[f"list-{n:02d}"] = sorted(names)
    orng = random.Random(OVERLAP_SEED)
    om = sorted(orng.sample(sorted(main), math.ceil(len(main) * OVERLAP_PERCENT / 100)))
    oc = sorted(orng.sample(sorted(ctl), math.ceil(len(ctl) * OVERLAP_PERCENT / 100)))
    hm, hc = -(-len(om) // 2), -(-len(oc) // 2)
    for tag, part in (("o1", om[:hm] + oc[:hc]), ("o2", om[hm:] + oc[hc:])):
        (calls / f"list-{tag}.txt").write_text("\n".join(sorted(part)) + "\n")
        written[f"list-{tag}"] = sorted(part)
    (calls / "reviewer-brief.md").write_text(BRIEF.format(folder=folder, root=ROOT))
    sets = {}
    for e in key:
        sets.setdefault(e["row"], []).append({"picture": e["picture"], "seed": e["seed"], "count": e["count"], "sets": e["sets"],
                                              **({"truth_touching": e["truth_touching"]} if e["row"] == CTL else {})})
    for v in sets.values():
        v.sort(key=lambda r: (r["count"], r["seed"]))
    (folder / "sets.json").write_text(json.dumps(sets, indent=1) + "\n")
    pats = leak_patterns(key)
    sheet_hits, calls_hits = cy.leak_hits(folder, sh.SHEET_DIR, pats), cy.leak_hits(folder, "calls", pats)
    on_sheet = sorted(p.name for p in sheet.iterdir())
    listed = sorted(x for n, v in written.items() if not n.startswith("list-o") for x in v)
    row_of = {e["picture"]: e["row"] for e in key}
    csv_in_calls = sorted(p.name for p in calls.rglob("*.csv"))
    out = {"n_lists": n_lists, "lists": {n: {"pictures": len(v), "controls": sum(row_of[x] == CTL for x in v),
                                             **{r: sum(row_of[x] == r for x in v) for r in ROWS}} for n, v in written.items()},
           "assignment": written, "pictures_on_sheet": len(on_sheet), "pictures_listed": len(listed),
           "every_picture_once": listed == on_sheet, "sheet_holds_only_png": all(n.endswith(".png") for n in on_sheet),
           "overlap": len(om) + len(oc), "overlap_controls": len(oc), "rows": {k: len(v) for k, v in sets.items()},
           "seeds": {"shuffle": SHUFFLE_SEED, "name_assignment": SHUFFLE_SEED + 1, "overlap": OVERLAP_SEED,
                     "control": f"{cy.CONTROL_SEED} (P1-cy's draw, reused)", "list": LIST_SEED},
           "leak_patterns": len(pats), "sheet_leak_hit_count": len(sheet_hits), "calls_leak_hit_count": len(calls_hits),
           "sheet_leak_hits": sheet_hits[:20], "calls_leak_hits": calls_hits[:20], "csv_in_calls": csv_in_calls}
    (folder / "lists.json").write_text(json.dumps(out, indent=1) + "\n")
    (folder / "check.json").write_text(json.dumps({k: out[k] for k in ("leak_patterns", "sheet_leak_hit_count", "calls_leak_hit_count",
                                                                       "sheet_leak_hits", "calls_leak_hits", "csv_in_calls")},
                                                  indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "assignment"}), flush=True)
    bad = sheet_hits or calls_hits or csv_in_calls or not out["every_picture_once"] or not out["sheet_holds_only_png"]
    raise SystemExit(1 if bad else 0)


def cmd_recheck(args):
    folder = resolve(args.run)
    out_path = folder / "check-recheck.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    key = json.loads((folder / "key.json").read_text())["key"]
    assignment = json.loads((folder / "lists.json").read_text())["assignment"]
    pats = leak_patterns(key)
    sheet_hits, calls_hits = cy.leak_hits(folder, sh.SHEET_DIR, pats), cy.leak_hits(folder, "calls", pats)
    on_sheet = sorted(p.name for p in (folder / sh.SHEET_DIR).iterdir())
    listed = sorted(x for n, v in assignment.items() if not n.startswith("list-o") for x in v)
    on_disk = {n: sorted((folder / "calls" / f"{n}.txt").read_text().split()) for n in assignment}
    csv_in_calls = sorted(p.name for p in (folder / "calls").rglob("*.csv"))
    out = {"leak_patterns": len(pats), "source_names": list(SOURCE_NAMES), "sheet_leak_hit_count": len(sheet_hits),
           "calls_leak_hit_count": len(calls_hits), "sheet_leak_hits": sheet_hits[:20], "calls_leak_hits": calls_hits[:20],
           "csv_in_calls": csv_in_calls, "pictures_on_sheet": len(on_sheet), "every_picture_once": listed == on_sheet,
           "list_files_match_lists_json": all(on_disk[n] == sorted(v) for n, v in assignment.items()),
           "brief_is_p1da_brief": (folder / "calls" / "reviewer-brief.md").read_text() == BRIEF.format(folder=folder, root=ROOT)}
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "source_names"}), flush=True)
    bad = (sheet_hits or calls_hits or csv_in_calls or not out["every_picture_once"] or not out["list_files_match_lists_json"]
           or not out["brief_is_p1da_brief"])
    raise SystemExit(1 if bad else 0)


# ---------------------------------------------------------------------------------------------------------------------------------------
# read


def outcome(s, counts_share, contact_share):
    """The design's lines for recipe s: falls in percentage points from its share on the 626."""
    ref = SHARES_626[s]
    fc_ = round(100 * (ref["counts_right"] - counts_share), 6)
    ft = round(100 * (ref["contact"] - contact_share), 6)
    checks = {"counts_fall_points": fc_, "contact_fall_points": ft, "share_626": ref,
              "selection_counts": fc_ > SELECTION_MIN_FALL, "selection_contact": ft > SELECTION_MIN_FALL,
              "survives_counts": fc_ <= SURVIVES_MAX_FALL, "survives_contact": ft <= SURVIVES_MAX_FALL}
    if checks["selection_counts"] or checks["selection_contact"]:
        return "measurable selection", checks
    if checks["survives_counts"] and checks["survives_contact"]:
        return "survives", checks
    return "inconclusive", checks


def cmd_read(args):
    import exp_f_blind as eb
    import exp_f_common as fc
    import paper1_count_read as pcr
    import paper1_sample as ps
    folder = resolve(args.run)
    out_path = folder / "blind-read.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    items = json.loads((folder / "items.json").read_text())["summary"]
    key = json.loads((folder / "key.json").read_text())["key"]
    assignment = json.loads((folder / "lists.json").read_text())["assignment"]
    by_list, problems = {}, []
    for name, pictures in assignment.items():
        path = folder / "calls" / f"calls-{name}.csv"
        if not path.is_file():
            problems.append(f"{path.name} missing")
            continue
        rows = read_csv(path)
        got = [r["picture"] for r in rows]
        if sorted(got) != sorted(pictures) or len(set(got)) != len(got):
            problems.append(f"{path.name}: pictures differ from {name}.txt ({len(got)} rows, {len(pictures)} listed)")
        bad = [r["picture"] for r in rows if not well_formed(r)]
        if bad:
            problems.append(f"{path.name}: {len(bad)} calls not yes/no or not a whole number, first {bad[:3]}")
        by_list[name] = {r["picture"]: r for r in rows if r["picture"] in set(pictures)}
    if problems:
        raise SystemExit("cannot read: " + "; ".join(problems))
    calls = {p: c for n, v in by_list.items() if not n.startswith("list-o") for p, c in v.items()}
    second = {p: c for n, v in by_list.items() if n.startswith("list-o") for p, c in v.items()}
    missing = [e["picture"] for e in key if e["picture"] not in calls]
    if missing:
        raise SystemExit(f"{len(missing)} pictures without a call, first {missing[:3]}")
    cs = cases()
    n = len(cs)
    ent = {s: {(e["count"], e["seed"]): e for e in key if s in e["sets"]} for s in SETS}
    if any(sorted(v) != sorted(cs) for v in ent.values()):
        raise SystemExit("a set does not cover the sealed cases")
    yes = lambda c, f: c[f] == "yes"  # noqa: E731
    out = {"sheet": str(folder), "cases": n, "cases_per_count": items["cases_per_count"],
           "call_rule": "list reviewer's call; contact = touching yes; counts right = (red_count, blue_count) == (k, k); a picture shared "
                        "by two or more sets counts for each; overlap calls for agreement and their lists' control accuracy only",
           "sets": {}}
    vec = {}
    for s in SETS:
        c = [calls[ent[s][k]["picture"]] for k in cs]
        kinds = [cx.kind(x, k[0], eb.to_int) for x, k in zip(c, cs)]
        vec[s] = {"contact": [yes(x, "touching") for x in c], "counts": [x == "right" for x in kinds]}
        cr, ct = kinds.count("right"), sum(vec[s]["contact"])
        out["sets"][s] = {"counts_right": cr, "contact": ct, "counts_share": round(cr / n, 4), "contact_share": round(ct / n, 4),
                          "counts_share_interval": cy.interval(cr, n), "contact_share_interval": cy.interval(ct, n),
                          "contact_by_count": [sum(t for t, k in zip(vec[s]["contact"], cs) if k[0] == m) for m in COUNTS],
                          "counts_right_by_count": [sum(x == "right" for x, k in zip(kinds, cs) if k[0] == m) for m in COUNTS],
                          "blended": sum(yes(x, "blended") for x in c),
                          "too_many": kinds.count("too many"), "too_few": kinds.count("too few"),
                          "wrong_split": kinds.count("wrong split"),
                          "counts_right_and_contact": sum(a and b for a, b in zip(vec[s]["counts"], vec[s]["contact"]))}
    out["outcome"] = {}
    for s in RECIPES:
        v = out["sets"][s]
        word, checks = outcome(s, v["counts_right"] / n, v["contact"] / n)
        out["outcome"][s] = {"word": word, "checks": checks}
    out["outcome"]["lines"] = {"survives": f"counts right and contact each no more than {SURVIVES_MAX_FALL} points below the recipe's "
                                           "share on the 626", "measurable selection": f"either share more than {SELECTION_MIN_FALL} "
                                           "points below", "inconclusive": "anything else",
                               "shares_on_the_626": SHARES_626,
                               "source": "review-experiment-designs.md, D23 (commit 30e73c11) and the sealed range (commit d76f28ad)"}
    out["outcome"]["joint_five_tries"] = "reported beside the recipes, no outcome"
    out["prediction_deciding_nothing"] = PREDICTION
    pairs = {}
    for i, a in enumerate(SETS):
        for b in SETS[i + 1:]:
            mc, mn = fc.mcnemar(vec[a]["contact"], vec[b]["contact"]), fc.mcnemar(vec[a]["counts"], vec[b]["counts"])
            pairs[f"{a}_against_{b}"] = {
                "contact": {k: mc[k] for k in ("only_a", "only_b", "p_a_better", "p_b_better")},
                "counts_right": {k: mn[k] for k in ("only_a", "only_b", "p_a_better", "p_b_better")}}
    out["paired_deciding_nothing"] = pairs
    ctl = [e for e in key if e["row"] == CTL]
    right = lambda e, c: yes(c, "touching") == e["truth_touching"]  # noqa: E731
    count_right = lambda e, c: cx.kind(c, e["count"], eb.to_int) == "right"  # noqa: E731
    hits = sum(right(e, calls[e["picture"]]) for e in ctl)
    chits = sum(count_right(e, calls[e["picture"]]) for e in ctl)
    per_list = {}
    ctl_by_pic = {e["picture"]: e for e in ctl}
    for name, pictures in assignment.items():
        here = [ctl_by_pic[p] for p in pictures if p in ctl_by_pic]
        h = sum(right(e, by_list[name][e["picture"]]) for e in here)
        acc = h / len(here) if here else None
        per_list[name] = {"controls": len(here), "right": h, "accuracy": None if acc is None else round(acc, 4),
                          "flagged_below_0_85": acc is not None and acc < CONTROL_FLAG}
    out["control"] = {"pictures": len(ctl), "right": hits, "accuracy": round(hits / len(ctl), 4), "interval_exact": cy.interval(hits, len(ctl)),
                      "touching_truth": {"n": sum(e["truth_touching"] for e in ctl),
                                         "called_touching": sum(right(e, calls[e["picture"]]) for e in ctl if e["truth_touching"])},
                      "apart_truth": {"n": sum(not e["truth_touching"] for e in ctl),
                                      "called_apart": sum(right(e, calls[e["picture"]]) for e in ctl if not e["truth_touching"])},
                      "counts_right_deciding_nothing": {"right": chits, "accuracy": round(chits / len(ctl), 4)},
                      "per_list": per_list, "flagged_lists": [k for k, v in per_list.items() if v["flagged_below_0_85"]],
                      "flag_rule": f"list control contact accuracy below {CONTROL_FLAG}; reported, changes nothing"}
    row_of = {e["picture"]: e["row"] for e in key}
    count_of = {e["picture"]: e["count"] for e in key}
    both = sorted(p for p in second if p in calls)
    same = {"touching": lambda p: calls[p]["touching"] == second[p]["touching"],
            "counts_right": lambda p: (cx.kind(calls[p], count_of[p], eb.to_int) == "right")
            == (cx.kind(second[p], count_of[p], eb.to_int) == "right")}
    out["overlap_agreement"] = {"pictures": len(both), **{f"same_{k}": sum(f(p) for p in both) for k, f in same.items()},
                                "per_row": {r: {"pictures": sum(row_of[p] == r for p in both),
                                                **{f"same_{k}": sum(row_of[p] == r and f(p) for p in both) for k, f in same.items()}}
                                            for r in ROWS + (CTL,)}}
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    pix = {}
    for s in SETS:
        p = ps.contact(pcr.load_paths([ent[s][k]["path"] for k in cs]), empty).numpy().astype(bool)
        b = np.asarray(vec[s]["contact"], bool)
        pix[s] = {"pixel_contact": int(p.sum()), "pixel_yes_blind_yes": int((p & b).sum()), "pixel_yes_blind_no": int((p & ~b).sum()),
                  "pixel_no_blind_yes": int((~p & b).sum()), "pixel_no_blind_no": int((~p & ~b).sum())}
    out["pixel_rule_for_reference_deciding_nothing"] = pix
    out["automatic_reads_by_tries_deciding_nothing"] = {
        s: json.loads((PICK_RUN[s] / "summary.json").read_text())["by_tries"] for s in SETS}
    out["network_calls_deciding_nothing"] = items["network_calls_deciding_nothing"]
    out["recipe"] = items["recipe"]
    fc.write_json(out_path, out)
    print(json.dumps({k: out[k] for k in ("sets", "outcome", "paired_deciding_nothing", "overlap_agreement")}, indent=1), flush=True)
    print(json.dumps({k: out["control"][k] for k in ("right", "accuracy", "interval_exact", "flagged_lists")}), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("recipe")
    p = sub.add_parser("verify")
    p.add_argument("--run", required=True, help="the job's run folder (carried for paper1_gpu.sbatch)")
    p.add_argument("--stage-name", required=True, choices=["cases", "methods", "pick"])
    for stage in ("split-identity", "sample-joint", "items", "build", "lists", "recheck", "read"):
        sub.add_parser(stage).add_argument("--run", required=True)
    sub.add_parser("cases")
    args = ap.parse_args(argv)
    {"recipe": cmd_recipe, "verify": cmd_verify, "split-identity": cmd_split_identity, "cases": cmd_cases,
     "sample-joint": cmd_sample_joint, "items": cmd_items, "build": cmd_build, "lists": cmd_lists, "recheck": cmd_recheck,
     "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
