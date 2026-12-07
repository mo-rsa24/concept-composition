#!/usr/bin/env python3
"""Paper 1, D30c: each side's better recipe, at a second training seed (artifacts/notes/paper-1-investigation/
review-experiment-designs.md, section "D30c: each side's better recipe, at a second training seed"; the owner's yes in e8f72106).
Sampling, picks, the reads beside the verdict, the blind sheet and the reader. Committed before any D30c picture exists and before
any reviewer exists. The bars below are the design's, copied; nothing here changes them. The networks are paper1_d30c.py's trainings;
the samplers are D30's (paper1_d30_tries.py, commit c42299bd) for the joint model and D14's (paper1_d14_tries.py, commit d9e60e17; its
later change, 5eb1de7a, touches only the sheet's leak words) for the correction, each unchanged on disk.

The eight sets on the sheet (the 626 evaluation touching cases; D15's rule layouts, four tries, D9's pick with the cell's subset
counter paper1-d14-checks/counter-n500 or counter-n1000, as D30):
  correction_five_hundred_plain_seed_zero        D14's paper1-d14-pick-n500 (stage 1 D5's paper1-d5-corr-n500)
  correction_five_hundred_plain_seed_one         paper1-d30c-pick-corr-n500-s1 (paper1-d30c-corr-ft-n500-s1)
  correction_thousand_augmented_seed_zero        D14's paper1-d14-pick-n1000-aug
  correction_thousand_augmented_seed_one         paper1-d30c-pick-corr-n1000-aug-s1 (paper1-d30c-corr-ft-n1000-aug-s1)
  joint_five_hundred_augmented_seed_zero         D30's paper1-d30-pick-n500-aug
  joint_five_hundred_augmented_seed_one          paper1-d30c-pick-joint-n500-aug-s1 (paper1-d30c-joint-ft-n500-aug-s1)
  joint_thousand_plain_seed_zero                 D30's paper1-d30-pick-n1000
  joint_thousand_plain_seed_one                  paper1-d30c-pick-joint-n1000-s1 (paper1-d30c-joint-ft-n1000-s1)
The four seed-0 sets are the pictures already on D30's sheet, reused; only the four seed-1 sets are drawn here.

Sampling the seed-1 sets (into paper1-d30c-tries-626/<side>-<cell>-s1-try<j>-c<k>; try 0 from the case seeds, try j from
s + 1,000,000 j; batches of 128 per count):
  joint        paper1_d30_tries.py sample --cell <cell>, with, for this process only, the cell's fine-tune run, its base run and the
               guide set to the seed-1 ones: LAYOUT_RUN[cell] = paper1-d30c-joint-ft-<cell>-s1, BASE_OF[cell] =
               paper1-d30c-joint-base-<cell>-s1, and GUIDE_KIMG = D30's guide_kimg() of the seed-1 fine-tune's start (its base's kept
               snapshot): the base run's EMA 0.100 snapshot nearest 250/1003 of the start's training images on the 64-thousand grid,
               at least 64. D30's check-cell then requires the guide to be a saved snapshot of the seed-1 base strictly earlier than
               the start; if the rule gives none (a start at 64 thousand), check-cell stops the job and nothing is sampled.
               Identity (D30's, before any try; a failure stops the job): the wrapper on the first 8 evaluation touching seeds per
               count against a direct load_tuned call with the same guide and the rule's layouts, byte for byte, in the same job.
  correction   paper1_d14_tries.py sample --cell <cell>, with CHECKPOINT_OF[cell] set for this process only to
               paper1-d30c-corr-ft-<cell>-s1/interaction-final-sampling.pt; the counter is the cell's subset counter, unchanged.
               Identity (D14's form, before any try; a failure stops the job): the same wrapper with the seed-0 checkpoint left in
               place on the first 128 evaluation touching cases of each count (one batch), against D14's own try 0
               (paper1-d14-tries-626/<cell>-try0-c<k>) by file bytes: the first 32 identical (as D14 required against D13), all 128
               reported.
  every seed   checked against 90,000 to 91,999 before any sample; none is ever drawn.
The pick: paper1_d9_pick.py pick unchanged over tries 0 to 3 with the cell's subset counter (paper1_d14_tries.COUNTER_OF), into
paper1-d30c-pick-<side>-<cell>-s1.

layouts --run paper1-d30c-reads/layouts (CPU, before the sheet): for each seed-1 set, count, try and case, the rule centres its try
recorded equal the ones D14's try of the same cell recorded (paper1-d14-tries-626/<cell>-try<j>-c<k>); for the joint sets also the
recorded map SHA-256 equals the rule's map recomputed here. Any difference exits 1.
copying --run paper1-d30c-reads/copying (CPU, deciding nothing): D5b's measure on each of the eight sets' 626 picked pictures (the
root-mean-square pixel distance, 0 to 1 scale over 64 x 64 x 3, to the nearest of the set's own subset's training scenes, a near-copy
when below the smallest such distance among the 300 validation scenes; copying share = near-copies / 626), and try 0 beside it; M (P1-ai's
learned counter counts right and pixel contact). The 384 is not sampled for D30c; D30's copying and KID on the 384 for the seed-0 sets
stay on D30's record.
quality --run paper1-d30c-reads/quality (GPU, deciding nothing): KID x 1000 against the 728 held-out joint renders
(investigation/qi_measure.py unchanged, D5's rule) for the eight sets on the 626; network calls per picture for best of 1 to 4 from
every try's summary.

The sheet (items, build, lists, recheck): eight sets on the 626 plus P1-dd's 60 renderer-known controls; D30's sheet otherwise (P1-da's
brief word for word, P1-cy's strict contact rule, 8x nearest neighbour). A case where two or more sets' picked pictures are
byte-identical shows once (row same_picture_two_or_more_sets), its call counting for each set it stands for. Name seeds: SHUFFLE_SEED
1570, names assigned by random.Random(1571), OVERLAP_SEED 1572, 1573 draws nothing, LIST_SEED 1574; every earlier key.json's shuffle
seed was scanned before this file was committed (none in 1570 to 1574) and is scanned again at build, and every name is checked
against every earlier sheet's names. N_LISTS = 37 lists of about 137 (5,068 pictures: 626 x 8 + 60, fewer if shared), overlap lists o1
and o2: 39 reviewer lists. The leak check is D15's (as D30's): sheet/ and calls/ are searched for row and set names, cell names,
source folder and file names, every picture's and try's path, file name and seed, and case, try and scene numbers; any hit exits 1.
'd30c' and the sheet folder's own name are left out of the leak words, since the brief names the sheet folder paper1-d30c-blind-626.

read --run paper1-d30c-blind-626 (the bar, the design's, fixed here before any picture; all eight sets called on this one sheet):
  call         each picture's call is its own list's reviewer's; overlap calls only for agreement and control accuracy; a malformed
               or missing call stops the read. contact = touching yes (the strict rule); counts right = (red, blue) == (k, k).
  per cell (500: correction_five_hundred_plain_* against joint_five_hundred_augmented_*; 1,000: correction_thousand_augmented_* against
  joint_thousand_plain_*), with the correction's two seeds c0, c1 and the joint model's j0, j1, in this order:
    supports the correction at this N   min(c0, c1) > max(j0, j1) on counts right, and mean(c) - mean(j) > MEAN_LEAD (10) on counts
                                        right, and mean contact of the correction - mean contact of the joint model >= -CONTACT_BEHIND (5)
    against                             mean(j) - mean(c) > AGAINST (10) on counts right or on contact
    inconclusive                        otherwise
  The comparison is mixed by design: the recipes differ (each side's better one on D30's sheet), as the design states.
  Reported beside it, deciding nothing: the seed-0 sets' counts right and contact on this sheet against D30's sheet
  (paper1-d30-blind-626/blind-read.json); KID x 1000 on the 626; copying by D5b's measure on the 626; network calls per picture; exact
  paired McNemar for every correction seed against every joint seed and between the two seeds of each side, on counts right and on
  contact; too many, too few, wrong split; per count; controls overall and per list (below 0.85 flagged); overlap agreement; the pixel
  contact rule against the calls; the prediction.

  bash launch_d30c.sh ...   (see its header)
  python paper1_d30c_tries.py read --run paper1-d30c-blind-626
"""
import argparse
import csv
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
import paper1_d14_tries as d14t  # noqa: E402
import paper1_d30_tries as d30t  # noqa: E402
import paper1_sheets as sh  # noqa: E402

ROOT = sh.PAPER1_ROOT
CODE = "D30c"
SPLIT = cx.SPLIT
COUNTS = cx.COUNTS
N_TRIES = 4
TRY_OFFSET = 1_000_000
TRY_RUN = ROOT / "paper1-d30c-tries-626"
READS = ROOT / "paper1-d30c-reads"
COPY_FILE = READS / "copying" / "copying.json"
QUALITY_FILE = READS / "quality" / "quality.json"
LAYOUTS_FILE = READS / "layouts" / "layouts.json"
D30_READ = ROOT / "paper1-d30-blind-626" / "blind-read.json"
MODE = ["--mode", "b442-look-undo-both"]                 # D14's sampler mode (launch_d14.sh)
D14_IDENTITY_CASES = d14t.IDENTITY_CASES                 # 128
D14_IDENTITY_REGISTERED = d14t.IDENTITY_REGISTERED       # 32

JOINT_CELLS = ("n500-aug", "n1000")
CORR_CELLS = ("n500", "n1000-aug")
JOINT_FT = {c: f"paper1-d30c-joint-ft-{c}-s1" for c in JOINT_CELLS}
JOINT_BASE = {c: f"paper1-d30c-joint-base-{c}-s1" for c in JOINT_CELLS}
CORR_FT = {c: f"paper1-d30c-corr-ft-{c}-s1" for c in CORR_CELLS}
NEW_CHECKPOINT = {c: ROOT / CORR_FT[c] / "interaction-final-sampling.pt" for c in CORR_CELLS}


def new_name(side, cell):
    return f"{side}-{cell}-s1"


def spec(name, side, cell, seed):
    if seed == 1:
        n = new_name(side, cell)
        return {"side": side, "cell": cell, "seed": seed, "pick": ROOT / f"paper1-d30c-pick-{n}",
                "tries": str(TRY_RUN / "links" / n / "try-{j}"), "try_run": str(TRY_RUN / (n + "-try{j}-c{k}"))}
    if side == "corr":
        return {"side": side, "cell": cell, "seed": 0, "pick": d14t.PICK_RUN[cell], "tries": str(d14t.TRIES[cell]),
                "try_run": str(d14t.TRY_RUN / (cell + "-try{j}-c{k}"))}
    return {"side": side, "cell": cell, "seed": 0, "pick": d30t.PICK_626[cell], "tries": str(d30t.tries_template("d30", cell, "626")),
            "try_run": str(d30t.TRY_RUN / "626" / (cell + "-try{j}-c{k}"))}


SETS = {
    "correction_five_hundred_plain_seed_zero": spec(None, "corr", "n500", 0),
    "correction_five_hundred_plain_seed_one": spec(None, "corr", "n500", 1),
    "correction_thousand_augmented_seed_zero": spec(None, "corr", "n1000-aug", 0),
    "correction_thousand_augmented_seed_one": spec(None, "corr", "n1000-aug", 1),
    "joint_five_hundred_augmented_seed_zero": spec(None, "joint", "n500-aug", 0),
    "joint_five_hundred_augmented_seed_one": spec(None, "joint", "n500-aug", 1),
    "joint_thousand_plain_seed_zero": spec(None, "joint", "n1000", 0),
    "joint_thousand_plain_seed_one": spec(None, "joint", "n1000", 1),
}
NAMES = tuple(SETS)
NEW_SETS = tuple(n for n in NAMES if SETS[n]["seed"] == 1)
CELLS_READ = {"500 scenes": {"correction": ("correction_five_hundred_plain_seed_zero", "correction_five_hundred_plain_seed_one"),
                             "joint": ("joint_five_hundred_augmented_seed_zero", "joint_five_hundred_augmented_seed_one")},
              "1,000 scenes": {"correction": ("correction_thousand_augmented_seed_zero", "correction_thousand_augmented_seed_one"),
                               "joint": ("joint_thousand_plain_seed_zero", "joint_thousand_plain_seed_one")}}
D30_SHEET_NAME = {"correction_five_hundred_plain_seed_zero": "correction_five_hundred_plain",
                  "correction_thousand_augmented_seed_zero": "correction_thousand_augmented",
                  "joint_five_hundred_augmented_seed_zero": "rival_five_hundred_augmented",
                  "joint_thousand_plain_seed_zero": "rival_thousand_plain"}
SHARED_ROW, CTL = "same_picture_two_or_more_sets", cy.CTL
ROWS = NAMES + (SHARED_ROW,)
SCALE = da.SCALE
SHUFFLE_SEED, OVERLAP_SEED, LIST_SEED = 1570, 1572, 1574
SEEDS_RESERVED = range(1570, 1575)
N_LISTS = 37                    # about 5,068 pictures (626 x 8 + 60), about 137 per list (D30's size); with o1 and o2, 39 lists
OVERLAP_PERCENT = da.OVERLAP_PERCENT
NUMBERS = da.NUMBERS
YESNO = da.YESNO
FIELDS = NUMBERS + YESNO
CONTROL_FLAG = da.CONTROL_FLAG  # 0.85
# the bar (review-experiment-designs.md, D30c), fixed before any D30c picture
MEAN_LEAD = 10                  # supports: the correction's lower seed above the joint model's higher seed on counts right, the mean
                                # lead on counts right more than 10, ...
CONTACT_BEHIND = 5              # ... and the correction's mean contact no more than 5 behind
AGAINST = 10                    # against: the joint model's mean ahead by more than 10 on counts right or contact
PREDICTION = ("At 1,000: supports, about 0.5 chance (mean lead about 12). At 500: inconclusive, about 0.6 chance (mean lead about 6). "
              "A surprise would be the joint model's mean ahead by more than 5 at 1,000: then D30's support there came from one lucky seed")
SOURCE_NAMES = tuple(dict.fromkeys(
    d30t.SOURCE_NAMES
    + ("paper1-d30c-tries-626", "paper1-d30c-reads", "paper1-d30-blind-626", "paper1-d14-blind-626", "paper1-d30-tries-sets",
       "paper1-d14-tries-626", "d30", "d14", "joint", "seed_zero", "seed_one", "links")
    # not "d30c" and not the sheet folder's name: the brief names the sheet folder paper1-d30c-blind-626
    + tuple(f"paper1-d30c-{w}-{c}-s1" for w in ("joint-base", "joint-ft") for c in JOINT_CELLS)
    + tuple(f"paper1-d30c-{w}-{c}-s1" for w in ("corr", "corr-ft") for c in CORR_CELLS)
    + tuple(f"paper1-d30c-pick-{new_name(SETS[n]['side'], SETS[n]['cell'])}" for n in NEW_SETS)
    + tuple(new_name(SETS[n]["side"], SETS[n]["cell"]) for n in NEW_SETS)
    + tuple(f"{new_name(SETS[n]['side'], SETS[n]['cell'])}-try{j}-c{k}" for n in NEW_SETS for j in range(N_TRIES) for k in COUNTS)))
BRIEF = da.BRIEF
resolve = cy.resolve
sha_file = d30t.sha_file
sha_map = d30t.sha_map
write_new = d30t.write_new


def try_dir(name, j, k):
    return Path(SETS[name]["try_run"].format(j=j, k=k))


def set_dir(name):
    return SETS[name]["pick"] / "both" / f"best-of-{N_TRIES}"


def counter_of(name):
    return d14t.COUNTER_OF[SETS[name]["cell"]]


def set_of(side, cell):
    return next(n for n in NEW_SETS if SETS[n]["side"] == side and SETS[n]["cell"] == cell)


def case_seeds(k):
    return d30t.case_seeds("626", k)


def check_seeds(seeds):
    bad = [s for s in seeds if 90_000 <= int(s) <= 91_999]
    if bad:
        raise SystemExit(f"seeds in 90,000 to 91,999 are never sampled: {bad[:3]}")


def argv_seeds(rest):
    """Every seed a sampler call will draw: --seeds, or the split's evaluation touching seeds (first --limit) of --counts."""
    if "--seeds" in rest:
        return [int(s) for s in rest[rest.index("--seeds") + 1].split(",")]
    ks = [int(x) for x in rest[rest.index("--counts") + 1].split(",")] if "--counts" in rest else list(COUNTS)
    lim = int(rest[rest.index("--limit") + 1]) if "--limit" in rest else None
    return [s for k in ks for s in (case_seeds(k)[:lim] if lim else case_seeds(k))]


def add_block(rest, block):
    run = rest[rest.index("--run") + 1]
    root = Path(rest[rest.index("--root") + 1]) if "--root" in rest else ROOT
    path = root / run / "summary.json"
    s = json.loads(path.read_text())
    s["d30c"] = block
    path.write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps({"d30c": block}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the joint model: D30's sampler on the seed-1 networks


def patch_joint(cell):
    if cell not in JOINT_CELLS:
        raise SystemExit(f"D30c's joint cells are {JOINT_CELLS}")
    t = json.loads((ROOT / JOINT_FT[cell] / "train.json").read_text())
    if (t.get("d30c") or {}).get("seed_index") != 1:
        raise SystemExit(f"{JOINT_FT[cell]}/train.json does not record D30c's seed 1")
    d30t.LAYOUT_RUN[cell] = JOINT_FT[cell]
    d30t.BASE_OF[cell] = ROOT / JOINT_BASE[cell]
    start_kimg = d30t.kimg_of(t["start"])
    d30t.GUIDE_KIMG = d30t.guide_kimg(start_kimg)
    return {"design": CODE, "set": set_of("joint", cell), "seed": 1, "fine_tune_run": JOINT_FT[cell], "base_run": JOINT_BASE[cell],
            "start_kimg": start_kimg, "guide_kimg": d30t.GUIDE_KIMG, "train_d30c": t["d30c"],
            "guide_rule": "D30's guide_kimg() on the seed-1 base's kept start: the EMA 0.100 snapshot nearest 250/1003 of the start's "
                          "training images on the 64-thousand grid, at least 64, strictly earlier than the start (check-cell)"}


def cmd_joint(argv):
    """joint <check-cell|direct|identity> --cell <cell> --run <run>, or joint sample --cell <cell> <D30's sample flags>."""
    if len(argv) < 3 or argv[1] != "--cell":
        raise SystemExit("usage: paper1_d30c_tries.py joint <stage> --cell <cell> ...")
    stage, cell, rest = argv[0], argv[2], argv[3:]
    block = patch_joint(cell)
    if "--run" not in rest or not rest[rest.index("--run") + 1].startswith("paper1-d30c-"):
        raise SystemExit("D30c writes only to paper1-d30c-* folders")
    if stage == "sample":
        check_seeds(argv_seeds(rest))
        d30t.cmd_sample(["--cell", cell, *rest])
        add_block(rest, block)
        return
    if stage not in ("check-cell", "direct", "identity"):
        raise SystemExit(f"unknown joint stage {stage}")
    if stage == "direct":
        check_seeds([s for k in COUNTS for s in case_seeds(k)[:d30t.IDENTITY_SEEDS]])
    args = argparse.Namespace(cell=cell, run=rest[rest.index("--run") + 1])
    {"check-cell": d30t.cmd_check_cell, "direct": d30t.cmd_direct, "identity": d30t.cmd_identity}[stage](args)
    if stage == "check-cell":
        p = resolve(args.run) / "d30c.json"
        write_new(p, block)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the correction: D14's sampler on the seed-1 networks


def cmd_corr(argv):
    """corr sample --cell <cell> [--seed-zero] <D14's sample flags>, or corr identity --cell <cell> --count k --run <run>."""
    if len(argv) < 3 or argv[1] != "--cell" or argv[2] not in CORR_CELLS:
        raise SystemExit("usage: paper1_d30c_tries.py corr <sample|identity> --cell <cell> ...")
    stage, cell, rest = argv[0], argv[2], argv[3:]
    if "--run" not in rest or not rest[rest.index("--run") + 1].startswith("paper1-d30c-"):
        raise SystemExit("D30c writes only to paper1-d30c-* folders")
    if stage == "identity":
        k = int(rest[rest.index("--count") + 1])
        return corr_identity(cell, k, rest[rest.index("--run") + 1])
    if stage != "sample":
        raise SystemExit(f"unknown corr stage {stage}")
    seed_zero = "--seed-zero" in rest
    rest = [x for x in rest if x != "--seed-zero"]
    check_seeds(argv_seeds(rest))
    if seed_zero:
        block = {"design": CODE, "identity": True, "seed": 0, "checkpoint": str(d14t.CHECKPOINT_OF[cell]),
                 "rule": "the seed-0 checkpoint through this wrapper, against D14's own try 0"}
    else:
        ckpt = NEW_CHECKPOINT[cell]
        rec = json.loads((ckpt.parent / "sampling-checkpoint.json").read_text())
        if rec["sampling_checkpoint"] != str(ckpt) or rec["sha256"] != sha_file(ckpt) or rec["max_abs_difference_with_layout"] != 0.0:
            raise SystemExit(f"{ckpt}: its sampling-checkpoint.json does not match it")
        stage1 = json.loads((ROOT / f"paper1-d30c-corr-{cell}-s1" / "train.json").read_text())["settings"]
        if stage1["seed"] != 1 or stage1["subset"] != d14t.SUBSET_OF[cell] or bool(stage1.get("augment")) != d14t.AUGMENT_OF[cell]:
            raise SystemExit("the seed-1 correction's record differs from its cell")
        d14t.CHECKPOINT_OF[cell] = ckpt
        block = {"design": CODE, "set": set_of("corr", cell), "seed": 1, "checkpoint": str(ckpt), "checkpoint_sha256": rec["sha256"],
                 "stage1": f"paper1-d30c-corr-{cell}-s1", "counter": str(d14t.COUNTER_OF[cell])}
    d14t.cmd_sample(["--cell", cell, *rest])
    add_block(rest, block)


def corr_identity(cell, k, run):
    folder = resolve(run)
    target = folder / "identity.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    a = folder
    b = d14t.TRY_RUN / f"{cell}-try0-c{k}"
    seeds = case_seeds(k)[:D14_IDENTITY_CASES]
    s = json.loads((a / "summary.json").read_text())
    d14b, blk, own = s.get("d14") or {}, s.get("d13") or {}, s.get("d30c") or {}
    same = []
    for x in seeds:
        pa, pb = a / f"count-{k}" / f"{x:06d}.png", b / f"count-{k}" / f"{x:06d}.png"
        same.append(pa.is_file() and pb.is_file() and pa.read_bytes() == pb.read_bytes())
    checks = {"pictures_are_the_first_128": sorted(p.name for p in (a / f"count-{k}").glob("*.png")) == [f"{x:06d}.png" for x in seeds],
              "seed_zero_checkpoint": d14b.get("checkpoint") == str(d14t.CHECKPOINT_OF[cell]) == own.get("checkpoint"),
              "cell_counter": s.get("rule_counter_checkpoint") == str(d14t.COUNTER_OF[cell]),
              "rule_layouts": d14b.get("layout_source") == "rule",
              "layout_row_mismatches_zero": (blk.get("layout_rows") or {}).get("mismatches") == 0,
              "first_32_identical": all(same[:D14_IDENTITY_REGISTERED]) and len(same) >= D14_IDENTITY_REGISTERED}
    out = {"rule": f"D14's sampler through this wrapper with the seed-0 checkpoint, one batch of {D14_IDENTITY_CASES}, against D14's own "
                   f"try 0 by file bytes; required: the first {D14_IDENTITY_REGISTERED} identical", "a": str(a), "b": str(b), "cell": cell,
           "count": k, "identical_first_32": sum(same[:D14_IDENTITY_REGISTERED]), "identical_all_128": sum(same),
           "differing": [f"{x:06d}" for x, ok in zip(seeds, same) if not ok], "checks": checks, "pass": all(checks.values())}
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({kk: out[kk] for kk in ("cell", "count", "identical_first_32", "identical_all_128", "checks", "pass")}), flush=True)
    if not out["pass"]:
        raise SystemExit(f"IDENTITY FAILED ({cell}, count {k}): " + ", ".join(n for n, v in checks.items() if not v))


# ---------------------------------------------------------------------------------------------------------------------------------------
# picks


def cmd_pick(args):
    import paper1_d9_pick as d9
    name = args.set
    if name not in NEW_SETS:
        raise SystemExit(f"D30c picks only its seed-1 sets: {NEW_SETS}")
    tmpl = SETS[name]["tries"]
    for k in COUNTS:
        for j in range(N_TRIES):
            src = try_dir(name, j, k)
            if not (src / "summary.json").is_file():
                raise SystemExit(f"missing {src}/summary.json")
            link = Path(tmpl.format(j=j)) / f"count-{k}"
            if link.is_symlink() and link.resolve() == (src / f"count-{k}").resolve():
                continue
            if link.exists() or link.is_symlink():
                raise SystemExit(f"{link} exists and points elsewhere; never overwrite")
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(src / f"count-{k}")
    out = SETS[name]["pick"]
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; never overwrite")
    d9.main(["pick", "--run", out.name, "--root", str(out.parent), "--tries-dir", tmpl, "--max-tries", str(N_TRIES), "--split", str(SPLIT),
             "--set", "evaluation", "--side", "touching", "--counts", "1,2,3", "--counter-checkpoint", str(counter_of(name))])


# ---------------------------------------------------------------------------------------------------------------------------------------
# layouts: the seed-1 sets' equal D14's per case


def cmd_layouts(args):
    import paper1_d15_rule as rule
    folder = resolve(args.run)
    target = folder / "layouts.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    if sha_file(Path(rule.__file__)) != d30t.RULE_SHA:
        raise SystemExit("paper1_d15_rule.py differs from D14's")
    out, bad = {"rule": "per seed-1 set, count, try and case: the recorded rule centres equal D14's try of the same cell; for the joint "
                        "sets also the recorded map SHA-256 equals the rule's map recomputed here", "rows": {}}, []
    for name in NEW_SETS:
        side, cell = SETS[name]["side"], SETS[name]["cell"]
        n = 0
        for k in COUNTS:
            for j in range(N_TRIES):
                s = json.loads((try_dir(name, j, k) / "summary.json").read_text())
                a = s["d30"] if side == "joint" else s["d14"]
                bp = d14t.TRY_RUN / f"{cell}-try{j}-c{k}" / "summary.json"
                b = json.loads(bp.read_text())["d14"]
                if b.get("layout_source") != "rule" or b.get("cell") != cell:
                    bad.append(f"{bp}: source {b.get('layout_source')}, cell {b.get('cell')}")
                if side == "corr" and (a.get("layout_source") != "rule" or a.get("cell") != cell):
                    bad.append(f"{name} try {j} count {k}: source {a.get('layout_source')}, cell {a.get('cell')}")
                seeds = [x + TRY_OFFSET * j for x in case_seeds(k)]
                keys = [f"count-{k}/{x:06d}" for x in seeds]
                for key in keys:
                    if a["rule_centres"].get(key) is None or a["rule_centres"].get(key) != b["rule_centres"].get(key):
                        bad.append(f"{name} {key}: centres differ")
                if side == "joint":
                    maps, _ = rule.rule_layouts(k, seeds)
                    for key, m in zip(keys, maps):
                        if a["map_sha256"].get(key) != sha_map(m):
                            bad.append(f"{name} {key}: map differs from the rule's")
                n += len(keys)
        out["rows"][name] = n
    out["differences"] = bad[:50]
    out["pass"] = not bad
    write_new(target, out)
    print(json.dumps({"rows": out["rows"], "differences": len(bad), "pass": out["pass"]}), flush=True)
    if bad:
        raise SystemExit(f"{len(bad)} layout differences, first {bad[:3]}")


# ---------------------------------------------------------------------------------------------------------------------------------------
# copying (D5b's measure) and M, quality and calls


def case_list():
    return [(k, s) for k in COUNTS for s in case_seeds(k)]


def cmd_copying(args):
    import torch
    import paper1_disc as pdisc
    import paper1_d5 as d5
    import paper1_d14 as pd14
    import paper1_sample as ps
    import paper1_count_read as pcr
    import paper1_best_sampler as pbs
    folder = resolve(args.run)
    target = folder / "copying.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    pics, _, names = pdisc.load_folder(d5.PACK)
    where = {n: i for i, n in enumerate(names)}
    proto = d5.check_protocol()
    pd14.check_subset_counts(proto)
    vflat = (pics[[where[n] for n in d5.validation_names()]].float().flatten(1) + 1) / 2
    banks = {}
    for sub in sorted({d14t.SUBSET_OF[SETS[n]["cell"]] for n in NAMES}):
        tn = d5.subset_names(sub, proto, (pics, None, names))
        if sorted(tn) != sorted(d14t.subset_names(sub)):
            raise SystemExit(f"{sub}: the protocol's names differ from paper1-g04-subsets/{sub}.txt")
        train = (pics[[where[n] for n in tn]].float().flatten(1) + 1) / 2
        dv = (torch.cdist(vflat.double(), train.double()).min(1).values / math.sqrt(train.shape[1])).numpy()
        banks[sub] = (tn, train, dv)
    counter = pbs.LearnedCounter(d14t.FULL_COUNTER)
    empty01 = ps.load_mean_empty(pcr.MEAN_EMPTY)
    q = lambda v: {"min": round(float(v.min()), 5), "p10": round(float(np.percentile(v, 10)), 5),  # noqa: E731
                   "median": round(float(np.median(v)), 5)}

    def read(paths, sub):
        tn, train, dv = banks[sub]
        imgs = d30t.load_pictures(paths)
        d = torch.cdist(imgs.double(), train.double()) / math.sqrt(train.shape[1])
        dmin = d.min(1).values.numpy()
        near = int((dmin < dv.min()).sum())
        return {"pictures": len(paths), "near_copies": near, "copying_share": round(near / len(paths), 4), "nearest_distance": q(dmin),
                "validation_300_reference": q(dv)}

    def m_read(paths, cs):
        p = pcr.load_paths(paths)
        rc, bc = counter.counts(p.numpy())
        touch = ps.contact(p, empty01).tolist()
        right = [(r, b) == (k, k) for (k, _), r, b in zip(cs, rc, bc)]
        both = sum(a and bool(t) for a, t in zip(right, touch))
        return {"M": round(both / len(cs), 4), "both": both, "counts_right_learned": sum(right), "contact_pixel": int(sum(touch)),
                "cases": len(cs)}
    cs = case_list()
    out = {"rule": "D5b's measure: each picture's root-mean-square pixel distance on the 0 to 1 scale over 64 x 64 x 3 to the nearest of "
                   "the set's own training scenes (its subset), double precision; near-copy when below the smallest such distance among "
                   "the 300 validation scenes; copying share = near-copies / pictures, on the set's 626 picked pictures (best of 4), try 0 "
                   "beside it. M: P1-ai's learned counter (k, k) and pixel contact on the picked pictures. Deciding nothing.", "sets": {}}
    for name in NAMES:
        sub = d14t.SUBSET_OF[SETS[name]["cell"]]
        picked = [set_dir(name) / f"count-{k}" / f"{s:06d}.png" for k, s in cs]
        rec = {"side": SETS[name]["side"], "cell": SETS[name]["cell"], "seed": SETS[name]["seed"], "subset": sub,
               "training_scenes": len(banks[sub][0]), "picked_626": {**read(picked, sub), "source": str(set_dir(name))},
               "M_626": m_read(picked, cs),
               "try0_626": read([try_dir(name, 0, k) / f"count-{k}" / f"{s:06d}.png" for k, s in cs], sub)}
        rec["copying_share"] = rec["picked_626"]["copying_share"]
        out["sets"][name] = rec
        print(json.dumps({name: {"copying_share_626": rec["copying_share"], "M_626": rec["M_626"]["M"]}}), flush=True)
    write_new(target, out)


def calls_of(name):
    per_try = {}
    for j in range(N_TRIES):
        ss = [json.loads((try_dir(name, j, k) / "summary.json").read_text()) for k in COUNTS]
        n = sum(x["cases"] for x in ss)
        per_try[str(j)] = round(sum(x["cases"] * x["network_calls_per_picture"] for x in ss) / n, 3)
    return {"per_try": per_try, "best_of_n": {str(n): round(sum(per_try[str(j)] for j in range(n)), 3) for n in range(1, N_TRIES + 1)}}


def cmd_quality(args):
    import qi_measure as qm
    qm.OUT = resolve(args.run)
    target = qm.OUT / "quality.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    out = {"rule": "investigation/qi_measure.py kid_pair against 'real' (the 728 held-out joint renders weighted to the case set's count "
                   "mix), unchanged (D5's rule); picked pictures, best of 4, on the 626. Deciding nothing.", "kid_x1000": {}, "sources": {}}
    qm.CASE_SET.update({"set": "evaluation", "limit": None})
    qm._cache.clear()
    if len(qm.cases()) != 626:
        raise SystemExit(f"qi_measure's case set holds {len(qm.cases())}, not 626")
    for name in NAMES:
        key = f"d30cq_626_{name}"
        qm.TUNING_SETS[key] = str(set_dir(name).relative_to(ROOT)) + "/count-{k}"
        out["sources"][name] = str(set_dir(name))
        out["kid_x1000"][name] = qm.kid_pair(key, "real")
        print(json.dumps({name: out["kid_x1000"][name]}), flush=True)
    out["network_calls_per_picture"] = {name: calls_of(name) for name in NAMES}
    out["device"] = str(qm.ps.DEV)
    qm.fc.write_json(target, out)


# ---------------------------------------------------------------------------------------------------------------------------------------
# items, build, lists, recheck


def picks_of(name):
    return {(p["count"], p["seed"]): p for p in json.loads((SETS[name]["pick"] / "picks.json").read_text())}


def try_path(name, k, s, j):
    return Path(SETS[name]["tries"].format(j=j)) / f"count-{k}" / f"{s + TRY_OFFSET * j:06d}.png"


def pick_checks(cs):
    problems = []
    for name in NAMES:
        summary = json.loads((SETS[name]["pick"] / "summary.json").read_text())
        if (summary.get("cases") != 626 or summary.get("max_tries") != N_TRIES or summary.get("tries_dir") != SETS[name]["tries"]
                or summary.get("counter_checkpoint") != str(counter_of(name))):
            problems.append(f"{name} pick summary: cases {summary.get('cases')}, max_tries {summary.get('max_tries')}, tries_dir "
                            f"{summary.get('tries_dir')}, counter {summary.get('counter_checkpoint')}")
    for name in NEW_SETS:
        side, cell = SETS[name]["side"], SETS[name]["cell"]
        if side == "joint":
            ident = [TRY_RUN / "identity" / new_name(side, cell) / "identity.json"]
            block = patch_joint(cell)
            kept, guide = str(d30t.kept_of(cell)), str(d30t.guide_of(cell))
        else:
            ident = [TRY_RUN / "identity" / f"{new_name(side, cell)}-c{k}" / "identity.json" for k in COUNTS]
        for p in ident:
            if not (p.is_file() and json.loads(p.read_text()).get("pass")):
                problems.append(f"{p}: identity missing or not passed")
        for k in COUNTS:
            for j in range(N_TRIES):
                s = json.loads((try_dir(name, j, k) / "summary.json").read_text())
                own = s.get("d30c") or {}
                if side == "joint":
                    g, d = s.get("g06", {}), s.get("d30", {})
                    got = {"arm": g.get("arm"), "network": g.get("network"), "guide": g.get("guide"), "layout": g.get("layout"),
                           "mismatches": (g.get("layout_rows") or {}).get("mismatches"), "cell": d.get("cell"), "set": own.get("set"),
                           "guide_kimg": own.get("guide_kimg"), **{kk: s.get(kk) for kk in ("guidance", "repair_step", "hold")}}
                    want = {"arm": "given", "network": kept, "guide": guide, "layout": "given", "mismatches": 0, "cell": cell,
                            "set": name, "guide_kimg": block["guide_kimg"], "guidance": 2.0, "repair_step": 10, "hold": 8}
                else:
                    db = s.get("d14") or {}
                    got = {"cell": db.get("cell"), "source": db.get("layout_source"), "identity": db.get("identity"),
                           "checkpoint": s.get("checkpoint"), "counter": s.get("rule_counter_checkpoint"), "set": own.get("set"),
                           "mismatches": (s.get("d13", {}).get("layout_rows") or {}).get("mismatches")}
                    want = {"cell": cell, "source": "rule", "identity": False, "checkpoint": str(NEW_CHECKPOINT[cell]),
                            "counter": str(counter_of(name)), "set": name, "mismatches": 0}
                if got != want:
                    problems.append(f"{name} try {j} count {k}: {got}")
                link = Path(SETS[name]["tries"].format(j=j)) / f"count-{k}"
                if link.resolve() != (try_dir(name, j, k) / f"count-{k}").resolve():
                    problems.append(f"{link} does not resolve to {try_dir(name, j, k)}")
    lay = json.loads(LAYOUTS_FILE.read_text()) if LAYOUTS_FILE.is_file() else {}
    if not lay.get("pass"):
        problems.append(f"{LAYOUTS_FILE}: the layouts check has not passed")
    if problems:
        raise SystemExit("; ".join(problems[:10]))
    picks = {x: picks_of(x) for x in NAMES}
    if any(sorted(v) != sorted(cs) for v in picks.values()):
        raise SystemExit("picks.json cover differs from the split")
    out, bad = {}, []
    for k, s in cs:
        entry = {}
        for x in NAMES:
            p = picks[x][(k, s)]
            j = p["try_by_n_both"][str(N_TRIES)]
            ok = [tuple(p["learned"][i]) == (k, k) for i in range(N_TRIES)]
            first_ok = next((i for i in range(N_TRIES) if ok[i]), 0)
            rl = next((i for i in range(N_TRIES) if ok[i] and p["pixel_contact"][i]), first_ok)
            if rl != j:
                bad.append(f"{x} count {k} seed {s}: picked try {j}, rule {rl}")
            path = set_dir(x) / f"count-{k}" / f"{s:06d}.png"
            tp = try_path(x, k, s, j)
            if path.read_bytes() != tp.read_bytes():
                bad.append(f"{x} count {k} seed {s}: the picked picture differs from try {j}")
            entry[x] = {"try": j, "path": str(path), "try_path": str(tp), "try_seed": s + TRY_OFFSET * j}
        groups = {}
        for x in NAMES:
            groups.setdefault(Path(entry[x]["path"]).read_bytes(), []).append(x)
        entry["groups"] = list(groups.values())
        out[(k, s)] = entry
    if bad:
        raise SystemExit(f"{len(bad)} pick checks fail, first: " + "; ".join(bad[:3]))
    return out


def cmd_items(args):
    folder = resolve(args.run)
    if (folder / "items.json").exists():
        raise SystemExit(f"{folder / 'items.json'} exists; refusing to overwrite")
    cs = cx.cases()
    if len(cs) != 626:
        raise SystemExit(f"the split holds {len(cs)} evaluation touching cases, not 626")
    for k in COUNTS:
        want = sorted(f"{s:06d}.png" for kk, s in cs if kk == k)
        for x in NAMES:
            if sorted(p.name for p in (set_dir(x) / f"count-{k}").glob("*.png")) != want:
                raise SystemExit(f"count {k}: {x}'s pictures differ from the split")
    picks = pick_checks(cs)
    folder.mkdir(parents=True, exist_ok=True)
    items = []
    for k, s in cs:
        p = picks[(k, s)]
        base = {"seed": s, "count": k, "side": "touching"}
        for group in p["groups"]:
            first = group[0]
            item = {"row": first if len(group) == 1 else SHARED_ROW, "sets": list(group), **base, "path": p[first]["path"],
                    "try": p[first]["try"], "try_seed": p[first]["try_seed"], "try_path": p[first]["try_path"]}
            if len(group) > 1:
                item["also"] = [{"set": x, "path": p[x]["path"], "try_path": p[x]["try_path"], "try_seed": p[x]["try_seed"]}
                                for x in group[1:]]
            items.append(item)
    ctl = cy.controls()
    dd_ctl = sorted(it["path"] for it in json.loads((d14t.P1DD / "items.json").read_text())["items"] if it["row"] == CTL)
    if sorted(c["path"] for c in ctl) != dd_ctl:
        raise SystemExit("the 60 controls differ from P1-dd's")
    items += ctl
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), **{r: sum(it["row"] == r for it in items) for r in ROWS}, CTL: len(ctl), "cases": len(cs),
               "cases_with_a_shared_picture": sum(len(p["groups"]) < len(NAMES) for p in picks.values()),
               "picked_try_histogram": {x: {str(j): sum(p[x]["try"] == j for p in picks.values()) for j in range(N_TRIES)} for x in NAMES},
               "missing_files": len(missing), "layouts_check": str(LAYOUTS_FILE), "sources": {x: str(set_dir(x)) for x in NAMES}}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        raise SystemExit(1)


def cmd_build(args):
    folder = resolve(args.run)
    sheet, key_path = folder / sh.SHEET_DIR, folder / "key.json"
    if key_path.exists() or (sheet.exists() and any(sheet.iterdir())):
        raise SystemExit(f"{folder} already holds a sheet; never overwrite")
    earlier = d30t.earlier_seeds(folder)
    used = {p: s for p, s in earlier.items() if s in SEEDS_RESERVED}
    if used:
        raise SystemExit(f"an earlier key.json used a seed in 1570 to 1574: {used}")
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
    key_path.write_text(json.dumps({"rule": "D30c: P1-da's brief (P1-cy contact rule and P1-cx count rules); eight sets (each side's "
                                            "better recipe on D30's sheet at training seeds 0 and 1, at 500 and 1,000 joint scenes); a "
                                            "shared picture's call counts for each set it stands for",
                                    "scale": SCALE, "shuffle_seed": SHUFFLE_SEED, "key": key}, indent=1) + "\n")
    print(json.dumps({"pictures": len(key), "sheet": str(sheet), "key": str(key_path), "names_checked_against_earlier_sheets": True,
                      "earlier_key_files_scanned": len(earlier)}), flush=True)


def leak_patterns(key):
    pats = da.leak_patterns(key)
    for e in key:
        for a in e.get("also", []):
            pats[f"path {a['path']}"] = re.compile(re.escape(a["path"]))
            pats[f"path {a['try_path']}"] = re.compile(re.escape(a["try_path"]))
            pats[f"file {Path(a['try_path']).name}"] = re.compile(re.escape(Path(a["try_path"]).name))
            pats[f"seed {a['try_seed']}"] = re.compile(rf"(?<!\d){a['try_seed']}(?!\d)")
    for s in SOURCE_NAMES + NAMES + ROWS:
        pats[f"source {s}"] = re.compile(rf"(?<![A-Za-z0-9]){re.escape(s)}(?![A-Za-z0-9])", re.I)
    return pats


def cmd_lists(args):
    folder = resolve(args.run)
    sheet, calls = folder / sh.SHEET_DIR, folder / "calls"
    if calls.exists() and any(calls.iterdir()):
        raise SystemExit(f"{calls} is not empty; never overwrite")
    calls.mkdir(exist_ok=True)
    key = json.loads((folder / "key.json").read_text())["key"]
    rng = random.Random(LIST_SEED)
    ctl = sorted(e["picture"] for e in key if e["row"] == CTL)
    main = sorted(e["picture"] for e in key if e["row"] != CTL)
    rng.shuffle(ctl)
    rng.shuffle(main)
    lists = [[] for _ in range(N_LISTS)]
    for j, name in enumerate(ctl + main):
        lists[j % N_LISTS].append(name)
    written = {}
    for n, names in enumerate(lists, 1):
        (calls / f"list-{n:02d}.txt").write_text("\n".join(sorted(names)) + "\n")
        written[f"list-{n:02d}"] = sorted(names)
    orng = random.Random(OVERLAP_SEED)
    om = sorted(orng.sample(sorted(e["picture"] for e in key if e["row"] != CTL), math.ceil(len(main) * OVERLAP_PERCENT / 100)))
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
    out = {"lists": {n: {"pictures": len(v), "controls": sum(row_of[x] == CTL for x in v),
                         **{r: sum(row_of[x] == r for x in v) for r in ROWS}} for n, v in written.items()},
           "assignment": written, "pictures_on_sheet": len(on_sheet), "pictures_listed": len(listed),
           "every_picture_once": listed == on_sheet, "sheet_holds_only_png": all(n.endswith(".png") for n in on_sheet),
           "overlap": len(om) + len(oc), "overlap_controls": len(oc), "rows": {k: len(v) for k, v in sets.items()},
           "seeds": {"shuffle": SHUFFLE_SEED, "name_assignment": SHUFFLE_SEED + 1, "overlap": OVERLAP_SEED,
                     "control": f"{cy.CONTROL_SEED} (P1-cy's draw, reused)", "list": LIST_SEED, "draws_nothing": 1573},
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


def read_csv(path):
    with open(path, newline="") as f:
        return [{"picture": (r.get("picture") or "").strip(), **{k: sh.normalise(r.get(k)) for k in FIELDS}} for r in csv.DictReader(f)]


def well_formed(r):
    return all(r[k] in ("yes", "no") for k in YESNO) and all(re.fullmatch(r"\d+", r[k] or "") for k in NUMBERS)


def cell_outcome(c, j):
    """The design's lines for one cell. c, j: the correction's and the joint model's two seeds, each {'counts_right', 'contact'}."""
    cm = sum(x["counts_right"] for x in c) / 2
    jm = sum(x["counts_right"] for x in j) / 2
    ct = sum(x["contact"] for x in c) / 2
    jt = sum(x["contact"] for x in j) / 2
    lower_c, higher_j = min(x["counts_right"] for x in c), max(x["counts_right"] for x in j)
    checks = {"correction_counts_right": [x["counts_right"] for x in c], "joint_counts_right": [x["counts_right"] for x in j],
              "correction_contact": [x["contact"] for x in c], "joint_contact": [x["contact"] for x in j],
              "correction_lower_seed_counts": lower_c, "joint_higher_seed_counts": higher_j,
              "lower_correction_above_higher_joint": lower_c > higher_j, "mean_counts_lead": cm - jm, "mean_contact_difference": ct - jt}
    if lower_c > higher_j and cm - jm > MEAN_LEAD and ct - jt >= -CONTACT_BEHIND:
        return "supports the correction at this N", (f"correction's lower seed {lower_c} above the joint model's higher seed {higher_j}; "
                                                     f"mean lead {cm - jm:+.1f} on counts right (more than {MEAN_LEAD}); mean contact "
                                                     f"{ct - jt:+.1f} (no more than {CONTACT_BEHIND} behind)"), checks
    if jm - cm > AGAINST or jt - ct > AGAINST:
        return "against", (f"the joint model's mean ahead by {jm - cm:+.1f} on counts right and {jt - ct:+.1f} on contact (more than "
                           f"{AGAINST} on one)"), checks
    return "inconclusive", f"mean lead {cm - jm:+.1f} on counts right, mean contact {ct - jt:+.1f}; lower correction seed {lower_c}, higher joint seed {higher_j}", checks


def cmd_read(args):
    import exp_f_blind as eb
    import exp_f_common as fc
    import paper1_count_read as pcr
    import paper1_sample as ps
    folder = resolve(args.run)
    out_path = folder / "blind-read.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    quality = json.loads(QUALITY_FILE.read_text())
    copying = json.loads(COPY_FILE.read_text())
    if any(quality["sources"][s] != str(set_dir(s)) for s in NAMES):
        raise SystemExit(f"{QUALITY_FILE} was read on other pictures")
    if any(copying["sets"][s]["picked_626"]["source"] != str(set_dir(s)) for s in NAMES):
        raise SystemExit(f"{COPY_FILE} was read on other pictures")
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
    cs = cx.cases()
    ent = {s: {(e["count"], e["seed"]): e for e in key if s in e["sets"]} for s in NAMES}
    if any(sorted(v) != sorted(cs) for v in ent.values()) or len(cs) != 626:
        raise SystemExit("a set does not cover the 626 cases")
    yes = lambda c, f: c[f] == "yes"  # noqa: E731
    out = {"sheet": str(folder), "cases": len(cs),
           "call_rule": "list reviewer's call; contact = touching yes; counts right = (red_count, blue_count) == (k, k); a shared picture "
                        "counts for each set; overlap calls for agreement and control accuracy only", "sets": {}}
    vec = {}
    for s in NAMES:
        c = [calls[ent[s][k]["picture"]] for k in cs]
        kinds = [cx.kind(x, k[0], eb.to_int) for x, k in zip(c, cs)]
        vec[s] = {"contact": [yes(x, "touching") for x in c], "counts": [x == "right" for x in kinds]}
        out["sets"][s] = {"side": SETS[s]["side"], "cell": SETS[s]["cell"], "training_seed": SETS[s]["seed"],
                          "contact": sum(vec[s]["contact"]),
                          "contact_by_count": [sum(t for t, k in zip(vec[s]["contact"], cs) if k[0] == n) for n in COUNTS],
                          "blended": sum(yes(x, "blended") for x in c), "counts_right": kinds.count("right"),
                          "counts_right_by_count": [sum(x == "right" for x, k in zip(kinds, cs) if k[0] == n) for n in COUNTS],
                          "too_many": kinds.count("too many"), "too_few": kinds.count("too few"),
                          "wrong_split": kinds.count("wrong split"),
                          "counts_right_and_contact": sum(a and b for a, b in zip(vec[s]["counts"], vec[s]["contact"]))}
    cells = {}
    for label, sides in CELLS_READ.items():
        c = [out["sets"][x] for x in sides["correction"]]
        j = [out["sets"][x] for x in sides["joint"]]
        word, why, checks = cell_outcome(c, j)
        paired = {}
        for a in sides["correction"] + sides["joint"]:
            for b in sides["correction"] + sides["joint"]:
                if a < b:
                    paired[f"{a} vs {b}"] = {"counts_right": fc.mcnemar(vec[a]["counts"], vec[b]["counts"]),
                                             "contact": fc.mcnemar(vec[a]["contact"], vec[b]["contact"])}
        cells[label] = {"correction_sets": list(sides["correction"]), "joint_sets": list(sides["joint"]),
                        "comparison": "mixed by design: each side's better recipe on D30's sheet (the recipes differ), two training "
                                      "seeds per side; layouts, tries, pick and counter matched",
                        "word": word, "why": why, "checks": checks, "paired_mcnemar_deciding_nothing": paired}
    out["outcome"] = {"per_cell": cells,
                      "bar": {"cell": f"supports the correction at this N: the correction's lower seed above the joint model's higher seed "
                                      f"on counts right, the mean lead on counts right more than {MEAN_LEAD}, and the correction's mean "
                                      f"contact no more than {CONTACT_BEHIND} behind; against: the joint model's mean ahead by more than "
                                      f"{AGAINST} on counts right or contact; inconclusive otherwise (in that order)",
                              "source": "artifacts/notes/paper-1-investigation/review-experiment-designs.md, D30c"},
                      "prediction_deciding_nothing": PREDICTION}
    d30 = json.loads(D30_READ.read_text())["sets"] if D30_READ.is_file() else {}
    out["seed_zero_on_d30s_sheet_deciding_nothing"] = {
        s: {"this_sheet": {k: out["sets"][s][k] for k in ("counts_right", "contact")},
            "d30_sheet": {k: (d30.get(n) or {}).get(k) for k in ("counts_right", "contact")}, "d30_sheet_name": n, "source": str(D30_READ)}
        for s, n in D30_SHEET_NAME.items()}
    out["kid_x1000_626_deciding_nothing"] = quality["kid_x1000"]
    out["copying_626_deciding_nothing"] = copying["sets"]
    out["network_calls_deciding_nothing"] = quality["network_calls_per_picture"]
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
                      "counts_right_deciding_nothing": {"right": chits, "accuracy": round(chits / len(ctl), 4)},
                      "per_list": per_list, "flagged_lists": [n for n, v in per_list.items() if v["flagged_below_0_85"]],
                      "flag_rule": f"list control contact accuracy below {CONTROL_FLAG}; reported, does not change the outcome"}
    row_of = {e["picture"]: e["row"] for e in key}
    count_of = {e["picture"]: e["count"] for e in key}
    both = sorted(p for p in second if p in calls)
    same = {"touching": lambda p: calls[p]["touching"] == second[p]["touching"],
            "counts_right": lambda p: (cx.kind(calls[p], count_of[p], eb.to_int) == "right")
            == (cx.kind(second[p], count_of[p], eb.to_int) == "right")}
    out["overlap_agreement"] = {"pictures": len(both), **{f"same_{n}": sum(f(p) for p in both) for n, f in same.items()},
                                "per_row": {r: {"pictures": sum(row_of[p] == r for p in both),
                                                **{f"same_{n}": sum(row_of[p] == r and f(p) for p in both) for n, f in same.items()}}
                                            for r in ROWS + (CTL,)}}
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    pix = {}
    for s in NAMES:
        p = ps.contact(pcr.load_paths([ent[s][k]["path"] for k in cs]), empty).numpy().astype(bool)
        b = np.asarray(vec[s]["contact"], bool)
        pix[s] = {"pixel_contact": int(p.sum()), "pixel_yes_blind_yes": int((p & b).sum()), "pixel_yes_blind_no": int((p & ~b).sum()),
                  "pixel_no_blind_yes": int((~p & b).sum())}
    out["pixel_rule_for_reference_deciding_nothing"] = pix
    out["on_record"] = {"picks": {s: str(SETS[s]["pick"] / "summary.json") for s in NAMES}, "quality": str(QUALITY_FILE),
                        "copying": str(COPY_FILE), "layouts": str(LAYOUTS_FILE)}
    fc.write_json(out_path, out)
    print(json.dumps({k: out[k] for k in ("sets", "outcome")}, indent=1), flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "joint":
        return cmd_joint(argv[1:])
    if argv and argv[0] == "corr":
        return cmd_corr(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("pick")
    p.add_argument("--run", required=True, help="the links folder (paper1-d30c-tries-626/links/...); the pick writes to its own folder")
    p.add_argument("--set", required=True, choices=NEW_SETS)
    for stage in ("layouts", "copying", "quality", "items", "build", "lists", "recheck", "read"):
        sub.add_parser(stage).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"pick": cmd_pick, "layouts": cmd_layouts, "copying": cmd_copying, "quality": cmd_quality, "items": cmd_items, "build": cmd_build,
     "lists": cmd_lists, "recheck": cmd_recheck, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
