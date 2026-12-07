#!/usr/bin/env python3
"""Paper 1, D30: each D14 set against its rival, a joint model given the same layouts (artifacts/notes/paper-1-investigation/
review-experiment-designs.md, section "D30: the rival that D14 is read against", and the copying rule of section "2026-12-07 07:20
UTC: D5b's read, and how copying enters D14, D30 and D31", commit 841306bb). Sampling, pick, copying, quality, the blind sheet and the
reader. Committed before any D30 picture exists and before any reviewer exists. The bars below are the design's, copied; nothing here
changes them. The networks are paper1_d30.py's (trained), the sampler is EXP-G-06's (paper1_g06_joint_layout.py), the D14 side is
paper1_d14_tries.py's, each unchanged on disk.

The four rivals, one per D14 set (the cell names are D14's and D30's):
  n1000       paper1-d30-layout-n1000       base paper1-d30-base-n1000      (d0-n1000, no augmentation)
  n1000-aug   paper1-d30-layout-n1000-aug   base paper1-d30-base-n1000-aug  (d0-n1000, with augmentation)
  n500        paper1-d30-layout-n500        base paper1-d5-joint-n500       (d0-n500, no augmentation)
  n500-aug    paper1-d30-layout-n500-aug    base paper1-d30-base-n500-aug   (d0-n500, with augmentation)
The network sampled: the kept snapshot named in paper1-d30-layout-<cell>/train.json ("kept"), through
paper1_g06_joint_layout.load_tuned, as that file says it is sampled (aug_in present and never given numbers, so it adds nothing).

The sampler: EXP-G-06's 'given' arm unchanged (paper1_g06_joint_layout.cmd_sample: EXP-F-05's chosen setting, repaired_heun with the
repair at step 10, hold 8, strength 1, look-ahead 4; autoguidance D = D_guide + 2 (D_main - D_guide); the per-call layout-row check;
batches of 128 per count), with three things set for this process only:
  the guide    EXP-G-06 used the full-data joint run's 250-kimg EMA 0.100 snapshot, which saw all 6,546 joint scenes and so cannot
               guide a rival that may see only its subset. Here the guide is the cell's own base run's EMA 0.100 snapshot at
               GUIDE_KIMG = 64 thousand images (<base>/edm2/network-snapshot-0000064-0.100.pkl). Why this one: it is the same training
               run as the network it guides and the same EMA length, as EXP-F-05's guide was; it saw only the subset's scenes (checked:
               the base's pack.json names exactly the subset's scenes); it is weaker than the main in the way EXP-F-05's guide was,
               fewer training images from the same run (EXP-F-05's guide had 250 of the main's 1,003 thousand, 0.249; the four bases'
               kept starts are at 128, 192, 256 and 384 thousand, so a quarter is 32, 48, 64 and 96, and the nearest saved snapshot on
               the 64-thousand grid is 64 in every cell, computed by guide_kimg() and checked against GUIDE_KIMG); and it is the only
               saved snapshot strictly earlier than every cell's start, so in no cell is the guide further trained than the main's
               own base. Given the same label and no layout, as EXP-G-06's guide. With augmentation, the guide is the augmented
               base's snapshot, called with no augmentation numbers (aug None: its own function).
  the layouts  D15's rule, the source D14 uses (paper1-d14-tries-626/layout-source.json says 'rule'; checked):
               paper1_d15_rule.rule_layouts(k, the seeds the pictures are drawn from), in place of layouts_for. The file
               paper1_d15_rule.py must hash to RULE_SHA, its hash at D14's commit d9e60e17, so both sides draw the same maps.
               Each try records the rule's centres per seed (rule_record, as D14 records them) and the SHA-256 of each map.
  the cases    the 626 evaluation touching cases, try j of case s from s + 1,000,000 j for j = 0 to 3 (D14's seeds), and the 384
               tuning touching cases (first 128 per count) the same way, for the copying share and KID the copying rule reads there.
The counter: EXP-G-06's sampler reads no learned counter (its step-10 repair reads the pixel rules), so the counter enters the rival
only through D9's pick. The pick is paper1_d9_pick.py pick unchanged over tries 0 to 3 with the paired D14 set's counter
(paper1-d14-checks/counter-n500 or counter-n1000, counter.pt; paper1_d14_tries.COUNTER_OF), the counter D14's own pick uses.

The D14 side on the 384 (sample-d14, the copying rule needs each set's copying share on the 384 and D14 sampled only the 626): D14's
own sampler, paper1_d14_tries.py sample --cell <cell>, unchanged, on the 384 with D14's seeds, then D9's pick with the same counter.

Identity (identity, before any try; exits 1 on a failure, so the job stops before any try is drawn):
  the wrapper  `sample --cell <cell>` on the first IDENTITY_SEEDS (8) evaluation touching seeds of each count, through this file's
               wrapper (the kept snapshot read from train.json, the guide set, the rule's layouts recorded)
  direct       `direct --cell <cell>`: paper1_g06_joint_layout.load_tuned(<kept>) called directly, ps.load_net(<guide>), and
               paper1_g06_joint_layout.sample_layout with layouts_for set to paper1_d15_rule.rule_layouts, the same 8 seeds per count
  identity     the 24 pictures byte-identical; the wrapper's recorded network and guide are the kept snapshot and the guide; the maps
               the wrapper recorded equal the rule's maps by SHA-256; 0 layout-row mismatches in both. Before it, check-cell (all
               checks below, each a stop): train.json's cell, subset, augmentation and start; the base is the start's run and its
               pack.json holds exactly the subset's scenes; the guide is in the base's train.json snapshots, at GUIDE_KIMG, earlier
               than the start; the rule's file hash; the layout source is 'rule'; the counter files exist.
The layouts equal D14's per case (layouts, CPU, before the sheet): for every cell, count, try and case, on the 626 and the 384, the
rule centres D30's try recorded equal the ones the paired D14 try recorded, and the map SHA-256 D30 recorded equals the rule's map
recomputed here. Any difference exits 1.

copying --run paper1-d30-blind-reads/copying (CPU; the copying rule's measure, D5b's): for each of the eight sets, its 384 picked
  pictures' root-mean-square pixel distance (0 to 1 scale, 64 x 64 x 3) to the nearest of the set's own training scenes (the subset;
  paper1_d5.subset_names, the pack paper1-pack-joint4-touching/s1), against the same distance for the 300 validation scenes
  (validation-300.txt); a near-copy is a picture nearer than the nearest validation scene is (below the validation minimum); copying
  share = near-copies / 384. Beside it, deciding nothing: the same on try 0 alone on the 384, and on the 626 picked pictures (/626).
  M (the protocol's: counts right by P1-ai's learned counter and pixel contact) on each set's picked pictures, 626 and 384.
quality --run paper1-d30-blind-reads/quality (GPU): KID x 1000 against the 728 held-out joint renders (investigation/qi_measure.py
  unchanged, D5's rule) for the eight sets on the 384 (the copying rule's KID note reads the rival's) and on the 626; network calls
  per picture for best of 1 to 4 from every try's summary.

The sheet (items, build, lists, recheck): eight sets on the 626, each D14 set's picked pictures (paper1-d14-pick-<cell>/both/best-of-4)
and its rival's (paper1-d30-pick-<cell>/both/best-of-4), plus P1-dd's 60 renderer-known controls; D13's sheet otherwise (P1-da's brief
word for word, P1-cy's strict contact rule, 8x nearest neighbour). A case where two or more sets' picked pictures are byte-identical
shows once (row same_picture_two_or_more_sets), its call counting for each set it stands for. Fresh letter-only names SHUFFLE_SEED
1550, assignment random.Random(1551), checked against every earlier sheet's key.json (names, and that no earlier key.json used a
shuffle seed in 1550 to 1554); N_LISTS = 37 lists of about 137 (5,068 pictures: 626 x 8 + 60, fewer if shared; D13's list size),
overlap lists o1 and o2 (OVERLAP_SEED 1552), dealt from LIST_SEED 1554: 39 reviewer lists. 1553 draws nothing. The leak check is
D15's: sheet/ and calls/ are searched for row and set names, cell names, source folder and file names, every picture's and try's
path, file name and seed, and case, try and scene numbers; any hit exits 1.

read --run paper1-d30-blind-626 (the bar, fixed here before any picture; every set called on this one sheet):
  call         each picture's call is its own list's reviewer's; overlap calls only for agreement and control accuracy; a malformed
               or missing call stops the read. contact = touching yes (the strict rule); counts right = (red, blue) == (k, k).
  per pair     (each D14 set against its rival; dc, dt = D14 minus rival on counts right and on contact; p = exact one-sided McNemar,
               D14 better), in this order:
    supports the correction at this N   dc > LEAD (10) or dt > LEAD, and dc >= -BEHIND (5) and dt >= -BEHIND, and p < P_MAX (0.05)
                                        on a measure where D14 is ahead by more than LEAD (the design's "paired test p below 0.05",
                                        read on the measure that carries the lead; fixed here, before any picture)
    against                             the rival ahead by more than LEAD on either: -dc > LEAD or -dt > LEAD
    inconclusive                        otherwise
  Then the copying rule (841306bb), applied after the verdict is reported as registered: (1) every set reports its copying share
  (above), its M, counts and contact beside the verdict; (2) a set with copying share above COPY_MAX (0.10) cannot carry the
  paper's data claim in either direction: if it wins, the read says it wins by copying; if the correction's set is above 0.10, its
  result is not used for the claim either; (3) a rival that loses (the pair supports the correction) with KID x 1000 on the 384 above
  KEPT_BEFORE_DRAW_KID (852, twice the full-data joint model's 426 on the 384, paper1-d5-read/d5-read.json) is reported as "kept
  before it could draw", and its loss is not counted as a win for the correction.
  Deciding nothing: too many, too few, wrong split; per count; KID on both case sets; copying on try 0 and on the 626; network calls;
  controls overall and per list (below 0.85 flagged); overlap agreement; the pixel contact rule against the calls; the prediction.

  bash launch_d30_tries.sh ...   (see its header)
  python paper1_d30_tries.py read --run paper1-d30-blind-626
"""
import argparse
import csv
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
import paper1_d14_tries as d14t  # noqa: E402
import paper1_sheets as sh  # noqa: E402

ROOT = sh.PAPER1_ROOT
CODE = "D30"
CELLS = d14t.CELLS                                     # n1000, n1000-aug, n500, n500-aug
SUBSET_OF = d14t.SUBSET_OF
AUGMENT_OF = d14t.AUGMENT_OF
COUNTER_OF = d14t.COUNTER_OF                           # the paired D14 set's counter (paper1-d14-checks/counter-<n>/counter.pt)
FULL_COUNTER = d14t.FULL_COUNTER                       # P1-ai's, the protocol's M
LAYOUT_RUN = {c: f"paper1-d30-layout-{c}" for c in CELLS}
BASE_OF = {"n1000": ROOT / "paper1-d30-base-n1000", "n1000-aug": ROOT / "paper1-d30-base-n1000-aug",
           "n500": ROOT / "paper1-d5-joint-n500", "n500-aug": ROOT / "paper1-d30-base-n500-aug"}
GUIDE_KIMG = 64
GUIDE_RATIO = 250 / 1003                               # EXP-F-05's guide over its main, in training images
SNAP_GRID_KIMG = 64                                    # D5's and D30's bases save an EMA snapshot every 64 thousand images
RULE_SHA = "e89a4c6eef442f0f73d7f31224d8106a24a423f3db961f3bb4cba7a34f42e83f"   # paper1_d15_rule.py at d9e60e17 (D14's sampler)
SPLIT = cx.SPLIT
TRY_RUN = ROOT / "paper1-d30-tries-sets"               # 626/, 384/, identity/, links/
PICK_626 = {c: ROOT / f"paper1-d30-pick-{c}" for c in CELLS}
PICK_384 = {c: ROOT / f"paper1-d30-pick384-{c}" for c in CELLS}
PICK_384_D14 = {c: ROOT / f"paper1-d30-pick384-d14-{c}" for c in CELLS}
READS = ROOT / "paper1-d30-blind-reads"
COPY_FILE = READS / "copying" / "copying.json"
QUALITY_FILE = READS / "quality" / "quality.json"
LAYOUTS_FILE = READS / "layouts" / "layouts.json"
N_TRIES = 4
TRY_OFFSET = 1_000_000
IDENTITY_SEEDS = 8
TUNING_LIMIT = 128
CASE_SETS = ("626", "384")
SET_NAME = {"626": "evaluation", "384": "tuning"}
LIMIT = {"626": None, "384": TUNING_LIMIT}
D14_SET = {"n1000": "correction_thousand_plain", "n1000-aug": "correction_thousand_augmented",
           "n500": "correction_five_hundred_plain", "n500-aug": "correction_five_hundred_augmented"}
D30_SET = {"n1000": "rival_thousand_plain", "n1000-aug": "rival_thousand_augmented",
           "n500": "rival_five_hundred_plain", "n500-aug": "rival_five_hundred_augmented"}
SIDE_CELL = {**{v: ("d14", c) for c, v in D14_SET.items()}, **{v: ("d30", c) for c, v in D30_SET.items()}}
SETS = tuple(x for c in CELLS for x in (D14_SET[c], D30_SET[c]))
SHARED_ROW, CTL = "same_picture_two_or_more_sets", cy.CTL
ROWS = SETS + (SHARED_ROW,)
COUNTS = cx.COUNTS
SCALE = da.SCALE
SHUFFLE_SEED, OVERLAP_SEED, LIST_SEED = 1550, 1552, 1554
SEEDS_RESERVED = range(1550, 1555)
N_LISTS = 37                    # about 5,068 pictures (626 x 8 + 60), about 137 per list (D13's size); with o1 and o2, 39 lists
OVERLAP_PERCENT = da.OVERLAP_PERCENT
NUMBERS = da.NUMBERS
YESNO = da.YESNO
FIELDS = NUMBERS + YESNO
CONTROL_FLAG = da.CONTROL_FLAG  # 0.85
# the bar (review-experiment-designs.md, D30), fixed before any D30 picture
LEAD = 10                       # supports: ahead by more than 10 on counts right or contact ...
BEHIND = 5                      # ... neither more than 5 behind ...
P_MAX = 0.05                    # ... paired test p below 0.05; against: the rival ahead by more than 10 on either
# the copying rule (841306bb), fixed before either sheet is read
COPY_MAX = 0.10                 # a set above this copying share cannot carry the data claim
FULL_JOINT_KID_384 = 426        # the full-data joint model's KID x 1000 on the 384 (paper1-d5-read/d5-read.json: 425.5769)
KEPT_BEFORE_DRAW_KID = 2 * FULL_JOINT_KID_384      # 852
PREDICTION = ("At 500 scenes the correction leads on counts by 10 to 40 and the two are within 10 on contact; at 1,000 they are within "
              "10 on both. A surprise would be the rival ahead on counts at 500")
SOURCE_NAMES = tuple(dict.fromkeys(
    d14t.SOURCE_NAMES
    + ("paper1-d30-tries-sets", "paper1-d30-blind-reads", "paper1-d14-checks", "paper1-d14-tries-626", "paper1-d5-joint-n500",
       "correction", "rival", "n500-aug", "n1000-aug", "d14", "d5", "g06", "guide", "wrapper", "direct")
    # not "d30": the brief names the sheet folder paper1-d30-blind-626, as D15's names paper1-d15-blind-626
    + tuple(f"paper1-d30-{w}-{c}" for w in ("pick", "pick384", "pick384-d14", "layout", "base") for c in CELLS)
    + tuple(f"paper1-d14-{w}-{c}" for w in ("pick", "layout") for c in CELLS)
    + tuple(f"{p}{c}-try{j}-c{k}" for p in ("", "d14-") for c in CELLS for j in range(N_TRIES) for k in COUNTS)))
BRIEF = da.BRIEF
resolve = cy.resolve


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def sha_map(m):
    return hashlib.sha256(m.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()


def write_new(path, obj):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{path} exists; never overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")


def train_record(cell):
    return json.loads((ROOT / LAYOUT_RUN[cell] / "train.json").read_text())


def kept_of(cell):
    return Path(train_record(cell)["kept"])


def guide_of(cell):
    return BASE_OF[cell] / "edm2" / f"network-snapshot-{GUIDE_KIMG:07d}-0.100.pkl"


def kimg_of(snapshot):
    return int(re.search(r"network-snapshot-(\d{7})-0\.100\.pkl$", str(snapshot)).group(1))


def guide_kimg(start_kimg):
    """The saved snapshot nearest EXP-F-05's guide ratio times the start's training images, at least the first saved one."""
    return max(SNAP_GRID_KIMG, int(round(start_kimg * GUIDE_RATIO / SNAP_GRID_KIMG)) * SNAP_GRID_KIMG)


def try_dir(cases, cell, j, k, side="d30"):
    return TRY_RUN / cases / f"{'d14-' if side == 'd14' else ''}{cell}-try{j}-c{k}"


def case_seeds(cases, k):
    s = sorted(json.loads(SPLIT.read_text())[SET_NAME[cases]][f"count-{k}"]["touching"])
    return s[:LIMIT[cases]] if LIMIT[cases] else s


def check_seeds(seeds):
    bad = [s for s in seeds if 90_000 <= s <= 91_999]
    if bad:
        raise SystemExit(f"seeds in 90,000 to 91,999 are never sampled: {bad[:3]}")


# ---------------------------------------------------------------------------------------------------------------------------------------
# check-cell, sample, direct, identity


def cell_checks(cell):
    """Every check on what the cell's rival is sampled from; returns the record, exits on a failure."""
    import paper1_d15_rule as rule
    problems = []
    t = train_record(cell)
    kept, start, base = Path(t["kept"]), Path(t["start"]), BASE_OF[cell]
    if (t.get("code"), t.get("stage"), t.get("cell"), t.get("subset"), t.get("augment")) != (
            "D30", "layout", cell, SUBSET_OF[cell], AUGMENT_OF[cell]):
        problems.append(f"train.json: {t.get('code')} {t.get('stage')} {t.get('cell')} {t.get('subset')} {t.get('augment')}")
    if not kept.is_file() or kept.parent != ROOT / LAYOUT_RUN[cell]:
        problems.append(f"kept snapshot {kept}")
    if Path(t["base"]) != base or start.parent != base / "edm2":
        problems.append(f"base {t['base']} or start {start} is not {base}")
    val = json.loads((base / "validation.json").read_text())
    if Path(val["kept"]) != start or sha_file(start) != t["start_sha256"]:
        problems.append(f"start {start} is not the base's kept snapshot {val['kept']}, or its SHA-256 differs")
    pack = json.loads((base / "pack.json").read_text())
    subset = d14t.subset_names(SUBSET_OF[cell])
    if pack.get("subset") != SUBSET_OF[cell] or sorted(pack.get("train_names", [])) != sorted(subset):
        problems.append(f"{base}/pack.json does not hold exactly {SUBSET_OF[cell]}'s {len(subset)} scenes")
    btrain = json.loads((base / "train.json").read_text())
    if btrain.get("subset") != SUBSET_OF[cell]:
        problems.append(f"{base}/train.json subset {btrain.get('subset')}")
    guide = guide_of(cell)
    start_kimg = kimg_of(start)
    if str(guide) not in btrain.get("snapshots", []) or not guide.is_file():
        problems.append(f"guide {guide} is not a saved snapshot of the base run")
    if guide_kimg(start_kimg) != GUIDE_KIMG or not GUIDE_KIMG < start_kimg:
        problems.append(f"guide rule: start {start_kimg} kimg gives {guide_kimg(start_kimg)}, GUIDE_KIMG {GUIDE_KIMG}")
    if sha_file(Path(rule.__file__)) != RULE_SHA:
        problems.append("paper1_d15_rule.py differs from D14's (d9e60e17)")
    if d14t.layout_source()["source"] != "rule":
        problems.append(f"D14's layout source is {d14t.layout_source()['source']}, not rule")
    if not COUNTER_OF[cell].is_file():
        problems.append(f"missing counter {COUNTER_OF[cell]}")
    if problems:
        raise SystemExit(f"check-cell {cell}: " + "; ".join(problems))
    return {"cell": cell, "subset": SUBSET_OF[cell], "augment": AUGMENT_OF[cell], "kept": str(kept), "kept_sha256": sha_file(kept),
            "kept_update": t["kept_update"], "base": str(base), "start": str(start), "start_kimg": start_kimg,
            "guide": str(guide), "guide_sha256": sha_file(guide), "guide_kimg": GUIDE_KIMG,
            "guide_rule": f"the base run's EMA 0.100 snapshot nearest {GUIDE_RATIO:.3f} x the start's {start_kimg} kimg on the "
                          f"{SNAP_GRID_KIMG}-kimg grid, at least {SNAP_GRID_KIMG}: {GUIDE_KIMG}; the base saw only {SUBSET_OF[cell]}",
            "base_scenes": len(pack["train_names"]), "counter_for_the_pick": str(COUNTER_OF[cell]), "rule_sha256": RULE_SHA,
            "layout_source": "rule"}


def cmd_check_cell(args):
    rec = cell_checks(args.cell)
    write_new(resolve(args.run) / "cell.json", rec)
    print(json.dumps(rec), flush=True)


def cmd_sample(argv):
    usage = "usage: paper1_d30_tries.py sample --cell <cell> <paper1_g06_joint_layout.py sample flags, without --arm and --kept>"
    if len(argv) < 2 or argv[0] != "--cell" or argv[1] not in CELLS:
        raise SystemExit(usage)
    cell, rest = argv[1], argv[2:]
    if "--arm" in rest or "--kept" in rest:
        raise SystemExit("D30: the cell sets the arm and the network")
    import torch  # noqa: F401
    import paper1_d11_layout as pdl
    import paper1_d15_rule as rule
    import paper1_g06_joint_layout as g06
    rec = cell_checks(cell)
    if "--seeds" in rest:
        check_seeds([int(s) for s in rest[rest.index("--seeds") + 1].split(",")])
    drawn, maps_sha = {}, {}

    def layouts(k, seeds):
        check_seeds([int(s) for s in seeds])
        drawn.update(rule.rule_record(k, seeds))
        maps, names = rule.rule_layouts(k, seeds)
        maps_sha.update({f"count-{k}/{int(s):06d}": sha_map(m) for s, m in zip(seeds, maps)})
        return maps, names
    pdl.layouts_for = layouts
    g06.GUIDE_NET = Path(rec["guide"])
    g06.main(["sample", "--arm", "given", "--kept", LAYOUT_RUN[cell], *rest])
    run = rest[rest.index("--run") + 1]
    root = Path(rest[rest.index("--root") + 1]) if "--root" in rest else ROOT
    path = root / run / "summary.json"
    s = json.loads(path.read_text())
    g = s["g06"]
    if g.get("network") != rec["kept"] or g.get("guide") != rec["guide"] or (g.get("layout_rows") or {}).get("mismatches") != 0:
        raise SystemExit(f"D30: the sampler read network {g.get('network')}, guide {g.get('guide')}")
    recorded = g["layout_scenes"]
    if sorted(recorded) != sorted(drawn) or any(not v.startswith("rule-count-") for v in recorded.values()):
        raise SystemExit("D30: the layouts the sampler recorded are not the rule's")
    s["d30"] = {"design": "review-experiment-designs.md, D30 (commits 49d764f1, 946b3e41) and the copying rule (841306bb)", **rec,
                "rule_centres": drawn, "map_sha256": maps_sha, "argv": argv}
    path.write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps({"d30": {k: v for k, v in s["d30"].items() if k not in ("rule_centres", "map_sha256")},
                      "layouts_drawn": len(drawn)}), flush=True)


def cmd_direct(args):
    """The identity's other side: load_tuned on the kept snapshot called directly, the guide by ps.load_net, the rule's layouts,
    EXP-G-06's sample_layout; the first IDENTITY_SEEDS evaluation touching seeds per count."""
    import paper1_sample as ps
    import paper1_d11_layout as pdl
    import paper1_d15_rule as rule
    import paper1_g06_joint_layout as g06
    import exp_f_common as fc
    import exp_f05_rival_tuning as f05
    folder = resolve(args.run)
    if (folder / "summary.json").exists() or (folder / "layout-calls.jsonl").exists():
        raise SystemExit(f"{folder} already holds a sample; never overwrite")
    folder.mkdir(parents=True, exist_ok=True)
    g06.STATE["log"] = folder / "layout-calls.jsonl"
    empty01, empty_model, prior = f05.common_setup()
    seeds_by_k = {k: fc.split_seeds(k, set_name="evaluation", limit=IDENTITY_SEEDS) for k in COUNTS}
    t = train_record(args.cell)
    net, encoder, _ = g06.load_tuned(t["kept"])
    guide, _ = ps.load_net(guide_of(args.cell))
    maps_sha = {}
    for k, seeds in seeds_by_k.items():
        maps, _ = rule.rule_layouts(k, seeds)
        maps_sha.update({f"count-{k}/{int(s):06d}": sha_map(m) for s, m in zip(seeds, maps)})
    pdl.layouts_for = rule.rule_layouts
    summary = g06.sample_layout(folder, net, guide, encoder, empty01, empty_model, prior, seeds_by_k, ps.BATCH, True)
    summary["direct"] = {"kept": t["kept"], "guide": str(guide_of(args.cell)), "map_sha256": maps_sha,
                         "layout_mismatches": g06.STATE["mismatches"], "calls": g06.STATE["calls"]}
    (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary["direct"].items() if k != "map_sha256"}), flush=True)


def cmd_identity(args):
    folder = resolve(args.run)
    target = folder / "identity.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    a, b = folder / "wrapper", folder / "direct"
    sa, sb = json.loads((a / "summary.json").read_text()), json.loads((b / "summary.json").read_text())
    rec = cell_checks(args.cell)
    same, names = [], []
    for k in COUNTS:
        for s in sorted(json.loads(SPLIT.read_text())["evaluation"][f"count-{k}"]["touching"])[:IDENTITY_SEEDS]:
            pa, pb = a / f"count-{k}" / f"{s:06d}.png", b / f"count-{k}" / f"{s:06d}.png"
            same.append(pa.is_file() and pb.is_file() and pa.read_bytes() == pb.read_bytes())
            names.append(f"count-{k}/{s:06d}")
    checks = {"pictures_byte_identical": all(same) and len(same) == IDENTITY_SEEDS * len(COUNTS),
              "wrapper_network_is_kept": sa["g06"]["network"] == rec["kept"] == sb["direct"]["kept"],
              "wrapper_guide": sa["g06"]["guide"] == rec["guide"] == sb["direct"]["guide"],
              "maps_equal": sa["d30"]["map_sha256"] == sb["direct"]["map_sha256"] and len(sb["direct"]["map_sha256"]) == len(same),
              "no_layout_row_mismatches": sa["g06"]["layout_rows"]["mismatches"] == 0 and sb["direct"]["layout_mismatches"] == 0,
              "settings": (sa.get("guidance"), sa.get("repair_step"), sa.get("hold")) == (sb.get("guidance"), sb.get("repair_step"),
                                                                                         sb.get("hold")) == (2.0, 10, 8)}
    out = {"rule": f"the cell's kept snapshot through this file's wrapper against a direct load_tuned call, {IDENTITY_SEEDS} seeds per "
                   "count, by file bytes; the maps by SHA-256", "cell": args.cell, "identical": sum(same), "pictures": len(same),
           "differing": [n for n, ok in zip(names, same) if not ok], "checks": checks, "pass": all(checks.values()), **rec}
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("cell", "identical", "pictures", "checks", "pass")}), flush=True)
    if not out["pass"]:
        raise SystemExit(f"IDENTITY FAILED ({args.cell}): " + ", ".join(n for n, v in checks.items() if not v))


# ---------------------------------------------------------------------------------------------------------------------------------------
# links and picks


def tries_template(side, cell, cases):
    return TRY_RUN / "links" / f"{side}-{cell}-{cases}" / "try-{j}"


def pick_run(side, cell, cases):
    if side == "d30":
        return PICK_626[cell] if cases == "626" else PICK_384[cell]
    if cases == "384":
        return PICK_384_D14[cell]
    return d14t.PICK_RUN[cell]


def side_tries(side, cell, cases):
    """The '{j}' tries folder a set's pick reads (D14's 626 tries are D14's own links)."""
    if side == "d14" and cases == "626":
        return d14t.TRIES[cell]
    return tries_template(side, cell, cases)


def cmd_pick(args):
    import paper1_d9_pick as d9
    side, cell, cases = args.side, args.cell, args.cases
    if side == "d14" and cases == "626":
        raise SystemExit("D14's pick on the 626 is D14's own (launch_d14.sh pick)")
    tmpl = tries_template(side, cell, cases)
    for k in COUNTS:
        for j in range(N_TRIES):
            src = try_dir(cases, cell, j, k, side) / f"count-{k}"
            if not (try_dir(cases, cell, j, k, side) / "summary.json").is_file():
                raise SystemExit(f"missing {try_dir(cases, cell, j, k, side)}/summary.json")
            link = Path(str(tmpl).format(j=j)) / f"count-{k}"
            if link.is_symlink() and link.resolve() == src.resolve():
                continue                                    # made by an earlier attempt of this same pick
            if link.exists() or link.is_symlink():
                raise SystemExit(f"{link} exists and points elsewhere; never overwrite")
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(src)
    out = pick_run(side, cell, cases)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; never overwrite")
    argv = ["--run", out.name, "--root", str(out.parent), "--tries-dir", str(tmpl), "--max-tries", str(N_TRIES), "--split", str(SPLIT),
            "--set", SET_NAME[cases], "--side", "touching", "--counts", "1,2,3", "--counter-checkpoint", str(COUNTER_OF[cell])]
    if LIMIT[cases]:
        argv += ["--limit", str(LIMIT[cases])]
    d9.main(["pick", *argv])


# ---------------------------------------------------------------------------------------------------------------------------------------
# layouts: D30's equal D14's per case


def cmd_layouts(args):
    import paper1_d15_rule as rule
    folder = resolve(args.run)
    target = folder / "layouts.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    if sha_file(Path(rule.__file__)) != RULE_SHA:
        raise SystemExit("paper1_d15_rule.py differs from D14's")
    out, bad = {"rule": "per cell, case set, count, try and case: D30's recorded rule centres equal the paired D14 try's; D30's "
                        "recorded map SHA-256 equals the rule's map recomputed here", "rows": {}}, []
    for cell in CELLS:
        for cases in CASE_SETS:
            n = 0
            for k in COUNTS:
                for j in range(N_TRIES):
                    a = json.loads((try_dir(cases, cell, j, k) / "summary.json").read_text())["d30"]
                    bp = (d14t.TRY_RUN / f"{cell}-try{j}-c{k}" if cases == "626" else try_dir(cases, cell, j, k, "d14")) / "summary.json"
                    b = json.loads(bp.read_text())["d14"]
                    seeds = [s + TRY_OFFSET * j for s in case_seeds(cases, k)]
                    keys = [f"count-{k}/{s:06d}" for s in seeds]
                    if b.get("layout_source") != "rule" or b.get("cell") != cell:
                        bad.append(f"{bp}: source {b.get('layout_source')}, cell {b.get('cell')}")
                    for key in keys:
                        if a["rule_centres"].get(key) is None or a["rule_centres"].get(key) != b["rule_centres"].get(key):
                            bad.append(f"{cell} {cases} {key}: centres differ")
                    maps, _ = rule.rule_layouts(k, seeds)
                    for key, m in zip(keys, maps):
                        if a["map_sha256"].get(key) != sha_map(m):
                            bad.append(f"{cell} {cases} {key}: map differs from the rule's")
                    n += len(keys)
            out["rows"][f"{cell}/{cases}"] = n
    out["differences"] = bad[:50]
    out["pass"] = not bad
    write_new(target, out)
    print(json.dumps({"rows": out["rows"], "differences": len(bad), "pass": out["pass"]}), flush=True)
    if bad:
        raise SystemExit(f"{len(bad)} layout differences, first {bad[:3]}")


# ---------------------------------------------------------------------------------------------------------------------------------------
# copying (D5b's measure) and M


def set_dir(name, cases):
    side, cell = SIDE_CELL[name]
    run = pick_run(side, cell, cases)
    return run / "both" / f"best-of-{N_TRIES}"


def try0_dir(name, cases):
    side, cell = SIDE_CELL[name]
    if side == "d14" and cases == "626":
        return d14t.TRY_RUN / f"{cell}-try0-c{{k}}" / "count-{k}"
    return try_dir(cases, cell, 0, "{k}", side) / "count-{k}"


def case_list(cases):
    return [(k, s) for k in COUNTS for s in case_seeds(cases, k)]


def load_pictures(paths):
    import torch
    return torch.stack([torch.from_numpy(np.asarray(Image.open(p).convert("RGB"))).permute(2, 0, 1).float() / 255.0
                        for p in paths]).flatten(1)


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
    for sub in sorted(set(SUBSET_OF.values())):
        tn = d5.subset_names(sub, proto, (pics, None, names))
        if sorted(tn) != sorted(d14t.subset_names(sub)):
            raise SystemExit(f"{sub}: the protocol's names differ from paper1-g04-subsets/{sub}.txt")
        train = (pics[[where[n] for n in tn]].float().flatten(1) + 1) / 2
        dv = (torch.cdist(vflat.double(), train.double()).min(1).values / math.sqrt(train.shape[1])).numpy()
        banks[sub] = (tn, train, dv)
    counter = pbs.LearnedCounter(FULL_COUNTER)
    empty01 = ps.load_mean_empty(pcr.MEAN_EMPTY)
    q = lambda v: {"min": round(float(v.min()), 5), "p10": round(float(np.percentile(v, 10)), 5),  # noqa: E731
                   "median": round(float(np.median(v)), 5)}

    def read(paths, sub):
        tn, train, dv = banks[sub]
        imgs = load_pictures(paths)
        d = torch.cdist(imgs.double(), train.double()) / math.sqrt(train.shape[1])
        dmin, arg = d.min(1)
        dmin = dmin.numpy()
        near = int((dmin < dv.min()).sum())
        return {"pictures": len(paths), "near_copies": near, "copying_share": round(near / len(paths), 4),
                "nearest_distance": q(dmin), "validation_300_reference": q(dv),
                "nearest_scenes": [tn[int(a)] for a in arg.tolist()]}

    def m_read(paths, cs):
        p = pcr.load_paths(paths)
        rc, bc = counter.counts(p.numpy())
        touch = ps.contact(p, empty01).tolist()
        right = [(r, b) == (k, k) for (k, _), r, b in zip(cs, rc, bc)]
        both = sum(a and bool(t) for a, t in zip(right, touch))
        return {"M": round(both / len(cs), 4), "both": both, "counts_right_learned": sum(right), "contact_pixel": int(sum(touch)),
                "cases": len(cs)}
    out = {"rule": "D5b's measure (the copying rule, 841306bb): each picture's root-mean-square pixel distance on the 0 to 1 scale over "
                   "64 x 64 x 3 to the nearest of the set's own training scenes (its subset), double precision; near-copy when below the "
                   "smallest such distance among the 300 validation scenes; copying share = near-copies / pictures. The registered share "
                   "is on the set's 384 picked pictures (best of 4); try 0 on the 384 and the 626 picked pictures are beside it, "
                   "deciding nothing. M: P1-ai's learned counter (k, k) and pixel contact, the protocol's metric, on the picked pictures",
           "copy_max": COPY_MAX, "sets": {}}
    for name in SETS:
        side, cell = SIDE_CELL[name]
        sub = SUBSET_OF[cell]
        rec = {"side": side, "cell": cell, "subset": sub, "training_scenes": len(banks[sub][0])}
        for cases in CASE_SETS:
            cs = case_list(cases)
            picked = [set_dir(name, cases) / f"count-{k}" / f"{s:06d}.png" for k, s in cs]
            r = read(picked, sub)
            rec[f"picked_{cases}"] = {kk: v for kk, v in r.items() if kk != "nearest_scenes"}
            rec[f"picked_{cases}"]["source"] = str(set_dir(name, cases))
            rec[f"M_{cases}"] = m_read(picked, cs)
            t0 = [Path(str(try0_dir(name, cases)).format(k=k)) / f"{s:06d}.png" for k, s in cs]
            rec[f"try0_{cases}"] = {kk: v for kk, v in read(t0, sub).items() if kk != "nearest_scenes"}
        rec["copying_share"] = rec["picked_384"]["copying_share"]
        rec["above_copy_max"] = rec["copying_share"] > COPY_MAX
        out["sets"][name] = rec
        print(json.dumps({name: {"copying_share_384": rec["copying_share"], "copying_share_626": rec["picked_626"]["copying_share"],
                                 "M_626": rec["M_626"]["M"]}}), flush=True)
    write_new(target, out)


# ---------------------------------------------------------------------------------------------------------------------------------------
# quality


def calls_of(name):
    side, cell = SIDE_CELL[name]
    per_try = {}
    for j in range(N_TRIES):
        paths = [(try_dir("626", cell, j, k) if side == "d30" else d14t.TRY_RUN / f"{cell}-try{j}-c{k}") / "summary.json" for k in COUNTS]
        ss = [json.loads(p.read_text()) for p in paths]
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
                   "mix), unchanged (D5's rule); picked pictures, best of 4", "kid_x1000": {}, "sources": {}}
    for cases in CASE_SETS:
        qm.CASE_SET.update({"set": SET_NAME[cases], "limit": LIMIT[cases]})
        qm._cache.clear()
        if len(qm.cases()) != int(cases):
            raise SystemExit(f"qi_measure's case set holds {len(qm.cases())}, not {cases}")
        out["kid_x1000"][cases] = {}
        for name in SETS:
            key = f"d30q_{cases}_{name}"
            qm.TUNING_SETS[key] = str(set_dir(name, cases).relative_to(ROOT)) + "/count-{k}"
            out["sources"][f"{name}/{cases}"] = str(set_dir(name, cases))
            out["kid_x1000"][cases][name] = qm.kid_pair(key, "real")
            print(json.dumps({cases: {name: out["kid_x1000"][cases][name]}}), flush=True)
    out["network_calls_per_picture"] = {name: calls_of(name) for name in SETS}
    out["device"] = str(qm.ps.DEV)
    qm.fc.write_json(target, out)


# ---------------------------------------------------------------------------------------------------------------------------------------
# items, build, lists, recheck


def picks_of(name):
    side, cell = SIDE_CELL[name]
    return {(p["count"], p["seed"]): p for p in json.loads((pick_run(side, cell, "626") / "picks.json").read_text())}


def try_path(name, k, s, j):
    side, cell = SIDE_CELL[name]
    return Path(str(side_tries(side, cell, "626")).format(j=j)) / f"count-{k}" / f"{s + TRY_OFFSET * j:06d}.png"


def pick_checks(cs):
    problems = []
    for name in SETS:
        side, cell = SIDE_CELL[name]
        summary = json.loads((pick_run(side, cell, "626") / "summary.json").read_text())
        if (summary.get("cases") != 626 or summary.get("max_tries") != N_TRIES
                or summary.get("tries_dir") != str(side_tries(side, cell, "626"))
                or summary.get("counter_checkpoint") != str(COUNTER_OF[cell])):
            problems.append(f"{name} pick summary: cases {summary.get('cases')}, max_tries {summary.get('max_tries')}, tries_dir "
                            f"{summary.get('tries_dir')}, counter {summary.get('counter_checkpoint')}")
    for cell in CELLS:
        ident = json.loads((TRY_RUN / "identity" / cell / "identity.json").read_text())
        if not ident.get("pass"):
            problems.append(f"identity {cell} did not pass")
        for k in COUNTS:
            for j in range(N_TRIES):
                s = json.loads((try_dir("626", cell, j, k) / "summary.json").read_text())
                g, d = s.get("g06", {}), s.get("d30", {})
                got = {"arm": g.get("arm"), "network": g.get("network"), "guide": g.get("guide"), "layout": g.get("layout"),
                       "mismatches": (g.get("layout_rows") or {}).get("mismatches"), "cell": d.get("cell"),
                       **{kk: s.get(kk) for kk in ("guidance", "repair_step", "hold")}}
                want = {"arm": "given", "network": str(kept_of(cell)), "guide": str(guide_of(cell)), "layout": "given", "mismatches": 0,
                        "cell": cell, "guidance": 2.0, "repair_step": 10, "hold": 8}
                if got != want:
                    problems.append(f"{cell}-try{j}-c{k}: {got}")
                link = Path(str(tries_template("d30", cell, "626")).format(j=j)) / f"count-{k}"
                if link.resolve() != (try_dir("626", cell, j, k) / f"count-{k}").resolve():
                    problems.append(f"{link} does not resolve to {cell}-try{j}-c{k}")
                b = json.loads((d14t.TRY_RUN / f"{cell}-try{j}-c{k}" / "summary.json").read_text())
                db = b.get("d14") or {}
                if (db.get("cell"), db.get("layout_source"), db.get("identity"), b.get("checkpoint"), b.get("rule_counter_checkpoint"),
                        (b.get("d13", {}).get("layout_rows") or {}).get("mismatches")) != (
                        cell, "rule", False, str(d14t.CHECKPOINT_OF[cell]), str(COUNTER_OF[cell]), 0):
                    problems.append(f"D14 {cell}-try{j}-c{k}: {db.get('cell')} {db.get('layout_source')} {b.get('checkpoint')}")
    lay = json.loads(LAYOUTS_FILE.read_text()) if LAYOUTS_FILE.is_file() else {}
    if not lay.get("pass"):
        problems.append(f"{LAYOUTS_FILE}: the layouts check has not passed")
    if problems:
        raise SystemExit("; ".join(problems[:10]))
    picks = {x: picks_of(x) for x in SETS}
    if any(sorted(v) != sorted(cs) for v in picks.values()):
        raise SystemExit("picks.json cover differs from the split")
    out, bad = {}, []
    for k, s in cs:
        entry = {}
        for x in SETS:
            p = picks[x][(k, s)]
            j = p["try_by_n_both"][str(N_TRIES)]
            ok = [tuple(p["learned"][i]) == (k, k) for i in range(N_TRIES)]
            first_ok = next((i for i in range(N_TRIES) if ok[i]), 0)
            rl = next((i for i in range(N_TRIES) if ok[i] and p["pixel_contact"][i]), first_ok)
            if rl != j:
                bad.append(f"{x} count {k} seed {s}: picked try {j}, rule {rl}")
            path = set_dir(x, "626") / f"count-{k}" / f"{s:06d}.png"
            tp = try_path(x, k, s, j)
            if path.read_bytes() != tp.read_bytes():
                bad.append(f"{x} count {k} seed {s}: the picked picture differs from try {j}")
            entry[x] = {"try": j, "path": str(path), "try_path": str(tp), "try_seed": s + TRY_OFFSET * j}
        groups = {}
        for x in SETS:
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
        for x in SETS:
            if sorted(p.name for p in (set_dir(x, "626") / f"count-{k}").glob("*.png")) != want:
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
               "cases_with_a_shared_picture": sum(len(p["groups"]) < len(SETS) for p in picks.values()),
               "picked_try_histogram": {x: {str(j): sum(p[x]["try"] == j for p in picks.values()) for j in range(N_TRIES)} for x in SETS},
               "missing_files": len(missing), "layouts_check": str(LAYOUTS_FILE),
               "sources": {x: str(set_dir(x, "626")) for x in SETS}}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        raise SystemExit(1)


def earlier_seeds(folder):
    """Every shuffle seed an earlier sheet's key.json records (top level and one folder down)."""
    seeds = {}
    for kp in list(ROOT.glob("*/key.json")) + list(ROOT.glob("*/*/key.json")):
        if kp.parent == folder:
            continue
        try:
            d = json.loads(kp.read_text())
        except ValueError:
            continue
        if isinstance(d, dict) and isinstance(d.get("shuffle_seed"), int):
            seeds[str(kp)] = d["shuffle_seed"]
    return seeds


def cmd_build(args):
    folder = resolve(args.run)
    sheet, key_path = folder / sh.SHEET_DIR, folder / "key.json"
    if key_path.exists() or (sheet.exists() and any(sheet.iterdir())):
        raise SystemExit(f"{folder} already holds a sheet; never overwrite")
    used = {p: s for p, s in earlier_seeds(folder).items() if s in SEEDS_RESERVED}
    if used:
        raise SystemExit(f"an earlier key.json used a seed in 1550 to 1554: {used}")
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
    key_path.write_text(json.dumps({"rule": "D30: P1-da's brief (P1-cy contact rule and P1-cx count rules); eight sets (four D14 sets "
                                            "and their rivals); a shared picture's call counts for each set it stands for",
                                    "scale": SCALE, "shuffle_seed": SHUFFLE_SEED, "key": key}, indent=1) + "\n")
    print(json.dumps({"pictures": len(key), "sheet": str(sheet), "key": str(key_path), "names_checked_against_earlier_sheets": True,
                      "earlier_key_files_scanned": len(earlier_seeds(folder))}), flush=True)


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
                     "control": f"{cy.CONTROL_SEED} (P1-cy's draw, reused)", "list": LIST_SEED, "draws_nothing": 1553},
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


def pair_outcome(ours, rival, mc, mn):
    """The design's lines for one pair, in order. ours, rival: {'counts_right', 'contact'}; mc, mn: McNemar on contact and counts,
    a = the D14 set."""
    dc, dt = ours["counts_right"] - rival["counts_right"], ours["contact"] - rival["contact"]
    lead_p = [p for d, p in ((dc, mn["p_a_better"]), (dt, mc["p_a_better"])) if d > LEAD]
    checks = {"counts_difference": dc, "contact_difference": dt, "p_counts_d14_better": mn["p_a_better"],
              "p_contact_d14_better": mc["p_a_better"], "p_counts_rival_better": mn["p_b_better"],
              "p_contact_rival_better": mc["p_b_better"]}
    if (dc > LEAD or dt > LEAD) and dc >= -BEHIND and dt >= -BEHIND and any(p < P_MAX for p in lead_p):
        return "supports the correction at this N", (f"counts {dc:+d}, contact {dt:+d}: ahead by more than {LEAD} on one, neither more "
                                                     f"than {BEHIND} behind, p below {P_MAX} on the lead"), checks
    if -dc > LEAD or -dt > LEAD:
        return "against", f"counts {dc:+d}, contact {dt:+d}: the rival ahead by more than {LEAD}", checks
    return "inconclusive", f"counts {dc:+d}, contact {dt:+d}", checks


def copying_notes(word, ours_copy, rival_copy, rival_kid_384):
    """The copying rule (841306bb), applied after the registered verdict."""
    notes = []
    if rival_copy > COPY_MAX and word == "against":
        notes.append(f"the rival wins by copying (copying share {rival_copy} above {COPY_MAX})")
    if ours_copy > COPY_MAX and word == "supports the correction at this N":
        notes.append(f"the correction wins by copying (copying share {ours_copy} above {COPY_MAX})")
    if ours_copy > COPY_MAX:
        notes.append(f"the correction's set copies above {COPY_MAX} ({ours_copy}); its result is not used for the data claim")
    if rival_copy > COPY_MAX:
        notes.append(f"the rival copies above {COPY_MAX} ({rival_copy}); this pair cannot carry the data claim")
    kept_early = word == "supports the correction at this N" and rival_kid_384 > KEPT_BEFORE_DRAW_KID
    if kept_early:
        notes.append(f"kept before it could draw: the rival's KID x 1000 on the 384 is {rival_kid_384}, above {KEPT_BEFORE_DRAW_KID}; "
                     "its loss is not counted as a win for the correction")
    return {"notes": notes, "carries_data_claim": ours_copy <= COPY_MAX and rival_copy <= COPY_MAX,
            "kept_before_it_could_draw": kept_early,
            "counts_as_win_for_correction": word == "supports the correction at this N" and not kept_early and ours_copy <= COPY_MAX
            and rival_copy <= COPY_MAX}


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
    if any(quality["sources"][f"{s}/{c}"] != str(set_dir(s, c)) for s in SETS for c in CASE_SETS):
        raise SystemExit(f"{QUALITY_FILE} was read on other pictures")
    if any(copying["sets"][s]["picked_626"]["source"] != str(set_dir(s, "626")) for s in SETS):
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
    ent = {s: {(e["count"], e["seed"]): e for e in key if s in e["sets"]} for s in SETS}
    if any(sorted(v) != sorted(cs) for v in ent.values()) or len(cs) != 626:
        raise SystemExit("a set does not cover the 626 cases")
    yes = lambda c, f: c[f] == "yes"  # noqa: E731
    out = {"sheet": str(folder), "cases": len(cs),
           "call_rule": "list reviewer's call; contact = touching yes; counts right = (red_count, blue_count) == (k, k); a shared picture "
                        "counts for each set; overlap calls for agreement and control accuracy only", "sets": {}}
    vec = {}
    for s in SETS:
        c = [calls[ent[s][k]["picture"]] for k in cs]
        kinds = [cx.kind(x, k[0], eb.to_int) for x, k in zip(c, cs)]
        vec[s] = {"contact": [yes(x, "touching") for x in c], "counts": [x == "right" for x in kinds]}
        out["sets"][s] = {"side": SIDE_CELL[s][0], "cell": SIDE_CELL[s][1], "contact": sum(vec[s]["contact"]),
                          "contact_by_count": [sum(t for t, k in zip(vec[s]["contact"], cs) if k[0] == n) for n in COUNTS],
                          "blended": sum(yes(x, "blended") for x in c), "counts_right": kinds.count("right"),
                          "counts_right_by_count": [sum(x == "right" for x, k in zip(kinds, cs) if k[0] == n) for n in COUNTS],
                          "too_many": kinds.count("too many"), "too_few": kinds.count("too few"),
                          "wrong_split": kinds.count("wrong split"),
                          "counts_right_and_contact": sum(a and b for a, b in zip(vec[s]["counts"], vec[s]["contact"]))}
    pairs = {}
    for cell in CELLS:
        a, b = D14_SET[cell], D30_SET[cell]
        mc, mn = fc.mcnemar(vec[a]["contact"], vec[b]["contact"]), fc.mcnemar(vec[a]["counts"], vec[b]["counts"])
        word, why, checks = pair_outcome(out["sets"][a], out["sets"][b], mc, mn)
        ca, cb = copying["sets"][a]["copying_share"], copying["sets"][b]["copying_share"]
        kid_b = quality["kid_x1000"]["384"][b]["kid_x1000"]
        pairs[cell] = {"correction": a, "rival": b, "scenes": SUBSET_OF[cell], "augmentation": AUGMENT_OF[cell],
                       "comparison": "clean: the pair differs in the model only (same subset, augmentation, layouts, tries, pick and counter)",
                       "word": word, "why": why, "checks": checks,
                       "mcnemar": {"counts_right": mn, "contact": mc},
                       "beside_the_verdict": {
                           s: {"counts_right": out["sets"][s]["counts_right"], "contact": out["sets"][s]["contact"],
                               "copying_share_384": copying["sets"][s]["copying_share"],
                               "near_copies_384": copying["sets"][s]["picked_384"]["near_copies"],
                               "M_626": copying["sets"][s]["M_626"]["M"], "M_384": copying["sets"][s]["M_384"]["M"],
                               "kid_x1000_384": quality["kid_x1000"]["384"][s]["kid_x1000"],
                               "kid_x1000_626": quality["kid_x1000"]["626"][s]["kid_x1000"]} for s in (a, b)},
                       "copying_rule": copying_notes(word, ca, cb, kid_b)}
    out["outcome"] = {"per_pair": pairs,
                      "bar": {"pair": f"supports the correction at this N: ahead by more than {LEAD} on counts right or contact, neither more "
                                      f"than {BEHIND} behind, exact one-sided McNemar p below {P_MAX} on a measure where it leads by more "
                                      f"than {LEAD}; against: the rival ahead by more than {LEAD} on either; inconclusive otherwise (in "
                                      "that order)",
                              "copying": f"copying share (D5b's measure, the 384 picked pictures) above {COPY_MAX}: cannot carry the data "
                                         f"claim; a rival that loses with KID x 1000 on the 384 above {KEPT_BEFORE_DRAW_KID} is 'kept "
                                         "before it could draw' and its loss is not a win for the correction",
                              "source": "artifacts/notes/paper-1-investigation/review-experiment-designs.md, D30 (49d764f1) and the "
                                        "copying rule (841306bb)"},
                      "prediction_deciding_nothing": PREDICTION}
    out["kid_x1000_deciding_nothing"] = quality["kid_x1000"]
    out["full_data_joint_kid_384_on_record"] = {"value": FULL_JOINT_KID_384, "source": str(ROOT / "paper1-d5-read" / "d5-read.json")}
    out["copying_deciding_nothing"] = {s: {k: v for k, v in copying["sets"][s].items()} for s in SETS}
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
    for s in SETS:
        p = ps.contact(pcr.load_paths([ent[s][k]["path"] for k in cs]), empty).numpy().astype(bool)
        b = np.asarray(vec[s]["contact"], bool)
        pix[s] = {"pixel_contact": int(p.sum()), "pixel_yes_blind_yes": int((p & b).sum()), "pixel_yes_blind_no": int((p & ~b).sum()),
                  "pixel_no_blind_yes": int((~p & b).sum())}
    out["pixel_rule_for_reference_deciding_nothing"] = pix
    out["on_record"] = {"picks": {s: str(pick_run(SIDE_CELL[s][0], SIDE_CELL[s][1], "626") / "summary.json") for s in SETS},
                        "quality": str(QUALITY_FILE), "copying": str(COPY_FILE), "layouts": str(LAYOUTS_FILE)}
    fc.write_json(out_path, out)
    print(json.dumps({k: out[k] for k in ("sets", "outcome")}, indent=1), flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "sample":
        return cmd_sample(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for stage in ("check-cell", "direct", "identity"):
        p = sub.add_parser(stage)
        p.add_argument("--run", required=True)
        p.add_argument("--cell", required=True, choices=CELLS)
    p = sub.add_parser("pick")
    p.add_argument("--run", required=True, help="the links folder (paper1-d30-tries-sets/links/...); the pick writes to its own folder")
    p.add_argument("--cell", required=True, choices=CELLS)
    p.add_argument("--side", required=True, choices=("d30", "d14"))
    p.add_argument("--cases", required=True, choices=CASE_SETS)
    for stage in ("layouts", "copying", "quality", "items", "build", "lists", "recheck", "read"):
        sub.add_parser(stage).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"check-cell": cmd_check_cell, "direct": cmd_direct, "identity": cmd_identity, "pick": cmd_pick, "layouts": cmd_layouts,
     "copying": cmd_copying, "quality": cmd_quality, "items": cmd_items, "build": cmd_build, "lists": cmd_lists,
     "recheck": cmd_recheck, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
