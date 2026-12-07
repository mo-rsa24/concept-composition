#!/usr/bin/env python3
"""Paper 1, D14: the best version trained on 500 and 1,000 joint scenes, with and without augmentation: sampling, the reads, the blind
sheet and its reader (artifacts/notes/paper-1-investigation/review-experiment-designs.md, sections "D14: ..." (commit 60d34085) and
"D14's counter fixed before any build" (commit 39156939)). Nothing here changes the design; this file is committed before any D14 try
is drawn and before any reviewer exists. The networks and counters are paper1_d14.py's.

What is sampled (launch_d14.sh identity, sample). D13's pipeline unchanged (paper1_d13_layout_best.py --arm d13, commit a580cf96:
P1-ct's repair at step 14 and removal with look-ahead at step 18, late weight 0, autoguidance placement a at weight 1.5 on steps 23 to
31, four tries from case seed + 1,000,000 j, batches of 128 per count, the per-call layout-row check), with three things set per cell
for this process only:
  the network   paper1-d14-layout-<cell>/interaction-final-sampling.pt (D14's layout fine-tune, aug_in removed: at sampling its three
                numbers are 0) in place of D11's
  the counter   the cell's subset's counter (paper1-d14-checks/counter-n500 or counter-n1000, counter.pt) through the sampler's
                --counter-checkpoint, so the step-14 repair and the step-18 removal read it; the pick reads the same counter
  the layouts   by the source in paper1-d14-tries-626/layout-source.json, written once by `source` from D15's blind read
                (paper1-d15-blind-626/blind-read.json): 'rule' if D15's outcome is pass (paper1_d15_rule.rule_layouts, D15's rule
                unchanged), otherwise 'subset': D11's layouts_for rule (a scene of count k by a fixed shuffle seeded 11 + k, scene
                number seed mod the pool) with its pool restricted to the cell's subset's scenes of count k
The autoguidance's weaker models (single-colour and empty renders) and every other part are D13's.
Into paper1-d14-tries-626:
  identity-c<k>       the wrapper with D13's own inputs (D11's network, P1-ai's counter, layouts_for unchanged) on the first 128 cases of
                      count k; `identity` checks the first 32 byte for byte against D13's try 0 (paper1-d13-tries-626/d13-try0-c<k>),
                      all 128 reported. Exits 1 on a failure, so no D14 try is drawn after a failed identity.
  <cell>-try<j>-c<k>  D14: try 0 from the case seeds, tries 1 to 3 from seeds s + 1,000,000 j in seed order, as D13's.
  tries/<cell>/try-<j>/count-<k>  links (launch_d14.sh pick).
The pick: paper1_d9_pick.py pick, unchanged, over the four tries with the cell's counter, into paper1-d14-pick-<cell>.

The five sets on the sheet (the 626 evaluation touching cases, the same pick rule over four tries, the same sampler):
  thousand_scenes_plain_four_tries        cell n1000       paper1-d14-pick-n1000/both/best-of-4
  thousand_scenes_augmented_four_tries    cell n1000-aug   paper1-d14-pick-n1000-aug/both/best-of-4
  five_hundred_scenes_plain_four_tries    cell n500        paper1-d14-pick-n500/both/best-of-4
  five_hundred_scenes_augmented_four_tries cell n500-aug   paper1-d14-pick-n500-aug/both/best-of-4
  full_data_reference_four_tries          the full-data reference: D15 (paper1-d15-pick/both/best-of-4) when the source is rule, D13
                                          (paper1-d13-pick/both/best-of-4) when the source is subset (the design: "if D15 passed and D13
                                          used training layouts, the comparison against D13 is mixed and D15 is the full-data reference")
A case where two or more sets' picked pictures are byte-identical shows once, as row same_picture_two_or_more_sets, its call counting
for each set it stands for.

copying --run paper1-d14-copying (CPU, deciding nothing; the design's "also read"): for each D14 set's 626 picked pictures, the
root-mean-square pixel distance (0 to 1 scale over 64 x 64 x 3, D11's read) to its nearest training scene in the cell's subset; D11's
given-is-nearest read against the subset scene whose layout is nearest to the layout the picked try was given (the given scene itself
under source subset); the same reads for the reference against the 6,546. With each correction's and fine-tune's best and final
validation losses on the 300 (stage 1's train.json, stage 2's), and the counters' agreement on the 300 (counter-check.json).
quality --run paper1-d14-quality (GPU, deciding nothing): KID x 1000 against the 728 held-out joint renders and the side reads for the
five sets, investigation/qi_measure.py unchanged, as paper1_d15_tries.py quality; network calls per picture from every try's summary.
items, build, lists, recheck: D13's sheet with five sets (P1-da's brief word for word, P1-cy's strict contact rule, 8x nearest neighbour,
P1-dd's 60 controls, fresh letter-only names SHUFFLE_SEED 1430 with assignment random.Random(1431) checked against every earlier sheet's
key.json, N_LISTS = 23 lists of 138 or 139 (3,190 pictures: 626 x 5 + 60, fewer if shared, D13's list size), overlap lists o1 and o2
(OVERLAP_SEED 1432), dealt from LIST_SEED 1434: 25 reviewer lists. 1433 draws nothing. The leak check searches sheet/ and calls/ for row
and set names, cell names, source paths and folder names, file names, case, try and scene numbers; any hit exits 1.

read --run paper1-d14-blind-626 (the bar, fixed here before any call; every set called on this one sheet):
  call         each picture's call is its own list's reviewer's; overlap calls only for agreement and control accuracy; a malformed
               or missing call stops the read. contact = touching yes (the strict rule); counts right = (red, blue) == (k, k).
  per set      target met: counts right >= TARGET_COUNTS (607) and contact >= TARGET_CONTACT (605); near: both >= NEAR_BOTH (600);
               short: either below 600. Checked in that order.
  augmentation at each size (augmented set minus plain set, same size): helps: counts or contact up by at least AUG_UP (10) and
               neither down by more than AUG_DOWN (5); null: both within AUG_NULL (5); anything else a trade. In that order.
  deciding nothing: each set against the full-data reference (marked clean when only the data differs: source subset with D13, or
  source rule with D15; the D14 augmented sets also differ by augmentation and are marked mixed), exact McNemar on counts and on
  contact for each pair; too many, too few, wrong split; per count; KID; copying and memorisation reads; counters' agreement; network
  calls; controls overall and per list (below 0.85 flagged); overlap agreement; the pixel contact rule against the calls; the
  prediction; and the joint data each set's networks saw (the design: any joint scenes among them are counted in the claim's data).

  bash launch_d14.sh source | identity | sample | pick | copying | quality | sheet
  python paper1_d14_tries.py read --run paper1-d14-blind-626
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
import paper1_d10_tries as d10  # noqa: E402
import paper1_d13_tries as d13  # noqa: E402
import paper1_sheets as sh  # noqa: E402

ROOT = sh.PAPER1_ROOT
CODE = "D14"
TRY_RUN = ROOT / "paper1-d14-tries-626"
SOURCE_FILE = TRY_RUN / "layout-source.json"
CELLS = ("n1000", "n1000-aug", "n500", "n500-aug")
SUBSET_OF = {"n1000": "d0-n1000", "n1000-aug": "d0-n1000", "n500": "d0-n500", "n500-aug": "d0-n500"}
AUGMENT_OF = {"n1000": False, "n1000-aug": True, "n500": False, "n500-aug": True}
CHECKPOINT_OF = {c: ROOT / f"paper1-d14-layout-{c}" / "interaction-final-sampling.pt" for c in CELLS}
STAGE1_OF = {"n1000": ROOT / "paper1-d14-corr-n1000", "n1000-aug": ROOT / "paper1-d14-corr-n1000-aug",
             "n500": ROOT / "paper1-d5-corr-n500", "n500-aug": ROOT / "paper1-d14-corr-n500-aug"}
COUNTER_RUN = {"d0-n500": ROOT / "paper1-d14-checks" / "counter-n500", "d0-n1000": ROOT / "paper1-d14-checks" / "counter-n1000"}
COUNTER_OF = {c: COUNTER_RUN[SUBSET_OF[c]] / "counter.pt" for c in CELLS}
FULL_COUNTER = ROOT / "paper1-p1ai-counter" / "counter.pt"
SUBSETS = ROOT / "paper1-g04-subsets"
TRIES = {c: TRY_RUN / "tries" / c / "try-{j}" for c in CELLS}
PICK_RUN = {c: ROOT / f"paper1-d14-pick-{c}" for c in CELLS}
QUALITY_RUN = ROOT / "paper1-d14-quality"
QUALITY_FILE = QUALITY_RUN / "d14-quality.json"
COPY_RUN = ROOT / "paper1-d14-copying"
COPY_FILE = COPY_RUN / "distances.json"
D15_READ = ROOT / "paper1-d15-blind-626" / "blind-read.json"
D15_TRY_RUN = ROOT / "paper1-d15-tries-626"
D15_PICK = ROOT / "paper1-d15-pick"
D13_TRY_RUN = d13.TRY_RUN
D11_CHECKPOINT = d13.CHECKPOINTS["d13"]
D12_SETTINGS = d13.D12_SETTINGS
P1DD = d13.P1DD
N_TRIES = 4
TRY_OFFSET = 1_000_000
IDENTITY_CASES = 128
IDENTITY_REGISTERED = 32
SET_OF = {"n1000": "thousand_scenes_plain_four_tries", "n1000-aug": "thousand_scenes_augmented_four_tries",
          "n500": "five_hundred_scenes_plain_four_tries", "n500-aug": "five_hundred_scenes_augmented_four_tries"}
CELL_OF = {v: k for k, v in SET_OF.items()}
REF_SET = "full_data_reference_four_tries"
SHARED_ROW, CTL = "same_picture_two_or_more_sets", cy.CTL
SETS = tuple(SET_OF[c] for c in CELLS) + (REF_SET,)
ROWS = SETS + (SHARED_ROW,)
COUNTS = cx.COUNTS
SCALE = da.SCALE
SHUFFLE_SEED, OVERLAP_SEED, LIST_SEED = 1430, 1432, 1434
N_LISTS = 23                    # about 3,190 pictures (626 x 5 + 60), 138 or 139 per list (D13's size); with o1 and o2, 25 lists
OVERLAP_PERCENT = da.OVERLAP_PERCENT
NUMBERS = da.NUMBERS
YESNO = da.YESNO
FIELDS = NUMBERS + YESNO
CONTROL_FLAG = da.CONTROL_FLAG  # 0.85
# the bar (review-experiment-designs.md, D14, blind round), fixed before any call
TARGET_COUNTS = 607             # target met: counts right at least 607 ...
TARGET_CONTACT = 605            # ... and contact at least 605
NEAR_BOTH = 600                 # near: both at least 600; short: either below 600
AUG_UP = 10                     # augmentation helps: counts or contact up by at least 10 ...
AUG_DOWN = 5                    # ... neither down by more than 5
AUG_NULL = 5                    # null: both within 5; anything else a trade
SIZES = {"1,000 scenes": ("n1000", "n1000-aug"), "500 scenes": ("n500", "n500-aug")}
PREDICTION = ("1,000 without augmentation: counts 590 to 605, contact 595 to 610 (near). 1,000 with: plus 5 to 10. 500 without: counts "
              "570 to 595, contact 580 to 605. 500 with: plus 10 to 20. Augmentation helps more at 500. The target is met at 1,000 with "
              "augmentation with a 0.35 chance. A surprise would be 500 without augmentation within 10 of D13, which would mean data is "
              "not what limits the method; or augmentation helping nothing at 500, which would mean the gap is not memorising and the "
              "sampler side has to carry it")
ON_RECORD = {"d13_blind_on_its_own_sheet": {"counts_right": 617, "contact_strict": 615,
                                            "source": str(ROOT / "paper1-d13-blind-626" / "blind-read.json")},
             "full_counter_per_colour_heldout_renders": 0.9988}
SOURCE_NAMES = tuple(dict.fromkeys(
    d13.SOURCE_NAMES
    + ("paper1-d14-tries-626", "paper1-d15-tries-626", "paper1-d15-pick", "paper1-d14-quality", "paper1-d14-copying",
       "paper1-d14-checks", "paper1-d13-tries-626", "paper1-d13-pick", "paper1-d5-corr-n500", "d13", "d15", "d5",  # "d14" left out: the brief names its own sheet folder paper1-d14-blind-626, as D15 left out "d15"
      
       "full_data", "thousand_scenes", "five_hundred_scenes", "n1000", "n500", "d0-n500", "d0-n1000", "rule_layout", "aug")
    + tuple(f"paper1-d14-{w}-{c}" for w in ("pick", "layout", "corr") for c in CELLS)
    + tuple(f"identity-c{k}" for k in COUNTS)
    + tuple(f"{c}-try{j}-c{k}" for c in CELLS for j in range(N_TRIES) for k in COUNTS)))
BRIEF = da.BRIEF
resolve = cy.resolve


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def layout_source():
    if not SOURCE_FILE.is_file():
        raise SystemExit(f"{SOURCE_FILE} is missing: run `source` after D15's blind read")
    return json.loads(SOURCE_FILE.read_text())


def ref_paths():
    """The reference's pick folder, tries folder and try summary run name pattern, by the layout source."""
    src = layout_source()["source"]
    if src == "rule":
        return D15_PICK, D15_TRY_RUN / "tries" / "try-{j}", lambda j, k: D15_TRY_RUN / f"rule-try{j}-c{k}" / "summary.json", "D15"
    return d13.PICK_RUN["d13"], d13.TRIES["d13"], lambda j, k: D13_TRY_RUN / f"d13-try{j}-c{k}" / "summary.json", "D13"


def source_pick(s):
    return ref_paths()[0] if s == REF_SET else PICK_RUN[CELL_OF[s]]


def source_dir(s):
    return source_pick(s) / "both" / "best-of-4"


def source_tries(s):
    return ref_paths()[1] if s == REF_SET else TRIES[CELL_OF[s]]


def try_summary(s, j, k):
    return ref_paths()[2](j, k) if s == REF_SET else TRY_RUN / f"{CELL_OF[s]}-try{j}-c{k}" / "summary.json"


def try_path(tries, k, s, j):
    return Path(str(tries).format(j=j)) / f"count-{k}" / f"{s + TRY_OFFSET * j:06d}.png"


def picks_of(s):
    return {(p["count"], p["seed"]): p for p in json.loads((source_pick(s) / "picks.json").read_text())}


def read_csv(path):
    with open(path, newline="") as f:
        return [{"picture": (r.get("picture") or "").strip(), **{k: sh.normalise(r.get(k)) for k in FIELDS}} for r in csv.DictReader(f)]


def well_formed(r):
    return all(r[k] in ("yes", "no") for k in YESNO) and all(re.fullmatch(r"\d+", r[k] or "") for k in NUMBERS)


def subset_names(subset):
    return [ln for ln in (SUBSETS / f"{subset}.txt").read_text().splitlines() if ln]


_MAPS = {}


def subset_layouts_for(subset):
    """D11's layouts_for rule (paper1_d11_layout.layouts_for) with its pool restricted to the subset's scenes of count k."""
    import torch
    import paper1_interaction as pi
    import paper1_d11_layout as pdl
    keep = set(subset_names(subset))

    def layouts(k, seeds):
        if "saved" not in _MAPS:
            _MAPS["saved"] = torch.load(pi.CENTRE_MAPS)
        saved = _MAPS["saved"]
        mine = [i for i, n in enumerate(saved["names"]) if n.startswith(f"count-{k}/") and n in keep]
        if not mine:
            raise SystemExit(f"no scenes of count {k} in {subset}")
        order = torch.randperm(len(mine), generator=torch.Generator().manual_seed(pdl.LAYOUT_SHUFFLE_SEED + k)).tolist()
        chosen = [mine[order[int(s) % len(mine)]] for s in seeds]
        return saved["maps"][chosen].float(), [saved["names"][i] for i in chosen]
    return layouts


# ---------------------------------------------------------------------------------------------------------------------------------------
# source, sample, identity


def cmd_source(args):
    if SOURCE_FILE.exists():
        raise SystemExit(f"{SOURCE_FILE} exists; never overwrite")
    if not D15_READ.is_file():
        raise SystemExit(f"{D15_READ} is missing: D15's blind read has not been made")
    word = json.loads(D15_READ.read_text())["outcome"]["word"]
    src = "rule" if word == "pass" else "subset"
    out = {"d15_read": str(D15_READ), "d15_read_sha256": sha_file(D15_READ), "d15_outcome": word, "source": src,
           "reference": "D15 (paper1-d15-pick)" if src == "rule" else "D13 (paper1-d13-pick)",
           "rule": "the design: layouts are the rule's if D15 passed, otherwise drawn from the same subset by layouts_for; D15 is the "
                   "full-data reference when it passed, D13 otherwise"}
    SOURCE_FILE.parent.mkdir(parents=True, exist_ok=True)
    SOURCE_FILE.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out), flush=True)


def cmd_sample(argv):
    usage = "usage: paper1_d14_tries.py sample {--cell <cell> | --identity} <paper1_d13_layout_best.py sample flags>"
    if not argv or argv[0] not in ("--cell", "--identity"):
        raise SystemExit(usage)
    identity = argv[0] == "--identity"
    cell, rest = (None, argv[1:]) if identity else (argv[1], argv[2:])
    if cell is not None and cell not in CELLS:
        raise SystemExit(usage)
    if "--counter-checkpoint" in rest:
        raise SystemExit("D14: the cell sets the counter")
    import paper1_d11_layout as pdl
    import paper1_d13_layout_best as pdlb
    drawn, names = {}, {}
    if identity:
        counter, src = FULL_COUNTER, "training (layouts_for, unchanged)"
        original = pdl.layouts_for

        def layouts(k, seeds):
            maps, nm = original(k, seeds)
            names.update({f"count-{k}/{int(s):06d}": n for s, n in zip(seeds, nm)})
            return maps, nm
        pdl.layouts_for = layouts
    else:
        ckpt = CHECKPOINT_OF[cell]
        if not ckpt.is_file():
            raise SystemExit(f"no sampling checkpoint at {ckpt}")
        pdlb.CHECKPOINTS["d13"] = ckpt
        counter, src = COUNTER_OF[cell], layout_source()["source"]
        if src == "rule":
            import paper1_d15_rule as rule

            def layouts(k, seeds):
                drawn.update(rule.rule_record(k, seeds))
                return rule.rule_layouts(k, seeds)
        else:
            inner = subset_layouts_for(SUBSET_OF[cell])

            def layouts(k, seeds):
                maps, nm = inner(k, seeds)
                names.update({f"count-{k}/{int(s):06d}": n for s, n in zip(seeds, nm)})
                return maps, nm
        pdl.layouts_for = layouts
    pdlb.main(["--arm", "d13", "sample", *rest, "--counter-checkpoint", str(counter)])
    run = rest[rest.index("--run") + 1]
    root = Path(rest[rest.index("--root") + 1]) if "--root" in rest else ROOT
    path = root / run / "summary.json"
    s = json.loads(path.read_text())
    if s.get("rule_counter_checkpoint") != str(counter):
        raise SystemExit(f"D14: the sampler read the counter {s.get('rule_counter_checkpoint')}, not {counter}")
    recorded = s["d13"]["layout_scenes"]
    if src == "rule":
        if sorted(recorded) != sorted(drawn) or any(not v.startswith("rule-count-") for v in recorded.values()):
            raise SystemExit("D14: the layouts the sampler recorded are not the rule's")
    elif recorded != names:
        raise SystemExit("D14: the layouts the sampler recorded are not the ones this wrapper drew")
    if cell is not None and src == "subset":
        keep = set(subset_names(SUBSET_OF[cell]))
        if any(v not in keep for v in recorded.values()):
            raise SystemExit("D14: a layout came from outside the subset")
    s["d14"] = {"design": "review-experiment-designs.md, D14 (commits 60d34085 and 39156939)", "identity": identity, "cell": cell,
                "subset": None if identity else SUBSET_OF[cell], "augment": None if identity else AUGMENT_OF[cell],
                "checkpoint": str(D11_CHECKPOINT if identity else CHECKPOINT_OF[cell]), "counter": str(counter),
                "counter_sha256": sha_file(counter), "layout_source": src,
                "rule_centres": drawn if src == "rule" else None, "argv": argv}
    path.write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps({"d14": {k: v for k, v in s["d14"].items() if k != "rule_centres"}, "layouts_drawn": len(drawn) or len(names)}),
          flush=True)


def cmd_identity(args):
    folder = resolve(args.run)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "identity.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    k = args.count
    a, b = TRY_RUN / f"identity-c{k}", D13_TRY_RUN / f"d13-try0-c{k}"
    seeds = sorted(json.loads(cx.SPLIT.read_text())["evaluation"][f"count-{k}"]["touching"])[:IDENTITY_CASES]
    s = json.loads((a / "summary.json").read_text())
    blk, d14b = s.get("d13") or {}, s.get("d14") or {}
    rows = blk.get("layout_rows") or {}
    got = sorted(p.name for p in (a / f"count-{k}").glob("*.png"))
    want = [f"{x:06d}.png" for x in seeds]
    same = []
    for name in want:
        pa, pb = a / f"count-{k}" / name, b / f"count-{k}" / name
        same.append(pa.is_file() and pb.is_file() and pa.read_bytes() == pb.read_bytes())
    checks = {"pictures_are_the_first_128": got == want, "summary_identity": d14b.get("identity") is True,
              "summary_arm_d13": blk.get("arm") == "d13", "summary_layout_given": blk.get("layout") == "given",
              "summary_checkpoint_d11s": s.get("checkpoint") == D11_CHECKPOINT,
              "summary_counter_full": s.get("rule_counter_checkpoint") == str(FULL_COUNTER),
              "summary_d12_settings": {"late_weight": s.get("late_weight"),
                                       **{kk: blk.get(kk) for kk in ("placement", "guide_weight", "guide_steps")}} == D12_SETTINGS,
              "layout_row_mismatches_zero": rows.get("mismatches") == 0 and rows.get("calls", 0) > 0,
              "first_32_identical": all(same[:IDENTITY_REGISTERED]) and len(same) >= IDENTITY_REGISTERED}
    out = {"rule": f"identity-c{k} (D14's wrapper with D13's network, counter and layouts, one batch of {IDENTITY_CASES}) against D13's "
                   f"try 0 by file bytes; required: the first {IDENTITY_REGISTERED} identical", "a": str(a), "b": str(b), "count": k,
           "identical_first_32": sum(same[:IDENTITY_REGISTERED]), "identical_all_128": sum(same),
           "differing": [w for w, ok in zip(want, same) if not ok],
           "layout_rows": {kk: v for kk, v in rows.items() if kk != "by_check"}, "checks": checks, "pass": all(checks.values())}
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({kk: out[kk] for kk in ("count", "identical_first_32", "identical_all_128", "layout_rows", "pass")}), flush=True)
    if not out["pass"]:
        raise SystemExit(f"IDENTITY FAILED (count {k}): " + ", ".join(n for n, v in checks.items() if not v))


# ---------------------------------------------------------------------------------------------------------------------------------------
# copying and memorisation (deciding nothing)


def cmd_copying(args):
    import torch
    import paper1_disc as pdisc
    import paper1_rollout_train as prt
    import paper1_d11_layout as pdl
    import paper1_interaction as pi
    folder = resolve(args.run)
    target = folder / "distances.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    cs = cx.cases()
    if len(cs) != 626:
        raise SystemExit(f"the split holds {len(cs)} evaluation touching cases, not 626")
    src = layout_source()["source"]
    pics, _, names = pdisc.load_folder(prt.POSITIVES)
    where_all = {n: i for i, n in enumerate(names)}
    held_out = pdl.training_names(pdl.START)
    full_keep = [n for n in names if n not in held_out]
    saved = torch.load(pi.CENTRE_MAPS)
    smaps = {n: i for i, n in enumerate(saved["names"])}

    def bank(scene_names):
        x = (pics[[where_all[n] for n in scene_names]].float().flatten(1) + 1) / 2
        return x, list(scene_names)

    out = {"rule": "D11's distance read: root-mean-square pixel distance on the 0 to 1 scale over 64 x 64 x 3. For each picked picture: "
                   "distance_nearest_any, to the nearest training scene of the set's own training scenes (the subset; the 6,546 for the "
                   "reference); layout_scene, the training scene (same pool, count k) whose centre map is nearest to the layout the "
                   "picked try was given (the given scene itself when layouts come from scenes); given_is_nearest when the picture is "
                   "nearer to that scene than to any other", "layout_source": src, "deciding": "nothing (the design's also-read)",
           "sets": {}}
    for s in SETS:
        cell = CELL_OF.get(s)
        pool_names = subset_names(SUBSET_OF[cell]) if cell else full_keep
        train, tnames = bank(pool_names)
        where = {n: i for i, n in enumerate(tnames)}
        picks, rows = picks_of(s), []
        for k in COUNTS:
            ks = [x for kk, x in cs if kk == k]
            js = [picks[(k, x)]["try_by_n_both"][str(N_TRIES)] for x in ks]
            tseeds = [x + TRY_OFFSET * j for x, j in zip(ks, js)]
            recorded = {}
            for j in set(js):
                rec = json.loads(try_summary(s, j, k).read_text())["d13"]["layout_scenes"]
                recorded.update(rec)
            pool_k = [n for n in tnames if n.startswith(f"count-{k}/")]
            pm = saved["maps"][[smaps[n] for n in pool_k]].float().flatten(1)
            given_name = [recorded.get(f"count-{k}/{t:06d}") for t in tseeds]
            if any(g is None for g in given_name):
                raise SystemExit(f"{s} count {k}: a picked try's layout is not in its summary")
            rule_given = given_name[0].startswith("rule-count-")      # the D15 rule's layouts (D14 under source rule, or D15)
            if rule_given:
                import paper1_d15_rule as rule
                given, _ = rule.rule_layouts(k, tseeds)
            else:
                given = saved["maps"][[smaps[n] for n in given_name]].float()
            ld = torch.cdist(given.flatten(1), pm)
            nearest_layout = ld.argmin(1).tolist()
            imgs = torch.stack([torch.from_numpy(np.asarray(Image.open(source_dir(s) / f"count-{k}" / f"{x:06d}.png").convert("RGB")))
                                .permute(2, 0, 1).float() / 255.0 for x in ks]).flatten(1)
            d = torch.cdist(imgs, train) / math.sqrt(train.shape[1])
            for m, (x, j, ts) in enumerate(zip(ks, js, tseeds)):
                scene = pool_k[nearest_layout[m]]
                g = where[scene]
                dg = float(d[m, g])
                other = d[m].clone()
                other[g] = float("inf")
                o = int(other.argmin())
                rows.append({"count": k, "seed": int(x), "try": int(j), "layout_scene": scene,
                             "given": None if rule_given else given_name[m], "layout_distance": round(float(ld[m, nearest_layout[m]]), 5),
                             "distance_layout_scene": round(dg, 5), "distance_nearest_other": round(float(other[o]), 5),
                             "nearest_any_scene": tnames[int(d[m].argmin())], "distance_nearest_any": round(float(d[m].min()), 5),
                             "given_is_nearest": dg < float(other[o])})
        dn = np.array([r["distance_nearest_any"] for r in rows])
        n_near = int(sum(r["given_is_nearest"] for r in rows))
        out["sets"][s] = {"cell": cell, "pictures": str(source_dir(s)), "training_scenes": len(tnames), "cases": len(rows),
                          "given_is_nearest": n_near, "given_is_nearest_share": round(n_near / len(rows), 4),
                          "median_distance_nearest_any": round(float(np.median(dn)), 5),
                          "p10_distance_nearest_any": round(float(np.percentile(dn, 10)), 5),
                          "min_distance_nearest_any": round(float(dn.min()), 5),
                          "median_distance_layout_scene": round(float(np.median([r["distance_layout_scene"] for r in rows])), 5),
                          "distinct_nearest_scenes": len({r["nearest_any_scene"] for r in rows}), "rows": rows}
        print(json.dumps({s: {kk: v for kk, v in out["sets"][s].items() if kk != "rows"}}), flush=True)
    mem = {}
    for c in CELLS:
        s1 = json.loads((STAGE1_OF[c] / "train.json").read_text())
        s2 = json.loads((ROOT / f"paper1-d14-layout-{c}" / "train.json").read_text())
        mem[c] = {"stage1": {"run": str(STAGE1_OF[c]), "best_update": s1["best_update"], "best_validation_loss": s1["best_validation_loss"],
                             "updates": s1["updates"], "stopped_early_at": s1["stopped_early_at"],
                             "validation_loss_plain_sum": s1["validation_loss_plain_sum"],
                             "final_validation_loss": s1["validation_curve"][-1]["validation_loss"]},
                  "stage2": {"run": str(ROOT / f"paper1-d14-layout-{c}"), "validation_loss_at_start": s2["validation_loss_at_start"],
                             "best_update": s2["best_update"], "best_validation_loss": s2["best_validation_loss"],
                             "final_validation_loss": s2["final_validation_loss"]}}
    out["memorisation_validation_losses_on_the_300"] = mem
    out["counters_on_the_300"] = {sub: json.loads((run / "counter-check.json").read_text()) for sub, run in COUNTER_RUN.items()}
    folder.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------------------------
# quality (deciding nothing)


def compute():
    out = {"rule": "per try, weighted by cases: summary network_calls_per_picture; best of N is the sum over tries 0 to N-1",
           "joint_best_of_5_on_record": d10.JOINT_BEST5_CALLS}
    for s in SETS:
        per_try = {}
        for j in range(N_TRIES):
            ss = [json.loads(try_summary(s, j, k).read_text()) for k in COUNTS]
            n = sum(x["cases"] for x in ss)
            per_try[str(j)] = {"cases": n, "network_calls_per_picture":
                               round(sum(x["cases"] * x["network_calls_per_picture"] for x in ss) / n, 3)}
        out[s] = {"per_try": per_try, "best_of_n_network_calls_per_picture":
                  {str(n): round(sum(per_try[str(j)]["network_calls_per_picture"] for j in range(n)), 3) for n in range(1, N_TRIES + 1)}}
    return out


def cmd_quality(args):
    import scipy.stats as stats
    import qi_measure as qm
    qm.OUT = resolve(args.run)
    target = qm.OUT / "d14-quality.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    for s in SETS:
        for k in COUNTS:
            if not (source_dir(s) / f"count-{k}").is_dir():
                raise SystemExit(f"{s}: no pictures at {source_dir(s) / f'count-{k}'}")
        qm.TUNING_SETS[s] = str(source_dir(s).relative_to(ROOT)) + "/count-{k}"
    qm.CASE_SET.update({"set": "evaluation", "limit": None})
    qm._cache.clear()
    if len(qm.cases()) != 626:
        raise SystemExit(f"the case set holds {len(qm.cases())} cases, not 626")
    real_iso = qm.colour_iso("real")
    real_all = {c: qm.hsv_pixels("real")[c] for c in ("red", "blue")}
    out = {"cases": "626 evaluation touching cases; real = the 728 held-out joint renders weighted to the evaluation count mix",
           "code": "investigation/qi_measure.py unchanged, as paper1_d15_tries.py quality",
           "sources": {s: str(source_dir(s)) for s in SETS}, "sets": {}}
    for name in SETS:
        v = {"counts_contact": qm.counts_contact(name), "ghosts": qm.ghost_split(name)}
        iso, allp = qm.colour_iso(name), qm.hsv_pixels(name)
        for colour in ("red", "blue"):
            h, w, n = iso[colour]
            rh, rw, _ = real_iso[colour]
            ah, aw = allp[colour]
            arh, arw = real_all[colour]
            v[colour] = {"isolated_objects": n,
                         "w1_isolated": {ch: round(float(stats.wasserstein_distance(h[:, j], rh[:, j], w, rw)), 5)
                                         for j, ch in enumerate(("hue", "saturation", "value"))} if n else None,
                         "w1_all_pixels": {ch: round(float(stats.wasserstein_distance(ah[:, j], arh[:, j], aw, arw)), 5)
                                           for j, ch in enumerate(("hue", "saturation", "value"))}}
        v["kid_vs_real"] = qm.kid_pair(name, "real")
        out["sets"][name] = v
        print(name, json.dumps(v), flush=True)
    out["automatic_reads_by_tries_deciding_nothing"] = {
        s: {"source": str(source_pick(s) / "summary.json"), "by_tries": json.loads((source_pick(s) / "summary.json").read_text())["by_tries"]}
        for s in SETS}
    out["compute"] = compute()
    out["device"] = str(qm.ps.DEV)
    qm.fc.write_json(target, out)


# ---------------------------------------------------------------------------------------------------------------------------------------
# items, build, lists, recheck


def pick_checks(cs):
    problems = []
    src = layout_source()
    ref_name = ref_paths()[3]
    for s in SETS:
        summary = json.loads((source_pick(s) / "summary.json").read_text())
        if summary.get("cases") != 626 or summary.get("max_tries") != N_TRIES or summary.get("tries_dir") != str(source_tries(s)):
            problems.append(f"{s} pick summary: cases {summary.get('cases')}, max_tries {summary.get('max_tries')}, "
                            f"tries_dir {summary.get('tries_dir')}")
        want_counter = str(COUNTER_OF[CELL_OF[s]]) if s != REF_SET else str(FULL_COUNTER)
        if summary.get("counter_checkpoint") != want_counter:
            problems.append(f"{s} pick counter {summary.get('counter_checkpoint')}, not {want_counter}")
    for k in COUNTS:
        ip = TRY_RUN / f"identity-c{k}-same" / "identity.json"
        r = json.loads(ip.read_text()) if ip.is_file() else {}
        if not r.get("pass") or r.get("identical_first_32") != IDENTITY_REGISTERED:
            problems.append(f"identity count {k}: {ip} says pass {r.get('pass')}")
        for j in range(N_TRIES):
            for s in SETS:
                summ = json.loads(try_summary(s, j, k).read_text())
                b = summ.get("d13", {})
                got = {"late_weight": summ.get("late_weight"), **{kk: b.get(kk) for kk in ("placement", "guide_weight", "guide_steps")}}
                if got != D12_SETTINGS:
                    problems.append(f"{s} try {j} count {k}: {got}")
                cell = CELL_OF.get(s)
                want = {"arm": "d13", "layout": "given", "mismatches": 0, "layout_in_trained": True,
                        "checkpoint": str(CHECKPOINT_OF[cell]) if cell else D11_CHECKPOINT,
                        "counter": str(COUNTER_OF[cell]) if cell else str(FULL_COUNTER)}
                have = {"arm": b.get("arm"), "layout": b.get("layout"), "mismatches": (b.get("layout_rows") or {}).get("mismatches"),
                        "layout_in_trained": b.get("layout_in_trained"), "checkpoint": summ.get("checkpoint"),
                        "counter": summ.get("rule_counter_checkpoint")}
                if have != want:
                    problems.append(f"{s} try {j} count {k}: {have}")
                if cell:
                    d = summ.get("d14") or {}
                    if d.get("cell") != cell or d.get("layout_source") != src["source"] or d.get("identity") is not False:
                        problems.append(f"{cell}-try{j}-c{k}: d14 block {d.get('cell')}, {d.get('layout_source')}")
                    t = Path(str(TRIES[cell]).format(j=j)) / f"count-{k}"
                    if t.resolve() != (TRY_RUN / f"{cell}-try{j}-c{k}" / f"count-{k}").resolve():
                        problems.append(f"{t} does not resolve to {cell}-try{j}-c{k}")
                elif ref_name == "D15" and (summ.get("d15") or {}).get("source") != "rule":
                    problems.append(f"D15 try {j} count {k}: source {(summ.get('d15') or {}).get('source')}")
    if problems:
        raise SystemExit("; ".join(problems[:10]))
    picks = {s: picks_of(s) for s in SETS}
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
            path = source_dir(x) / f"count-{k}" / f"{s:06d}.png"
            tp = try_path(source_tries(x), k, s, j)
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
            if sorted(p.name for p in (source_dir(x) / f"count-{k}").glob("*.png")) != want:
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
    dd_ctl = sorted(it["path"] for it in json.loads((P1DD / "items.json").read_text())["items"] if it["row"] == CTL)
    if sorted(c["path"] for c in ctl) != dd_ctl:
        raise SystemExit("the 60 controls differ from P1-dd's")
    items += ctl
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), **{r: sum(it["row"] == r for it in items) for r in ROWS}, CTL: len(ctl), "cases": len(cs),
               "cases_with_a_shared_picture": sum(len(p["groups"]) < len(SETS) for p in picks.values()),
               "picked_try_histogram": {x: {str(j): sum(p[x]["try"] == j for p in picks.values()) for j in range(N_TRIES)} for x in SETS},
               "layout_source": layout_source(), "missing_files": len(missing),
               "sources": {**{x: str(source_dir(x)) for x in SETS}, **{f"{x}_tries": str(source_tries(x)) for x in SETS}}}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        raise SystemExit(1)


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
    key_path.write_text(json.dumps({"rule": "D14: P1-da's brief (P1-cy contact rule and P1-cx count rules); five sets; a shared picture's "
                                            "call counts for each set it stands for", "scale": SCALE, "shuffle_seed": SHUFFLE_SEED,
                                    "key": key}, indent=1) + "\n")
    print(json.dumps({"pictures": len(key), "sheet": str(sheet), "key": str(key_path), "names_checked_against_earlier_sheets": True}),
          flush=True)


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


def set_outcome(n):
    """The design's per-set lines, in order: target met, near, short. n: {'counts_right', 'contact'} on this sheet."""
    c, t = n["counts_right"], n["contact"]
    if c >= TARGET_COUNTS and t >= TARGET_CONTACT:
        return "target met", f"counts right {c} >= {TARGET_COUNTS} and contact {t} >= {TARGET_CONTACT}"
    if c >= NEAR_BOTH and t >= NEAR_BOTH:
        return "near", f"counts right {c} and contact {t} both >= {NEAR_BOTH}, not both at the target"
    return "short", f"counts right {c}, contact {t}: " + " and ".join(
        f"{name} below {NEAR_BOTH}" for name, v in (("counts right", c), ("contact", t)) if v < NEAR_BOTH)


def aug_outcome(plain, aug):
    """The design's augmentation lines at one size, in order: helps, null, trade."""
    dc, dt = aug["counts_right"] - plain["counts_right"], aug["contact"] - plain["contact"]
    checks = {"counts_change": dc, "contact_change": dt}
    if (dc >= AUG_UP or dt >= AUG_UP) and dc >= -AUG_DOWN and dt >= -AUG_DOWN:
        return "helps", f"counts {dc:+d}, contact {dt:+d}: one up by at least {AUG_UP}, neither down by more than {AUG_DOWN}", checks
    if abs(dc) <= AUG_NULL and abs(dt) <= AUG_NULL:
        return "null", f"counts {dc:+d}, contact {dt:+d}: both within {AUG_NULL}", checks
    return "trade", f"counts {dc:+d}, contact {dt:+d}", checks


def data_seen(src):
    """The joint scenes each set's networks and counter saw (the design asks these to be counted in the claim's data)."""
    out = {}
    for c in CELLS:
        sub = SUBSET_OF[c]
        n = len(subset_names(sub))
        cdata = json.loads((COUNTER_RUN[sub] / "counter-data.json").read_text())
        out[SET_OF[c]] = {
            "correction_and_layout_fine_tune": f"{n} joint scenes ({sub}), with augmentation" if AUGMENT_OF[c] else f"{n} joint scenes ({sub})",
            "checkpoint_choice": "stage 1's kept update by validation loss on 300 held-out joint scenes (validation-300.txt); stage 2 "
                                 "sampled at its last update",
            "counter": f"{sub}'s scenes only: {cdata['split']} (train, threshold choice, test)",
            "layouts_at_sampling": "the D15 rule (no joint scene)" if src == "rule" else f"{sub}'s scenes (layouts_for's rule)",
            "experts_and_guides": "single-colour and empty renders only (no joint scene)",
            "joint_scenes_touched": n + 300, "joint_scenes_trained_on": n}
    out[REF_SET] = "D15 (6,546 joint scenes; rule layouts)" if src == "rule" else "D13 (6,546 joint scenes; layouts from them)"
    return out


def cmd_read(args):
    import exp_f_blind as eb
    import exp_f_common as fc
    import paper1_count_read as pcr
    import paper1_sample as ps
    folder = resolve(args.run)
    out_path = folder / "blind-read.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    src = layout_source()
    quality = json.loads(QUALITY_FILE.read_text())
    if quality.get("sources") != {s: str(source_dir(s)) for s in SETS}:
        raise SystemExit(f"{QUALITY_FILE} was read on other pictures")
    copying = json.loads(COPY_FILE.read_text())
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
    out = {"sheet": str(folder), "cases": len(cs), "layout_source": src,
           "call_rule": "list reviewer's call; contact = touching yes; counts right = (red_count, blue_count) == (k, k); a shared picture "
                        "counts for each set; overlap calls for agreement and control accuracy only", "sets": {}}
    vec = {}
    for s in SETS:
        c = [calls[ent[s][k]["picture"]] for k in cs]
        kinds = [cx.kind(x, k[0], eb.to_int) for x, k in zip(c, cs)]
        vec[s] = {"contact": [yes(x, "touching") for x in c], "counts": [x == "right" for x in kinds]}
        out["sets"][s] = {"cell": CELL_OF.get(s), "contact": sum(vec[s]["contact"]),
                          "contact_by_count": [sum(t for t, k in zip(vec[s]["contact"], cs) if k[0] == n) for n in COUNTS],
                          "blended": sum(yes(x, "blended") for x in c), "counts_right": kinds.count("right"),
                          "counts_right_by_count": [sum(x == "right" for x, k in zip(kinds, cs) if k[0] == n) for n in COUNTS],
                          "too_many": kinds.count("too many"), "too_few": kinds.count("too few"),
                          "wrong_split": kinds.count("wrong split"),
                          "counts_right_and_contact": sum(a and b for a, b in zip(vec[s]["counts"], vec[s]["contact"]))}
    per_set = {}
    for c in CELLS:
        s = SET_OF[c]
        word, why = set_outcome(out["sets"][s])
        per_set[s] = {"word": word, "why": why, "counts_right": out["sets"][s]["counts_right"], "contact": out["sets"][s]["contact"]}
    per_size = {}
    for size, (cp, ca) in SIZES.items():
        word, why, checks = aug_outcome(out["sets"][SET_OF[cp]], out["sets"][SET_OF[ca]])
        per_size[size] = {"word": word, "why": why, "checks": checks, "plain": SET_OF[cp], "augmented": SET_OF[ca],
                          "comparison": "only augmentation differs"}
    out["outcome"] = {"per_set": per_set, "augmentation": per_size,
                      "bar": {"per_set": f"target met: counts right >= {TARGET_COUNTS} and contact >= {TARGET_CONTACT}; near: both >= "
                                         f"{NEAR_BOTH}; short: either below {NEAR_BOTH} (in that order)",
                              "augmentation": f"helps: counts or contact up by >= {AUG_UP}, neither down by more than {AUG_DOWN}; "
                                              f"null: both within {AUG_NULL}; else a trade (in that order)",
                              "source": "artifacts/notes/paper-1-investigation/review-experiment-designs.md, D14 (commit 60d34085)"},
                      "prediction_deciding_nothing": PREDICTION}
    ref = ref_paths()[3]
    paired = {}

    def pair(a, b, note):
        mc, mn = fc.mcnemar(vec[a]["contact"], vec[b]["contact"]), fc.mcnemar(vec[a]["counts"], vec[b]["counts"])
        return {"a": a, "b": b, "comparison": note,
                "counts_right": {"a": out["sets"][a]["counts_right"], "b": out["sets"][b]["counts_right"], "only_a": mn["only_a"],
                                 "only_b": mn["only_b"], "p_a_better": mn["p_a_better"], "p_b_better": mn["p_b_better"]},
                "contact": {"a": out["sets"][a]["contact"], "b": out["sets"][b]["contact"], "only_a": mc["only_a"], "only_b": mc["only_b"],
                            "p_a_better": mc["p_a_better"], "p_b_better": mc["p_b_better"]}}
    for size, (cp, ca) in SIZES.items():
        paired[f"augmentation at {size}"] = pair(SET_OF[ca], SET_OF[cp], "clean: only augmentation differs")
    for c in CELLS:
        clean = not AUGMENT_OF[c]
        note = (f"against {ref} (full data): " + ("clean: only the data differs (same layout source)" if clean else
                                                  "mixed: the data and augmentation differ"))
        paired[f"{c} against the full-data reference"] = pair(SET_OF[c], REF_SET, note)
    out["paired_deciding_nothing"] = paired
    out["full_data_reference"] = {"set": REF_SET, "is": ref, "counts_right": out["sets"][REF_SET]["counts_right"],
                                  "contact": out["sets"][REF_SET]["contact"]}
    out["kid_x1000_deciding_nothing"] = {s: quality["sets"][s]["kid_vs_real"] for s in SETS}
    out["copying_and_memorisation_deciding_nothing"] = {
        "sets": {s: {k: v for k, v in copying["sets"][s].items() if k != "rows"} for s in SETS},
        "validation_losses": copying["memorisation_validation_losses_on_the_300"],
        "counters_on_the_300": {sub: {"this": v["validation_300"]["this"], "full": v["validation_300"]["full"]}
                                for sub, v in copying["counters_on_the_300"].items()}}
    out["data_seen"] = data_seen(src["source"])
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
    out["network_calls_deciding_nothing"] = {s: quality["compute"][s]["best_of_n_network_calls_per_picture"] for s in SETS}
    out["on_record"] = {**ON_RECORD, "picks": {s: str(source_pick(s) / "summary.json") for s in SETS}, "quality": str(QUALITY_FILE),
                        "copying": str(COPY_FILE)}
    fc.write_json(out_path, out)
    print(json.dumps({k: out[k] for k in ("sets", "outcome")}, indent=1), flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "sample":
        return cmd_sample(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("identity")
    p.add_argument("--run", required=True)
    p.add_argument("--count", type=int, required=True, choices=COUNTS)
    for stage in ("source", "copying", "quality", "items", "build", "lists", "recheck", "read"):
        sub.add_parser(stage).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"source": cmd_source, "identity": cmd_identity, "copying": cmd_copying, "quality": cmd_quality, "items": cmd_items,
     "build": cmd_build, "lists": cmd_lists, "recheck": cmd_recheck, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
