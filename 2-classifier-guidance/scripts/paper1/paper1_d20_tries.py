#!/usr/bin/env python3
"""Paper 1, D20 stage 2: the single-colour counter inside the best version (artifacts/notes/paper-1-investigation/
review-experiment-designs.md, section 'D20: a counter trained only on single-colour renders', design commit 5c51dcfb; stage 1 is
paper1_d20_counter.py, commit b1e80ff1). Nothing here changes the design; this file writes down how stage 2's tries are drawn, checked
and read, committed before any stage-2 try, pick or sheet exists and before any reviewer exists.

What is drawn. D14's best 500-scene set (cell n500, no augmentation; blind counts 602, contact 623 on D14's sheet) sampled again with
D20's counter (paper1-d20-counter/counter.pt) in the step-18 removal and in the pick, everything else D14's:
  the code      D14's own files at commit d9e60e17, imported from the worktree pinned there (D14_CODE below, checked clean at that
                commit before any import): paper1_d14_tries.cmd_sample --cell n500 (D13's sampler, paper1_d13_layout_best.py --arm
                d13, mode b442-look-undo-both: B442's repair at step 14 with the blob counter, the learned counter's removal with
                look-ahead at step 18; late weight 0, autoguidance placement a at weight 1.5 on steps 23 to 31; D14's n500 layout
                network; D15's rule layouts, by D14's layout-source.json) and paper1_d9_pick.py pick (the first of four tries whose
                learned count is (k, k) and whose pixel contact holds, else the first with (k, k), else try 0).
  the swap      in this process only, paper1_best_sampler.LearnedCounter(<D20's checkpoint>) returns D20Adapter (D20's counter with
                LearnedCounter's read() and counts() and its own threshold, 0.2); any other path loads as before. D14's COUNTER_OF['n500']
                is set to D20's checkpoint for --counter d20. In mode b442-look-undo-both the learned counter is read only at step 18
                (the plan of removals and each removal's look-ahead read); step 14 is B442's blob-counter repair, which reads no
                learned counter. The pick reads the same counter. Every paper1_* module loaded by a sampling or pick run must come
                from D14_CODE (paper1_d20_* excepted); the run stops otherwise.
  the tries     try 0 from the 626 evaluation touching case seeds, tries 1 to 3 from seeds s + 1,000,000 j in seed order, batches of
                128 per count, as D14's.
Into paper1-d20-tries-626:
  identity-c<k>        D14's counter swapped back in (--counter n500) on the first 128 cases of count k, one batch as D14 drew;
                       `identity` compares them with D14's n500 try 0 (paper1-d14-tries-626/n500-try0-c<k>) by file bytes: the first
                       IDENTITY_REGISTERED (32) required identical (D14's own registered size), all 128 reported; also required: the
                       run's counter is D14's n500 counter, D14's n500 network, D12's settings, 0 layout-row mismatches, the rule centres
                       equal those D14's try 0 recorded for the same seeds, and D20's adapter never loaded. Exits 1 on a failure, so no
                       D20 try is drawn after a failed identity.
  d20-try<j>-c<k>      the D20 tries (--counter d20).
  tries/try-<j>/count-<k>  links.
paper1-d20-pick-identity: the pick identity. paper1_d9_pick.py pick through this file's swap with D14's n500 counter over D14's n500
  tries (paper1-d14-tries-626/tries/n500/try-{j}); every case's picks (old and both rules for N = 1 to 4), learned counts and pixel
  contact, and the summary's by_tries, must equal paper1-d14-pick-n500's, and each best-of-4 picture must be byte-identical to D14's.
  pick-identity.json; exits 1 on a difference.
paper1-d20-pick: the D20 pick (D20's counter, D20's tries).

The two sets on the sheet (the 626 evaluation touching cases, the same pick rule over four tries, the same sampler, network and layouts;
only the counter in the step-18 removal and the pick differs):
  five_hundred_scenes_single_colour_counter_four_tries   paper1-d20-pick/both/best-of-4
  five_hundred_scenes_plain_four_tries                   paper1-d14-pick-n500/both/best-of-4 (D14's n500 set)
A case where both picked pictures are byte-identical shows once, as row same_picture_two_or_more_sets, its call counting for both.

items, build, lists, recheck: D19's sheet with these two sets: P1-da's brief word for word, 8x nearest neighbour, P1-dd's 60 controls,
fresh letter-only names SHUFFLE_SEED 1560 with assignment random.Random(1561), checked against every earlier key.json under paper1/ (to
three folders deep; a repeated name, or an earlier sheet whose shuffle seed is 1560 to 1564, stops the build), N_LISTS = 14 lists of 93
or 94 (1,312 pictures, fewer if shared), overlap lists o1 and o2 (OVERLAP_SEED 1562), dealt from LIST_SEED 1564: 16 reviewer lists. 1563
draws nothing. The leak check searches sheet/ and calls/ for row and set names, source paths and folder names, file names, case and try
seeds and D14's leak words; 'd20' is not a leak word: the brief names its own sheet folder paper1-d20-blind-626.
  items checks, each a stop: each set holds the 626 split names per count; each pick summary says 626 cases, 4 tries, its own tries
  folder and its own counter; each sample identity passes per count and the pick identity passes; every try of both sets records cell
  n500, D14's n500 network, its own counter (D20's or D14's n500), layout source rule, arm d13, the layout given, 0 layout-row mismatches,
  D12's settings; per try and count the two sets' rule centres are equal (only the counter differs); tries/try-<j> resolves to D20's own
  tries; per case each set's picked try follows the rule on its own picks.json and each picked picture is byte-identical to its try.

read (the bar, review-experiment-designs.md D20 stage 2, fixed here before any call; new = D20's set, ref = D14's n500 set, both
called on this one sheet):
  call       each picture's call is its own list's reviewer's; overlap calls only for agreement and their lists' control accuracy;
             malformed or missing calls stop the read.
  contact    touching == yes (the strict contact rule).   counts right   (red_count, blue_count) == (k, k).
  outcome, in this order:
    pass          counts right (new) not more than PASS_COUNTS_FALL (5) below ref's and contact (new) not more than PASS_CONTACT_FALL
                  (8) below ref's
    fail          counts right (new) more than FAIL_COUNTS_FALL (15) below ref's
    inconclusive  anything else, reported as a trade with every number
  Deciding nothing: paired counts and contact (exact McNemar both ways); too many, too few, wrong split; per count; the automatic reads
  by tries from both pick summaries; network calls per picture from every try's summary; the step-18 removals tried, kept and undone
  per set; calibration controls overall, by truth and per list (below 0.85 flagged); overlap agreement; the pixel contact rule against
  the calls; D14's n500 numbers on its own sheet and D20's stage-1 numbers, on record; the prediction. Writes blind-read.json.

  bash launch_d20.sh sample2 | post2
  python paper1_d20_tries.py read --run paper1-d20-blind-626
"""
import argparse
import csv
import hashlib
import json
import math
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = Path("/datasets/mmolefe/poe_repair_min/paper1")
D14_WORKTREE = Path("/home-mscluster/mmolefe/Playground/PhD/.worktrees/p1d14-d9e60e17")
D14_CODE = D14_WORKTREE / "2-classifier-guidance" / "scripts" / "paper1"
D14_COMMIT = "d9e60e170ed0f47e701f87a301cb12ff9f1e630c"
D20_COUNTER = ROOT / "paper1-d20-counter" / "counter.pt"
N500_COUNTER = ROOT / "paper1-d14-checks" / "counter-n500" / "counter.pt"
N500_CHECKPOINT = ROOT / "paper1-d14-layout-n500" / "interaction-final-sampling.pt"
COUNTER_PATH = {"d20": D20_COUNTER, "n500": N500_COUNTER}
SPLIT = ROOT / "paper1-first-lone-red" / "split.json"
TRY_RUN = ROOT / "paper1-d20-tries-626"
TRIES = TRY_RUN / "tries" / "try-{j}"
PICK_RUN = ROOT / "paper1-d20-pick"
PICK_ID_RUN = ROOT / "paper1-d20-pick-identity"
D14_TRY_RUN = ROOT / "paper1-d14-tries-626"
D14_TRIES = D14_TRY_RUN / "tries" / "n500" / "try-{j}"
D14_PICK = ROOT / "paper1-d14-pick-n500"
D14_BLIND = ROOT / "paper1-d14-blind-626" / "blind-read.json"
STAGE1_CHECK = ROOT / "paper1-d20-counter" / "check.json"
STAGE1_D13 = ROOT / "paper1-d20-counter" / "d13-read.json"
N_TRIES = 4
TRY_OFFSET = 1_000_000
IDENTITY_CASES = 128
IDENTITY_REGISTERED = 32
D12_SETTINGS = {"late_weight": 0.0, "placement": "a", "guide_weight": 1.5, "guide_steps": "23-31"}   # paper1_d13_tries.D12_SETTINGS
NEW_SET, REF_SET = "five_hundred_scenes_single_colour_counter_four_tries", "five_hundred_scenes_plain_four_tries"
SETS = (NEW_SET, REF_SET)
SHARED_ROW, CTL = "same_picture_two_or_more_sets", "renderer_control"
ROWS = SETS + (SHARED_ROW,)
SOURCE_PICK = {NEW_SET: PICK_RUN, REF_SET: D14_PICK}
SOURCE_DIR = {s: SOURCE_PICK[s] / "both" / "best-of-4" for s in SETS}
SOURCE_TRIES = {NEW_SET: TRIES, REF_SET: D14_TRIES}
SOURCE_COUNTER = {NEW_SET: D20_COUNTER, REF_SET: N500_COUNTER}
COUNTS = (1, 2, 3)
SHUFFLE_SEED, OVERLAP_SEED, LIST_SEED = 1560, 1562, 1564
SEED_RANGE = range(1560, 1565)
N_LISTS = 14                    # 1,312 pictures (626 x 2 + 60), 93 or 94 per list; with o1 and o2, 16 reviewer lists
# the bar (review-experiment-designs.md, D20 stage 2), fixed before any call
PASS_COUNTS_FALL = 5            # pass: counts right (new) not more than 5 below the reference's ...
PASS_CONTACT_FALL = 8           # ... and contact (new) not more than 8 below the reference's
FAIL_COUNTS_FALL = 15           # fail: counts right (new) more than 15 below the reference's
PREDICTION = ("Stage 1 about 0.97 per colour, with errors where a red and a blue object overlap, which no single-colour render shows. "
              "Stage 2 passes with a 0.6 chance")
D20_NAMES = ("paper1-d20-tries-626", "paper1-d20-pick", "paper1-d20-pick-identity", "paper1-d20-counter", "paper1-d14-blind-626",
             "paper1-d14-pick-n500", "counter-n500", "single_colour", "single-colour", "single_colour_counter", "d14",
             "five_hundred_scenes_single_colour_counter", "joint_counter") \
    + tuple(f"d20-try{j}-c{k}" for j in range(N_TRIES) for k in COUNTS) \
    + tuple(f"n500-try{j}-c{k}" for j in range(N_TRIES) for k in COUNTS)
# not "d20": the brief names its own sheet folder paper1-d20-blind-626 (as D14 left "d14" out of its own words and D19 left "d19")


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def try_path(tries, k, s, j):
    return Path(str(tries).format(j=j)) / f"count-{k}" / f"{s + TRY_OFFSET * j:06d}.png"


def try_summary(s, j, k):
    run = TRY_RUN / f"d20-try{j}-c{k}" if s == NEW_SET else D14_TRY_RUN / f"n500-try{j}-c{k}"
    return run / "summary.json"


# ---------------------------------------------------------------------------------------------------------------------------------------
# the swap (sampling and pick processes only)


def use_d14_code():
    """Put D14's pinned code first on the import path, after checking the worktree is clean at D14_COMMIT."""
    head = subprocess.run(["git", "-C", str(D14_WORKTREE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(D14_WORKTREE), "status", "--porcelain", "--untracked-files=no", "--",
                            "2-classifier-guidance/scripts/paper1"], capture_output=True, text=True).stdout.strip()
    if head != D14_COMMIT or dirty:
        raise SystemExit(f"D20: {D14_WORKTREE} is at {head} (want {D14_COMMIT}) or has changes: {dirty[:200]}")
    pin_path()


def pin_path():
    for p in (str(D14_CODE), str(D14_CODE / "investigation")):
        while p in sys.path:
            sys.path.remove(p)
    sys.path[0:0] = [str(D14_CODE), str(D14_CODE / "investigation")]


SWAP = {"adapters": 0, "reads": 0}


def install_swap():
    """paper1_best_sampler.LearnedCounter(D20's path) -> D20Adapter; any other path -> the original class."""
    import paper1_best_sampler as pbs
    import paper1_count_read  # noqa: F401  (D14's copies, loaded before paper1_d20_counter puts its own folder first)
    import paper1_sample  # noqa: F401
    original = pbs.LearnedCounter
    sys.path.append(str(HERE))
    import paper1_d20_counter as d20c
    pin_path()      # paper1_d20_counter put HERE first; D14's code goes first again for every later import

    class D20Adapter:
        def __init__(self, path):
            self.inner = d20c.D20Counter(path)
            self.thr = self.inner.thr
            self.path = str(path)
            SWAP["adapters"] += 1

        def read(self, p01, batch=256):
            SWAP["reads"] += len(p01)
            return self.inner.read(p01)

        def counts(self, p01):
            pk = self.read(p01)
            return [len(p[0]) for p in pk], [len(p[1]) for p in pk]

    def factory(path):
        return D20Adapter(path) if Path(str(path)).resolve() == D20_COUNTER.resolve() else original(path)
    pbs.LearnedCounter = factory
    return d20c


def module_origins():
    """Every loaded paper1_* module's file; all must be under D14_CODE except paper1_d20_*."""
    got = {n: getattr(m, "__file__", None) for n, m in sys.modules.items() if n.startswith("paper1_")}
    bad = {n: f for n, f in got.items() if not n.startswith("paper1_d20_") and (f is None or not str(f).startswith(str(D14_CODE)))}
    return got, bad


def cmd_sample(argv):
    usage = "usage: paper1_d20_tries.py sample --counter {d20,n500} <paper1_d14_tries.py sample flags after --cell>"
    if len(argv) < 3 or argv[0] != "--counter" or argv[1] not in COUNTER_PATH:
        raise SystemExit(usage)
    which, rest = argv[1], argv[2:]
    use_d14_code()
    import paper1_d14_tries as d14
    install_swap()
    if d14.COUNTER_OF["n500"] != N500_COUNTER or d14.CHECKPOINT_OF["n500"] != N500_CHECKPOINT:
        raise SystemExit("D20: D14's n500 counter or network is not where this file expects")
    d14.COUNTER_OF["n500"] = COUNTER_PATH[which]
    d14.cmd_sample(["--cell", "n500", *rest])
    origins, bad = module_origins()
    if bad:
        raise SystemExit(f"D20: modules loaded from outside D14's code: {bad}")
    if which == "n500" and SWAP["adapters"]:
        raise SystemExit("D20: the identity run loaded D20's counter")
    if which == "d20" and (not SWAP["adapters"] or not SWAP["reads"]):
        raise SystemExit("D20: D20's counter was never read")
    run = rest[rest.index("--run") + 1]
    path = ROOT / run / "summary.json"
    s = json.loads(path.read_text())
    s["d20"] = {"design": "review-experiment-designs.md, D20 stage 2 (commit 5c51dcfb)", "counter": which,
                "counter_path": str(COUNTER_PATH[which]), "counter_sha256": sha_file(COUNTER_PATH[which]),
                "d20_adapters_loaded": SWAP["adapters"], "d20_pictures_read": SWAP["reads"], "d14_code": str(D14_CODE),
                "d14_commit": D14_COMMIT, "modules": origins, "argv": argv}
    path.write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps({"d20": {k: v for k, v in s["d20"].items() if k != "modules"}}), flush=True)


def cmd_identity(args):
    import paper1_cy_blind as cy
    folder = cy.resolve(args.run)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "identity.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    k = args.count
    a, b = TRY_RUN / f"identity-c{k}", D14_TRY_RUN / f"n500-try0-c{k}"
    seeds = sorted(json.loads(SPLIT.read_text())["evaluation"][f"count-{k}"]["touching"])[:IDENTITY_CASES]
    s, sb = json.loads((a / "summary.json").read_text()), json.loads((b / "summary.json").read_text())
    blk, d14b, d20b = s.get("d13") or {}, s.get("d14") or {}, s.get("d20") or {}
    rows = blk.get("layout_rows") or {}
    want_names = [f"count-{k}/{x:06d}" for x in seeds]
    mine, theirs = d14b.get("rule_centres") or {}, (sb.get("d14") or {}).get("rule_centres") or {}
    got = sorted(p.name for p in (a / f"count-{k}").glob("*.png"))
    want = [f"{x:06d}.png" for x in seeds]
    same = []
    for name in want:
        pa, pb = a / f"count-{k}" / name, b / f"count-{k}" / name
        same.append(pa.is_file() and pb.is_file() and pa.read_bytes() == pb.read_bytes())
    differ = [w for w, ok in zip(want, same) if not ok]
    pixels = {}
    for name in differ[:10]:
        pa, pb = a / f"count-{k}" / name, b / f"count-{k}" / name
        if pa.is_file() and pb.is_file():
            xa = np.asarray(Image.open(pa).convert("RGB")).astype(int)
            xb = np.asarray(Image.open(pb).convert("RGB")).astype(int)
            pixels[name] = {"max_abs": int(np.abs(xa - xb).max()), "pixels_differ": int((xa != xb).any(2).sum())}
    checks = {"pictures_are_the_first_128": got == want,
              "summary_cell_n500": d14b.get("cell") == "n500",
              "summary_counter_d14_n500": s.get("rule_counter_checkpoint") == str(N500_COUNTER) == d14b.get("counter"),
              "summary_d20_counter_n500_no_adapter": d20b.get("counter") == "n500" and d20b.get("d20_adapters_loaded") == 0,
              "summary_checkpoint_n500": s.get("checkpoint") == str(N500_CHECKPOINT) == sb.get("checkpoint"),
              "summary_layout_source_rule": d14b.get("layout_source") == "rule",
              "summary_arm_d13_layout_given": blk.get("arm") == "d13" and blk.get("layout") == "given",
              "summary_d12_settings": {"late_weight": s.get("late_weight"), **{kk: blk.get(kk) for kk in ("placement", "guide_weight",
                                                                                                          "guide_steps")}}
              == {"late_weight": sb.get("late_weight"), **{kk: (sb.get("d13") or {}).get(kk) for kk in ("placement", "guide_weight",
                                                                                                         "guide_steps")}},
              "layout_row_mismatches_zero": rows.get("mismatches") == 0 and rows.get("calls", 0) > 0,
              "centres_equal_d14_try0_record": sorted(mine) == want_names and all(mine[n] == theirs.get(n) for n in want_names),
              "first_32_identical": all(same[:IDENTITY_REGISTERED]) and len(same) >= IDENTITY_REGISTERED}
    out = {"rule": f"identity-c{k} (D20's wrapper with D14's n500 counter swapped back in, one batch of {IDENTITY_CASES}) against "
                   f"D14's n500 try 0 by file bytes; registered: the first {IDENTITY_REGISTERED} identical",
           "a": str(a), "b": str(b), "count": k, "cases": len(want), "identical_first_32": sum(same[:IDENTITY_REGISTERED]),
           "identical_all_128": sum(same), "differing": differ, "differing_pixels_first_10": pixels,
           "layout_rows": {kk: v for kk, v in rows.items() if kk != "by_check"}, "checks": checks, "pass": all(checks.values())}
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({kk: out[kk] for kk in ("count", "identical_first_32", "identical_all_128", "pass")}), flush=True)
    if not out["pass"]:
        raise SystemExit(f"IDENTITY FAILED (count {k}): " + ", ".join(n for n, v in checks.items() if not v))


def run_pick(run, tries, which):
    use_d14_code()
    import paper1_d9_pick as d9
    install_swap()
    d9.main(["pick", "--run", run, "--tries-dir", str(tries), "--max-tries", str(N_TRIES), "--split", str(SPLIT), "--set", "evaluation",
             "--side", "touching", "--counts", "1,2,3", "--counter-checkpoint", str(COUNTER_PATH[which])])
    origins, bad = module_origins()
    if bad:
        raise SystemExit(f"D20: modules loaded from outside D14's code: {bad}")
    if (which == "n500") == bool(SWAP["adapters"]):
        raise SystemExit(f"D20: the pick with counter {which} loaded D20's adapter {SWAP['adapters']} times")
    return origins


def cmd_pick(args):
    if args.run != PICK_RUN.name:
        raise SystemExit(f"the D20 pick writes {PICK_RUN.name}")
    origins = run_pick(PICK_RUN.name, TRIES, "d20")
    s = json.loads((PICK_RUN / "summary.json").read_text())
    s["d20"] = {"counter": str(D20_COUNTER), "counter_sha256": sha_file(D20_COUNTER), "d14_commit": D14_COMMIT, "modules": origins,
                "d20_pictures_read": SWAP["reads"]}
    (PICK_RUN / "summary.json").write_text(json.dumps(s, indent=1) + "\n")


def cmd_pick_identity(args):
    if args.run != PICK_ID_RUN.name:
        raise SystemExit(f"the pick identity writes {PICK_ID_RUN.name}")
    target = PICK_ID_RUN / "pick-identity.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    run_pick(PICK_ID_RUN.name, D14_TRIES, "n500")
    mine = json.loads((PICK_ID_RUN / "picks.json").read_text())
    theirs = json.loads((D14_PICK / "picks.json").read_text())
    key = lambda p: (p["count"], p["seed"])  # noqa: E731
    fields = ("try_by_n_old", "try_by_n_both", "learned", "pixel_contact")
    tm = {key(p): p for p in theirs}
    differ = [key(p) for p in mine if key(p) not in tm or any(p[f] != tm[key(p)][f] for f in fields)]
    sm, st = (json.loads((r / "summary.json").read_text()) for r in (PICK_ID_RUN, D14_PICK))
    bytes_differ = []
    for p in mine:
        k, s = key(p)
        a, b = PICK_ID_RUN / "both" / "best-of-4" / f"count-{k}" / f"{s:06d}.png", SOURCE_DIR[REF_SET] / f"count-{k}" / f"{s:06d}.png"
        if a.read_bytes() != b.read_bytes():
            bytes_differ.append([k, s])
    checks = {"cases_626_both": len(mine) == len(theirs) == 626, "every_case_same_picks_counts_contact": not differ,
              "by_tries_equal": sm["by_tries"] == st["by_tries"], "counter_is_d14_n500": sm["counter_checkpoint"] == st["counter_checkpoint"]
              == str(N500_COUNTER), "best_of_4_pictures_byte_identical": not bytes_differ}
    out = {"rule": "paper1_d9_pick.py pick through D20's wrapper with D14's n500 counter swapped back in, over D14's n500 tries, against "
                   "paper1-d14-pick-n500: every case's picks (old and both, N = 1 to 4), learned counts and pixel contact equal, "
                   "by_tries equal, best-of-4 pictures byte-identical",
           "a": str(PICK_ID_RUN), "b": str(D14_PICK), "cases": len(mine), "cases_differing": differ[:20], "n_differing": len(differ),
           "pictures_differing": bytes_differ[:20], "checks": checks, "pass": all(checks.values())}
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("cases", "n_differing", "checks", "pass")}), flush=True)
    if not out["pass"]:
        raise SystemExit("PICK IDENTITY FAILED: " + ", ".join(n for n, v in checks.items() if not v))


# ---------------------------------------------------------------------------------------------------------------------------------------
# the sheet (imports from this file's own folder)


def sheet_modules():
    sys.path[0:0] = [str(HERE), str(HERE / "investigation")]
    import paper1_cx_blind as cx
    import paper1_cy_blind as cy
    import paper1_da_blind as da
    import paper1_sheets as sh
    import paper1_d14_tries as d14h
    return cx, cy, da, sh, d14h


def picks_of(s):
    return {(p["count"], p["seed"]): p for p in json.loads((SOURCE_PICK[s] / "picks.json").read_text())}


def pick_checks(cs):
    problems = []
    for s in SETS:
        summary = json.loads((SOURCE_PICK[s] / "summary.json").read_text())
        if (summary.get("cases") != 626 or summary.get("max_tries") != N_TRIES or summary.get("tries_dir") != str(SOURCE_TRIES[s])
                or summary.get("counter_checkpoint") != str(SOURCE_COUNTER[s])):
            problems.append(f"{s} pick summary: cases {summary.get('cases')}, max_tries {summary.get('max_tries')}, tries_dir "
                            f"{summary.get('tries_dir')}, counter {summary.get('counter_checkpoint')}")
    pid = PICK_ID_RUN / "pick-identity.json"
    if not (pid.is_file() and json.loads(pid.read_text()).get("pass")):
        problems.append(f"{pid} does not say pass")
    for k in COUNTS:
        ip = TRY_RUN / f"identity-c{k}-same" / "identity.json"
        r = json.loads(ip.read_text()) if ip.is_file() else {}
        if not r.get("pass") or r.get("identical_first_32") != IDENTITY_REGISTERED:
            problems.append(f"identity count {k}: {ip} says pass {r.get('pass')}, first 32 identical {r.get('identical_first_32')}")
        for j in range(N_TRIES):
            t = Path(str(TRIES).format(j=j)) / f"count-{k}"
            if t.resolve() != (TRY_RUN / f"d20-try{j}-c{k}" / f"count-{k}").resolve():
                problems.append(f"{t} does not resolve to d20-try{j}-c{k}")
            centres = {}
            for s in SETS:
                summ = json.loads(try_summary(s, j, k).read_text())
                b, d14b = summ.get("d13") or {}, summ.get("d14") or {}
                have = {"arm": b.get("arm"), "layout": b.get("layout"), "mismatches": (b.get("layout_rows") or {}).get("mismatches"),
                        "checkpoint": summ.get("checkpoint"), "cell": d14b.get("cell"), "layout_source": d14b.get("layout_source"),
                        "counter": summ.get("rule_counter_checkpoint"), "late_weight": summ.get("late_weight"),
                        **{kk: b.get(kk) for kk in ("placement", "guide_weight", "guide_steps")}}
                want = {"arm": "d13", "layout": "given", "mismatches": 0, "checkpoint": str(N500_CHECKPOINT), "cell": "n500",
                        "layout_source": "rule", "counter": str(SOURCE_COUNTER[s]), **D12_SETTINGS}
                if have != want:
                    problems.append(f"{s} try {j} count {k} summary: {have}")
                if s == NEW_SET and (summ.get("d20") or {}).get("counter") != "d20":
                    problems.append(f"d20-try{j}-c{k}: no d20 block naming counter d20")
                centres[s] = d14b.get("rule_centres")
            if not centres[NEW_SET] or centres[NEW_SET] != centres[REF_SET]:
                problems.append(f"try {j} count {k}: the two sets' rule centres differ")
    if problems:
        raise SystemExit("; ".join(problems[:10]))
    picks = {s: picks_of(s) for s in SETS}
    if any(sorted(v) != sorted(cs) for v in picks.values()):
        raise SystemExit("picks.json cover: " + ", ".join(f"{s} {len(v)}" for s, v in picks.items()) + f", split {len(cs)}")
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
            path = SOURCE_DIR[x] / f"count-{k}" / f"{s:06d}.png"
            tp = try_path(SOURCE_TRIES[x], k, s, j)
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
    cx, cy, da, sh, _ = sheet_modules()
    if cy.CTL != CTL:
        raise SystemExit(f"control row is {cy.CTL}")
    folder = cy.resolve(args.run)
    if (folder / "items.json").exists():
        raise SystemExit(f"{folder / 'items.json'} exists; refusing to overwrite")
    cs = cx.cases()
    if len(cs) != 626:
        raise SystemExit(f"the split holds {len(cs)} evaluation touching cases, not 626")
    for k in COUNTS:
        want = sorted(f"{s:06d}.png" for kk, s in cs if kk == k)
        got = {x: sorted(p.name for p in (SOURCE_DIR[x] / f"count-{k}").glob("*.png")) for x in SETS}
        if any(v != want for v in got.values()):
            raise SystemExit(f"count {k}: " + ", ".join(f"{x} {len(v)}" for x, v in got.items()) + f", split {len(want)}; names differ")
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
    p1dd = ROOT / "paper1-p1dd-blind-626"
    dd_ctl = sorted(it["path"] for it in json.loads((p1dd / "items.json").read_text())["items"] if it["row"] == CTL)
    if sorted(c["path"] for c in ctl) != dd_ctl:
        raise SystemExit("the 60 controls differ from P1-dd's")
    items += ctl
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), **{r: sum(it["row"] == r for it in items) for r in ROWS}, CTL: len(ctl), "cases": len(cs),
               "cases_with_a_shared_picture": sum(len(p["groups"]) < len(SETS) for p in picks.values()),
               "picked_try_histogram": {x: {str(j): sum(p[x]["try"] == j for p in picks.values()) for j in range(N_TRIES)} for x in SETS},
               "rule_for_shared_pictures": "a case where both sets' picked pictures are byte-identical shows one picture; its call "
                                           "counts for each set it stands for",
               "missing_files": len(missing),
               "control": {"touching": sum(c["truth_touching"] for c in ctl), "apart": sum(not c["truth_touching"] for c in ctl),
                           "per_count": {k: sum(c["count"] == k for c in ctl) for k in COUNTS}, "drawn_by": "paper1_cy_blind.controls()",
                           "same_as_p1dd": True},
               "sources": {**{x: str(SOURCE_DIR[x]) for x in SETS}, **{f"{x}_tries": str(SOURCE_TRIES[x]) for x in SETS},
                           **{f"{x}_counter": str(SOURCE_COUNTER[x]) for x in SETS}},
               "pick_checks": {"two_pick_summaries_with_their_counters": True, "sample_identities_first_32_per_count": True,
                               "pick_identity_against_d14_n500": True, "every_try_n500_network_rule_layouts_d12_settings": True,
                               "rule_centres_equal_between_sets": True, "tries_are_d20s": True, "each_pick_follows_the_rule": True,
                               "every_picture_byte_identical_to_its_try": True}}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        raise SystemExit(f"missing, first: {missing[:1]}")


def earlier_keys(folder):
    """Every key.json under paper1/ to three folders deep, other than this sheet's own."""
    out = []
    for pattern in ("*/key.json", "*/*/key.json", "*/*/*/key.json"):
        out += [p for p in ROOT.glob(pattern) if p.parent != folder]
    return sorted(set(out))


def cmd_build(args):
    cx, cy, da, sh, _ = sheet_modules()
    folder = cy.resolve(args.run)
    sheet, key_path = folder / sh.SHEET_DIR, folder / "key.json"
    if key_path.exists() or (sheet.exists() and any(sheet.iterdir())):
        raise SystemExit(f"{folder} already holds a sheet; never overwrite")
    items = json.loads((folder / "items.json").read_text())["items"]
    earlier, seeds_used, scanned = set(), {}, earlier_keys(folder)
    for kp in scanned:
        try:
            d = json.loads(kp.read_text())
            earlier |= {e["picture"] for e in d.get("key", [])}
            if d.get("shuffle_seed") is not None:
                seeds_used[str(kp)] = d["shuffle_seed"]
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    taken = {k: v for k, v in seeds_used.items() if v in SEED_RANGE}
    if taken:
        raise SystemExit(f"an earlier sheet used a seed in {SEED_RANGE.start} to {SEED_RANGE.stop - 1}: {taken}")
    names = [f"{n}.png" for n in sh.neutral_names(len(items), SHUFFLE_SEED)]
    clash = sorted(set(names) & (earlier | cy.earlier_names(folder)))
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
        Image.fromarray(pixels.repeat(da.SCALE, 0).repeat(da.SCALE, 1), "RGB").save(sheet / name)
        key.append({"picture": name, **item})
    key_path.write_text(json.dumps({"rule": "D20 stage 2: P1-da's brief (P1-cy contact rule and P1-cx count rules); two sets; a shared "
                                            "picture's call counts for each set it stands for", "scale": da.SCALE,
                                    "shuffle_seed": SHUFFLE_SEED, "key": key}, indent=1) + "\n")
    (folder / "name-scan.json").write_text(json.dumps({"key_files_scanned": len(scanned), "earlier_names": len(earlier),
                                                       "shuffle_seeds_seen": sorted(set(seeds_used.values())),
                                                       "seed_range_free": True, "name_clashes": 0}, indent=1) + "\n")
    print(json.dumps({"pictures": len(key), "sheet": str(sheet), "key": str(key_path), "size": 64 * da.SCALE,
                      "key_files_scanned": len(scanned), "names_checked_against_earlier_sheets": True}), flush=True)


def leak_patterns(key):
    cx, cy, da, sh, d14h = sheet_modules()
    pats = da.leak_patterns(key)
    for e in key:
        for a in e.get("also", []):
            pats[f"path {a['path']}"] = re.compile(re.escape(a["path"]))
            pats[f"path {a['try_path']}"] = re.compile(re.escape(a["try_path"]))
            pats[f"file {Path(a['try_path']).name}"] = re.compile(re.escape(Path(a["try_path"]).name))
            pats[f"seed {a['try_seed']}"] = re.compile(rf"(?<!\d){a['try_seed']}(?!\d)")
    for s in source_names(d14h) + SETS + ROWS:
        pats[f"source {s}"] = re.compile(rf"(?<![A-Za-z0-9]){re.escape(s)}(?![A-Za-z0-9])", re.I)
    return pats


def source_names(d14h):
    names = tuple(dict.fromkeys(d14h.SOURCE_NAMES + D20_NAMES))
    if "d20" in names:
        raise SystemExit("'d20' must not be a leak word: the brief names the sheet folder")
    return names


def cmd_lists(args):
    cx, cy, da, sh, d14h = sheet_modules()
    folder = cy.resolve(args.run)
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
    om = sorted(orng.sample(sorted(e["picture"] for e in key if e["row"] != CTL), math.ceil(len(main) * da.OVERLAP_PERCENT / 100)))
    oc = sorted(orng.sample(sorted(ctl), math.ceil(len(ctl) * da.OVERLAP_PERCENT / 100)))
    hm, hc = -(-len(om) // 2), -(-len(oc) // 2)
    for tag, part in (("o1", om[:hm] + oc[:hc]), ("o2", om[hm:] + oc[hc:])):
        (calls / f"list-{tag}.txt").write_text("\n".join(sorted(part)) + "\n")
        written[f"list-{tag}"] = sorted(part)
    (calls / "reviewer-brief.md").write_text(da.BRIEF.format(folder=folder, root=ROOT))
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
                     "control": "P1-cy's draw, reused", "list": LIST_SEED},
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
    cx, cy, da, sh, d14h = sheet_modules()
    folder = cy.resolve(args.run)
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
    out = {"leak_patterns": len(pats), "source_names": list(source_names(d14h)), "sheet_leak_hit_count": len(sheet_hits),
           "calls_leak_hit_count": len(calls_hits), "sheet_leak_hits": sheet_hits[:20], "calls_leak_hits": calls_hits[:20],
           "csv_in_calls": csv_in_calls, "pictures_on_sheet": len(on_sheet), "every_picture_once": listed == on_sheet,
           "list_files_match_lists_json": all(on_disk[n] == sorted(v) for n, v in assignment.items()),
           "brief_is_p1da_brief": (folder / "calls" / "reviewer-brief.md").read_text() == da.BRIEF.format(folder=folder, root=ROOT)}
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "source_names"}), flush=True)
    bad = (sheet_hits or calls_hits or csv_in_calls or not out["every_picture_once"] or not out["list_files_match_lists_json"]
           or not out["brief_is_p1da_brief"])
    raise SystemExit(1 if bad else 0)


# ---------------------------------------------------------------------------------------------------------------------------------------
# read


def outcome(new, ref):
    """The design's stage-2 lines, in order: pass, fail, inconclusive. new, ref: {'counts_right', 'contact'} on this sheet."""
    counts_fall = ref["counts_right"] - new["counts_right"]
    contact_fall = ref["contact"] - new["contact"]
    checks = {"counts_fall": counts_fall, "contact_fall": contact_fall,
              "pass_counts": counts_fall <= PASS_COUNTS_FALL, "pass_contact": contact_fall <= PASS_CONTACT_FALL,
              "fail_counts": counts_fall > FAIL_COUNTS_FALL}
    text = (f"counts right {new['counts_right']} against the reference's {ref['counts_right']} ({counts_fall} below); contact "
            f"{new['contact']} against {ref['contact']} ({contact_fall} below)")
    if checks["pass_counts"] and checks["pass_contact"]:
        return "pass", f"{text}; at most {PASS_COUNTS_FALL} and {PASS_CONTACT_FALL} below", checks
    if checks["fail_counts"]:
        return "fail", f"{text}; counts more than {FAIL_COUNTS_FALL} below", checks
    return "inconclusive", f"a trade: {text}", checks


def cmd_read(args):
    cx, cy, da, sh, _ = sheet_modules()
    import exp_f_blind as eb
    import exp_f_common as fc
    import paper1_count_read as pcr
    import paper1_sample as ps
    folder = cy.resolve(args.run)
    out_path = folder / "blind-read.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    key = json.loads((folder / "key.json").read_text())["key"]
    assignment = json.loads((folder / "lists.json").read_text())["assignment"]
    by_list, problems = {}, []
    for name, pictures in assignment.items():
        path = folder / "calls" / f"calls-{name}.csv"
        if not path.is_file():
            problems.append(f"{path.name} missing")
            continue
        with open(path, newline="") as f:
            rows = [{"picture": (r.get("picture") or "").strip(), **{k: sh.normalise(r.get(k)) for k in da.NUMBERS + da.YESNO}}
                    for r in csv.DictReader(f)]
        got = [r["picture"] for r in rows]
        if sorted(got) != sorted(pictures) or len(set(got)) != len(got):
            problems.append(f"{path.name}: pictures differ from {name}.txt ({len(got)} rows, {len(pictures)} listed)")
        bad = [r["picture"] for r in rows if not (all(r[k] in ("yes", "no") for k in da.YESNO)
                                                  and all(re.fullmatch(r"\d+", r[k] or "") for k in da.NUMBERS))]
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
           "call_rule": "list reviewer's call; contact = touching yes; counts right = (red_count, blue_count) == (k, k); a picture shared "
                        "by both sets counts for each; overlap calls for agreement and their lists' control accuracy only",
           "sets": {}}
    vec = {}
    for s in SETS:
        c = [calls[ent[s][k]["picture"]] for k in cs]
        kinds = [cx.kind(x, k[0], eb.to_int) for x, k in zip(c, cs)]
        vec[s] = {"contact": [yes(x, "touching") for x in c], "counts": [x == "right" for x in kinds]}
        out["sets"][s] = {"contact": sum(vec[s]["contact"]),
                          "contact_by_count": [sum(t for t, k in zip(vec[s]["contact"], cs) if k[0] == n) for n in COUNTS],
                          "blended": sum(yes(x, "blended") for x in c),
                          "counts_right": kinds.count("right"),
                          "counts_right_by_count": [sum(x == "right" for x, k in zip(kinds, cs) if k[0] == n) for n in COUNTS],
                          "too_many": kinds.count("too many"), "too_few": kinds.count("too few"),
                          "wrong_split": kinds.count("wrong split"),
                          "counts_right_and_contact": sum(a and b for a, b in zip(vec[s]["counts"], vec[s]["contact"]))}
    n, r = out["sets"][NEW_SET], out["sets"][REF_SET]
    word, why, checks = outcome(n, r)
    out["outcome"] = {"word": word, "why": why, "checks": checks,
                      "bar": {"pass": f"counts right (new) >= reference - {PASS_COUNTS_FALL} and contact (new) >= reference - "
                                      f"{PASS_CONTACT_FALL}",
                              "fail": f"counts right (new) < reference - {FAIL_COUNTS_FALL}",
                              "inconclusive": "anything else, reported as a trade", "order": "pass, fail, inconclusive",
                              "comparison": "D20's single-colour counter against D14's n500 counter in the step-18 removal and the pick, "
                                            "on one sheet; network, layouts, sampler and pick rule the same",
                              "source": "artifacts/notes/paper-1-investigation/review-experiment-designs.md, D20 (commit 5c51dcfb)"},
                      "prediction_deciding_nothing": PREDICTION}
    mc, mn = fc.mcnemar(vec[NEW_SET]["contact"], vec[REF_SET]["contact"]), fc.mcnemar(vec[NEW_SET]["counts"], vec[REF_SET]["counts"])
    out["paired_deciding_nothing"] = {"a": NEW_SET, "b": REF_SET,
                                      "contact": {kk: mc[kk] for kk in ("only_a", "only_b", "p_a_better", "p_b_better")},
                                      "counts_right": {kk: mn[kk] for kk in ("only_a", "only_b", "p_a_better", "p_b_better")}}
    ctl = [e for e in key if e["row"] == CTL]
    right = lambda e, c: yes(c, "touching") == e["truth_touching"]  # noqa: E731
    hits = sum(right(e, calls[e["picture"]]) for e in ctl)
    ctl_by_pic = {e["picture"]: e for e in ctl}
    per_list = {}
    for name, pictures in assignment.items():
        here = [ctl_by_pic[p] for p in pictures if p in ctl_by_pic]
        h = sum(right(e, by_list[name][e["picture"]]) for e in here)
        acc = h / len(here) if here else None
        per_list[name] = {"controls": len(here), "right": h, "accuracy": None if acc is None else round(acc, 4),
                          "flagged_below_0_85": acc is not None and acc < da.CONTROL_FLAG}
    out["control"] = {"pictures": len(ctl), "right": hits, "accuracy": round(hits / len(ctl), 4),
                      "interval_exact": cy.interval(hits, len(ctl)),
                      "touching_truth": {"n": sum(e["truth_touching"] for e in ctl),
                                         "called_touching": sum(right(e, calls[e["picture"]]) for e in ctl if e["truth_touching"])},
                      "apart_truth": {"n": sum(not e["truth_touching"] for e in ctl),
                                      "called_apart": sum(right(e, calls[e["picture"]]) for e in ctl if not e["truth_touching"])},
                      "counts_right": sum(cx.kind(calls[e["picture"]], e["count"], eb.to_int) == "right" for e in ctl),
                      "per_list": per_list, "flagged_lists": [nm for nm, v in per_list.items() if v["flagged_below_0_85"]],
                      "flag_rule": f"list control contact accuracy below {da.CONTROL_FLAG}; reported, does not change the outcome"}
    row_of = {e["picture"]: e["row"] for e in key}
    count_of = {e["picture"]: e["count"] for e in key}
    both = sorted(p for p in second if p in calls)
    same = {"touching": lambda p: calls[p]["touching"] == second[p]["touching"],
            "counts_right": lambda p: (cx.kind(calls[p], count_of[p], eb.to_int) == "right")
            == (cx.kind(second[p], count_of[p], eb.to_int) == "right"),
            "red_blue_pair": lambda p: all(eb.to_int(calls[p][f]) == eb.to_int(second[p][f]) for f in da.NUMBERS)}
    out["overlap_agreement"] = {"pictures": len(both), **{f"same_{nm}": sum(f(p) for p in both) for nm, f in same.items()},
                                "per_row": {rw: {"pictures": sum(row_of[p] == rw for p in both)} for rw in ROWS + (CTL,)}}
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    pix = {}
    for s in SETS:
        p = ps.contact(pcr.load_paths([ent[s][k]["path"] for k in cs]), empty).numpy().astype(bool)
        b = np.asarray(vec[s]["contact"], bool)
        pix[s] = {"pixel_contact": int(p.sum()), "pixel_yes_blind_yes": int((p & b).sum()), "pixel_yes_blind_no": int((p & ~b).sum()),
                  "pixel_no_blind_yes": int((~p & b).sum()), "pixel_no_blind_no": int((~p & ~b).sum())}
    out["pixel_rule_for_reference_deciding_nothing"] = pix
    auto, calls_per, removals = {}, {}, {}
    for s in SETS:
        auto[s] = json.loads((SOURCE_PICK[s] / "summary.json").read_text())["by_tries"]
        ev, rm = [], {"tried": 0, "made": 0, "undone": 0, "cases_with_a_removal_made": 0}
        for k in COUNTS:
            for j in range(N_TRIES):
                summ = json.loads(try_summary(s, j, k).read_text())
                ev.append(summ.get("evaluations_per_picture"))
                rv = summ.get("removal_log") or {}
                for kk, f in (("tried", "removals_tried"), ("made", "removals_made"), ("undone", "removals_undone"),
                              ("cases_with_a_removal_made", "cases_with_a_removal_made")):
                    rm[kk] += rv.get(f) or 0
        calls_per[s] = {"evaluations_per_picture_by_try_and_count": ev}
        removals[s] = rm
    out["automatic_reads_by_tries_deciding_nothing"] = auto
    out["network_calls_deciding_nothing"] = calls_per
    out["step18_removals_deciding_nothing"] = removals
    out["on_record"] = {"d14_n500_on_d14s_sheet": (json.loads(D14_BLIND.read_text())["sets"].get(REF_SET) if D14_BLIND.is_file()
                                                   else None),
                        "d14_blind_read": str(D14_BLIND), "stage1_check": str(STAGE1_CHECK), "stage1_d13_read": str(STAGE1_D13),
                        "picks": {s: str(SOURCE_PICK[s] / "summary.json") for s in SETS},
                        "pick_identity": str(PICK_ID_RUN / "pick-identity.json")}
    fc.write_json(out_path, out)
    print(json.dumps({k: out[k] for k in ("sets", "outcome", "paired_deciding_nothing", "overlap_agreement")}, indent=1), flush=True)
    print(json.dumps({k: out["control"][k] for k in ("right", "accuracy", "interval_exact", "flagged_lists")}), flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "sample":
        return cmd_sample(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("identity")
    p.add_argument("--run", required=True)
    p.add_argument("--count", type=int, required=True, choices=COUNTS)
    for stage in ("pick", "pick-identity", "items", "build", "lists", "recheck", "read"):
        sub.add_parser(stage).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    if args.stage == "identity":
        sys.path[0:0] = [str(HERE), str(HERE / "investigation")]
    {"identity": cmd_identity, "pick": cmd_pick, "pick-identity": cmd_pick_identity, "items": cmd_items, "build": cmd_build,
     "lists": cmd_lists, "recheck": cmd_recheck, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
