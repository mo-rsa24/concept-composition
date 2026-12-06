#!/usr/bin/env python3
"""Paper 1, D26 part 2: the correction's training seeds 1 and 2 through the paper's recipe, read blind on one sheet with seed 0
(artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D26: accuracy of the reviewers by method, and the two
other training seeds', design commit 30e73c11; the supervisor's decision of 2026-12-06 to train the two layout fine-tunes first).
Nothing here changes the design. This file is committed before any D26 fine-tune, try, pick or sheet exists and before any reviewer.

The three versions differ only in the correction's training seed and its layout fine-tune:
  seed 0   D11's fine-tune of paper1-methodA-joint4-w192-u48k-centre: paper1-d11-layout/interaction-final.pt (D15's network)
  seed 1   D11's recipe from paper1-p1am-centre-s1 (interaction.pt and centre-head.pt): paper1-d26-layout-s1/interaction-final.pt
  seed 2   the same from paper1-p1am-centre-s2: paper1-d26-layout-s2/interaction-final.pt
The fine-tunes (launch_d26.sh train) are paper1_d11_layout.py train with --start set and nothing else changed: the same plan.json
(13,000 updates, 2 micro-batches), the same draws (--seed 0), the same in-training monitor (every 1,000 updates), resumable parts of
at most 23 hours. Identity before them (launch_d26.sh checks): a zero-update run from seed 0's correction through the same code must
read D11's update-0 validation loss 0.025149 (paper1_d11_layout.py check-start, D11's own identity check); zero-update runs from
seeds 1 and 2 are read beside it and decide nothing (their own records: 0.025229 and 0.025179).

The recipe (D15's pipeline, unchanged): paper1_d15_tries.py sample --source rule, which runs paper1_d13_layout_best.py --arm d13
(D12's sampler: P1-ct's repair at step 14 and removal at step 18, late weight 0, autoguidance placement a, w 1.5, steps 23 to 31) with
the D15 rule's layouts; four tries, try 0 from the case seeds and try j from seed + 1,000,000 j, in the sampler's batches of 128 per
count; paper1_d9_pick.py pick (D9's rule) over the four tries. The only change: paper1_d13_layout_best.CHECKPOINTS['d13'] is set to
the seed's network for this process.
  sample --net {0,1,2} <paper1_d15_tries.py sample flags after --source rule>
      Writes a 'd26' block into the run's summary.json (net seed, checkpoint and its sha256).
  identity --run paper1-d26-tries-626/s0-identity-c<k>-same --count k
      Seed 0 through this wrapper (s0-identity-c<k>, the first IDENTITY_CASES = 128 cases of count k, one batch) against D15's try 0
      (paper1-d15-tries-626/rule-try0-c<k>) by file bytes: the first 32 must be identical (registered), all 128 reported; the run
      must record source rule, arm d13, D11's checkpoint, the layout given, layout_in trained, D12's settings and 0 layout-row
      mismatches. Exits 1 on a failure, so the seed 1 and 2 tries are drawn only after it passes.
Seed 0's tries and picks are D15's own (paper1-d15-tries-626, paper1-d15-pick); seeds 1 and 2 go to paper1-d26-tries-626/s<n>-try<j>-c<k>,
linked as paper1-d26-tries-626/tries-s<n>/try-<j>/count-<k>, picked into paper1-d26-pick-s<n>.

The sheet (items, build, lists, recheck): D15's, with three sets in place of two:
  training_seed_0   paper1-d15-pick/both/best-of-4
  training_seed_1   paper1-d26-pick-s1/both/best-of-4
  training_seed_2   paper1-d26-pick-s2/both/best-of-4
plus P1-dd's 60 renderer-known controls (paper1_cy_blind.controls()); a case whose picked pictures are byte-identical across sets shows
once (row same_picture_two_or_more_sets), its call counting for each. P1-da's brief word for word (counts and P1-cy's strict contact
rule), 8x nearest neighbour to 512 x 512. Name seeds: SHUFFLE_SEED 1480, names assigned by random.Random(1481), OVERLAP_SEED 1482,
1483 draws nothing, LIST_SEED 1484; no earlier key.json or script uses 1480 to 1484 (checked 2026-12-06), and every name is checked
against every earlier sheet's names at build. N_LISTS 21 lists (1,938 pictures: 626 x 3 + 60) plus overlap lists o1 and o2 (10
percent of the non-control pictures and of the controls): 23 reviewer lists. The leak check is D15's: row and set names, source
paths, file names (each picked copy and its try), case, try and scene numbers and source folder names, over sheet/ and calls/; any
hit exits 1. 'd26' itself is left out of the leak words, since the brief names the sheet folder paper1-d26-blind-626 (as D15 left out
'd15').

read (fixed here before any call; numbers only, no bar):
  call          each picture's call is its own list's reviewer's; overlap calls only for agreement and their lists' control accuracy;
                malformed or missing calls stop the read.
  per seed      counts right ((red, blue) == (k, k)), contact (touching == yes, the strict rule), too many, too few, wrong split,
                blended, both, each by count.
  across seeds  mean and range (largest minus smallest) of counts right and of contact over the three seeds. The design's rule: a
                gain between two versions is quoted only if it exceeds this spread; the paper reports the mean and the range.
  deciding nothing  paired exact McNemar between each two seeds; the automatic reads of each pick (learned counter counts right and
                pixel contact for best of 1 to 4, from each pick's summary.json), and their range; calibration controls overall, by
                truth and per list (a list below 0.85 flagged); overlap agreement; the pixel contact rule against the calls; the
                prediction.
  Writes blind-read.json; refuses to overwrite.
"""
import argparse
import hashlib
import itertools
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
import paper1_d13_tries as d13  # noqa: E402
import paper1_d15_tries as d15  # noqa: E402
import paper1_sheets as sh  # noqa: E402

ROOT = sh.PAPER1_ROOT
TRY_RUN = ROOT / "paper1-d26-tries-626"
NETS = (0, 1, 2)
LAYOUT_RUN = {1: ROOT / "paper1-d26-layout-s1", 2: ROOT / "paper1-d26-layout-s2"}
START = {0: ROOT / "paper1-methodA-joint4-w192-u48k-centre", 1: ROOT / "paper1-p1am-centre-s1", 2: ROOT / "paper1-p1am-centre-s2"}
CHECKPOINT = {0: Path(d15.D11_CHECKPOINT), 1: LAYOUT_RUN[1] / "interaction-final.pt", 2: LAYOUT_RUN[2] / "interaction-final.pt"}
TRIES = {0: d15.TRIES, 1: TRY_RUN / "tries-s1" / "try-{j}", 2: TRY_RUN / "tries-s2" / "try-{j}"}
PICK = {0: d15.PICK_RUN, 1: ROOT / "paper1-d26-pick-s1", 2: ROOT / "paper1-d26-pick-s2"}
SETS = tuple(f"training_seed_{n}" for n in NETS)
NET_OF = dict(zip(SETS, NETS))
SHARED_ROW, CTL = "same_picture_two_or_more_sets", cy.CTL
ROWS = SETS + (SHARED_ROW,)
SOURCE_DIR = {s: PICK[NET_OF[s]] / "both" / "best-of-4" for s in SETS}
N_TRIES = d15.N_TRIES                 # 4
TRY_OFFSET = d15.TRY_OFFSET           # 1,000,000
IDENTITY_CASES = 128
IDENTITY_REGISTERED = 32
D12_SETTINGS = d15.D12_SETTINGS
COUNTS = cx.COUNTS
SCALE = da.SCALE                      # 8
SHUFFLE_SEED, OVERLAP_SEED, LIST_SEED = 1480, 1482, 1484
N_LISTS = 21
OVERLAP_PERCENT = da.OVERLAP_PERCENT
NUMBERS, YESNO = da.NUMBERS, da.YESNO
CONTROL_FLAG = da.CONTROL_FLAG        # 0.85
BRIEF = da.BRIEF
PREDICTION = ("Reviewer accuracy within 0.03 between methods on counts, but not on contact. Seed range on the best version 5 to 20 "
              "counts, smaller than the automatic one-try spread of 49, because the pick and repair absorb part of it")
RULE = ("a gain between two versions is quoted only if it exceeds the spread between these three seeds; the paper reports the mean "
        "and the range across seeds")
SOURCE_NAMES = tuple(dict.fromkeys(
    d15.SOURCE_NAMES
    + ("paper1-d15-blind-626", "paper1-d26-tries-626", "paper1-d26-pick-s1", "paper1-d26-pick-s2", "paper1-d26-layout-s1",
       "paper1-d26-layout-s2", "paper1-d26-layout-checks", "paper1-d11-layout", "paper1-p1am-centre-s1", "paper1-p1am-centre-s2",
       "tries-s1", "tries-s2", "training_seed")
    + tuple(f"s{n}-try{j}-c{k}" for n in (1, 2) for j in range(N_TRIES) for k in COUNTS)
    + tuple(f"s0-identity-c{k}" for k in COUNTS)))
resolve = cy.resolve


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def try_path(n, k, s, j):
    return Path(str(TRIES[n]).format(j=j)) / f"count-{k}" / f"{s + TRY_OFFSET * j:06d}.png"


def try_summary(n, j, k):
    return (d15.TRY_RUN / f"rule-try{j}-c{k}" if n == 0 else TRY_RUN / f"s{n}-try{j}-c{k}") / "summary.json"


# ---------------------------------------------------------------------------------------------------------------------------------------
# sample, identity


def cmd_sample(argv):
    if len(argv) < 3 or argv[0] != "--net" or int(argv[1]) not in NETS:
        raise SystemExit("usage: paper1_d26_seeds.py sample --net {0,1,2} <paper1_d15_tries.py sample flags after --source rule>")
    n, rest = int(argv[1]), argv[2:]
    if "--source" in rest:
        raise SystemExit("D26 draws with the rule's layouts only; give no --source")
    ck = CHECKPOINT[n]
    if not ck.is_file():
        raise SystemExit(f"no checkpoint at {ck}")
    import paper1_d13_layout_best as pdlb
    pdlb.CHECKPOINTS["d13"] = ck
    d15.cmd_sample(["--source", "rule", *rest])
    run = rest[rest.index("--run") + 1]
    root = Path(rest[rest.index("--root") + 1]) if "--root" in rest else ROOT
    path = root / run / "summary.json"
    s = json.loads(path.read_text())
    if s.get("checkpoint") != str(ck) or (s.get("d13") or {}).get("checkpoint") != str(ck):
        raise SystemExit(f"{path}: checkpoint {s.get('checkpoint')}, expected {ck}")
    s["d26"] = {"design": "review-experiment-designs.md, D26 (commit 30e73c11)", "net_seed": n, "checkpoint": str(ck),
                "checkpoint_sha256": sha_file(ck), "start": str(START[n]), "argv": argv}
    path.write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps({"d26_net_seed": n, "checkpoint": str(ck)}), flush=True)


def cmd_identity(args):
    folder = resolve(args.run)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "identity.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    k = args.count
    a = TRY_RUN / f"s0-identity-c{k}"
    b = d15.TRY_RUN / f"rule-try0-c{k}"
    split = json.loads(cx.SPLIT.read_text())["evaluation"][f"count-{k}"]["touching"]
    seeds = sorted(split)[:IDENTITY_CASES]
    s = json.loads((a / "summary.json").read_text())
    blk, d15b, d26b = s.get("d13") or {}, s.get("d15") or {}, s.get("d26") or {}
    rows = blk.get("layout_rows") or {}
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
              "summary_source_rule": d15b.get("source") == "rule",
              "summary_net_seed_0": d26b.get("net_seed") == 0,
              "summary_arm_d13": blk.get("arm") == "d13",
              "summary_layout_given": blk.get("layout") == "given",
              "summary_layout_in_trained": blk.get("layout_in_trained") is True,
              "summary_checkpoint_d11s": s.get("checkpoint") == str(CHECKPOINT[0]),
              "summary_d12_settings": {"late_weight": s.get("late_weight"),
                                       **{kk: blk.get(kk) for kk in ("placement", "guide_weight", "guide_steps")}} == D12_SETTINGS,
              "layout_row_mismatches_zero": rows.get("mismatches") == 0 and rows.get("calls", 0) > 0,
              "first_32_identical": all(same[:IDENTITY_REGISTERED]) and len(same) >= IDENTITY_REGISTERED}
    out = {"rule": f"s0-identity-c{k} (seed 0 through paper1_d26_seeds.py sample, one batch of {IDENTITY_CASES}) against D15's try 0 "
                   f"by file bytes; registered: the first {IDENTITY_REGISTERED} cases identical",
           "a": str(a), "b": str(b), "count": k, "cases": len(want),
           "identical_first_32": sum(same[:IDENTITY_REGISTERED]), "identical_all_128": sum(same),
           "differing": differ, "differing_pixels_first_10": pixels,
           "layout_rows": {kk: v for kk, v in rows.items() if kk != "by_check"}, "checks": checks, "pass": all(checks.values())}
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({kk: out[kk] for kk in ("count", "identical_first_32", "identical_all_128", "layout_rows", "pass")}), flush=True)
    if not out["pass"]:
        raise SystemExit(f"IDENTITY FAILED (count {k}): " + ", ".join(x for x, v in checks.items() if not v))


# ---------------------------------------------------------------------------------------------------------------------------------------
# items, build, lists, recheck


def picks_of(n):
    return {(p["count"], p["seed"]): p for p in json.loads((PICK[n] / "picks.json").read_text())}


def pick_checks(cs):
    problems = []
    for n in NETS:
        summary = json.loads((PICK[n] / "summary.json").read_text())
        if summary.get("cases") != 626 or summary.get("max_tries") != N_TRIES or summary.get("tries_dir") != str(TRIES[n]):
            problems.append(f"seed {n} pick summary: cases {summary.get('cases')}, max_tries {summary.get('max_tries')}, "
                            f"tries_dir {summary.get('tries_dir')}")
    for k in COUNTS:
        ip = TRY_RUN / f"s0-identity-c{k}-same" / "identity.json"
        r = json.loads(ip.read_text()) if ip.is_file() else {}
        if not r.get("pass") or r.get("identical_first_32") != IDENTITY_REGISTERED:
            problems.append(f"identity count {k}: {ip} says pass {r.get('pass')}, first 32 identical {r.get('identical_first_32')}")
        for n in NETS:
            for j in range(N_TRIES):
                t = Path(str(TRIES[n]).format(j=j)) / f"count-{k}"
                if t.resolve() != try_summary(n, j, k).parent.joinpath(f"count-{k}").resolve():
                    problems.append(f"{t} does not resolve to {try_summary(n, j, k).parent}")
                summ = json.loads(try_summary(n, j, k).read_text())
                b = summ.get("d13") or {}
                got = {"late_weight": summ.get("late_weight"), **{x: b.get(x) for x in ("placement", "guide_weight", "guide_steps")}}
                if got != D12_SETTINGS:
                    problems.append(f"seed {n} try {j} count {k} settings: {got}")
                have = {"arm": b.get("arm"), "checkpoint": summ.get("checkpoint"), "layout": b.get("layout"),
                        "mismatches": (b.get("layout_rows") or {}).get("mismatches"), "layout_in_trained": b.get("layout_in_trained"),
                        "source": (summ.get("d15") or {}).get("source")}
                if have != {"arm": "d13", "checkpoint": str(CHECKPOINT[n]), "layout": "given", "mismatches": 0,
                            "layout_in_trained": True, "source": "rule"}:
                    problems.append(f"seed {n} try {j} count {k} summary: {have}")
                if n and (summ.get("d26") or {}).get("net_seed") != n:
                    problems.append(f"seed {n} try {j} count {k}: d26 block {summ.get('d26')}")
    if problems:
        raise SystemExit("; ".join(problems[:10]))
    picks = {n: picks_of(n) for n in NETS}
    if any(sorted(v) != sorted(cs) for v in picks.values()):
        raise SystemExit("picks.json cover: " + ", ".join(f"seed {n} {len(v)}" for n, v in picks.items()) + f", split {len(cs)}")
    out, bad = {}, []
    for k, s in cs:
        entry = {}
        for x in SETS:
            n = NET_OF[x]
            p = picks[n][(k, s)]
            j = p["try_by_n_both"][str(N_TRIES)]
            ok = [tuple(p["learned"][i]) == (k, k) for i in range(N_TRIES)]
            first_ok = next((i for i in range(N_TRIES) if ok[i]), 0)
            rl = next((i for i in range(N_TRIES) if ok[i] and p["pixel_contact"][i]), first_ok)
            if rl != j:
                bad.append(f"{x} count {k} seed {s}: picked try {j}, rule {rl}")
            path = SOURCE_DIR[x] / f"count-{k}" / f"{s:06d}.png"
            tp = try_path(n, k, s, j)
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
    dd_ctl = sorted(it["path"] for it in json.loads((d13.P1DD / "items.json").read_text())["items"] if it["row"] == CTL)
    if sorted(c["path"] for c in ctl) != dd_ctl:
        raise SystemExit("the 60 controls differ from P1-dd's")
    items += ctl
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), **{r: sum(it["row"] == r for it in items) for r in ROWS}, CTL: len(ctl), "cases": len(cs),
               "cases_with_a_shared_picture": sum(len(p["groups"]) < len(SETS) for p in picks.values()),
               "picked_try_histogram": {x: {str(j): sum(p[x]["try"] == j for p in picks.values()) for j in range(N_TRIES)} for x in SETS},
               "rule_for_shared_pictures": "a case where two or more sets' picked pictures are byte-identical shows one picture; its "
                                           "call counts for each set it stands for",
               "missing_files": len(missing),
               "control": {"source": str(cy.F08_TRUTH), "touching": sum(c["truth_touching"] for c in ctl),
                           "apart": sum(not c["truth_touching"] for c in ctl), "seed": cy.CONTROL_SEED,
                           "drawn_by": "paper1_cy_blind.controls()", "same_as_p1dd": True},
               "sources": {**{x: str(SOURCE_DIR[x]) for x in SETS}, **{f"{x}_tries": str(TRIES[NET_OF[x]]) for x in SETS},
                           **{f"{x}_checkpoint": str(CHECKPOINT[NET_OF[x]]) for x in SETS}},
               "pick_checks": {"three_pick_summaries": True, "seed_0_identities_first_32_per_count_against_d15_try0": True,
                               "every_try_records_d12_settings": D12_SETTINGS, "every_try_its_seeds_checkpoint_layout_given_zero_mismatches":
                               True, "every_try_source_rule": True, "each_pick_follows_the_rule": True,
                               "every_picture_byte_identical_to_its_try": True}}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        print("missing, first:", missing[:1])
        raise SystemExit(1)


def cmd_build(args):
    folder = resolve(args.run)
    sheet, key_path = folder / sh.SHEET_DIR, folder / "key.json"
    if key_path.exists() or (sheet.exists() and any(sheet.iterdir())):
        raise SystemExit(f"{folder} already holds a sheet; never overwrite")
    items = json.loads((folder / "items.json").read_text())["items"]
    names = [f"{x}.png" for x in sh.neutral_names(len(items), SHUFFLE_SEED)]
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
    key_path.write_text(json.dumps({"rule": "D26: P1-da's brief (P1-cy contact rule and P1-cx count rules); three sets; a shared "
                                            "picture's call counts for each set it stands for", "scale": SCALE,
                                    "shuffle_seed": SHUFFLE_SEED, "key": key}, indent=1) + "\n")
    print(json.dumps({"pictures": len(key), "sheet": str(sheet), "key": str(key_path), "size": 64 * SCALE,
                      "names_checked_against_earlier_sheets": True}), flush=True)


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
    for i, names in enumerate(lists, 1):
        (calls / f"list-{i:02d}.txt").write_text("\n".join(sorted(names)) + "\n")
        written[f"list-{i:02d}"] = sorted(names)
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
    listed = sorted(x for nm, v in written.items() if not nm.startswith("list-o") for x in v)
    row_of = {e["picture"]: e["row"] for e in key}
    csv_in_calls = sorted(p.name for p in calls.rglob("*.csv"))
    out = {"lists": {nm: {"pictures": len(v), "controls": sum(row_of[x] == CTL for x in v),
                          **{r: sum(row_of[x] == r for x in v) for r in ROWS}} for nm, v in written.items()},
           "assignment": written, "pictures_on_sheet": len(on_sheet), "pictures_listed": len(listed),
           "every_picture_once": listed == on_sheet, "sheet_holds_only_png": all(x.endswith(".png") for x in on_sheet),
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
    listed = sorted(x for nm, v in assignment.items() if not nm.startswith("list-o") for x in v)
    on_disk = {nm: sorted((folder / "calls" / f"{nm}.txt").read_text().split()) for nm in assignment}
    csv_in_calls = sorted(p.name for p in (folder / "calls").rglob("*.csv"))
    out = {"leak_patterns": len(pats), "source_names": list(SOURCE_NAMES), "sheet_leak_hit_count": len(sheet_hits),
           "calls_leak_hit_count": len(calls_hits), "sheet_leak_hits": sheet_hits[:20], "calls_leak_hits": calls_hits[:20],
           "csv_in_calls": csv_in_calls, "pictures_on_sheet": len(on_sheet), "every_picture_once": listed == on_sheet,
           "list_files_match_lists_json": all(on_disk[nm] == sorted(v) for nm, v in assignment.items()),
           "brief_is_p1da_brief": (folder / "calls" / "reviewer-brief.md").read_text() == BRIEF.format(folder=folder, root=ROOT)}
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "source_names"}), flush=True)
    bad = (sheet_hits or calls_hits or csv_in_calls or not out["every_picture_once"] or not out["list_files_match_lists_json"]
           or not out["brief_is_p1da_brief"])
    raise SystemExit(1 if bad else 0)


# ---------------------------------------------------------------------------------------------------------------------------------------
# read


def spread(values):
    return {"per_seed": values, "mean": round(sum(values) / len(values), 2), "range": max(values) - min(values),
            "smallest": min(values), "largest": max(values)}


def cmd_read(args):
    import exp_f_blind as eb
    import exp_f_common as fc
    import paper1_count_read as pcr
    import paper1_sample as ps
    folder = resolve(args.run)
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
        rows = d15.read_csv(path)
        got = [r["picture"] for r in rows]
        if sorted(got) != sorted(pictures) or len(set(got)) != len(got):
            problems.append(f"{path.name}: pictures differ from {name}.txt ({len(got)} rows, {len(pictures)} listed)")
        bad = [r["picture"] for r in rows if not d15.well_formed(r)]
        if bad:
            problems.append(f"{path.name}: {len(bad)} calls not yes/no or not a whole number, first {bad[:3]}")
        by_list[name] = {r["picture"]: r for r in rows if r["picture"] in set(pictures)}
    if problems:
        raise SystemExit("cannot read: " + "; ".join(problems))
    calls = {p: c for nm, v in by_list.items() if not nm.startswith("list-o") for p, c in v.items()}
    second = {p: c for nm, v in by_list.items() if nm.startswith("list-o") for p, c in v.items()}
    missing = [e["picture"] for e in key if e["picture"] not in calls]
    if missing:
        raise SystemExit(f"{len(missing)} pictures without a call, first {missing[:3]}")
    cs = cx.cases()
    ent = {s: {(e["count"], e["seed"]): e for e in key if s in e["sets"]} for s in SETS}
    if any(sorted(v) != sorted(cs) for v in ent.values()) or len(cs) != 626:
        raise SystemExit("a set does not cover the 626 cases")
    yes = lambda c, f: c[f] == "yes"  # noqa: E731
    out = {"sheet": str(folder), "cases": len(cs), "design": "review-experiment-designs.md, D26 (commit 30e73c11)",
           "call_rule": "list reviewer's call; contact = touching yes (strict rule); counts right = (red_count, blue_count) == (k, k); "
                        "a picture shared by two or more sets counts for each; overlap calls for agreement and their lists' control "
                        "accuracy only",
           "sets": {}, "checkpoints": {s: str(CHECKPOINT[NET_OF[s]]) for s in SETS}}
    vec = {}
    for s in SETS:
        c = [calls[ent[s][k]["picture"]] for k in cs]
        kinds = [cx.kind(x, k[0], eb.to_int) for x, k in zip(c, cs)]
        vec[s] = {"contact": [yes(x, "touching") for x in c], "counts": [x == "right" for x in kinds]}
        out["sets"][s] = {"counts_right": kinds.count("right"),
                          "counts_right_by_count": [sum(x == "right" for x, k in zip(kinds, cs) if k[0] == m) for m in COUNTS],
                          "contact": sum(vec[s]["contact"]),
                          "contact_by_count": [sum(t for t, k in zip(vec[s]["contact"], cs) if k[0] == m) for m in COUNTS],
                          "too_many": kinds.count("too many"), "too_few": kinds.count("too few"),
                          "wrong_split": kinds.count("wrong split"), "blended": sum(yes(x, "blended") for x in c),
                          "counts_right_and_contact": sum(a and b for a, b in zip(vec[s]["counts"], vec[s]["contact"]))}
    out["across_seeds"] = {"counts_right": spread([out["sets"][s]["counts_right"] for s in SETS]),
                           "contact": spread([out["sets"][s]["contact"] for s in SETS]),
                           "counts_right_and_contact": spread([out["sets"][s]["counts_right_and_contact"] for s in SETS]),
                           "rule": RULE, "prediction_deciding_nothing": PREDICTION}
    paired = {}
    for a, b in itertools.combinations(SETS, 2):
        mc, mn = fc.mcnemar(vec[a]["contact"], vec[b]["contact"]), fc.mcnemar(vec[a]["counts"], vec[b]["counts"])
        paired[f"{a}_against_{b}"] = {
            "contact": {x: mc[x] for x in ("only_a", "only_b", "p_a_better", "p_b_better")},
            "counts_right": {x: mn[x] for x in ("only_a", "only_b", "p_a_better", "p_b_better")}}
    out["paired_deciding_nothing"] = paired
    auto = {}
    for s in SETS:
        bt = json.loads((PICK[NET_OF[s]] / "summary.json").read_text())["by_tries"]
        auto[s] = {n: {"counts_right_learned": bt[n]["both"]["counts_right"], "contact_pixel": bt[n]["both"]["contact"]} for n in sorted(bt)}
    out["automatic_reads_deciding_nothing"] = {
        "per_seed": auto, "source": {s: str(PICK[NET_OF[s]] / "summary.json") for s in SETS},
        "one_try_counts_right_learned": spread([auto[s]["1"]["counts_right_learned"] for s in SETS]),
        "best_of_4_counts_right_learned": spread([auto[s]["4"]["counts_right_learned"] for s in SETS]),
        "best_of_4_contact_pixel": spread([auto[s]["4"]["contact_pixel"] for s in SETS]),
        "note": "D9's pick was made on these reads, so best of 2 to 4 here is optimistic"}
    ctl = [e for e in key if e["row"] == CTL]
    right = lambda e, c: yes(c, "touching") == e["truth_touching"]  # noqa: E731
    count_right = lambda e, c: cx.kind(c, e["count"], eb.to_int) == "right"  # noqa: E731
    hits = sum(right(e, calls[e["picture"]]) for e in ctl)
    chits = sum(count_right(e, calls[e["picture"]]) for e in ctl)
    tt = [e for e in ctl if e["truth_touching"]]
    ta = [e for e in ctl if not e["truth_touching"]]
    ctl_by_pic = {e["picture"]: e for e in ctl}
    per_list = {}
    for name, pictures in assignment.items():
        here = [ctl_by_pic[p] for p in pictures if p in ctl_by_pic]
        h = sum(right(e, by_list[name][e["picture"]]) for e in here)
        acc = h / len(here) if here else None
        per_list[name] = {"controls": len(here), "right": h, "accuracy": None if acc is None else round(acc, 4),
                          "flagged_below_0_85": acc is not None and acc < CONTROL_FLAG,
                          "counts_right": sum(count_right(e, by_list[name][e["picture"]]) for e in here)}
    out["control"] = {"source": str(cy.F08_TRUTH), "pictures": len(ctl), "right": hits, "accuracy": round(hits / len(ctl), 4),
                      "interval_exact": cy.interval(hits, len(ctl)),
                      "touching_truth": {"n": len(tt), "called_touching": sum(right(e, calls[e["picture"]]) for e in tt)},
                      "apart_truth": {"n": len(ta), "called_apart": sum(right(e, calls[e["picture"]]) for e in ta)},
                      "blended_yes": sum(yes(calls[e["picture"]], "blended") for e in ctl),
                      "counts_right": {"right": chits, "accuracy": round(chits / len(ctl), 4)},
                      "per_list": per_list, "flagged_lists": [nm for nm, v in per_list.items() if v["flagged_below_0_85"]],
                      "flag_rule": f"list control contact accuracy below {CONTROL_FLAG}; reported"}
    row_of = {e["picture"]: e["row"] for e in key}
    count_of = {e["picture"]: e["count"] for e in key}
    both = sorted(p for p in second if p in calls)
    same = {"touching": lambda p: calls[p]["touching"] == second[p]["touching"],
            "blended": lambda p: calls[p]["blended"] == second[p]["blended"],
            "counts_right": lambda p: (cx.kind(calls[p], count_of[p], eb.to_int) == "right")
            == (cx.kind(second[p], count_of[p], eb.to_int) == "right"),
            "red_blue_pair": lambda p: all(eb.to_int(calls[p][f]) == eb.to_int(second[p][f]) for f in NUMBERS)}
    out["overlap_agreement"] = {"pictures": len(both), **{f"same_{nm}": sum(f(p) for p in both) for nm, f in same.items()},
                                "per_row": {r: {"pictures": sum(row_of[p] == r for p in both),
                                                **{f"same_{nm}": sum(row_of[p] == r and f(p) for p in both) for nm, f in same.items()}}
                                            for r in ROWS + (CTL,)}}
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    pix = {}
    for s in SETS:
        p = ps.contact(pcr.load_paths([ent[s][k]["path"] for k in cs]), empty).numpy().astype(bool)
        b = np.asarray(vec[s]["contact"], bool)
        pix[s] = {"pixel_contact": int(p.sum()), "pixel_yes_blind_yes": int((p & b).sum()), "pixel_yes_blind_no": int((p & ~b).sum()),
                  "pixel_no_blind_yes": int((~p & b).sum()), "pixel_no_blind_no": int((~p & ~b).sum())}
    pc = ps.contact(pcr.load_paths([e["path"] for e in ctl]), empty).numpy().astype(bool)
    pix["controls_against_truth"] = {"right": int(sum(bool(x) == e["truth_touching"] for x, e in zip(pc, ctl))), "pictures": len(ctl)}
    out["pixel_rule_deciding_nothing"] = pix
    out["on_record"] = {"d15_blind_on_its_own_sheet": str(ROOT / "paper1-d15-blind-626" / "blind-read.json"),
                        "f02_older_recipe_blind_counts_right_seeds_0_1_2": [442, 451, 415],
                        "f02_source": str(ROOT / "paper1-exp-f04-matched-compute" / "blind-read.json")}
    fc.write_json(out_path, out)
    print(json.dumps({k: out[k] for k in ("sets", "across_seeds")}, indent=1), flush=True)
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
    for stage in ("items", "build", "lists", "recheck", "read"):
        sub.add_parser(stage).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"identity": cmd_identity, "items": cmd_items, "build": cmd_build, "lists": cmd_lists, "recheck": cmd_recheck,
     "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
