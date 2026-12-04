#!/usr/bin/env python3
"""Paper 1, P1-cy: a stricter blind contact read of P1-ct's single try against the joint model's tuned single try on the 626 evaluation
touching cases (supervisor page, entry 'P1-cy registered', 2026-12-04 11:53 UTC; registered before any sheet existed; no sampling,
both sets already drawn, the same pictures as P1-cx). Contact only; counts are not re-called.

The two sets (the same folders as paper1_cx_blind.py, imported from it):
  P1-ct single try      paper1-p1cu-626/rows
  tuned joint, 1 try    paper1-exp-f05-rival-tuning/final/ema0.100-0001003-g2.0-r10 (EXP-F-05's chosen setting)

The calibration control (renderer_control): 60 real renders from EXP-F-08's renderer check (paper1-exp-f08-evaluator), the 'cycle'
set f08touch (k red and k blue objects, k = 1, 2, 3, seed base 8,600,000), as its pack-renders stage squashed them to 64 pixels
(renders-64/f08touch/<index:06d>.png, the experts' Lanczos squash). Contact truth is the 'touching' field of renders-64/truth.json:
  touching   paper1_pack.near on the renderer's own per-object masks at 64 by 64 (masks/<stem>.npz, each object's visible share per
             pixel; an object pixel is one at least half covered, paper1_pack.MASK_COVER), unioned per colour: true when some red
             object pixel lies within one pixel (3 by 3, so a diagonal neighbour counts) of some blue object pixel.
It is image-space contact from the renderer's object masks, not 3D contact and not from colours. Drawn per count k: 10 renders with
touching true and 10 with touching false, among usable renders (every object at least 8 visible pixels, truth.json 'usable') with k
red and k blue, by random.Random(CONTROL_SEED).sample over the index-sorted pool; 30 touching, 30 apart. The nearest red-to-blue
mask distance (chessboard pixels, 1 = adjacent) and whether the masks share an edge are recorded per control in key.json; they guide
reading and decide nothing. Some of these renders sat on EXP-F-02's sheet as hidden controls under other names; the reviewers here
are new agents.

Sheet (fresh, nothing reused from an earlier sheet):
  pictures   every picture's 64 by 64 pixels enlarged 8 times by nearest neighbour to 512 by 512, saved from pixels (no text chunk
             travels) under a fresh letter-only name (paper1_sheets.neutral_names with SHUFFLE_SEED 1290; which item gets which name
             by random.Random(SHUFFLE_SEED + 1)); names are checked against every earlier sheet's key.json under the paper1 root and
             must not repeat one. sheet/ holds the PNGs and nothing else; key.json, items.json and lists.json sit outside it.
  lists      N_LISTS = 14 lists of 93 or 94 (about 96): the 60 controls, shuffled by random.Random(LIST_SEED), dealt in turn to lists
             1 to 14 (5, 5, 5, 5, then 4 each), then the 1,252 set pictures, shuffled by the same generator, dealt in turn from where
             the controls stopped; each list in name order. Every picture is on exactly one list.
  overlap    two second-reviewer lists, o1 and o2, 132 pictures in all (about 10 percent): random.Random(OVERLAP_SEED) samples 126 of
             the 1,252 set pictures and 6 of the 60 controls; each overlap list takes half of each, in name order.
  brief      calls/reviewer-brief.md (BRIEF below): the registered contact rule word for word, the 512 by 512 enlargement, the same
             isolation and write instructions as the earlier briefs; CSV header picture,touching,blended.
  leaks      every file name, file text and PNG text chunk under sheet/ and calls/ searched for row names, source paths, source file
             names, seeds as 6-digit stems (and 4-digit-or-more seeds as numbers), and the source folder names; check.json holds hit
             counts per folder; any hit exits 1. calls/ must hold no CSV.
  Seeds SHUFFLE_SEED 1290 (and 1291), OVERLAP_SEED 1292, CONTROL_SEED 1293, LIST_SEED 1294: none used by an earlier sheet (P1-cx
  used 1280 and 1281).

read (choices fixed here before any call exists):
  call       each picture's call is its own list's reviewer's (calls-list-NN.csv); the overlap calls (calls-list-oN.csv) are used only
             for agreement and for those lists' control accuracy. A picture without a call, a call outside yes/no, or a picture called
             twice in the main lists stops the read (exit 1) naming the pictures.
  contact    touching == yes. blended == yes is reported beside it, and so is blended yes with touching no (the brief says blended
             counts as touching; the call is read as written, not corrected).
  claim      contact higher for P1-ct than for the tuned joint, and the one-sided exact McNemar p (exp_f_common.mcnemar, P1-ct as a,
             tuned joint as b) p_a_better below MAX_P (0.05). The only claim; it decides P1-cy.
  control    accuracy of the touching call against the renderer truth: overall with an exact binomial interval, on touching truth
             and on apart truth separately, and per list (the 14 main lists and o1, o2); a list below CONTROL_FLAG (0.85) is flagged.
             With 4 or 5 controls on a list, 0.85 means every control right. Blended yes on a control is reported (none of these
             renders blends). Flags are reported; they do not change the claim.
  pixel      for reference, deciding nothing: the pixel contact rule (paper1_sample.contact, the rule QI13 states) on each set's 626
             pictures (on record: P1-ct 555, tuned joint 524) and its 2 by 2 against this read's call per set; on the controls, the
             pixel rule against the renderer truth.
  on record  P1-cx's blind contact under the occlusion field (P1-ct 558, tuned joint 554); the prediction (P1-ct ahead by 10 to 25).
  Writes blind-read.json; refuses to overwrite.

  bash launch_p1cy_blind.sh             (items, build, lists)
  python paper1_cy_blind.py read --run paper1-p1cy-blind-626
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
import paper1_sheets as sh  # noqa: E402

ROOT = sh.PAPER1_ROOT
F08 = ROOT / "paper1-exp-f08-evaluator"
F08_TRUTH = F08 / "renders-64" / "truth.json"
F08_SET = "f08touch"
CT_SET, JT_SET, CTL = cx.CT_SET, cx.JT_SET, "renderer_control"
COUNTS = cx.COUNTS
SCALE = 8                       # 64 x 64 shown at 512 x 512, nearest neighbour
SHUFFLE_SEED, OVERLAP_SEED, CONTROL_SEED, LIST_SEED = 1290, 1292, 1293, 1294
CONTROL_PER_COUNT = 10          # per count, touching and apart each: 30 + 30 = 60
N_LISTS = 14                    # 1,312 pictures, 93 or 94 per list
OVERLAP_PERCENT = 10
FIELDS = ("touching", "blended")
MAX_P = 0.05                    # claim: contact higher for P1-ct with one-sided exact McNemar p below 0.05
CONTROL_FLAG = 0.85             # a list whose control accuracy is below this is flagged
PIXEL_ON_RECORD = {CT_SET: 555, JT_SET: 524}
P1CX_BLIND_CONTACT_ON_RECORD = {CT_SET: 558, JT_SET: 554}
PREDICTION = "P1-ct ahead by 10 to 25 of 626 (QI13's inference about 19)"
SOURCE_NAMES = ("paper1-p1cu-626", "paper1-exp-f05-rival-tuning", "ema0.100-0001003-g2.0-r10", "paper1-exp-f08-evaluator",
                F08_SET, "renders-64", "p1ct", "p1cu", "joint_tuned", "rival", "exp-f05", "exp-f08", "exp_f08", "control")

BRIEF = """You are a blind reviewer deciding whether objects touch in small rendered pictures. Each picture is a 64 by 64 render of simple 3D objects (cubes, spheres, cylinders) on a grey floor, enlarged 8 times to 512 by 512 so that every original pixel is an 8 by 8 square and single pixels are visible. Some objects are red, some blue.

Your list of pictures (one file name per line): {folder}/calls/<LIST>.txt
The pictures are in: {folder}/sheet/<name>
Open each picture with the Read tool and look at it carefully. Open ONLY your list and those pictures: do not open, list or search anything else under {root}/ (never key.json, items.json, lists.json, other lists or other reviewers' calls), and do not use any code to measure the pictures. Your calls must come from looking.

The rule for touching, fixed before any picture was shown:
A red object and a blue object touch if their shapes meet with no floor-coloured (grey) pixel between them anywhere along the place they meet. A dark seam or shadow line between them still counts as touching. Any visible grey floor gap, even one pixel wide, means not touching. Purple or blended pixels where they meet are recorded separately and count as touching.

For each picture record:
- touching: yes if at least one red object touches at least one blue object by the rule above, else no.
- blended: yes if purple or blended pixels show where a red and a blue object meet, else no. A picture with blended yes is touching yes.

Write your calls with the Write tool, in one go at the end, to {folder}/calls/calls-<LIST>.csv with exactly this header and one row per picture in list order, each value yes or no:
picture,touching,blended
If the write is refused, do not try another route; say so in your final message.

Final message: the number of pictures called, whether the file was written, and any genuinely ambiguous pictures with a one-line reason each.
"""


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


# ---------------------------------------------------------------------------------------------------------------------------------------
# items


def mask_gap(index):
    """Nearest red-to-blue distance between the renderer's object masks (chessboard pixels, 1 = adjacent) and whether they share an
    edge (4-neighbour); for reading the control, deciding nothing."""
    from scipy import ndimage
    import paper1_pack as pp
    _, scene, masks = pp.read_scene(F08 / "renders" / F08_SET, F08_SET, index)
    colours = [o["color"] for o in scene["objects"]]
    red = np.any([m for m, c in zip(masks, colours) if c == "red"], axis=0)
    blue = np.any([m for m, c in zip(masks, colours) if c == "blue"], axis=0)
    d = ndimage.distance_transform_cdt(~red, metric="chessboard")
    d4 = ndimage.distance_transform_cdt(~red, metric="taxicab")
    return int(d[blue].min()), bool(d4[blue].min() <= 1), sorted({o["material"] for o in scene["objects"]})


def controls():
    truth = json.loads(F08_TRUTH.read_text())
    rng, out = random.Random(CONTROL_SEED), []
    for k in COUNTS:
        for touch in (True, False):
            pool = sorted((v for v in truth.values() if v["set"] == F08_SET and v["red"] == k and v["blue"] == k and v["usable"]
                           and v["touching"] is touch), key=lambda v: v["index"])
            if len(pool) < CONTROL_PER_COUNT:
                raise SystemExit(f"count {k}, touching {touch}: {len(pool)} usable renders, fewer than {CONTROL_PER_COUNT}")
            for v in sorted(rng.sample(pool, CONTROL_PER_COUNT), key=lambda v: v["index"]):
                gap, edge, materials = mask_gap(v["index"])
                if (gap <= 1) != touch:
                    raise SystemExit(f"{F08_SET} {v['index']}: mask distance {gap} disagrees with truth.json touching {touch}")
                out.append({"row": CTL, "sets": [CTL], "seed": v["index"], "count": k, "side": "touching" if touch else "apart",
                            "path": str(F08 / "renders-64" / F08_SET / f"{v['index']:06d}.png"), "truth_touching": touch,
                            "mask_gap_px": gap, "masks_share_edge": edge, "materials": materials, "render_seed": v["seed"]})
    return out


def cmd_items(args):
    folder = resolve(args.run)
    if (folder / "items.json").exists():
        raise SystemExit(f"{folder / 'items.json'} exists; refusing to overwrite")
    folder.mkdir(parents=True, exist_ok=True)
    items, identical = [], 0
    for k, s in cx.cases():
        ct, jt = cx.CT / f"count-{k}" / f"{s:06d}.png", cx.JT / f"count-{k}" / f"{s:06d}.png"
        identical += int(ct.is_file() and jt.is_file() and ct.read_bytes() == jt.read_bytes())
        items.append({"row": CT_SET, "sets": [CT_SET], "seed": s, "count": k, "side": "touching", "path": str(ct)})
        items.append({"row": JT_SET, "sets": [JT_SET], "seed": s, "count": k, "side": "touching", "path": str(jt)})
    ctl = controls()
    items += ctl
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), CT_SET: sum(it["row"] == CT_SET for it in items), JT_SET: sum(it["row"] == JT_SET for it in items),
               CTL: len(ctl), "cases_byte_identical": identical, "missing_files": len(missing),
               "control": {"source": str(F08_TRUTH), "pictures": str(F08 / "renders-64" / F08_SET),
                           "truth_field": "touching = paper1_pack.near(red union mask, blue union mask) on the renderer's per-object "
                                          "masks at 64 x 64 (pixel at least half covered), 3 x 3 neighbourhood",
                           "touching": sum(c["truth_touching"] for c in ctl), "apart": sum(not c["truth_touching"] for c in ctl),
                           "per_count": {k: sum(c["count"] == k for c in ctl) for k in COUNTS},
                           "touching_sharing_an_edge": sum(c["truth_touching"] and c["masks_share_edge"] for c in ctl),
                           "touching_diagonal_only": sum(c["truth_touching"] and not c["masks_share_edge"] for c in ctl),
                           "apart_gap_2px": sum(c["mask_gap_px"] == 2 for c in ctl),
                           "with_metal": sum("metal" in c["materials"] for c in ctl), "seed": CONTROL_SEED},
               "sources": {CT_SET: str(cx.CT), JT_SET: str(cx.JT)}, "compute": cx.compute()}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        print("missing, first:", missing[:1])
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# build


def earlier_names(folder):
    names = set()
    for kp in ROOT.glob("*/key.json"):
        if kp.parent == folder:
            continue
        try:
            names |= {e["picture"] for e in json.loads(kp.read_text()).get("key", [])}
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return names


def cmd_build(args):
    folder = resolve(args.run)
    sheet, key_path = folder / sh.SHEET_DIR, folder / "key.json"
    if key_path.exists() or (sheet.exists() and any(sheet.iterdir())):
        raise SystemExit(f"{folder} already holds a sheet; never overwrite")
    items = json.loads((folder / "items.json").read_text())["items"]
    names = [f"{n}.png" for n in sh.neutral_names(len(items), SHUFFLE_SEED)]
    clash = sorted(set(names) & earlier_names(folder))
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
    key_path.write_text(json.dumps({"rule": "P1-cy contact rule (BRIEF in paper1_cy_blind.py)", "scale": SCALE,
                                    "shuffle_seed": SHUFFLE_SEED, "key": key}, indent=1) + "\n")
    print(json.dumps({"pictures": len(key), "sheet": str(sheet), "key": str(key_path), "size": 64 * SCALE,
                      "names_checked_against_earlier_sheets": True}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# lists


def leak_patterns(key):
    pats = sh.leak_patterns(key)
    for s in SOURCE_NAMES:
        pats[f"source {s}"] = re.compile(rf"(?<![A-Za-z0-9]){re.escape(s)}(?![A-Za-z0-9])", re.I)
    return pats


def leak_hits(folder, sub, pats):
    hits = []
    if any(p.name in ("key.json", "items.json", "lists.json", "sets.json") for p in (folder / sub).rglob("*")):
        hits.append(f"{sub}: holds a key, items, lists or sets file")
    for path in sorted((folder / sub).rglob("*")):
        rel = str(path.relative_to(folder))
        texts = [("name", rel)]
        if path.is_file():
            texts.append(("png text", sh.png_text(path)) if path.suffix.lower() == ".png"
                         else ("content", path.read_text(errors="replace")))
        hits += [f"{rel}: {where} carries {label}" for where, text in texts for label, pat in pats.items() if pat.search(text)]
    return hits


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
        sets.setdefault(e["row"], []).append({"picture": e["picture"], "seed": e["seed"], "count": e["count"],
                                              **({"truth_touching": e["truth_touching"]} if e["row"] == CTL else {})})
    for v in sets.values():
        v.sort(key=lambda r: (r["count"], r["seed"]))
    (folder / "sets.json").write_text(json.dumps(sets, indent=1) + "\n")
    pats = leak_patterns(key)
    sheet_hits, calls_hits = leak_hits(folder, sh.SHEET_DIR, pats), leak_hits(folder, "calls", pats)
    on_sheet = sorted(p.name for p in sheet.iterdir())
    listed = sorted(x for n, v in written.items() if not n.startswith("list-o") for x in v)
    row_of = {e["picture"]: e["row"] for e in key}
    csv_in_calls = sorted(p.name for p in calls.rglob("*.csv"))
    out = {"lists": {n: {"pictures": len(v), "controls": sum(row_of[x] == CTL for x in v), CT_SET: sum(row_of[x] == CT_SET for x in v),
                         JT_SET: sum(row_of[x] == JT_SET for x in v)} for n, v in written.items()},
           "assignment": written, "pictures_on_sheet": len(on_sheet), "pictures_listed": len(listed),
           "every_picture_once": listed == on_sheet, "sheet_holds_only_png": all(n.endswith(".png") for n in on_sheet),
           "overlap": len(om) + len(oc), "overlap_controls": len(oc), "sets": {k: len(v) for k, v in sets.items()},
           "seeds": {"shuffle": SHUFFLE_SEED, "name_assignment": SHUFFLE_SEED + 1, "overlap": OVERLAP_SEED, "control": CONTROL_SEED,
                     "list": LIST_SEED},
           "leak_patterns": len(pats), "sheet_leak_hit_count": len(sheet_hits), "calls_leak_hit_count": len(calls_hits),
           "sheet_leak_hits": sheet_hits[:20], "calls_leak_hits": calls_hits[:20], "csv_in_calls": csv_in_calls}
    (folder / "lists.json").write_text(json.dumps(out, indent=1) + "\n")
    (folder / "check.json").write_text(json.dumps({k: out[k] for k in ("leak_patterns", "sheet_leak_hit_count", "calls_leak_hit_count",
                                                                       "sheet_leak_hits", "calls_leak_hits", "csv_in_calls")},
                                                  indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "assignment"}), flush=True)
    bad = sheet_hits or calls_hits or csv_in_calls or not out["every_picture_once"] or not out["sheet_holds_only_png"]
    raise SystemExit(1 if bad else 0)


# ---------------------------------------------------------------------------------------------------------------------------------------
# read


def read_csv(path):
    with open(path, newline="") as f:
        return [{"picture": (r.get("picture") or "").strip(), **{k: sh.normalise(r.get(k)) for k in FIELDS}} for r in csv.DictReader(f)]


def interval(hits, n):
    from scipy.stats import binomtest
    if not n:
        return None
    ci = binomtest(hits, n).proportion_ci(method="exact")
    return [round(ci.low, 4), round(ci.high, 4)]


def cmd_read(args):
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
        rows = read_csv(path)
        got = [r["picture"] for r in rows]
        if sorted(got) != sorted(pictures) or len(set(got)) != len(got):
            problems.append(f"{path.name}: pictures differ from {name}.txt ({len(got)} rows, {len(pictures)} listed)")
        bad = [r["picture"] for r in rows if any(r[k] not in ("yes", "no") for k in FIELDS)]
        if bad:
            problems.append(f"{path.name}: {len(bad)} calls outside yes/no, first {bad[:3]}")
        by_list[name] = {r["picture"]: r for r in rows if r["picture"] in set(pictures)}
    if problems:
        raise SystemExit("cannot read: " + "; ".join(problems))
    calls = {p: c for n, v in by_list.items() if not n.startswith("list-o") for p, c in v.items()}
    second = {p: c for n, v in by_list.items() if n.startswith("list-o") for p, c in v.items()}
    missing = [e["picture"] for e in key if e["picture"] not in calls]
    if missing:
        raise SystemExit(f"{len(missing)} pictures without a call, first {missing[:3]}")
    cs = cx.cases()
    ent = {s: {(e["count"], e["seed"]): e for e in key if e["row"] == s} for s in (CT_SET, JT_SET)}
    if any(sorted(v) != sorted(cs) for v in ent.values()) or len(cs) != 626:
        raise SystemExit("a set does not cover the 626 cases")
    yes = lambda c, f: c[f] == "yes"  # noqa: E731
    out = {"sheet": str(folder), "cases": len(cs), "call_rule": "list reviewer's call; contact = touching yes; overlap calls for "
           "agreement and their lists' control accuracy only", "sets": {}}
    vec = {}
    for s in (CT_SET, JT_SET):
        c = [calls[ent[s][k]["picture"]] for k in cs]
        vec[s] = [yes(x, "touching") for x in c]
        out["sets"][s] = {"contact": sum(vec[s]),
                          "contact_by_count": [sum(t for t, k in zip(vec[s], cs) if k[0] == n) for n in COUNTS],
                          "blended": sum(yes(x, "blended") for x in c),
                          "blended_yes_touching_no": sum(yes(x, "blended") and not yes(x, "touching") for x in c)}
    m = fc.mcnemar(vec[CT_SET], vec[JT_SET])
    ct, jt = out["sets"][CT_SET]["contact"], out["sets"][JT_SET]["contact"]
    out["paired_p1ct_vs_joint_tuned"] = {**m, "difference": ct - jt}
    out["claim"] = {"contact_higher_for_p1ct": {"p1ct": ct, "joint_tuned": jt, "difference": ct - jt, "p_p1ct_better": m["p_a_better"],
                                                "max_p": MAX_P, "holds": ct > jt and m["p_a_better"] < MAX_P},
                    "prediction_deciding_nothing": PREDICTION}
    # calibration control
    ctl = [e for e in key if e["row"] == CTL]
    right = lambda e, c: yes(c, "touching") == e["truth_touching"]  # noqa: E731
    hits = sum(right(e, calls[e["picture"]]) for e in ctl)
    tt = [e for e in ctl if e["truth_touching"]]
    ta = [e for e in ctl if not e["truth_touching"]]
    per_list = {}
    ctl_by_pic = {e["picture"]: e for e in ctl}
    for name, pictures in assignment.items():
        here = [ctl_by_pic[p] for p in pictures if p in ctl_by_pic]
        h = sum(right(e, by_list[name][e["picture"]]) for e in here)
        acc = h / len(here) if here else None
        per_list[name] = {"controls": len(here), "right": h, "accuracy": None if acc is None else round(acc, 4),
                          "flagged_below_0_85": acc is not None and acc < CONTROL_FLAG}
    out["control"] = {"source": str(F08_TRUTH), "truth": "truth.json 'touching': paper1_pack.near on the renderer's object masks",
                      "pictures": len(ctl), "right": hits, "accuracy": round(hits / len(ctl), 4), "interval_exact": interval(hits, len(ctl)),
                      "touching_truth": {"n": len(tt), "called_touching": sum(right(e, calls[e["picture"]]) for e in tt)},
                      "apart_truth": {"n": len(ta), "called_apart": sum(right(e, calls[e["picture"]]) for e in ta)},
                      "wrong_cases": [{"picture": e["picture"], "count": e["count"], "truth_touching": e["truth_touching"],
                                       "mask_gap_px": e["mask_gap_px"], "masks_share_edge": e["masks_share_edge"]}
                                      for e in ctl if not right(e, calls[e["picture"]])],
                      "blended_yes": sum(yes(calls[e["picture"]], "blended") for e in ctl),
                      "per_list": per_list, "flagged_lists": [n for n, v in per_list.items() if v["flagged_below_0_85"]],
                      "flag_rule": f"list control accuracy below {CONTROL_FLAG}; reported, does not change the claim"}
    # overlap agreement
    row_of = {e["picture"]: e["row"] for e in key}
    both = sorted(p for p in second if p in calls)
    out["overlap_agreement"] = {"pictures": len(both),
                                "same_touching": sum(calls[p]["touching"] == second[p]["touching"] for p in both),
                                "same_blended": sum(calls[p]["blended"] == second[p]["blended"] for p in both),
                                "per_row": {r: {"pictures": sum(row_of[p] == r for p in both),
                                                "same_touching": sum(row_of[p] == r and calls[p]["touching"] == second[p]["touching"]
                                                                     for p in both)} for r in (CT_SET, JT_SET, CTL)}}
    # pixel rule, for reference
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    pix = {}
    for s in (CT_SET, JT_SET):
        p = ps.contact(pcr.load_paths([ent[s][k]["path"] for k in cs]), empty).numpy().astype(bool)
        b = np.asarray(vec[s], bool)
        pix[s] = {"pixel_contact": int(p.sum()), "pixel_contact_on_record": PIXEL_ON_RECORD[s],
                  "pixel_yes_blind_yes": int((p & b).sum()), "pixel_yes_blind_no": int((p & ~b).sum()),
                  "pixel_no_blind_yes": int((~p & b).sum()), "pixel_no_blind_no": int((~p & ~b).sum())}
    pc = ps.contact(pcr.load_paths([e["path"] for e in ctl]), empty).numpy().astype(bool)
    pix["controls_against_truth"] = {"right": int(sum(bool(x) == e["truth_touching"] for x, e in zip(pc, ctl))), "pictures": len(ctl)}
    pix["rule"] = (f"paper1_sample.contact: red R - B > {ps.COLOUR_MARGIN}, blue B - R > {ps.COLOUR_MARGIN} among foreground pixels "
                   f"(any channel > {ps.MASK_THRESHOLD} from the mean empty scene); some blue pixel within 1 pixel (3 x 3) of a red one")
    out["pixel_rule_for_reference_deciding_nothing"] = pix
    out["p1cx_blind_contact_on_record"] = P1CX_BLIND_CONTACT_ON_RECORD
    fc.write_json(out_path, out)
    print(json.dumps(out, indent=1), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for stage in ("items", "build", "lists", "read"):
        sub.add_parser(stage).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"items": cmd_items, "build": cmd_build, "lists": cmd_lists, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
