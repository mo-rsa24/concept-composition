#!/usr/bin/env python3
"""EXP-F-08: evaluator validity against renderer ground truth, with hidden controls (registered at commit 85829943, used verbatim).

Question: do the blind reviewers, the learned counter and the contact rule call blending, extra objects and contact correctly when
the truth is known? Primary hypothesis: reviewers catch at least 0.9 of plain-sum blends and of renders with one extra object;
learned counter agrees with renderer counts at 0.99. Independent variable: control type (plain-sum blends 40, automatic 'mostly
purple' 40, renders with a known extra object 40, real touching renders 40). Dependent: hit rate per field; learned counter and
contact-rule accuracy on renders; owner's agreement with agents on 100 stratified pictures. Negative control: real touching renders
must read correct. Data: new renders at seed base 8,600,000; plain-sum pictures from existing runs. Success: 0.9 or more on every
control (the instrument is usable for that field). Failure: under 0.7 on a control (that field is dropped from claims).
Inconclusive: 0.7 to 0.9 (field reported with its measured error). Statistics: hit rates with exact binomial intervals; Cohen's
kappa owner against agents; learned-counter McNemar redo of 442 against 407.

What a hit is, per control and field, fixed here before any call exists:
  plainsum_blend, mostly_purple   blended field: "yes" is a hit
  extra_render                    counts field: the reviewer's (red, blue) equals the renderer's (one colour has k + 1); also
                                  reported: "caught", the call differs from (k, k) on the colour with the extra object
  touching_render                 counts field: (red, blue) equals the renderer's (k, k); blended field: "no"; occlusion field:
                                  filled and "yes" (the renders are chosen with every touching red-blue pair nearer-object-lower,
                                  paper1_pack.depth_order, so rubric parts (a) to (c) hold); contact: the field is filled
The four controls sit hidden on the shared blind sheet of EXP-F-02 and EXP-F-04 (paper1-exp-f02-blind-seeds), called by the same
reviewers under the same rubric.

Renders (CPU, paper1_render.sbatch on the batch partition, seed base 8,600,000, scene i seeded 8,600,000 + i):
  f08touch      'cycle' (k red and k blue, k = 1, 2, 3 in turn), indices 0 to 179
  f08x-r<r>b<b> one extra object: (2,1) indices 1000+, (1,2) 2000+, (3,2) 3000+, (2,3) 4000+, (4,3) 5000+, (3,4) 6000+, 12 each
A render is usable when every object shows at least MIN_VISIBLE pixels at 64 by 64 (so its truth is visible). touching_render takes,
per k, the first usable f08touch renders in index order whose red and blue masks touch (paper1_pack.near) and whose every touching
pair is nearer-object-lower (13, 13, 14); extra_render takes the first usable renders of each extra set in index order (7, 7, 7, 7, 6,
6). plainsum_blend: 13, 13, 14 drawn (random.Random(CONTROL_SEED)) from the plain-sum row at the touching evaluation seeds among the
pictures the automatic rule calls mostly purple (purple share above 0.5 inside the lone pictures' overlap). mostly_purple: 40 drawn the
same way from the automatic rule's mostly-purple pictures of five earlier versions not on this sheet (Method A twice per step, the
centre head twice per step, Method A with repair (P1-x), repair twice (P1-ah) and Method A best of 4 (P1-ao)), duplicates by pixels
removed, and any picture whose pixels equal a sheet picture's removed.

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/paper1-exp-f08-evaluator/):
  pack-renders  renders-64/<set>/<index>.png and truth.json (counts, visible pixels, touching, depth order, usable)
  controls      controls.json: the 160 control items (row, path, truth)
  instrument    instrument.json: learned counter, blob counter and contact rule against renderer truth on every usable render;
                the learned-counter McNemar redo of 442 (P1-af) against 407 (P1-ao joint with repair) on the 626
  owner-sheet   owner/: 100 stratified pictures from the built shared sheet, under their sheet names, calls-owner.csv,
                index.html and INSTRUCTIONS.md; owner-strata.json beside owner/ (outside it)
  validity      validity.json: per control and field, hits, rate, exact interval and the row's band; with owner calls, kappa
"""
import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import exp_f_common as fc  # noqa: E402
import paper1_sample as ps  # noqa: E402
import paper1_count_read as pcr  # noqa: E402
import paper1_pack as pp  # noqa: E402

ROOT = ps.PAPER1_ROOT
RUN = ROOT / "paper1-exp-f08-evaluator"
SHEET_RUN = ROOT / "paper1-exp-f02-blind-seeds"
SEED_BASE = 8_600_000
MIN_VISIBLE = 8
CONTROL_SEED = 20261205
PER_COUNT = {1: 13, 2: 13, 3: 14}
EXTRA_SETS = {"f08x-r2b1": (2, 1, 1000), "f08x-r1b2": (1, 2, 2000), "f08x-r3b2": (3, 2, 3000), "f08x-r2b3": (2, 3, 4000),
              "f08x-r4b3": (4, 3, 5000), "f08x-r3b4": (3, 4, 6000)}
EXTRA_TAKE = {"f08x-r2b1": 7, "f08x-r1b2": 7, "f08x-r3b2": 7, "f08x-r2b3": 7, "f08x-r4b3": 6, "f08x-r3b4": 6}
EXTRA_RENDERS = 12
TOUCH_SET, TOUCH_RENDERS = "f08touch", 180
PURPLE_POOL = {"method_a_twice": {k: ROOT / "paper1-methodA-joint4-w192-u48k-twice" / "rows" for k in ps.COUNTS},
               "centre_twice": {k: ROOT / "paper1-methodA-joint4-w192-u48k-centre-twice" / "rows" for k in ps.COUNTS},
               "p1x_repair": {k: ROOT / f"paper1-p1x-eval-r14-h8-c{k}" / "rows" for k in ps.COUNTS},
               "repair_twice": {k: ROOT / "paper1-p1ah-r14-18-626" / "rows" for k in ps.COUNTS},
               "method_a_best_of_4": {k: ROOT / "paper1-p1ao-best-of-n" / "best-of-4" for k in ps.COUNTS}}
PLAINSUM = ROOT / "paper1-first-row-plainsum"
CONTROL_ROWS = ("control_plainsum_blend", "control_mostly_purple", "control_extra_render", "control_touching_render")
USABLE, DROPPED = 0.9, 0.7
OWNER_STRATA = {"b442_s0": 10, "b442_s1": 10, "b442_s2": 10, "joint_repair_try0": 10, "joint_repair_later_try": 10,
                "anchor_repair": 10, "control_plainsum_blend": 10, "control_mostly_purple": 10, "control_extra_render": 10,
                "control_touching_render": 10}
OWNER_SEED = 20261206


def sha(path):
    return hashlib.sha256(np.asarray(Image.open(path).convert("RGB")).tobytes()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------------------------------
# renders


def render_sets():
    out = {TOUCH_SET: (None, None, 0, TOUCH_RENDERS)}
    for name, (r, b, start) in EXTRA_SETS.items():
        out[name] = (r, b, start, EXTRA_RENDERS)
    return out


def cmd_pack_renders(args):
    folder = ps.run_dir(args)
    truth = {}
    for name, (r, b, start, n) in render_sets().items():
        renders = RUN / "renders" / name
        for i in range(start, start + n):
            stem, scene, masks = pp.read_scene(renders, name, i)
            colours = [o["color"] for o in scene["objects"]]
            vis = [int(m.sum()) for m in masks]
            red = np.any([m for m, c in zip(masks, colours) if c == "red"], axis=0)
            blue = np.any([m for m, c in zip(masks, colours) if c == "blue"], axis=0)
            order = pp.depth_order(scene, masks)
            small = np.clip(np.round(pp.to_64(renders / "images" / f"{stem}.png") * 255), 0, 255).astype(np.uint8)   # as paper1_mixed_pack.py
            dst = folder / name / f"{i:06d}.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(small, "RGB").save(dst)
            truth[f"{name}/{i:06d}.png"] = {"set": name, "index": i, "seed": SEED_BASE + i, "red": colours.count("red"),
                                           "blue": colours.count("blue"), "visible_pixels": vis,
                                           "usable": min(vis) >= MIN_VISIBLE, "touching": pp.near(red, blue),
                                           "depth_order_pairs": order, "depth_order_ok": all(order)}
    fc.write_json(folder / "truth.json", truth)
    usable = sum(v["usable"] for v in truth.values())
    print(json.dumps({"renders": len(truth), "usable": usable,
                      "touching_usable_ok": sum(v["usable"] and v["touching"] and v["depth_order_ok"] and v["set"] == TOUCH_SET
                                                for v in truth.values())}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# controls


def purple_flags(folder_by_k, k, seeds, empty):
    pics = ps.load_pictures(folder_by_k[k] / f"count-{k}", seeds)
    rc, bc = pcr.count_objects(pics, empty)
    rows = pcr.right_read(pics, empty, k, rc, bc, pcr.lone_overlap(k, seeds, empty))
    return [r["mostly_purple"] for r in rows]


def sheet_hashes():
    """Pixel hashes of every non-control picture the shared sheet carries that exists before the F-04 tries: B442 seeds 0 to 2 and
    the anchors (the joint model's tries are not in the purple pool's sources)."""
    hs = set()
    for k in ps.COUNTS:
        for base in (ROOT / f"paper1-p1af-centre-repair-c{k}" / "rows", ROOT / f"paper1-p1am-centre-s1-repair-c{k}" / "rows",
                     ROOT / f"paper1-p1am-centre-s2-repair-c{k}" / "rows"):
            hs |= {sha(base / f"count-{k}" / f"{s:06d}.png") for s in fc.split_seeds(k)}
    for e in json.loads((ROOT / "paper1-p1aq-blind-626" / "key.json").read_text())["key"]:
        if e["row"] == "anchor_repair":
            hs.add(sha(e["path"]))
    return hs


def cmd_controls(args):
    folder = ps.run_dir(args)
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    truth = json.loads((RUN / "renders-64" / "truth.json").read_text())
    items = []
    for k in ps.COUNTS:                                            # touching renders
        pool = sorted((v for v in truth.values() if v["set"] == TOUCH_SET and v["red"] == k and v["blue"] == k and v["usable"]
                       and v["touching"] and v["depth_order_ok"]), key=lambda v: v["index"])
        if len(pool) < PER_COUNT[k]:
            raise SystemExit(f"only {len(pool)} usable touching renders at k = {k}; render more before building")
        for v in pool[:PER_COUNT[k]]:
            items.append({"row": "control_touching_render", "sets": ["control_touching_render"], "seed": v["seed"], "count": k,
                          "side": "touching", "path": str(RUN / "renders-64" / v["set"] / f"{v['index']:06d}.png"),
                          "truth": {"red": k, "blue": k, "blended": "no", "occlusion": "yes", "touching": True}})
    for name, take in EXTRA_TAKE.items():                         # one extra object
        r, b, _ = EXTRA_SETS[name]
        pool = sorted((v for v in truth.values() if v["set"] == name and v["usable"]), key=lambda v: v["index"])
        if len(pool) < take:
            raise SystemExit(f"only {len(pool)} usable renders in {name}")
        for v in pool[:take]:
            items.append({"row": "control_extra_render", "sets": ["control_extra_render"], "seed": v["seed"], "count": min(r, b),
                          "side": "touching" if v["touching"] else "apart",
                          "path": str(RUN / "renders-64" / v["set"] / f"{v['index']:06d}.png"),
                          "truth": {"red": r, "blue": b, "extra_colour": "red" if r > b else "blue", "asked": min(r, b),
                                    "touching": v["touching"]}})
    rng = random.Random(CONTROL_SEED)
    for k in ps.COUNTS:                                            # plain-sum blends
        seeds = fc.split_seeds(k)
        flags = purple_flags({k: PLAINSUM}, k, seeds, empty)
        pool = [s for s, f in zip(seeds, flags) if f]
        for s in sorted(rng.sample(pool, PER_COUNT[k])):
            items.append({"row": "control_plainsum_blend", "sets": ["control_plainsum_blend"], "seed": s, "count": k, "side": "touching",
                          "path": str(PLAINSUM / f"count-{k}" / f"{s:06d}.png"), "truth": {"blended": "yes"}})
    taken = sheet_hashes()
    pool_all, seen = {k: [] for k in ps.COUNTS}, set()
    for src, by_k in PURPLE_POOL.items():                          # automatic mostly purple, five earlier versions
        for k in ps.COUNTS:
            seeds = fc.split_seeds(k)
            for s, f in zip(seeds, purple_flags(by_k, k, seeds, empty)):
                if not f:
                    continue
                path = by_k[k] / f"count-{k}" / f"{s:06d}.png"
                h = sha(path)
                if h in seen or h in taken:
                    continue
                seen.add(h)
                pool_all[k].append((src, s, str(path)))
    pool_sizes = {k: len(v) for k, v in pool_all.items()}
    want = dict(PER_COUNT)
    short = sum(max(0, want[k] - pool_sizes[k]) for k in ps.COUNTS)
    for k in sorted(ps.COUNTS, key=lambda k: -pool_sizes[k]):     # a count with too few gives its share to the largest pools
        if short and pool_sizes[k] > want[k]:
            extra = min(short, pool_sizes[k] - want[k])
            want[k] += extra
            short -= extra
    for k in ps.COUNTS:
        want[k] = min(want[k], pool_sizes[k])
        for src, s, path in sorted(rng.sample(pool_all[k], want[k]), key=lambda x: (x[0], x[1])):
            items.append({"row": "control_mostly_purple", "sets": ["control_mostly_purple"], "seed": s, "count": k, "side": "touching",
                          "path": path, "source": src, "truth": {"blended": "yes"}})
    counts = {r: sum(i["row"] == r for i in items) for r in CONTROL_ROWS}
    fc.write_json(folder / "controls.json", {"rule": __doc__.split("Renders (CPU")[1].split("Subcommands")[0].strip(),
                                             "counts": counts, "mostly_purple_pool_per_count": pool_sizes, "items": items})
    print(json.dumps({"controls": counts, "mostly_purple_pool": pool_sizes}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# instrument


def cmd_instrument(args):
    folder = ps.run_dir(args)
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    truth = json.loads((RUN / "renders-64" / "truth.json").read_text())
    keys = [k for k, v in truth.items() if v["usable"]]
    got = fc.read_paths([RUN / "renders-64" / k for k in keys], empty)
    rows = []
    for key, lc, bc, t in zip(keys, got["learned"], got["blob"], got["contact"]):
        v = truth[key]
        rows.append({"render": key, "truth": [v["red"], v["blue"]], "touching": v["touching"], "learned": list(lc), "blob": list(bc),
                     "contact_rule": bool(t)})

    def acc(sel):
        n = len(sel)
        both_l = sum(r["learned"] == r["truth"] for r in sel)
        both_b = sum(r["blob"] == r["truth"] for r in sel)
        colour_l = sum((r["learned"][0] == r["truth"][0]) + (r["learned"][1] == r["truth"][1]) for r in sel)
        colour_b = sum((r["blob"][0] == r["truth"][0]) + (r["blob"][1] == r["truth"][1]) for r in sel)
        contact = sum(r["contact_rule"] == r["touching"] for r in sel)
        return {"renders": n, "learned_both_right": both_l, "learned_both_rate": round(both_l / n, 4), "learned_both_ci": fc.binom_ci(both_l, n),
                "learned_per_colour_rate": round(colour_l / (2 * n), 4), "blob_both_right": both_b, "blob_both_rate": round(both_b / n, 4),
                "blob_per_colour_rate": round(colour_b / (2 * n), 4), "contact_rule_agrees": contact,
                "contact_rule_rate": round(contact / n, 4), "contact_rule_ci": fc.binom_ci(contact, n),
                "contact_rule_on_touching": sum(r["contact_rule"] for r in sel if r["touching"]),
                "touching": sum(r["touching"] for r in sel)}
    controls = {(i["path"]) for i in json.loads((RUN / "controls" / "controls.json").read_text())["items"]
                if i["row"] in ("control_extra_render", "control_touching_render")}
    out = {"min_visible_pixels": MIN_VISIBLE, "all_usable_renders": acc(rows),
           "equal_touching_set": acc([r for r in rows if r["render"].startswith(TOUCH_SET + "/")]),
           "extra_object_sets": acc([r for r in rows if r["render"].startswith("f08x-")]),
           "the_80_controls": acc([r for r in rows if str(RUN / "renders-64" / r["render"]) in controls]), "rows": rows}
    cases = [(k, s) for k in ps.COUNTS for s in fc.split_seeds(k)]
    b442 = []
    for k in ps.COUNTS:
        b442 += fc.read_folder(ROOT / f"paper1-p1af-centre-repair-c{k}" / "rows", [c for c in cases if c[0] == k], empty)
    joint = fc.read_folder(ROOT / "paper1-p1ao-joint-repair" / "rows", cases, empty)
    out["learned_counter_mcnemar_442_vs_407"] = {
        "a": "B442 (paper1-p1af-centre-repair-c<k>/rows)", "b": "joint with repair (paper1-p1ao-joint-repair/rows)",
        "counts_right": fc.mcnemar([r["right_learned"] for r in b442], [r["right_learned"] for r in joint]),
        "sign_flip": fc.sign_flip([r["right_learned"] for r in b442], [r["right_learned"] for r in joint], [c[1] for c in cases]),
        "blob_counts_right": fc.mcnemar([r["right_blob"] for r in b442], [r["right_blob"] for r in joint]),
        "contact_pixel": fc.mcnemar([r["contact"] for r in b442], [r["contact"] for r in joint])}
    fc.write_json(folder / "instrument.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the owner's 100


INSTRUCTIONS = """# Calling 100 pictures by hand

This takes about an hour. Your calls are compared with the reviewer agents' calls on the same pictures, to measure whether the
agents can be trusted. Nobody else sees which picture is which until your calls are in.

## What you have

- `pictures/`: 100 small renders of red and blue objects on a grey floor, each shown 4 times larger than drawn. The file names are
  random letters and say nothing about where a picture came from.
- `index.html`: all 100 pictures on one page in file order, each with its name under it. Open it in a browser.
- `calls-owner.csv`: one row per picture, in the same order, with four empty columns for you to fill.

## What to look at, for each picture

1. **red_count**: how many separate red objects you see. A red object partly hidden behind another still counts as one. A red and
   a blue object that touch count as one each. A tiny speck or faint smear that is not an object does not count. A blob that looks
   like two objects merged counts as what it most looks like.
2. **blue_count**: the same for blue objects.
3. **blended_band**: `yes` if a purple or blended strip shows where a red object and a blue object meet, otherwise `no`.
4. **occlusion_correct**: only when a red object meets a blue one. `yes` if all three hold: (a) one sits cleanly in front of the
   other, with no purple or blended pixels and neither showing through the other; (b) the object in front is the one whose base
   sits lower in the frame, nearer the camera; (c) the two still touch. Otherwise `no`. Leave it empty when no red object meets a
   blue one.

## How to record

Fill `calls-owner.csv` in any spreadsheet or text editor: numbers for the two counts, `yes` or `no` for the other two, empty where
the rule says empty. Keep the header and the row order. Do not open any other file in the run folders (no key, no lists, no other
calls) until you have finished: the comparison only means something if your calls come from looking.

When done, save the file in place and tell the supervisor session it is filled. It runs
`exp_f08_evaluator.py validity`, which compares your calls with the agents' field by field (Cohen's kappa).

## Where it lives

On the cluster: `{owner}`. On the laptop, after
`scripts/cluster.sh pull outputs/paper1/paper1-exp-f08-evaluator`, the same folder is under
`outputs/paper1/paper1-exp-f08-evaluator/owner/`; copy your filled `calls-owner.csv` back to the cluster path above.
"""


def cmd_owner_sheet(args):
    folder = ps.run_dir(args)
    owner = folder / "owner"
    if owner.exists() and any(owner.iterdir()):
        raise SystemExit(f"{owner} is not empty")
    key = json.loads((SHEET_RUN / "key.json").read_text())["key"]
    by = {s: [] for s in OWNER_STRATA}
    for e in key:
        sets = e.get("sets", [e["row"]])
        if e["row"] == "joint_repair_tries":
            by["joint_repair_try0" if e.get("try") == 0 else "joint_repair_later_try"].append(e)
        elif e["row"] in by:
            by[e["row"]].append(e)
        elif any(s in by for s in sets):
            by[next(s for s in sets if s in by)].append(e)
    rng = random.Random(OWNER_SEED)
    chosen = []
    for s, n in OWNER_STRATA.items():
        pool = sorted(by[s], key=lambda e: e["picture"])
        if len(pool) < n:
            raise SystemExit(f"stratum {s} has {len(pool)} pictures, needs {n}")
        chosen += [(s, e) for e in rng.sample(pool, n)]
    chosen.sort(key=lambda x: x[1]["picture"])
    (owner / "pictures").mkdir(parents=True)
    for _, e in chosen:
        shutil.copyfile(SHEET_RUN / "sheet" / e["picture"], owner / "pictures" / e["picture"])
    with open(owner / "calls-owner.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("picture", "red_count", "blue_count", "blended_band", "occlusion_correct"))
        for _, e in chosen:
            w.writerow((e["picture"], "", "", "", ""))
    tiles = "\n".join(f'<figure><img src="pictures/{e["picture"]}" width="256"><figcaption>{e["picture"]}</figcaption></figure>'
                      for _, e in chosen)
    (owner / "index.html").write_text("<!doctype html><meta charset='utf-8'><title>Owner calls</title><style>body{font-family:sans-serif;"
                                      "margin:16px}figure{display:inline-block;margin:6px}figcaption{font-family:monospace;font-size:12px}"
                                      f"</style>\n<h1>100 pictures, in file order</h1>\n<p>Read INSTRUCTIONS.md first.</p>\n{tiles}\n")
    (owner / "INSTRUCTIONS.md").write_text(INSTRUCTIONS.format(owner=owner))
    fc.write_json(folder / "owner-strata.json", {"seed": OWNER_SEED, "strata": OWNER_STRATA,
                                                 "pictures": [{"picture": e["picture"], "stratum": s} for s, e in chosen]})
    print(json.dumps({"owner_pictures": len(chosen), "folder": str(owner)}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# validity (after the calls)


def band(rate):
    if rate is None:
        return None
    return "usable (0.9 or more)" if rate >= USABLE else ("dropped (under 0.7)" if rate < DROPPED else "reported with its error (0.7 to 0.9)")


def norm(v):
    v = (v or "").strip().lower()
    return {"y": "yes", "n": "no", "true": "yes", "false": "no"}.get(v, v)


def to_int(v):
    try:
        return int(str(v).strip())
    except ValueError:
        return None


def cmd_validity(args):
    folder = ps.run_dir(args)
    sys.path.insert(0, str(HERE))
    import exp_f_blind as fb
    calls = fb.merged_calls(SHEET_RUN)
    key = {e["picture"]: e for e in json.loads((SHEET_RUN / "key.json").read_text())["key"]}
    out = {"bands": {"usable": USABLE, "dropped_below": DROPPED}, "controls": {}}
    for row in CONTROL_ROWS:
        items = [e for e in key.values() if e["row"] == row]
        got = [(e, calls.get(e["picture"])) for e in items]
        missing = sum(c is None for _, c in got)
        got = [(e, c) for e, c in got if c is not None]
        fields = {}
        if row in ("control_plainsum_blend", "control_mostly_purple"):
            fields["blended"] = [norm(c["blended_band"]) == "yes" for _, c in got]
        if row == "control_extra_render":
            fields["counts_exact"] = [(to_int(c["red_count"]), to_int(c["blue_count"])) == (e["truth"]["red"], e["truth"]["blue"])
                                      for e, c in got]
            fields["extra_caught"] = [to_int(c["red_count" if e["truth"]["extra_colour"] == "red" else "blue_count"]) != e["truth"]["asked"]
                                      for e, c in got]
        if row == "control_touching_render":
            fields["counts_exact"] = [(to_int(c["red_count"]), to_int(c["blue_count"])) == (e["truth"]["red"], e["truth"]["blue"])
                                      for e, c in got]
            fields["blended_no"] = [norm(c["blended_band"]) == "no" for _, c in got]
            fields["contact_filled"] = [norm(c["occlusion_correct"]) != "" for _, c in got]
            fields["occlusion_yes"] = [norm(c["occlusion_correct"]) == "yes" for _, c in got]
        out["controls"][row] = {"pictures": len(items), "calls_missing": missing, "fields": {
            f: {"hits": int(sum(v)), "n": len(v), "rate": round(sum(v) / len(v), 4) if v else None, "ci95": fc.binom_ci(int(sum(v)), len(v)),
                "band": band(sum(v) / len(v) if v else None)} for f, v in fields.items()}}
    owner_path = folder / "owner" / "calls-owner.csv"
    if owner_path.exists():
        with open(owner_path, newline="") as f:
            owner = {r["picture"]: r for r in csv.DictReader(f)}
        filled = {p: r for p, r in owner.items() if any((r.get(x) or "").strip() for x in ("red_count", "blue_count", "blended_band"))}
        if filled:
            both = [p for p in filled if p in calls]
            out["owner"] = {"filled": len(filled), "with_agent_calls": len(both), "kappa": {}, "agreement": {}}
            for field in ("red_count", "blue_count", "blended_band", "occlusion_correct"):
                x = [norm(filled[p][field]) for p in both]
                y = [norm(calls[p][field]) for p in both]
                k = fc.kappa(x, y)
                out["owner"]["kappa"][field] = None if k is None else round(k, 4)
                out["owner"]["agreement"][field] = round(sum(a == b for a, b in zip(x, y)) / max(1, len(both)), 4)
            rights = [(to_int(filled[p]["red_count"]) == key[p]["count"] and to_int(filled[p]["blue_count"]) == key[p]["count"],
                       to_int(calls[p]["red_count"]) == key[p]["count"] and to_int(calls[p]["blue_count"]) == key[p]["count"]) for p in both]
            k = fc.kappa([a for a, _ in rights], [b for _, b in rights])
            out["owner"]["kappa"]["counts_right"] = None if k is None else round(k, 4)
    instr = RUN / "instrument" / "instrument.json"
    if instr.exists():
        out["instrument"] = {k: v for k, v in json.loads(instr.read_text()).items() if k != "rows"}
    fc.write_json(folder / "validity.json", out)
    print(json.dumps(out, indent=1), flush=True)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for name in ("pack-renders", "controls", "instrument", "owner-sheet", "validity"):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True)
        p.add_argument("--root", default=str(ROOT))
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"pack-renders": cmd_pack_renders, "controls": cmd_controls, "instrument": cmd_instrument, "owner-sheet": cmd_owner_sheet,
     "validity": cmd_validity}[args.stage](args)


if __name__ == "__main__":
    main()
