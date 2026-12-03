#!/usr/bin/env python3
"""EXP-E-02 (Paper 1 investigation, master register draft, commit 85829943): does layout repair manufacture
the best version's over-counts? The repair log joined to the blind calls, and the blind strip sheet two reviewer agents call.

The best version (B442) is the centre-head correction applied twice per step with layout repair at step 14, held 8 steps, single try,
on the 626 touching evaluation cases: rows paper1-p1af-centre-repair-c{1,2,3}/rows/ (final pictures count-<k>/<seed>.png, the repair
log repairs.jsonl, and for the 331 repaired cases repairs/count-<k>/<seed>-{before,preview,edited,after}.png). Its blind calls are the
P1-af round, paper1-p1af-blind-626 (key.json, calls/calls-list-0{1..6}.csv, one first-reviewer call per picture).

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/paper1-exp-e02-repair-audit/):
  join    table.json: blind outcome (counts right, too many, too few, right total with a wrong split) by repair action (none, added a
          copy, removed an object), with the rule that reproduces adversarial objection 8's table (a case whose actions include an
          add is "added"; one with a remove and no add is "removed"; every other case, including no-room and no-template only, is
          "none"); the 51 "too many after an added copy" cases; the 51 no-repair cases drawn to mix in (per asked count as many as
          among the 51, numpy default_rng(DRAW_SEED) over the no-repair cases of that count); the negative control (repair removed
          an object) listed beside.
  regen   GPU. The no-repair cases have no saved step-14 views, so their strips cannot be built from disk. This reruns the best
          version's sampler (paper1_layout_repair.cmd_sample, the P1-af settings, --dry-run so nothing is edited) on the drawn
          no-repair seeds of one count and saves each case's step-14 clean-picture prediction (before) and look-ahead preview, as the
          repaired cases' files were saved. Identity check (regen-check-c<k>.json): the regenerated final picture against the saved
          final picture the blind call was made on (pixels differing, largest difference in grey levels), and the step-14 plan
          against repairs.jsonl (preview counts equal, still no repair).
  build   the strips and the sheet. A strip is four panels left to right, each 64 pixels shown at 4 times size by nearest neighbour:
          1 the step-14 prediction (before), 2 the look-ahead preview, 3 the prediction after the edit (edited; for a no-repair
          case the same picture as panel 1, since nothing was edited), 4 the final picture. Strips get shuffled neutral names
          (paper1_sheets.neutral_names, --shuffle-seed); key.json sits beside sheet/, never inside; each of the two reviewers gets
          the 102 strips in an own seeded order (calls/list-a.txt, list-b.txt, with the asked count per strip), an empty calls file
          and the brief calls/reviewer-brief.md. Then paper1_sheets' leak check runs over sheet/ and calls/ (check.json); exit 1
          on any hit.
  read    after the reviewers: per reviewer and where both agree, how many of the 51 have extra_is_pasted = yes, with exact binomial
          (Clopper-Pearson) 95% intervals, the no-repair strips' pasted calls (a check that reviewers do not see pastes that are not
          there), size and shadow fit of the pastes. read.json. The verdict against the row's thresholds is the supervisor's.

  python e02_repair_audit.py join
  python e02_repair_audit.py regen --count 2 --run paper1-exp-e02-repair-audit/regen/c2
  python e02_repair_audit.py build
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PAPER1 = HERE.parent
sys.path.insert(0, str(PAPER1))
import paper1_sheets as sh  # noqa: E402  (numpy and Pillow only)

ROOT = Path("/datasets/mmolefe/poe_repair_min/paper1")
RUN = ROOT / "paper1-exp-e02-repair-audit"
ROWS = {k: ROOT / f"paper1-p1af-centre-repair-c{k}" / "rows" for k in (1, 2, 3)}
BLIND = ROOT / "paper1-p1af-blind-626"
CENTRE = ROOT / "paper1-methodA-joint4-w192-u48k-centre" / "interaction.pt"
DRAW_SEED = 20261203
SHUFFLE_SEED = 1203
GAP = 8                                         # white pixels between panels
OUTCOMES = ("counts right", "too many objects", "too few objects", "right total, wrong split")
ACTIONS = ("none", "added", "removed")
ROW_ADDED, ROW_NONE = "copy_and_over", "untouched_drawn"     # key row names; neither word appears in the brief
FIELDS = ("red_count", "blue_count", "object_pasted", "pasted_colour", "pasted_object_in_final", "extra_is_pasted",
          "pasted_size_fits", "pasted_shadow_fits")


def outcome(rc, bc, k):
    if (rc, bc) == (k, k):
        return OUTCOMES[0]
    return OUTCOMES[1] if rc + bc > 2 * k else OUTCOMES[2] if rc + bc < 2 * k else OUTCOMES[3]


def action(rec):
    kinds = {a["kind"] for a in rec.get("actions", [])}
    if not rec["repaired"]:
        return "none"
    return "added" if "add" in kinds else "removed" if "remove" in kinds else "none"


def cases():
    key = [r for r in json.loads((BLIND / "key.json").read_text())["key"] if r["row"] == "centre_repair"]
    calls = {}
    for f in sorted((BLIND / "calls").glob("calls-list-0*.csv")):
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                calls[r["picture"]] = r
    rep = {}
    for k, folder in ROWS.items():
        for line in (folder / "repairs.jsonl").read_text().splitlines():
            r = json.loads(line)
            rep[(r["count"], r["seed"])] = r
    out = []
    for it in key:
        k, s = it["count"], it["seed"]
        c = calls[it["picture"]]
        rc, bc = int(c["red_count"]), int(c["blue_count"])
        r = rep[(k, s)]
        out.append({"seed": s, "count": k, "blind_picture": it["picture"], "blind_red": rc, "blind_blue": bc,
                    "outcome": outcome(rc, bc, k), "action": action(r), "actions": r.get("actions", []),
                    "preview_counts": r.get("preview_counts"), "final": str(ROWS[k] / f"count-{k}" / f"{s:06d}.png")})
    return out


def cmd_join(args):
    RUN.mkdir(parents=True, exist_ok=True)
    rows = cases()
    table = {o: {a: sum(1 for r in rows if r["outcome"] == o and r["action"] == a) for a in ACTIONS} for o in OUTCOMES}
    added = sorted((r for r in rows if r["outcome"] == OUTCOMES[1] and r["action"] == "added"), key=lambda r: (r["count"], r["seed"]))
    removed = sorted((r for r in rows if r["outcome"] == OUTCOMES[1] and r["action"] == "removed"), key=lambda r: (r["count"], r["seed"]))
    rng = np.random.default_rng(DRAW_SEED)
    drawn = []
    for k in (1, 2, 3):
        need = sum(1 for r in added if r["count"] == k)
        pool = sorted((r for r in rows if r["action"] == "none" and r["count"] == k), key=lambda r: r["seed"])
        drawn += sorted((pool[i] for i in rng.permutation(len(pool))[:need]), key=lambda r: r["seed"])
    out = {"experiment": "EXP-E-02", "best_version_rows": {str(k): str(v) for k, v in ROWS.items()}, "blind_round": str(BLIND),
           "calls": "calls/calls-list-01 to 06 (first reviewer per picture)",
           "action_rule": "added: actions include an add; removed: a remove and no add; none: no edit (including no-room or "
                          "no-template only)",
           "outcome_rule": "counts right (k, k); too many: red + blue > 2k; too few: < 2k; right total, wrong split: = 2k otherwise",
           "table": table, "cases": len(rows), "counts_right": sum(table[OUTCOMES[0]].values()),
           "too_many_after_copy": {"n": len(added), "per_count": {str(k): sum(1 for r in added if r["count"] == k) for k in (1, 2, 3)},
                                   "cases": added},
           "no_repair_drawn": {"n": len(drawn), "rule": f"per count as many as the 51; numpy default_rng({DRAW_SEED}).permutation over "
                                                        "that count's no-repair cases in seed order", "cases": drawn},
           "negative_control_too_many_after_removal": {"n": len(removed), "cases": removed}}
    (RUN / "table.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"table": table, "added_too_many": len(added), "drawn": {str(k): sum(1 for r in drawn if r["count"] == k)
                                                                              for k in (1, 2, 3)}}, indent=1))


def cmd_regen(args):
    import torch
    import paper1_layout_repair as lr
    import paper1_sample as ps
    data = json.loads((RUN / "table.json").read_text())
    k = args.count
    seeds = [r["seed"] for r in data["no_repair_drawn"]["cases"] if r["count"] == k]
    logged = {r["seed"]: r for r in (json.loads(l) for l in (ROWS[k] / "repairs.jsonl").read_text().splitlines())}
    if not seeds:
        print(json.dumps({"count": k, "seeds": 0}))
        return
    stash = []
    plan = lr.plan_repair

    def recording_plan(p01, p_model, d_model, *rest, **kw):
        stash.append((p_model.clone(), d_model.clone()))
        return plan(p01, p_model, d_model, *rest, **kw)
    lr.plan_repair = recording_plan
    enc = {}
    to01 = lr.to01

    def recording_to01(encoder, d):
        enc["encoder"] = encoder
        return to01(encoder, d)
    lr.to01 = recording_to01
    run = args.run
    argv = ["sample", "--run", run, "--counts", str(k), "--seeds", ",".join(map(str, seeds)), "--checkpoint", str(CENTRE),
            "--repair-step", "14", "--hold", "8", "--preview-steps", "4", "--dry-run"]
    lr_args = lr.build_parser().parse_args(argv)
    lr.cmd_sample(lr_args)
    folder = ps.run_dir(lr_args)
    encoder = enc["encoder"]                        # the sampler's own decoder, caught at its first use
    if len(stash) != len(seeds):
        raise SystemExit(f"stashed {len(stash)} plans for {len(seeds)} seeds")
    rows = []
    regen_log = {json.loads(l)["seed"]: json.loads(l) for l in (folder / "repairs.jsonl").read_text().splitlines()}
    for s, (prev, d) in zip(seeds, stash):
        stem = folder / "views" / f"count-{k}" / f"{s:06d}"
        lr.save_one(encoder, d.to(ps.DEV), Path(f"{stem}-before.png"))
        lr.save_one(encoder, prev.to(ps.DEV), Path(f"{stem}-preview.png"))
        a = np.asarray(Image.open(folder / f"count-{k}" / f"{s:06d}.png").convert("RGB")).astype(int)
        b = np.asarray(Image.open(ROWS[k] / f"count-{k}" / f"{s:06d}.png").convert("RGB")).astype(int)
        diff = np.abs(a - b)
        g = regen_log[s]
        rows.append({"seed": s, "final_pixels_differing": int((diff.max(-1) > 0).sum()), "final_max_grey_levels": int(diff.max()),
                     "preview_counts_regen": g.get("preview_counts"), "preview_counts_logged": logged[s].get("preview_counts"),
                     "preview_counts_equal": g.get("preview_counts") == logged[s].get("preview_counts"),
                     "would_repair_now": bool(g.get("would_repair", False)), "repaired_logged": bool(logged[s]["repaired"])})
    check = {"count": k, "seeds": len(seeds), "device": ps.device_name(),
             "identical_finals": sum(r["final_pixels_differing"] == 0 for r in rows),
             "largest_grey_difference": max(r["final_max_grey_levels"] for r in rows),
             "largest_pixels_differing": max(r["final_pixels_differing"] for r in rows),
             "preview_counts_equal": sum(r["preview_counts_equal"] for r in rows),
             "would_repair_now": sum(r["would_repair_now"] for r in rows), "rows": rows}
    (folder / f"regen-check-c{k}.json").write_text(json.dumps(check, indent=1) + "\n")
    print(json.dumps({x: v for x, v in check.items() if x != "rows"}))


def panel(path):
    return np.asarray(Image.open(path).convert("RGB")).repeat(sh.SCALE, 0).repeat(sh.SCALE, 1)


def strip(paths):
    tiles = [panel(p) for p in paths]
    h, w = tiles[0].shape[:2]
    out = np.full((h, 4 * w + 3 * GAP, 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        out[:, i * (w + GAP): i * (w + GAP) + w] = t
    return out


BRIEF = """You are a blind reviewer looking at strips of small rendered pictures. Each strip shows one scene of simple 3D objects (cubes,
spheres, cylinders) on a grey floor, some red and some blue, at four moments of an automatic drawing process, left to right:

  panel 1  a blurry early guess of the finished scene, taken part way through the drawing;
  panel 2  a quick look-ahead of where the drawing was heading from that moment;
  panel 3  the early guess after an automatic edit. The edit may paste a copy of an object into an empty spot, may wipe an object out,
           or may change nothing at all (then panel 3 is the same picture as panel 1);
  panel 4  the finished picture.

Each panel is a 64 by 64 picture shown at 256 by 256, with a white gap between panels. Every strip was drawn to show the same number
of red objects as blue objects; your list gives that asked number per colour for each strip.

Your list (one strip per line: file name, a tab, the asked number per colour): {lists}/<LIST>.txt
The strips are in: {sheet}/<name>
Open each strip with the Read tool and look at it carefully. Open ONLY your list and those strips: do not open, list or search anything
else under /datasets/mmolefe/poe_repair_min/paper1/ (never key.json, table.json, other lists or other reviewers' calls), and do not use
any counting or image code. Your calls must come from looking.

For each strip record:
- red_count: how many separate red objects you see in panel 4. A red object partly hidden behind another counts as one. A tiny red
  speck or faint smear that is not an object does not count.
- blue_count: the same for blue objects in panel 4.
- object_pasted: yes if panel 3 shows an object that is not in panel 1 (a pasted copy), else no.
- pasted_colour: red, blue or both, the colour of what was pasted; empty when object_pasted is no.
- pasted_object_in_final: yes if the pasted object is still there as its own object in panel 4, at the place it was pasted, else no;
  empty when object_pasted is no.
- extra_is_pasted: none if panel 4 shows no colour with more objects than the asked number. Otherwise yes if, for a colour with more
  objects than asked, the pasted object of that colour is one of that colour's objects in panel 4; no if the colour over the asked
  number has no pasted object among its objects in panel 4 (including when nothing was pasted).
- pasted_size_fits: yes if the pasted object's size in panel 4 fits where it stands (objects lower in the frame are nearer the camera
  and look larger, so compare with the other objects), else no; empty when nothing pasted survives into panel 4.
- pasted_shadow_fits: yes if the pasted object in panel 4 has a shadow falling the same way as the other objects' shadows, else no;
  empty when nothing pasted survives into panel 4.

Write your calls with the Write tool, in one go at the end, to {lists}/calls-<LIST>.csv with exactly this header and one row per
strip in list order:
{header}
If the write is refused, do not try another route; say so in your final message.

Final message: the number of strips called, whether the file was written, and any genuinely ambiguous strips with a one-line reason each.
"""


def cmd_build(args):
    data = json.loads((RUN / "table.json").read_text())
    sheet, calls_dir, key_path = RUN / sh.SHEET_DIR, RUN / "calls", RUN / "key.json"
    if sheet.exists() and any(sheet.iterdir()):
        raise SystemExit(f"{sheet} is not empty; build into a fresh run")
    sheet.mkdir(parents=True, exist_ok=True)
    calls_dir.mkdir(parents=True, exist_ok=True)
    regen = RUN / "regen"
    items = []
    for r in data["too_many_after_copy"]["cases"]:
        k, s = r["count"], r["seed"]
        rep = ROWS[k] / "repairs" / f"count-{k}" / f"{s:06d}"
        items.append({"row": ROW_ADDED, "seed": s, "count": k, "side": "touching", "path": r["final"],
                      "panels": [f"{rep}-before.png", f"{rep}-preview.png", f"{rep}-edited.png", r["final"]]})
    for r in data["no_repair_drawn"]["cases"]:
        k, s = r["count"], r["seed"]
        v = regen / f"c{k}" / "views" / f"count-{k}" / f"{s:06d}"
        items.append({"row": ROW_NONE, "seed": s, "count": k, "side": "touching", "path": r["final"],
                      "panels": [f"{v}-before.png", f"{v}-preview.png", f"{v}-before.png", r["final"]]})
    missing = [p for it in items for p in it["panels"] if not Path(p).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} panels missing, first {missing[0]}")
    names = sh.neutral_names(len(items), args.shuffle_seed)
    order = list(range(len(items)))
    random.Random(args.shuffle_seed + 1).shuffle(order)
    key = []
    for name, i in zip(names, order):
        it = items[i]
        Image.fromarray(strip(it["panels"]), "RGB").save(sheet / f"{name}.png")   # from pixels: no text chunk travels with it
        key.append({"picture": f"{name}.png", **it})
    key_path.write_text(json.dumps({"experiment": "EXP-E-02", "shuffle_seed": args.shuffle_seed, "key": key}, indent=1) + "\n")
    asked = {e["picture"]: e["count"] for e in key}
    for j, reviewer in enumerate(("a", "b")):
        mine = list(names)
        random.Random(args.shuffle_seed + 10 + j).shuffle(mine)
        (calls_dir / f"list-{reviewer}.txt").write_text("".join(f"{n}.png\t{asked[n + '.png']}\n" for n in mine))
        with open(calls_dir / f"calls-list-{reviewer}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(("picture",) + FIELDS)
            for n in mine:
                w.writerow((f"{n}.png",) + ("",) * len(FIELDS))
    (calls_dir / "reviewer-brief.md").write_text(BRIEF.format(lists=calls_dir, sheet=sheet, header="picture," + ",".join(FIELDS)))
    # the leak check: paper1_sheets' patterns (row names, seeds, paths, file names) over sheet/ and calls/
    pats = sh.leak_patterns(key)
    hits = []
    for folder in (sheet, calls_dir):
        if any(p.name == "key.json" for p in folder.rglob("*")):
            hits.append(f"key.json inside {folder}")
        for path in sorted(folder.rglob("*")):
            texts = [("name", str(path.relative_to(RUN)))]
            if path.is_file():
                texts.append(("png text", sh.png_text(path)) if path.suffix.lower() == ".png" else ("content", path.read_text(errors="replace")))
            for where, text in texts:
                for label, pat in pats.items():
                    if pat.search(text):
                        hits.append(f"{path.relative_to(RUN)}: {where} carries {label}")
    report = {"strips": len(key), "patterns": len(pats), "hit_count": len(hits), "hits": hits[:50],
              "per_row": {ROW_ADDED: sum(e["row"] == ROW_ADDED for e in key), ROW_NONE: sum(e["row"] == ROW_NONE for e in key)}}
    (RUN / "check.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({x: v for x, v in report.items() if x != "hits"}))
    raise SystemExit(1 if hits else 0)


def clopper_pearson(x, n, alpha=0.05):
    from scipy.stats import beta
    lo = 0.0 if x == 0 else float(beta.ppf(alpha / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(1 - alpha / 2, x + 1, n - x))
    return [round(lo, 4), round(hi, 4)]


def cmd_read(args):
    key = {e["picture"]: e for e in json.loads((RUN / "key.json").read_text())["key"]}
    calls = {rv: sh.read_calls(RUN / "calls" / f"calls-list-{rv}.csv") for rv in ("a", "b")}
    out = {"experiment": "EXP-E-02", "reviewers": {}}
    added = [p for p, e in key.items() if e["row"] == ROW_ADDED]
    none = [p for p, e in key.items() if e["row"] == ROW_NONE]
    for rv, c in calls.items():
        yes = sum(c[p]["extra_is_pasted"] == "yes" for p in added)
        out["reviewers"][rv] = {
            "extra_is_pasted_yes_of_51": yes, "interval_95": clopper_pearson(yes, len(added)),
            "extra_is_pasted_calls_51": {v: sum(c[p]["extra_is_pasted"] == v for p in added) for v in ("yes", "no", "none", "")},
            "object_pasted_yes_51": sum(c[p]["object_pasted"] == "yes" for p in added),
            "object_pasted_yes_no_repair_51": sum(c[p]["object_pasted"] == "yes" for p in none),
            "pasted_size_fits_no": sum(c[p]["pasted_size_fits"] == "no" for p in added),
            "pasted_shadow_fits_no": sum(c[p]["pasted_shadow_fits"] == "no" for p in added)}
    both = sum(calls["a"][p]["extra_is_pasted"] == "yes" and calls["b"][p]["extra_is_pasted"] == "yes" for p in added)
    agree = sum(calls["a"][p]["extra_is_pasted"] == calls["b"][p]["extra_is_pasted"] for p in added)
    out["both_yes_of_51"] = both
    out["both_yes_interval_95"] = clopper_pearson(both, len(added))
    out["agreement_on_extra_is_pasted_51"] = agree
    out["row_thresholds"] = {"success": "30 or more", "failure": "under 15", "inconclusive": "15 to 29"}
    (RUN / "read.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("join")
    p = sub.add_parser("regen")
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--run", required=True, help="paper1-exp-e02-repair-audit/regen/c<k> (paper1_gpu.sbatch checks --run)")
    p = sub.add_parser("build")
    p.add_argument("--shuffle-seed", type=int, default=SHUFFLE_SEED)
    sub.add_parser("read")
    a = ap.parse_args(argv)
    {"join": cmd_join, "regen": cmd_regen, "build": cmd_build, "read": cmd_read}[a.stage](a)


if __name__ == "__main__":
    main()
