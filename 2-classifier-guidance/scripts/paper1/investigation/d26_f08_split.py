#!/usr/bin/env python3
"""Paper 1, D26 part 1: EXP-F-08's reviewer accuracy against its anchors, split by method and by kind of call
(artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D26: accuracy of the reviewers by method, and the two
other training seeds', design commit 30e73c11). Nothing here changes the design or EXP-F-08's calls; CPU, saved files only.

The calls. Every reviewer call is from the shared blind sheet of EXP-F-02, F-04 and F-08 (paper1-exp-f02-blind-seeds, 2,982 pictures,
24 main lists and 2 overlap lists), main list calls only (exp_f_blind.merged_calls), never re-called here.

The two methods, by the sheet's key rows:
  best_version   b442_s0, b442_s1, b442_s2 (the best version at training seeds 0, 1 and 2; 626 each); seed 0 alone also reported
  joint          joint_repair_tries (the joint model with layout repair, every saved try on the sheet, 818); try 0 alone also reported

The kinds of call, per picture asked for k red and k blue (fixed here before this reader ran):
  too_few    red < k or blue < k
  too_many   red > k or blue > k
  contact    a red object meets a blue one: for a reviewer, occlusion_correct filled (exp_f_blind.touching); for the owner the same
             field; for a render, the renderer's 'touching'; for the pixel rule, paper1_sample.contact
For each kind the reviewer's yes/no is compared with the anchor's yes/no on the same picture: agreement = share of pictures where the
two are equal, with the full 2 by 2 table and an exact binomial 95 percent interval.

The anchors (D26's wording: renders of known answer and the owner's hand calls):
  renders     control_extra_render (40, one colour has k + 1) and control_touching_render (40, k and k, touching) from EXP-F-08. Their
              asked k is the renderer's 'asked' (extra) or its count (touching). These renders belong to neither method, so they are
              reported once, as 'no method', never inside a method's row.
  owner       the owner's hand calls in paper1-exp-f08-evaluator/owner/calls-owner.csv and paper1-d26-anchors/owner/calls-owner.csv,
              each picture's method from that sheet's key. A row with no count filled is not a hand call.
Deciding nothing, and labelled as not an anchor: the reviewer against the pixel contact rule (0.970 agreement with the renderer in
EXP-F-08) and against the learned counter (paper1-p1ai-counter/counter.pt, 0.986 both colours right on renders), per method and kind;
and the overlap lists' second reviewer against the main reviewer, per method and kind.

  split     writes paper1-d26-f08-split/split.json (refuses to overwrite unless --out names a new file)
  anchors   writes paper1-d26-anchors/: owner/ (pictures, calls-owner.csv, index.html, list.txt, INSTRUCTIONS.md) and key.json beside
            owner/ (outside it). PER_METHOD pictures per method from the shared sheet, excluding every picture already on the F-08
            owner sheet, stratified evenly over count (and, for the best version, over training seed), drawn by
            random.Random(ANCHOR_SEED). Refuses to overwrite.
"""
import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import exp_f_blind as fb  # noqa: E402
import exp_f_common as fc  # noqa: E402
import paper1_sample as ps  # noqa: E402

ROOT = ps.PAPER1_ROOT
SHEET_RUN = ROOT / "paper1-exp-f02-blind-seeds"
F08_RUN = ROOT / "paper1-exp-f08-evaluator"
SPLIT_RUN = ROOT / "paper1-d26-f08-split"
ANCHOR_RUN = ROOT / "paper1-d26-anchors"
COUNTER = ROOT / "paper1-p1ai-counter" / "counter.pt"
METHODS = {"best_version": ("b442_s0", "b442_s1", "b442_s2"), "joint": ("joint_repair_tries",)}
SUBSETS = {"best_version_seed0": lambda e: e["row"] == "b442_s0", "joint_try0": lambda e: e["row"] == "joint_repair_tries" and e.get("try") == 0}
RENDER_ROWS = ("control_extra_render", "control_touching_render")
KINDS = ("too_few", "too_many", "contact")
PER_METHOD = 50
ANCHOR_SEED = 2612260
RULE_GAP = 0.03   # the design's rule: no method comparison is quoted where accuracy differs by more than this on that kind


def to_int(v):
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return None


def kinds_of_call(call, k):
    """Reviewer or owner call -> {kind: bool}, or None when a count is missing."""
    r, b = to_int(call.get("red_count")), to_int(call.get("blue_count"))
    if r is None or b is None:
        return None
    return {"too_few": r < k or b < k, "too_many": r > k or b > k, "contact": (call.get("occlusion_correct") or "").strip() != ""}


def compare(pairs):
    """pairs: list of (reviewer_kinds, anchor_kinds). Per kind: agreement, interval and the 2 by 2 table."""
    out = {"n": len(pairs)}
    for kind in KINDS:
        t = {"reviewer_yes_anchor_yes": 0, "reviewer_yes_anchor_no": 0, "reviewer_no_anchor_yes": 0, "reviewer_no_anchor_no": 0}
        for rv, an in pairs:
            t[f"reviewer_{'yes' if rv[kind] else 'no'}_anchor_{'yes' if an[kind] else 'no'}"] += 1
        agree = t["reviewer_yes_anchor_yes"] + t["reviewer_no_anchor_no"]
        out[kind] = {"agreement": round(agree / len(pairs), 4) if pairs else None, "agree": agree, "ci95": fc.binom_ci(agree, len(pairs)),
                     "table": t}
    return out


def method_of(e):
    for m, rows in METHODS.items():
        if e["row"] in rows:
            return m
    return None


def gaps(per_method):
    a, b = per_method.get("best_version"), per_method.get("joint")
    out = {}
    for kind in KINDS:
        x = a and a.get(kind, {}).get("agreement")
        y = b and b.get(kind, {}).get("agreement")
        out[kind] = None if x is None or y is None else {"best_version_minus_joint": round(x - y, 4),
                                                          "absolute_difference_above_0.03": abs(x - y) > RULE_GAP}
    return out


def owner_calls(path):
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        rows = {r["picture"].strip(): r for r in csv.DictReader(f)}
    return {p: r for p, r in rows.items() if to_int(r.get("red_count")) is not None and to_int(r.get("blue_count")) is not None}


def cmd_split(args):
    out_path = Path(args.out) if args.out else SPLIT_RUN / "split.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; never overwrite")
    key = json.loads((SHEET_RUN / "key.json").read_text())["key"]
    by_pic = {e["picture"]: e for e in key}
    calls = fb.merged_calls(SHEET_RUN)
    second = fb.read_list_calls(SHEET_RUN / "calls", "overlap")
    res = {"design": "D26 part 1", "design_commit": "30e73c11", "sheet": str(SHEET_RUN), "kinds": list(KINDS), "rule_gap": RULE_GAP,
           "methods": {m: list(r) for m, r in METHODS.items()}}

    # 1. renders of known answer (no method)
    pairs, per_row = [], {}
    for row in RENDER_ROWS:
        rp = []
        for e in (e for e in key if e["row"] == row):
            t = e["truth"]
            k = t["asked"] if row == "control_extra_render" else t["red"]
            c = calls.get(e["picture"])
            rv = c and kinds_of_call(c, k)
            if rv is None:
                continue
            an = {"too_few": t["red"] < k or t["blue"] < k, "too_many": t["red"] > k or t["blue"] > k, "contact": bool(t["touching"])}
            rp.append((rv, an))
        per_row[row] = compare(rp)
        pairs += rp
    res["anchor_renders_no_method"] = {"pooled": compare(pairs), "by_row": per_row,
                                       "note": "renders belong to neither method; one row, never split"}

    # 2. owner's hand calls, per method
    owner = {}
    sheets = {"f08_owner_sheet": (F08_RUN / "owner" / "calls-owner.csv", None),
              "d26_anchor_sheet": (ANCHOR_RUN / "owner" / "calls-owner.csv", ANCHOR_RUN / "key.json")}
    pooled = {m: [] for m in METHODS}
    for name, (csv_path, _) in sheets.items():
        filled = owner_calls(csv_path)
        listed = 0
        if csv_path.exists():
            with open(csv_path, newline="") as f:
                listed = sum(1 for _ in csv.DictReader(f))
        on_sheet = {m: 0 for m in METHODS}
        if csv_path.exists():
            with open(csv_path, newline="") as f:
                for r in csv.DictReader(f):
                    e = by_pic.get(r["picture"].strip())
                    if e and method_of(e):
                        on_sheet[method_of(e)] += 1
        called = {m: 0 for m in METHODS}
        for p, r in filled.items():
            e = by_pic.get(p)
            m = e and method_of(e)
            if not m or p not in calls:
                continue
            rv, an = kinds_of_call(calls[p], e["count"]), kinds_of_call(r, e["count"])
            if rv is None or an is None:
                continue
            called[m] += 1
            pooled[m].append((rv, an))
        owner[name] = {"file": str(csv_path), "exists": csv_path.exists(), "rows": listed, "rows_filled": len(filled),
                       "method_pictures_on_sheet": on_sheet, "hand_called_per_method": called}
    per_method = {m: compare(v) for m, v in pooled.items()}
    res["anchor_owner_per_method"] = {"sheets": owner, "hand_called_per_method": {m: len(v) for m, v in pooled.items()},
                                      "per_method": per_method, "best_version_minus_joint": gaps(per_method),
                                      "fewer_than_50_for_a_method": any(len(v) < 50 for v in pooled.values())}

    # 3. not anchors, deciding nothing: pixel contact rule, learned counter, second reviewer
    import paper1_count_read as pcr
    import paper1_best_sampler as pbs
    sel = [e for e in key if method_of(e) and e["picture"] in calls]
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    imgs = pcr.load_paths([e["path"] for e in sel])
    pix = ps.contact(imgs, empty).tolist()
    red, blue = pbs.LearnedCounter(COUNTER).counts(imgs.numpy())
    auto = {}
    for e, p, r, b in zip(sel, pix, red, blue):
        k = e["count"]
        auto[e["picture"]] = {"too_few": r < k or b < k, "too_many": r > k or b > k, "contact": bool(p)}
    groups = {m: [e for e in sel if method_of(e) == m] for m in METHODS}
    groups.update({s: [e for e in sel if f(e)] for s, f in SUBSETS.items()})
    vs_auto = {g: compare([(kinds_of_call(calls[e["picture"]], e["count"]), auto[e["picture"]]) for e in es
                           if kinds_of_call(calls[e["picture"]], e["count"]) is not None]) for g, es in groups.items()}
    vs_second = {g: compare([(kinds_of_call(calls[e["picture"]], e["count"]), kinds_of_call(second[e["picture"]], e["count"]))
                             for e in es if e["picture"] in second and kinds_of_call(second[e["picture"]], e["count"]) is not None
                             and kinds_of_call(calls[e["picture"]], e["count"]) is not None]) for g, es in groups.items()}
    res["not_anchors"] = {
        "note": "deciding nothing. 'anchor' in these tables is the automatic read (too_few and too_many: learned counter; contact: pixel "
                "rule) or the overlap list's second reviewer, not a known answer",
        "reviewer_vs_automatic": vs_auto, "reviewer_vs_automatic_gap": gaps(vs_auto),
        "reviewer_vs_second_reviewer": vs_second, "reviewer_vs_second_reviewer_gap": gaps(vs_second),
        "counter": str(COUNTER), "pixel_rule": "paper1_sample.contact"}
    fc.write_json(out_path, res)
    print(json.dumps({"written": str(out_path)}), flush=True)


INSTRUCTIONS = """# Calling {n} more pictures by hand (D26)

This takes about 40 minutes. Your calls are the known answer the reviewer agents' calls are checked against, separately for each
way of making the pictures. Nobody else sees which picture came from where until your calls are in.

## What you have

- `pictures/`: {n} small renders of red and blue objects on a grey floor, each shown larger than drawn. The file names are random
  letters and say nothing about where a picture came from.
- `index.html`: all {n} pictures on one page in file order, each with its name under it. Open it in a browser.
- `list.txt`: one line per picture, in the same order, with the picture's full path on the cluster.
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
   blue one. Filling it at all is what records that the two touch, so leave it empty only when nothing red meets anything blue.

These are the same four columns, with the same meaning, as the 100-picture sheet in `paper1-exp-f08-evaluator/owner/`. That sheet is
still waiting for your calls too; the two sheets hold different pictures, so both count.

## How to record

Fill `calls-owner.csv` in any spreadsheet or text editor: numbers for the two counts, `yes` or `no` for the other two, empty where
the rule says empty. Keep the header and the row order. Do not open `../key.json` or any other file in the run folders (no key, no
lists, no other calls) until you have finished: the comparison only means something if your calls come from looking.

When done, save the file in place and tell the supervisor session it is filled. It runs
`python 2-classifier-guidance/scripts/paper1/investigation/d26_f08_split.py split --out <new file>`, which compares your calls with
the agents' calls for each kind of call (too few, too many, contact), separately for each way of making the pictures.

## Where it lives

On the cluster: `{owner}`. On the laptop, after `scripts/cluster.sh pull outputs/paper1/paper1-d26-anchors`, the same folder is under
`outputs/paper1/paper1-d26-anchors/owner/`; copy your filled `calls-owner.csv` back to the cluster path above.
"""


def cmd_anchors(args):
    owner = ANCHOR_RUN / "owner"
    for p in (owner, ANCHOR_RUN / "key.json"):
        if p.exists():
            raise SystemExit(f"{p} exists; never overwrite")
    key = json.loads((SHEET_RUN / "key.json").read_text())["key"]
    taken = {d["picture"] for d in json.loads((F08_RUN / "owner-strata.json").read_text())["pictures"]}
    rng = random.Random(ANCHOR_SEED)
    chosen = []
    for m, rows in METHODS.items():
        cells = [(r, k) for r in rows for k in ps.COUNTS] if m == "best_version" else [(rows[0], k) for k in ps.COUNTS]
        base, extra = divmod(PER_METHOD, len(cells))
        for i, (r, k) in enumerate(cells):
            pool = sorted((e for e in key if e["row"] == r and e["count"] == k and e["picture"] not in taken), key=lambda e: e["picture"])
            n = base + (1 if i < extra else 0)
            chosen += [(m, e) for e in rng.sample(pool, n)]
    chosen.sort(key=lambda x: x[1]["picture"])
    (owner / "pictures").mkdir(parents=True)
    for _, e in chosen:
        shutil.copyfile(SHEET_RUN / "sheet" / e["picture"], owner / "pictures" / e["picture"])
    with open(owner / "calls-owner.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("picture", "red_count", "blue_count", "blended_band", "occlusion_correct"))
        for _, e in chosen:
            w.writerow((e["picture"], "", "", "", ""))
    (owner / "list.txt").write_text("".join(f"{owner / 'pictures' / e['picture']}\n" for _, e in chosen))
    tiles = "\n".join(f'<figure><img src="pictures/{e["picture"]}" width="256"><figcaption>{e["picture"]}</figcaption></figure>'
                      for _, e in chosen)
    (owner / "index.html").write_text("<!doctype html><meta charset='utf-8'><title>Owner calls, D26</title><style>body{font-family:"
                                      "sans-serif;margin:16px}figure{display:inline-block;margin:6px}figcaption{font-family:monospace;"
                                      f"font-size:12px}}</style>\n<h1>{len(chosen)} pictures, in file order</h1>\n<p>Read INSTRUCTIONS.md "
                                      f"first.</p>\n{tiles}\n")
    (owner / "INSTRUCTIONS.md").write_text(INSTRUCTIONS.format(n=len(chosen), owner=owner))
    fc.write_json(ANCHOR_RUN / "key.json", {
        "design": "D26 part 1", "seed": ANCHOR_SEED, "per_method": PER_METHOD, "sheet": str(SHEET_RUN),
        "excluded": "every picture on paper1-exp-f08-evaluator/owner (owner-strata.json)",
        "pictures": [{"picture": e["picture"], "method": m, "row": e["row"], "count": e["count"], "seed": e["seed"], "try": e.get("try"),
                      "source": e["path"], "sheet_picture": str(SHEET_RUN / "sheet" / e["picture"])} for m, e in chosen]})
    print(json.dumps({"anchors": len(chosen), "per_method": {m: sum(1 for x, _ in chosen if x == m) for m in METHODS},
                      "folder": str(ANCHOR_RUN)}), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("split")
    p.add_argument("--out", default=None, help="a new file (default paper1-d26-f08-split/split.json)")
    sub.add_parser("anchors")
    args = ap.parse_args(argv)
    {"split": cmd_split, "anchors": cmd_anchors}[args.stage](args)


if __name__ == "__main__":
    main()
