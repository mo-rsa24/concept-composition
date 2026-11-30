#!/usr/bin/env python3
"""Paper 1's automatic count read: how many red objects and how many blue objects a 64 by 64 picture shows, read from its pixels.

The contact read (paper1_sample.contact: some red pixel within 1 pixel of some blue pixel) says whether red meets blue, but not how
many objects of each colour are there, and in the blind test of Method A against the lower-on-top paste (paper1-blind-a-vs-paste)
most misses were wrong counts. This file adds the count.

How a picture is counted (count_objects):
  1. foreground: a pixel differing from the mean empty scene by more than FG on any channel (paper1_sample.foreground uses 0.1);
  2. red pixels: foreground with R - B above MARGIN; blue pixels: foreground with B - R above MARGIN (paper1_sample.colour_masks
     uses 0.1). Shadows are grey, so R and B move together and a shadow is neither; a purple blend is neither too;
  3. each colour's mask is closed (dilated then eroded) by CLOSE pixels, which joins a specular highlight or a dark reflection back
     into its object, and then split into connected objects (8-neighbour);
  4. the count is the number of objects with at least MIN_SIZE pixels.
The four settings were chosen on the blind test's tuning half only (the validate subcommand); the defaults below are that choice.

The combined automatic "right" read of one picture at asked count k (right_read):
  counts right   the red count and the blue count both equal k;
  contact        paper1_sample.contact, unchanged;
  not purple     the purple share of paper1_overlap_stats.purple_share (of the picture's foreground pixels inside the overlap of the
                 two lone samples' dilated object masks, the share with |R - B| <= 0.1) is not above 0.5, the same "mostly purple"
                 line as paper1_overlap_stats.MOSTLY_PURPLE; a seed whose overlap holds no foreground pixel is not purple.
All three must hold. It needs the seed's two lone samples, so it reads composed pictures at pair seeds, not real scenes.

Subcommands:
  validate  agreement with the blind test's settled human calls. The seed split is written first (split.json): per count, the 64
            touching evaluation seeds in seed order, even ranks to tuning and odd ranks to held-out; the 76 real scenes all go to
            tuning. The settings grid is scored on tuning pictures only (both counts agreeing with the settled calls), the best
            setting is recorded, and only then is the held-out half read: per-colour exact agreement, agreement on both counts right,
            and the combined read's confusion table against the settled human "right" (both counts equal the asked count, blended
            band no, occlusion correct yes; this rule reproduces the blind test's 96 and 87). Output validate.json.
  read      on picture folders at split seeds: per count and pooled, the contact read, automatic both-counts-right and combined
            right, with per-seed rows. Output count-read.json, one entry per folder, merged into an existing file.
  settle    where the count is set during sampling. Reads a sample run made with paper1_interaction.py sample
            --save-step-predictions: the final pictures <folder>/count-<k>/ and each step's clean-image prediction
            <folder>/steps/step-<ii>/count-<k>/, all with the settings above. Per step and per asked count: the share of seeds whose
            (red count, blue count) at that step equals the final picture's (the count-settled share), the share whose step counts
            both equal the asked count, and the first step where the settled share reaches SETTLED_SHARE (0.9). Output
            count-settle.json and count-settle.md (the table) in the run folder.
  pick      chooses a training checkpoint by count. Reads a count-read.json written by read over sample folders named
            u<update:06d> (one per checkpoint ckpt-<update:06d>.pt of --train-run), picks the folder with the most seeds with both
            counts right (ties: more contact, then the earlier update), copies its checkpoint to <run>/picked.pt and writes
            picked.json with every folder's pooled numbers. Meant for tuning seeds, so the evaluation seeds are read only once.

Usage (CPU is enough; folders absolute or under /datasets/mmolefe/poe_repair_min/paper1/):
  python paper1_count_read.py validate --run paper1-count-read-validate
  python paper1_count_read.py read --run paper1-count-read-rows --folders paper1-first-row-paste-lower,paper1-methodA-joint4-w192-u48k-rows \
      --split paper1-first-lone-red/split.json --set evaluation --side touching --counts 1,2,3
"""
import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_overlap_stats as pos  # noqa: E402

BLIND = ps.PAPER1_ROOT / "paper1-blind-a-vs-paste"
LONE_RED = ps.PAPER1_ROOT / "paper1-first-lone-red"
LONE_BLUE = ps.PAPER1_ROOT / "paper1-first-lone-blue"
MEAN_EMPTY = LONE_RED / "mean-empty.pt"

# The count read's settings: the validate subcommand's choice on the tuning half (validate.json, "chosen")
FG, MARGIN, CLOSE, MIN_SIZE = 0.06, 0.1, 0, 4
GRID = {"fg": (0.06, 0.08, 0.1, 0.13, 0.16), "margin": (0.04, 0.07, 0.1, 0.14, 0.2), "close": (0, 1),
        "min_size": (1, 2, 3, 4, 6, 8, 10)}
MOSTLY_PURPLE = pos.MOSTLY_PURPLE
SETTLED_SHARE = 0.9           # settle reports the first step where this share of seeds holds its final count
EIGHT = np.ones((3, 3), bool)


def colour_pixels(images, empty, fg=FG, margin=MARGIN):
    """Red and blue object pixels (two boolean arrays (n, 64, 64)) of pictures (n, 64, 64, 3) on 0 to 1."""
    images, empty = torch.as_tensor(images), torch.as_tensor(empty)
    front = (images - empty).abs().amax(-1) > fg
    r, b = images[..., 0], images[..., 2]
    return (front & (r - b > margin)).numpy(), (front & (b - r > margin)).numpy()


def count_mask(mask, close=CLOSE, min_size=MIN_SIZE):
    """Objects in one boolean mask (64, 64): closed by `close` pixels, 8-neighbour components with at least min_size pixels."""
    if close:
        mask = ndimage.binary_closing(mask, EIGHT, iterations=close, border_value=0)
    labels, n = ndimage.label(mask, EIGHT)
    if n == 0:
        return 0
    sizes = np.bincount(labels.ravel())[1:]
    return int((sizes >= min_size).sum())


def count_objects(images, empty, fg=FG, margin=MARGIN, close=CLOSE, min_size=MIN_SIZE):
    """(red counts, blue counts), one integer per picture."""
    red, blue = colour_pixels(images, empty, fg, margin)
    return ([count_mask(m, close, min_size) for m in red], [count_mask(m, close, min_size) for m in blue])


def load_paths(paths):
    from PIL import Image
    return torch.from_numpy(np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])).float() / 255.0


def right_read(images, empty, k, red_counts, blue_counts, overlap):
    """Per picture: counts right, contact, purple share and the combined right read (see the docstring). overlap (n, 64, 64)."""
    touch = ps.contact(images, empty).tolist()
    shares = pos.purple_share(images, empty, overlap)
    rows = []
    for rc, bc, t, sh in zip(red_counts, blue_counts, touch, shares):
        counts_ok = rc == k and bc == k
        purple = sh is not None and sh > MOSTLY_PURPLE
        rows.append({"red_count": rc, "blue_count": bc, "counts_right": counts_ok, "contact": bool(t),
                     "purple_share": None if sh is None else round(sh, 4), "mostly_purple": purple,
                     "right": counts_ok and bool(t) and not purple})
    return rows


def lone_overlap(k, seeds, empty):
    overlap, _ = pos.lone_overlap(LONE_RED, LONE_BLUE, k, seeds, empty)
    return overlap


# ---------------------------------------------------------------------------------------------------------------------------------------
# validate


def human_right(call, k):
    return (call["red_count"] == str(k) and call["blue_count"] == str(k) and call["blended_band"] == "no"
            and call["occlusion_correct"] == "yes")


def agreement(items, counts):
    """Per-colour exact agreement and agreement on 'both counts right' between automatic counts and the settled calls."""
    n = len(items)
    red = sum(c[0] == int(it["call"]["red_count"]) for it, c in zip(items, counts))
    blue = sum(c[1] == int(it["call"]["blue_count"]) for it, c in zip(items, counts))
    both = sum(c[0] == int(it["call"]["red_count"]) and c[1] == int(it["call"]["blue_count"]) for it, c in zip(items, counts))
    auto_ok = [c[0] == it["count"] and c[1] == it["count"] for it, c in zip(items, counts)]
    human_ok = [it["call"]["red_count"] == str(it["count"]) and it["call"]["blue_count"] == str(it["count"]) for it in items]
    right_agree = sum(a == h for a, h in zip(auto_ok, human_ok))
    return {"pictures": n, "red_exact": red, "blue_exact": blue, "both_exact": both, "counts_right_agree": right_agree,
            "red_exact_share": round(red / n, 4), "blue_exact_share": round(blue / n, 4), "both_exact_share": round(both / n, 4),
            "counts_right_agree_share": round(right_agree / n, 4),
            "counts_right_confusion": confusion(auto_ok, human_ok)}


def confusion(auto, human):
    return {"auto_yes_human_yes": sum(a and h for a, h in zip(auto, human)), "auto_yes_human_no": sum(a and not h for a, h in zip(auto, human)),
            "auto_no_human_yes": sum(h and not a for a, h in zip(auto, human)), "auto_no_human_no": sum(not a and not h for a, h in zip(auto, human))}


def cmd_validate(args):
    folder = ps.run_dir(args)
    empty = ps.load_mean_empty(args.mean_empty)
    key = json.loads((BLIND / "key.json").read_text())["key"]
    calls = {r["picture"]: r for r in csv.DictReader(open(BLIND / "settled.csv"))}
    items = [{**e, "call": calls[e["picture"]]} for e in key]

    # The split, written before anything is scored
    split_path = folder / "split.json"
    seeds = {k: sorted({e["seed"] for e in items if e["row"] != "real" and e["count"] == k}) for k in ps.COUNTS}
    split = {"rule": "per count, the blind test's touching evaluation seeds in seed order: even ranks tuning, odd ranks held-out; "
                     "both rows (candidate and paste) of a seed on the same side; every real scene in tuning",
             "tuning": {f"count-{k}": s[0::2] for k, s in seeds.items()}, "heldout": {f"count-{k}": s[1::2] for k, s in seeds.items()}}
    if split_path.exists():
        if json.loads(split_path.read_text()) != split:
            raise SystemExit(f"{split_path} exists and differs; use a new --run")
    else:
        split_path.write_text(json.dumps(split, indent=1) + "\n")
    held = {(k, s) for k in ps.COUNTS for s in split["heldout"][f"count-{k}"]}
    tune = [it for it in items if it["row"] == "real" or (it["count"], it["seed"]) not in held]
    test = [it for it in items if it["row"] != "real" and (it["count"], it["seed"]) in held]
    print(json.dumps({"tuning_pictures": len(tune), "heldout_pictures": len(test)}), flush=True)

    # Tune on the tuning pictures only
    tune_img = load_paths([it["path"] for it in tune])
    grid = []
    for fg, margin, close, min_size in itertools.product(GRID["fg"], GRID["margin"], GRID["close"], GRID["min_size"]):
        c = list(zip(*count_objects(tune_img, empty, fg, margin, close, min_size)))
        a = agreement(tune, c)
        grid.append({"fg": fg, "margin": margin, "close": close, "min_size": min_size, "both_exact": a["both_exact"],
                     "red_exact": a["red_exact"], "blue_exact": a["blue_exact"]})
    best = max(grid, key=lambda g: (g["both_exact"], g["red_exact"] + g["blue_exact"]))
    chosen = {k: best[k] for k in ("fg", "margin", "close", "min_size")}
    defaults = {"fg": FG, "margin": MARGIN, "close": CLOSE, "min_size": MIN_SIZE}
    print(json.dumps({"chosen": chosen, "tuning_both_exact": best["both_exact"], "of": len(tune), "code_defaults": defaults}), flush=True)
    tune_counts = list(zip(*count_objects(tune_img, empty, **chosen)))

    # The held-out half, read once with the chosen setting
    test_img = load_paths([it["path"] for it in test])
    test_counts = list(zip(*count_objects(test_img, empty, **chosen)))
    per_row = {}
    combined_rows = []
    for row in ("candidate", "paste", None):
        sel = [i for i, it in enumerate(test) if row is None or it["row"] == row]
        per_row[row or "both rows"] = agreement([test[i] for i in sel], [test_counts[i] for i in sel])
    for k in ps.COUNTS:
        idx = [i for i, it in enumerate(test) if it["count"] == k]
        overlap = lone_overlap(k, [test[i]["seed"] for i in idx], empty)
        rows = right_read(test_img[idx], empty, k, [test_counts[i][0] for i in idx], [test_counts[i][1] for i in idx], overlap)
        for i, r in zip(idx, rows):
            combined_rows.append({"picture": test[i]["picture"], "row": test[i]["row"], "seed": test[i]["seed"], "count": k, **r,
                                  "human_red": test[i]["call"]["red_count"], "human_blue": test[i]["call"]["blue_count"],
                                  "human_right": human_right(test[i]["call"], k)})
    auto = [r["right"] for r in combined_rows]
    human = [r["human_right"] for r in combined_rows]
    comb = {"pictures": len(auto), "agree": sum(a == h for a, h in zip(auto, human)),
            "agree_share": round(sum(a == h for a, h in zip(auto, human)) / len(auto), 4),
            "confusion": confusion(auto, human),
            "per_row": {row: {"auto_right": sum(r["right"] for r in combined_rows if r["row"] == row),
                              "human_right": sum(r["human_right"] for r in combined_rows if r["row"] == row),
                              "agree": sum(r["right"] == r["human_right"] for r in combined_rows if r["row"] == row),
                              "confusion": confusion([r["right"] for r in combined_rows if r["row"] == row],
                                                     [r["human_right"] for r in combined_rows if r["row"] == row])}
                        for row in ("candidate", "paste")}}
    result = {"split": str(split_path), "grid": GRID, "chosen": chosen, "code_defaults": defaults,
              "tuning": {"pictures": len(tune), **agreement(tune, tune_counts)},
              "heldout_counts": per_row, "heldout_combined_right": comb,
              "human_right_rule": "red_count and blue_count both equal the asked count, blended_band no, occlusion_correct yes",
              "combined_rule": "both automatic counts equal the asked count, paper1_sample.contact, and purple share (paper1_overlap_stats) "
                               f"not above {MOSTLY_PURPLE}",
              "heldout_rows": combined_rows, "grid_scores": grid}
    (folder / "validate.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({"heldout_counts": {k: {x: v[x] for x in ("pictures", "red_exact_share", "blue_exact_share", "both_exact_share",
                                                                  "counts_right_agree_share", "counts_right_confusion")}
                                         for k, v in per_row.items()},
                      "heldout_combined_right": comb}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# read


def cmd_read(args):
    folder = ps.run_dir(args)
    empty = ps.load_mean_empty(args.mean_empty)
    path = folder / "count-read.json"
    result = json.loads(path.read_text()) if path.exists() else {}
    counts = ps.parse_counts(args.counts)
    overlaps = {k: lone_overlap(k, ps.seeds_for(args, k), empty) for k in counts}
    for name in args.folders.split(","):
        src = Path(name) if Path(name).is_absolute() else Path(args.root) / name
        per, pooled = {}, []
        for k in counts:
            seeds = ps.seeds_for(args, k)
            images = ps.load_pictures(src / f"count-{k}", seeds)
            rc, bc = count_objects(images, empty)
            rows = [{"seed": s, **r} for s, r in zip(seeds, right_read(images, empty, k, rc, bc, overlaps[k]))]
            per[f"count-{k}"] = summary(rows) | {"per_seed": rows}
            pooled += rows
        result[name] = {"pictures": str(src), "settings": {"fg": FG, "margin": MARGIN, "close": CLOSE, "min_size": MIN_SIZE},
                        "seed_choice": {"split": args.split, "set": args.set, "side": args.side, "limit": args.limit},
                        "pooled": summary(pooled), "per_count": per}
        print(json.dumps({name: {"pooled": result[name]["pooled"], **{c: {x: v[x] for x in ("seeds", "contact", "counts_right", "right")}
                                                                       for c, v in per.items()}}}), flush=True)
    path.write_text(json.dumps(result, indent=1) + "\n")


def cmd_settle(args):
    folder = ps.run_dir(args)
    empty = ps.load_mean_empty(args.mean_empty)
    src = Path(args.folder) if Path(args.folder).is_absolute() else Path(args.root) / args.folder
    counts = ps.parse_counts(args.counts)
    sig = ps.sigmas("cpu").tolist()
    steps = sorted(int(d.name.split("-")[1]) for d in (src / "steps").iterdir() if d.name.startswith("step-"))
    final, rows = {}, {}
    for k in counts:
        seeds = ps.seeds_for(args, k)
        final[k] = list(zip(*count_objects(ps.load_pictures(src / f"count-{k}", seeds), empty)))
        for i in steps:
            got = list(zip(*count_objects(ps.load_pictures(src / "steps" / f"step-{i:02d}" / f"count-{k}", seeds), empty)))
            rows.setdefault(i, {})[k] = {"seeds": len(seeds), "settled": sum(g == f for g, f in zip(got, final[k])),
                                         "counts_right": sum(g == (k, k) for g in got)}
    table = []
    for i in steps:
        n = sum(r["seeds"] for r in rows[i].values())
        settled = sum(r["settled"] for r in rows[i].values())
        right = sum(r["counts_right"] for r in rows[i].values())
        table.append({"step": i, "sigma": round(sig[i], 4), "seeds": n, "settled": settled, "settled_share": round(settled / n, 4),
                      "counts_right": right, **{f"settled_share_count_{k}": round(r["settled"] / r["seeds"], 4) for k, r in rows[i].items()}})
    first = next((r for r in table if r["settled_share"] >= SETTLED_SHARE), None)
    first_k = {k: next((r["step"] for r in table if r[f"settled_share_count_{k}"] >= SETTLED_SHARE), None) for k in counts}
    final_right = sum(sum(f == (k, k) for f in final[k]) for k in counts)
    result = {"folder": str(src), "settings": {"fg": FG, "margin": MARGIN, "close": CLOSE, "min_size": MIN_SIZE},
              "seed_choice": {"split": args.split, "set": args.set, "side": args.side, "limit": args.limit},
              "rule": "settled: the (red count, blue count) of the step's clean-image prediction equals that of the final picture",
              "settled_share_bar": SETTLED_SHARE, "first_step_reaching": first and {"step": first["step"], "sigma": first["sigma"]},
              "first_step_reaching_per_count": first_k, "final_counts_right": final_right, "table": table,
              "per_step_per_count": {str(i): rows[i] for i in steps}}
    (folder / "count-settle.json").write_text(json.dumps(result, indent=1) + "\n")
    lines = [f"Count-settled share per sampler step, {src.name}, {table[0]['seeds']} seeds; final counts right {final_right}.", "",
             "| step | sigma | settled share | " + " | ".join(f"count {k}" for k in counts) + " | counts right at this step |",
             "|---|---|---|" + "---|" * len(counts) + "---|"]
    for r in table:
        lines.append(f"| {r['step']} | {r['sigma']} | {r['settled_share']} | "
                     + " | ".join(str(r[f'settled_share_count_{k}']) for k in counts) + f" | {r['counts_right']} |")
    lines += ["", f"First step where the settled share reaches {SETTLED_SHARE}: "
              + (f"step {first['step']} (sigma {first['sigma']})" if first else "none") + f"; per count {first_k}."]
    (folder / "count-settle.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def cmd_pick(args):
    import shutil
    folder = ps.run_dir(args)
    read = json.loads(Path(args.count_read).read_text())
    train = Path(args.train_run) if Path(args.train_run).is_absolute() else Path(args.root) / args.train_run
    rows = []
    for name, entry in read.items():
        update = int(Path(name).name.lstrip("u"))
        pooled = entry["pooled"]
        rows.append({"folder": name, "update": update, "checkpoint": str(train / f"ckpt-{update:06d}.pt"), **pooled})
    rows.sort(key=lambda r: r["update"])
    best = max(rows, key=lambda r: (r["counts_right"], r["contact"], -r["update"]))
    shutil.copyfile(best["checkpoint"], folder / "picked.pt")
    result = {"rule": "most seeds with both counts right; ties more contact, then the earlier update", "count_read": args.count_read,
              "picked": best, "picked_copy": str(folder / "picked.pt"), "rows": rows}
    (folder / "picked.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({"picked": best, "rows": [{k: r[k] for k in ("update", "seeds", "counts_right", "contact", "right")} for r in rows]}),
          flush=True)


def summary(rows):
    return {"seeds": len(rows), "contact": sum(r["contact"] for r in rows), "counts_right": sum(r["counts_right"] for r in rows),
            "mostly_purple": sum(r["mostly_purple"] for r in rows), "right": sum(r["right"] for r in rows)}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for name in ("validate", "read", "settle", "pick"):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True, help="outputs go to <root>/<run>/")
        p.add_argument("--root", default=str(ps.PAPER1_ROOT))
        p.add_argument("--mean-empty", default=str(MEAN_EMPTY))
        if name == "pick":
            p.add_argument("--count-read", required=True, help="count-read.json over sample folders named u<update:06d>")
            p.add_argument("--train-run", required=True, help="the training run folder holding ckpt-<update:06d>.pt")
        if name == "settle":
            p.add_argument("--folder", required=True, help="a sample run made with --save-step-predictions")
        if name == "read":
            p.add_argument("--folders", required=True, help="comma-separated picture folders holding count-<k>/<seed:06d>.png")
        if name in ("read", "settle"):
            p.add_argument("--counts", default="1,2,3")
            p.add_argument("--seeds", help="seed ranges; or choose them from a split file below")
            p.add_argument("--split", help="split.json from paper1_sample.py split")
            p.add_argument("--set", choices=ps.SEED_SETS)
            p.add_argument("--side", choices=["touching", "apart"], default="touching")
            p.add_argument("--limit", type=int)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"validate": cmd_validate, "read": cmd_read, "settle": cmd_settle, "pick": cmd_pick}[args.stage](args)


if __name__ == "__main__":
    main()
