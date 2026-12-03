#!/usr/bin/env python3
"""Paper 1, P1-br: the blind count of four picture sets on the 384 tuning touching cases, with anchors from the last blind round.

Why (supervisor page, 2026-12-03 12:06 UTC): on the 384 tuning touching cases the colour-blob counter and the learned counter
disagree sharply about what B442's failures are, so P1-bm and P1-bn's screens cannot be read. Reviewer agents count the pictures
by eye, blind to which set each came from; that settles which counter matches what a person sees, and whether the two fixes help.
It is an exploratory measurement, not a rescue of the bars those screens failed.

The sheet is built like paper1-p1aq-blind-626: paper1_sheets.py build (shuffled neutral names, key.json outside the sheet folder,
rubric v1 without shadows), pages (reviewer pages and a seeded overlap share for second reviewers) and check (the leak check).
This script adds the two pieces that round did by hand:

  items   items.json: every picture of each --sets folder (count-<k>/<seed:06d>.png at the tuning touching seeds) plus every
          anchor_repair picture of the last blind round's key (126, blind-called there and in P1-af), each anchor carrying its
          neutral name in that round so its calls can be compared
  lists   after build, pages and check: calls/list-NN.txt, one per page of pages.txt (the sheet's pictures in file order);
          calls/list-o1.txt and list-o2.txt, overlap.txt split in two; calls/reviewer-brief.md, the last round's brief with its
          folder swapped for this one; sets.json beside key.json; then the same leak search over calls/ as check runs over sheet/

  python paper1_tuning_blind.py items --run paper1-p1br-blind-tuning \\
      --sets b442=paper1-p1ah-screen-b442/rows,b442_best_of_4_blob=paper1-p1aj-screen-n4/rows,...
  python paper1_sheets.py build --run paper1-p1br-blind-tuning --items paper1-p1br-blind-tuning/items.json \\
      --rubric without-shadows --shuffle-seed 1203
  python paper1_sheets.py pages --run paper1-p1br-blind-tuning --per-page 128 --overlap-percent 10 --overlap-seed 1204
  python paper1_sheets.py check --run paper1-p1br-blind-tuning
  python paper1_tuning_blind.py lists --run paper1-p1br-blind-tuning
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sheets as sh  # noqa: E402

ROOT = sh.PAPER1_ROOT
LAST_ROUND = ROOT / "paper1-p1aq-blind-626"
ANCHOR_ROW = "anchor_repair"
COUNTS = (1, 2, 3)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def cmd_items(args):
    folder = resolve(args.run)
    folder.mkdir(parents=True, exist_ok=True)
    sets = [pair.split("=", 1) for pair in args.sets.split(",")]
    items, seeds_by_set = [], {}
    for name, src in sets:
        rows = resolve(src)
        seeds_by_set[name] = []
        for k in COUNTS:
            for png in sorted((rows / f"count-{k}").glob("*.png")):
                seed = int(png.stem)
                seeds_by_set[name].append((k, seed))
                items.append({"row": name, "sets": [name], "seed": seed, "count": k, "side": "touching", "path": str(png)})
    first = seeds_by_set[sets[0][0]]
    same_cases = all(v == first for v in seeds_by_set.values())
    last_key = json.loads((LAST_ROUND / "key.json").read_text())["key"]
    anchors = sorted((e for e in last_key if e["row"] == ANCHOR_ROW), key=lambda e: (e["count"], e["seed"]))
    for e in anchors:
        items.append({"row": ANCHOR_ROW, "sets": [ANCHOR_ROW], "seed": e["seed"], "count": e["count"], "side": "touching",
                      "path": e["path"], "p1aq_picture": e["picture"], **({"p1af_picture": e["p1af_picture"]} if "p1af_picture" in e else {})})
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), **{name: len(v) for name, v in seeds_by_set.items()},
               "per_count": {name: {k: sum(1 for c, _ in v if c == k) for k in COUNTS} for name, v in seeds_by_set.items()},
               "same_cases_in_every_set": same_cases, "sources": dict(sets),
               "anchors": len(anchors), "anchors_per_count": {k: sum(e["count"] == k for e in anchors) for k in COUNTS},
               "anchor_rule": f"every {ANCHOR_ROW} picture blind-called in {LAST_ROUND.name}", "missing_files": len(missing)}
    (folder / "items.json").write_text(json.dumps({"set": "tuning", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing or not same_cases:
        print("missing, first:", missing[:1], "same cases:", same_cases)
        raise SystemExit(1)


def cmd_lists(args):
    folder = resolve(args.run)
    sheet, calls = folder / sh.SHEET_DIR, folder / "calls"
    calls.mkdir(exist_ok=True)
    written = []
    for n, line in enumerate((sheet / "pages.txt").read_text().splitlines(), 1):
        names = line.split("\t")[2].split()
        (calls / f"list-{n:02d}.txt").write_text("\n".join(names) + "\n")
        written.append((f"list-{n:02d}.txt", len(names)))
    overlap = (sheet / "overlap.txt").read_text().split()
    half = -(-len(overlap) // 2)
    for tag, part in (("o1", overlap[:half]), ("o2", overlap[half:])):
        (calls / f"list-{tag}.txt").write_text("\n".join(part) + "\n")
        written.append((f"list-{tag}.txt", len(part)))
    brief = (LAST_ROUND / "calls" / "reviewer-brief.md").read_text().replace(str(LAST_ROUND), str(folder))
    if LAST_ROUND.name in brief:
        raise SystemExit("the last round's folder is still named in the brief")
    (calls / "reviewer-brief.md").write_text(brief)
    key = json.loads((folder / "key.json").read_text())["key"]
    sets = {}
    for e in key:
        for name in e["sets"]:
            sets.setdefault(name, []).append({"picture": e["picture"], "seed": e["seed"], "count": e["count"],
                                              **{f: e[f] for f in ("p1aq_picture", "p1af_picture") if f in e}})
    for v in sets.values():
        v.sort(key=lambda r: (r["count"], r["seed"]))
    (folder / "sets.json").write_text(json.dumps(sets, indent=1) + "\n")
    pats, hits = sh.leak_patterns(key), []
    for path in sorted(calls.rglob("*")):
        rel = str(path.relative_to(folder))
        for where, text in (("name", rel), ("content", path.read_text(errors="replace") if path.is_file() else "")):
            hits += [f"{rel}: {where} carries {label}" for label, pat in pats.items() if pat.search(text)]
    on_sheet = set(p.name for p in sheet.glob("*.png"))
    listed = [x for name, _ in written if not name.startswith("list-o") for x in (calls / name).read_text().split()]
    out = {"lists": written, "pictures_listed": len(listed), "every_picture_once": sorted(listed) == sorted(on_sheet),
           "overlap": len(overlap), "sets": {k: len(v) for k, v in sets.items()}, "calls_leak_hits": hits[:20],
           "calls_leak_hit_count": len(hits)}
    (folder / "lists.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out), flush=True)
    raise SystemExit(1 if hits or not out["every_picture_once"] else 0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("items")
    p.add_argument("--run", required=True)
    p.add_argument("--sets", required=True, help="name=rows-folder pairs, comma-separated; each folder holds count-<k>/<seed:06d>.png")
    p = sub.add_parser("lists")
    p.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"items": cmd_items, "lists": cmd_lists}[args.stage](args)


if __name__ == "__main__":
    main()
