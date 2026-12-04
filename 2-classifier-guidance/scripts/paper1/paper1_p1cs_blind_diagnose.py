#!/usr/bin/env python3
"""Paper 1, P1-cs diagnosis of the blind too-few cases, CPU only, from saved files; no sampling.

The blind read (paper1-p1cs-blind-384/blind-read.json) found P1-cs too few on 39 cases against B442's 25. For each case the list
reviewer called too few in P1-cs (red + blue under 2k, the reader's rule), in two groups (all of them; too few in P1-cs but not in
B442 by the same round's calls), joins:
  (a) the step-18 removals of that case (paper1-p1cs-screen/rows/removal-log.json): colour, kept ('remove') or undone, the
      look-ahead's learned counts and learned_before;
  (b) the learned counter's final read of the P1-cs picture (paper1-p1cs-screen/read-learned/count-read.json) against the
      reviewer's red/blue call, and the same pair for B442's picture of the case;
  (c) the colour(s) the reviewer found short (below k), and whether a short colour is a kept removal's colour;
  plus the reviewer list the call came from.
  (d) a contact sheet PNG, one row per case: the P1-cs picture beside B442's picture of the same case (both 64 px, drawn at 4x,
      nearest neighbour), the reviewer call and the counter read written under each.
Writes <root>/<run>/diagnosis.json, diagnosis.md and contact-sheet.png (a new folder only) and prints the markdown.

  python paper1_p1cs_blind_diagnose.py --run paper1-p1cs-blind-384/diagnose-too-few
  python paper1_p1cs_blind_diagnose.py --run paper1-p1cs-blind-384/diagnose-too-few --step14    (step14.json, step14.md)
"""
import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/datasets/mmolefe/poe_repair_min/paper1")
COLOURS = ("red", "blue")
SCALE = 4
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def kind(r, b, k):          # p1cs_blind_read.kind on whole numbers
    if (r, b) == (k, k):
        return "right"
    return "too many" if r + b > 2 * k else "too few" if r + b < 2 * k else "wrong split"


def to_int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def per_case(entry):
    return {(int(c.split("-")[1]), r["seed"]): r for c, b in entry["per_count"].items() for r in b["per_seed"]}


def step14_actions(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        out[(r["count"], r["seed"])] = [[a.get("colour", "?"), a["kind"]] for rep in r.get("repairs", []) if rep["step"] == 14
                                        for a in rep.get("actions", [])]
    return out


def step14(args):
    """A second stage over diagnosis.json: per case, P1-cs's step-14 actions (rows/repairs.jsonl) beside B442's, and whether the
    colour the reviewer found short in P1-cs is one B442 added at step 14 where P1-cs skipped the add (skip-disagree), or one B442
    removed at step 14 where P1-cs deferred the removal to step 18 (remove-deferred). Writes step14.json and step14.md beside it."""
    out = ROOT / args.run
    for name in ("step14.json", "step14.md"):
        if (out / name).exists():
            raise SystemExit(f"{out / name} exists; refusing to overwrite")
    diag = json.loads((out / "diagnosis.json").read_text())
    cs = step14_actions(Path(args.screen) / "rows/repairs.jsonl")
    b4 = step14_actions(Path(args.b442) / "repairs.jsonl")
    res, md = {}, []
    for name, g in diag["groups"].items():
        rows = []
        for r in g["cases"]:
            c = (r["count"], r["seed"])
            short = r["p1cs"]["reviewer_short"]
            skipped = [col for col, kd in cs[c] if kd == "skip-disagree" and [col, "add"] in b4[c]]
            deferred = [col for col, kd in cs[c] if kd == "remove-deferred"]
            rows.append({"count": c[0], "seed": c[1], "step18_removal_tried": bool(r["removals"]), "reviewer_short": short,
                         "p1cs_step14": cs[c], "b442_step14": b4[c], "add_skipped_where_b442_added": skipped,
                         "removal_deferred": deferred,
                         "short_colour_add_skipped": bool(set(short) & set(skipped)),
                         "identical_step14": cs[c] == b4[c]})
        s = {"cases": len(rows),
             "short_colour_is_a_step14_add_p1cs_skipped": sum(x["short_colour_add_skipped"] for x in rows),
             "of_those_no_step18_removal": sum(x["short_colour_add_skipped"] and not x["step18_removal_tried"] for x in rows),
             "any_step14_add_skipped_where_b442_added": sum(bool(x["add_skipped_where_b442_added"]) for x in rows),
             "any_step14_removal_deferred": sum(bool(x["removal_deferred"]) for x in rows),
             "same_step14_actions_as_b442": sum(x["identical_step14"] for x in rows)}
        res[name] = {"summary": s, "cases": rows}
        md += [f"### {name}: step 14", "", "counts: " + ", ".join(f"{a} {b}" for a, b in s.items()), "",
               "| k | seed | short (reviewer) | step-18 removal tried | P1-cs step 14 | B442 step 14 |", "|---:|---:|---|---|---|---|"]
        md += [f"| {x['count']} | {x['seed']} | {','.join(x['reviewer_short'])} | {'yes' if x['step18_removal_tried'] else 'no'} | "
               f"{', '.join(f'{a} {b}' for a, b in x['p1cs_step14']) or '-'} | {', '.join(f'{a} {b}' for a, b in x['b442_step14']) or '-'} |"
               for x in rows]
        md.append("")
    (out / "step14.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "step14.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", default="paper1-p1cs-blind-384/diagnose-too-few")
    ap.add_argument("--sheet", default=str(ROOT / "paper1-p1cs-blind-384"))
    ap.add_argument("--screen", default=str(ROOT / "paper1-p1cs-screen"))
    ap.add_argument("--b442", default=str(ROOT / "paper1-p1ah-screen-b442/rows"))
    ap.add_argument("--step14", action="store_true", help="the second stage: step-14 actions beside an existing diagnosis.json")
    args = ap.parse_args()
    if args.step14:
        return step14(args)
    sheet, scr = Path(args.sheet), Path(args.screen)
    out = ROOT / args.run
    if out.exists():
        raise SystemExit(f"{out} exists; this writes a new folder only")

    calls, list_of = {}, {}
    for path in sorted((sheet / "calls").glob("calls-list-[0-9]*.csv")):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                calls[r["picture"]] = r
                list_of[r["picture"]] = path.stem.replace("calls-", "")
    key = json.loads((sheet / "key.json").read_text())["key"]
    pic = {(e["row"], e["count"], e["seed"]): e for e in key if e["row"] in ("p1cs", "b442")}
    read = json.loads((scr / "read-learned/count-read.json").read_text())
    learned = {"p1cs": per_case(read[str(scr / "rows")]), "b442": per_case(read[args.b442])}
    removals = {}
    for e in json.loads((scr / "rows/removal-log.json").read_text())["entries"]:
        removals.setdefault((e["count"], e["seed"]), []).append(e)

    def side(row, case):
        e = pic[(row, *case)]
        c = calls[e["picture"]]
        rv = [to_int(c["red_count"]), to_int(c["blue_count"])]
        lr = learned[row][case]
        lv = [lr["red_count"], lr["blue_count"]]
        return {"picture": e["picture"], "list": list_of[e["picture"]], "path": e["path"], "reviewer": rv,
                "reviewer_kind": kind(*rv, case[0]), "learned": lv, "learned_kind": kind(*lv, case[0]),
                "reviewer_short": [col for col, v in zip(COLOURS, rv) if v < case[0]],
                "learned_short": [col for col, v in zip(COLOURS, lv) if v < case[0]]}

    rows = []
    for case in sorted(k[1:] for k in pic if k[0] == "p1cs"):
        cs = side("p1cs", case)
        if cs["reviewer_kind"] != "too few":
            continue
        b4 = side("b442", case)
        rems = removals.get(case, [])
        kept = [e["colour"] for e in rems if e["kind"] == "remove"]
        rows.append({"count": case[0], "seed": case[1], "p1cs": cs, "b442": b4,
                     "removals": [{"colour": e["colour"], "kind": e["kind"], "learned_before": e["learned_before"],
                                   "lookahead_counts": e["lookahead_learned_counts"], "undo_reason": e.get("undo_reason")}
                                  for e in rems],
                     "kept_colours": kept,
                     "short_is_kept_colour": bool(set(kept) & set(cs["reviewer_short"])),
                     "short_is_other_than_kept": bool(kept) and bool(set(cs["reviewer_short"]) - set(kept))})

    groups = {"all P1-cs blind too few": rows,
              "too few in P1-cs, not in B442 (blind)": [r for r in rows if r["b442"]["reviewer_kind"] != "too few"]}

    def summary(g):
        return {"cases": len(g), "per_count": {str(k): sum(r["count"] == k for r in g) for k in (1, 2, 3)},
                "a_removal_kept": sum(bool(r["kept_colours"]) for r in g),
                "kept_red": sum(r["kept_colours"].count("red") for r in g),
                "kept_blue": sum(r["kept_colours"].count("blue") for r in g),
                "only_undone_removals": sum(bool(r["removals"]) and not r["kept_colours"] for r in g),
                "no_removal_tried": sum(not r["removals"] for r in g),
                "reviewer_short_red": sum("red" in r["p1cs"]["reviewer_short"] for r in g),
                "reviewer_short_blue": sum("blue" in r["p1cs"]["reviewer_short"] for r in g),
                "reviewer_short_is_kept_colour": sum(r["short_is_kept_colour"] for r in g),
                "kept_removal_but_short_other_colour": sum(r["short_is_other_than_kept"] and not r["short_is_kept_colour"]
                                                           for r in g),
                "learned_read_same_red_blue_as_reviewer": sum(r["p1cs"]["learned"] == r["p1cs"]["reviewer"] for r in g),
                "learned_read_also_too_few": sum(r["p1cs"]["learned_kind"] == "too few" for r in g),
                "learned_read_right": sum(r["p1cs"]["learned_kind"] == "right" for r in g),
                "b442_blind": {kd: sum(r["b442"]["reviewer_kind"] == kd for r in g)
                               for kd in ("right", "too many", "too few", "wrong split")},
                "reviewer_lists": {ls: sum(r["p1cs"]["list"] == ls for r in g) for ls in sorted({r["p1cs"]["list"] for r in g})}}

    res = {"source": {"sheet": str(sheet), "screen": str(scr), "b442": args.b442},
           "groups": {name: {"summary": summary(g), "cases": g} for name, g in groups.items()}}
    md = []
    for name, g in groups.items():
        s = res["groups"][name]["summary"]
        md += [f"### {name}: {s['cases']} cases", "", "counts: " + ", ".join(f"{a} {b}" for a, b in s.items()), "",
               "| k | seed | P1-cs reviewer r/b (list) | P1-cs learned r/b | short (reviewer) | step-18 removals | "
               "B442 reviewer r/b | B442 learned r/b |", "|---:|---:|---|---|---|---|---|---|"]
        for r in g:
            c, b = r["p1cs"], r["b442"]
            rem = "; ".join(f"{x['colour']} {'kept' if x['kind'] == 'remove' else 'undone'}, before {x['learned_before']} -> "
                            f"{x['lookahead_counts'][0]}/{x['lookahead_counts'][1]}" for x in r["removals"]) or "none"
            md.append(f"| {r['count']} | {r['seed']} | {c['reviewer'][0]}/{c['reviewer'][1]} ({c['list']}) | "
                      f"{c['learned'][0]}/{c['learned'][1]} | {','.join(c['reviewer_short'])} | {rem} | "
                      f"{b['reviewer'][0]}/{b['reviewer'][1]} {b['reviewer_kind']} | {b['learned'][0]}/{b['learned'][1]} |")
        md.append("")

    # (d) contact sheet: one row per case, P1-cs left, B442 right
    font = ImageFont.truetype(FONT, 13)
    cell, text_h, gap, left = 64 * SCALE, 52, 12, 150
    W = left + 2 * cell + 3 * gap
    H = 40 + len(rows) * (cell + text_h + gap)
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((left + gap, 12), "P1-cs (blind too few)", fill="black", font=font)
    d.text((left + 2 * gap + cell, 12), "B442, same case", fill="black", font=font)
    y = 40
    for r in rows:
        rem = ", ".join(f"{x['colour'][0]} {'kept' if x['kind'] == 'remove' else 'undone'}" for x in r["removals"]) or "no removal"
        d.text((8, y + 4), f"k={r['count']}\nseed {r['seed']}\n{rem}\n" + ("B442 not too few" if r["b442"]["reviewer_kind"] != "too few"
                                                                         else "B442 too few too"), fill="black", font=font)
        for i, s in enumerate((r["p1cs"], r["b442"])):
            x = left + gap + i * (cell + gap)
            img.paste(Image.open(s["path"]).convert("RGB").resize((cell, cell), Image.NEAREST), (x, y))
            d.text((x, y + cell + 4), f"reviewer {s['reviewer'][0]}r/{s['reviewer'][1]}b {s['reviewer_kind']}\n"
                                      f"counter  {s['learned'][0]}r/{s['learned'][1]}b {s['learned_kind']}", fill="black", font=font)
        y += cell + text_h + gap

    out.mkdir(parents=True)
    (out / "diagnosis.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "diagnosis.md").write_text("\n".join(md) + "\n")
    img.save(out / "contact-sheet.png")
    print("\n".join(md))
    print("wrote", out / "contact-sheet.png")


if __name__ == "__main__":
    main()
