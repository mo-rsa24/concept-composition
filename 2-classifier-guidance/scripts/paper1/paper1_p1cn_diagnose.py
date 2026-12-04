#!/usr/bin/env python3
"""Paper 1, P1-cn diagnosis of the too-few cases (learned read), CPU only, from saved files; no sampling.

For each case P1-cn leaves too few (red + blue under 2k on the learned read of the finished picture), in three groups (all of
P1-cn's; too few in P1-cn and not in B442; too few in both), joins:
  - the finished picture's learned counts per colour (paper1-p1cn-screen/read-learned/count-read.json), and B442's;
  - the step-18 removals of that case (rows/removal-log.json): colour, kept or undone, the look-ahead's learned counts after the
    removal, and learned_before (the step-18 preview's learned count of that colour before any removal);
  - the step-14 action kinds (rows/repairs.jsonl), for context;
  - for a kept removal whose look-ahead read its colour at the target while the finished picture is short: which colour is short
    in the finished picture.
Writes <root>/<run>/diagnosis.json and diagnosis.md (a new folder only) and prints the markdown.
"""
import argparse
import json
from pathlib import Path

ROOT = Path("/datasets/mmolefe/poe_repair_min/paper1")
COLOURS = ("red", "blue")


def per_case(entry):
    return {(int(c.split("-")[1]), r["seed"]): r for c, b in entry["per_count"].items() for r in b["per_seed"]}


def failure(r, k):          # paper1_improved_sampler.failure
    if r["counts_right"]:
        return "right"
    total = r["red_count"] + r["blue_count"]
    return "too few" if total < 2 * k else "too many" if total > 2 * k else "wrong split"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", default="paper1-p1cn-screen/diagnose-too-few")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--screen", default=str(ROOT / "paper1-p1cn-screen"))
    ap.add_argument("--b442", default=str(ROOT / "paper1-p1ah-screen-b442/rows"))
    args = ap.parse_args()
    scr = Path(args.screen)
    out = Path(args.root) / args.run
    if out.exists():
        raise SystemExit(f"{out} exists; this writes a new folder only")
    read = json.loads((scr / "read-learned/count-read.json").read_text())
    cn = per_case(read[str(scr / "rows")])
    b4 = per_case(read[args.b442])
    log = json.loads((scr / "rows/removal-log.json").read_text())["entries"]
    removals = {}
    for e in log:
        removals.setdefault((e["count"], e["seed"]), []).append(e)
    step14 = {}
    for line in (scr / "rows/repairs.jsonl").read_text().splitlines():
        r = json.loads(line)
        kinds = [f"{a.get('colour', '?')} {a['kind']}" for rep in r.get("repairs", []) if rep["step"] == 14
                 for a in rep.get("actions", []) if a["kind"] in ("add", "no-room", "no-template")]
        step14[(r["count"], r["seed"])] = kinds

    rows = []
    for key in sorted(cn):
        k, seed = key
        if failure(cn[key], k) != "too few":
            continue
        fin = [cn[key]["red_count"], cn[key]["blue_count"]]
        short = [c for c, v in zip(COLOURS, fin) if v < k]
        rems = removals.get(key, [])
        kept = [e for e in rems if e["kind"] == "remove"]
        target_then_short = [e for e in kept if e["lookahead_learned_counts"][COLOURS.index(e["colour"])] >= k
                             and fin[COLOURS.index(e["colour"])] < k]
        rows.append({"count": k, "seed": seed, "b442": failure(b4[key], k),
                     "b442_counts": [b4[key]["red_count"], b4[key]["blue_count"]], "final_counts": fin, "short_colours": short,
                     "step14": step14.get(key, []),
                     "removals": [{"colour": e["colour"], "kind": e["kind"], "learned_before": e["learned_before"],
                                   "lookahead_counts": e["lookahead_learned_counts"], "pixels": e["pixels"]} for e in rems],
                     "kept_colours": [e["colour"] for e in kept],
                     "lookahead_at_target_final_short": [{"colour": e["colour"], "learned_before": e["learned_before"],
                                                          "lookahead_counts": e["lookahead_learned_counts"]}
                                                         for e in target_then_short]})

    groups = {"all P1-cn too few": rows,
              "too few in P1-cn, not in B442": [r for r in rows if r["b442"] != "too few"],
              "too few in both": [r for r in rows if r["b442"] == "too few"]}

    def summary(g):
        kept_any = [r for r in g if r["kept_colours"]]
        same_colour = [r for r in kept_any if set(r["kept_colours"]) & set(r["short_colours"])]
        return {"cases": len(g),
                "a_removal_kept": len(kept_any),
                "kept_red": sum(r["kept_colours"].count("red") for r in g),
                "kept_blue": sum(r["kept_colours"].count("blue") for r in g),
                "no_removal_tried": sum(not r["removals"] for r in g),
                "a_removal_undone": sum(any(x["kind"] == "undone" for x in r["removals"]) for r in g),
                "short_colour_is_a_kept_removal_colour": len(same_colour),
                "lookahead_read_target_but_final_short": sum(bool(r["lookahead_at_target_final_short"]) for r in g),
                "step14_paste": sum(any(s.endswith(" add") for s in r["step14"]) for r in g),
                "short_red": sum("red" in r["short_colours"] for r in g),
                "short_blue": sum("blue" in r["short_colours"] for r in g),
                "per_count": {str(k): sum(r["count"] == k for r in g) for k in (1, 2, 3)}}

    res = {"groups": {name: {"summary": summary(g), "cases": g} for name, g in groups.items()}}
    md = []
    for name, g in groups.items():
        s = res["groups"][name]["summary"]
        md += [f"### {name}: {s['cases']} cases", "", "counts: " + ", ".join(f"{a} {b}" for a, b in s.items()), "",
               "| k | seed | B442 | final r/b | short | step 14 | step-18 removals: colour, kept/undone, before -> look-ahead r/b |",
               "|---:|---:|---|---|---|---|---|"]
        for r in g:
            rem = "; ".join(f"{x['colour']} {x['kind']}, before {x['learned_before']} -> {x['lookahead_counts'][0]}/"
                            f"{x['lookahead_counts'][1]}" for x in r["removals"]) or "none"
            md.append(f"| {r['count']} | {r['seed']} | {r['b442']} {r['b442_counts'][0]}/{r['b442_counts'][1]} | "
                      f"{r['final_counts'][0]}/{r['final_counts'][1]} | {','.join(r['short_colours']) or '-'} | "
                      f"{', '.join(r['step14']) or '-'} | {rem} |")
        md.append("")
    out.mkdir(parents=True)
    (out / "diagnosis.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "diagnosis.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
