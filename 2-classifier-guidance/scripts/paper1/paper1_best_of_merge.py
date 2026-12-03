"""Best of N from tries drawn in two runs of paper1_best_sampler.py (P1-ba, stage 0: best of 8 on B442).

paper1_best_sampler.py has no switch to start at a later try, so tries 4 to 7 were drawn as a second run with every base seed moved
up by 4,000,000 and --tries 4: its try j starts from (seed + 4,000,000) + 1,000,000 j, which is the first run's try 4 + j. Seeds
only name files inside the sampler, so those pictures are the ones a single --tries 8 run would have drawn.

This script applies the sampler's own pick rule over all tries: the chosen picture is the first try whose blob count of the step-22
clean-picture prediction (pick_read["blob"] in repairs.jsonl) equals (k, k), try 0 when none does. Before picking it re-derives the
first run's own best-of pick from the same records and refuses to go on unless it matches that run's picks.json and pick-blob/
pictures byte for byte.

  python paper1_best_of_merge.py --first <run> --more <run> --more-start 4 --out <folder> --counts 1,2,3

Each run holds c<k>/repairs.jsonl and c<k>/tries/try-<j>/count-<k>/<seed + 1,000,000 j>.png. Writes <out>/count-<k>/<seed>.png,
<out>/picks.json and <out>/summary.json (pick histogram, compute per picture).
"""
import argparse
import json
import shutil
from pathlib import Path

TRY_OFFSET = 1_000_000


def records(run, k, start):
    """{(base seed, try): record} for one count, try numbered from start."""
    out = {}
    for line in (Path(run) / f"c{k}" / "repairs.jsonl").read_text().splitlines():
        r = json.loads(line)
        j = r["try"] + start
        base = r["base_seed"] - start * TRY_OFFSET
        if r["seed"] != base + TRY_OFFSET * j:
            raise SystemExit(f"{run} c{k}: seed {r['seed']} is not base {base} + {TRY_OFFSET} x try {j}")
        out[(base, j)] = r | {"run": str(run), "local_try": r["try"]}
    return out


def picture(rec, k):
    return Path(rec["run"]) / f"c{k}" / "tries" / f"try-{rec['local_try']}" / f"count-{k}" / f"{rec['seed']:06d}.png"


def pick(recs, seeds, tries, k):
    return {s: next((j for j in range(tries) if tuple(recs[(s, j)]["pick_read"]["blob"]) == (k, k)), 0) for s in seeds}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--first", required=True)
    ap.add_argument("--more", required=True)
    ap.add_argument("--more-start", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--counts", default="1,2,3")
    args = ap.parse_args()
    out = Path(args.out)
    first_summary = json.loads((Path(args.first) / "c1" / "summary.json").read_text())
    first_tries = first_summary["tries"]
    if first_tries != args.more_start:
        raise SystemExit(f"--first drew {first_tries} tries, --more-start is {args.more_start}")
    all_picks, histogram, evals, one_try, cases, check = [], {}, 0.0, [], 0, {}
    for k in [int(c) for c in args.counts.split(",")]:
        recs = records(args.first, k, 0) | records(args.more, k, args.more_start)
        seeds = sorted({s for s, _ in recs})
        more_tries = json.loads((Path(args.more) / f"c{k}" / "summary.json").read_text())["tries"]
        tries = args.more_start + more_tries
        missing = [(s, j) for s in seeds for j in range(tries) if (s, j) not in recs]
        if missing:
            raise SystemExit(f"count {k}: {len(missing)} (seed, try) records missing, first {missing[:3]}")
        # the check: the first run's own pick, re-derived, equals its picks.json and its pick-blob pictures
        own = pick(recs, seeds, first_tries, k)
        logged = {p["seed"]: p["try"] for p in json.loads((Path(args.first) / f"c{k}" / "picks.json").read_text())
                  if p["counter"] == "blob"}
        differ = [s for s in seeds if own[s] != logged[s]]
        bytes_differ = [s for s in seeds if picture(recs[(s, own[s])], k).read_bytes()
                        != (Path(args.first) / f"c{k}" / "pick-blob" / f"count-{k}" / f"{s:06d}.png").read_bytes()]
        check[f"count-{k}"] = {"cases": len(seeds), "pick_differs": len(differ), "picture_differs": len(bytes_differ)}
        if differ or bytes_differ:
            raise SystemExit(f"count {k}: re-derived best of {first_tries} differs from the run's own ({check[f'count-{k}']})")
        chosen = pick(recs, seeds, tries, k)
        folder = out / f"count-{k}"
        folder.mkdir(parents=True, exist_ok=True)
        for s in seeds:
            shutil.copyfile(picture(recs[(s, chosen[s])], k), folder / f"{s:06d}.png")
            all_picks.append({"seed": s, "count": k, "counter": "blob", "try": chosen[s]})
            histogram[str(chosen[s])] = histogram.get(str(chosen[s]), 0) + 1
        evals += sum(r["evaluations"] for r in recs.values())
        one_try += [r["evaluations"] for r in recs.values()]
        cases += len(seeds)
    tries = args.more_start + json.loads((Path(args.more) / "c1" / "summary.json").read_text())["tries"]
    per_try = sum(one_try) / len(one_try)
    to_pick = 2 * first_summary["pick_step"] + sum(1 for s in first_summary["repair_steps"] if s < first_summary["pick_step"]) * (
        first_summary["preview_steps"] - 1)
    ratio_expert = first_summary["expert_calls_per_picture"] / first_summary["evaluations_per_picture"]
    ratio_delta = first_summary["delta_calls_per_picture"] / first_summary["evaluations_per_picture"]
    per_picture = evals / cases
    summary = {"stage": "p1-best-of-merge", "first": args.first, "more": args.more, "more_start": args.more_start, "tries": tries,
               "try_offset": TRY_OFFSET, "pick_step": first_summary["pick_step"], "pick_counter": "blob",
               "pick_rule": first_summary["pick_rule"], "check_best_of_first": check, "pick_try_histogram": histogram,
               "cases": cases, "evaluations_per_picture": round(per_picture, 3), "evaluations_per_try_mean": round(per_try, 3),
               "evaluations_base": first_summary["evaluations_base"],
               "evaluations_if_only_chosen_finished": round(tries * to_pick + (per_try - to_pick), 1),
               "expert_calls_per_picture": round(per_picture * ratio_expert, 2),
               "delta_calls_per_picture": round(per_picture * ratio_delta, 2)}
    (out / "picks.json").write_text(json.dumps(all_picks) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
