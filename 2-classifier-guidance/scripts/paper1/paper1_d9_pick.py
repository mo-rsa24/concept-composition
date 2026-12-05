#!/usr/bin/env python3
"""Paper 1, design D9: pick among saved tries on counts and contact together (the design and its bar:
artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D9: pick among saved tries on counts and contact
together', written before this file). Nothing is sampled: it reads tries already saved as <tries-dir with {j}>/count-<k>/<seed +
1,000,000 j>.png (P1-cv's P1-ct tries, paper1-p1cv-626/tries/try-{j}).

Two pick rules over the same tries, for every N from 1 to --max-tries:
  old   P1-bt's rule (paper1_improved_sampler.py pick-saved): the first of tries 0 to N-1 whose learned count on the finished
        picture is (k, k); try 0 when none.
  both  the first of tries 0 to N-1 whose learned count is (k, k) and whose pixel contact holds (paper1_sample.contact: some red
        pixel within 1 pixel of some blue pixel); the old rule's pick when none. So whenever the old pick has the learned count
        right, this pick has it right too.

Also the ceiling for every N: the cases where some try has the counts right, some try has contact, and some try has both.

The contact gain read here is by the pixel rule the 'both' pick was made on, so it is optimistic; the blind round under the strict
rule decides. The gate to that round is fixed below, before any pick exists.

  pick   --run <run> --tries-dir '<path with {j}>' --max-tries 4 --split <split.json> --set evaluation --side touching
         [--old-picks <picks.json of the old rule>]   the identity check: this file's old rule against a saved picks.json
         Writes <run>/both/best-of-<N>/count-<k>/<seed>.png, picks.json and summary.json. Refuses to overwrite a summary.json.

CPU is enough (set CUDA_VISIBLE_DEVICES="").
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_count_read as pcr  # noqa: E402
import paper1_best_sampler as pbs  # noqa: E402

ROOT = ps.PAPER1_ROOT
COUNTER = ROOT / "paper1-p1ai-counter" / "counter.pt"
MIN_CONTACT_GAIN = 10          # gate: the 'both' pick's pixel contact at --max-tries at least this far above the old pick's
MAX_COUNTS_FALL = 5            # gate: its learned counts right not more than this below the old pick's


def old_rule(counts_ok, n):
    """P1-bt's rule over tries 0 to n-1."""
    return next((j for j in range(n) if counts_ok[j]), 0)


def both_rule(counts_ok, touch, n):
    """The first try with counts right and contact; the old rule's pick when none."""
    return next((j for j in range(n) if counts_ok[j] and touch[j]), old_rule(counts_ok, n))


def cmd_pick(args):
    begin = time.time()
    folder = ps.run_dir(args)
    if (folder / "summary.json").exists():
        raise SystemExit(f"{folder / 'summary.json'} exists; never overwrite")
    counter = pbs.LearnedCounter(args.counter_checkpoint)
    empty01 = ps.load_mean_empty(args.mean_empty)
    tries = args.max_tries
    picks = []
    tally = {n: {"old": {"counts_right": 0, "contact": 0, "both": 0}, "both": {"counts_right": 0, "contact": 0, "both": 0},
                 "ceiling": {"some_try_counts_right": 0, "some_try_contact": 0, "some_try_both": 0}, "picks_that_differ": 0}
             for n in range(1, tries + 1)}
    for k in ps.parse_counts(args.counts):
        seeds = ps.seeds_for(args, k)
        paths = {j: [Path(args.tries_dir.format(j=j)) / f"count-{k}" / f"{s + pbs.TRY_OFFSET * j:06d}.png" for s in seeds]
                 for j in range(tries)}
        missing = [str(p) for j in paths for p in paths[j] if not p.exists()]
        if missing:
            raise SystemExit(f"count {k}: {len(missing)} saved tries missing, first {missing[:2]}")
        learned, touch = [], []
        for j in range(tries):
            pics = pcr.load_paths(paths[j])
            rc, bc = counter.counts(pics.numpy())
            learned.append(list(zip(rc, bc)))
            touch.append([bool(t) for t in ps.contact(pics, empty01).tolist()])
        for m, s in enumerate(seeds):
            ok = [tuple(learned[j][m]) == (k, k) for j in range(tries)]
            tc = [touch[j][m] for j in range(tries)]
            chosen = {"old": {}, "both": {}}
            for n in range(1, tries + 1):
                jo, jb = old_rule(ok, n), both_rule(ok, tc, n)
                chosen["old"][str(n)], chosen["both"][str(n)] = jo, jb
                for rule, j in (("old", jo), ("both", jb)):
                    t = tally[n][rule]
                    t["counts_right"] += ok[j]
                    t["contact"] += tc[j]
                    t["both"] += ok[j] and tc[j]
                c = tally[n]["ceiling"]
                c["some_try_counts_right"] += any(ok[:n])
                c["some_try_contact"] += any(tc[:n])
                c["some_try_both"] += any(a and b for a, b in zip(ok[:n], tc[:n]))
                tally[n]["picks_that_differ"] += jo != jb
                out = folder / "both" / f"best-of-{n}" / f"count-{k}"
                out.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(paths[jb][m], out / f"{s:06d}.png")
            picks.append({"seed": int(s), "count": k, "try_by_n_old": chosen["old"], "try_by_n_both": chosen["both"],
                          "learned": [list(map(int, learned[j][m])) for j in range(tries)], "pixel_contact": tc})
    cases = len(picks)
    identity = None
    if args.old_picks:
        saved = {(p["count"], p["seed"]): p["try_by_n"] for p in json.loads(Path(args.old_picks).read_text())}
        same = sum(all(saved.get((p["count"], p["seed"]), {}).get(str(n)) == p["try_by_n_old"][str(n)]
                       for n in range(1, tries + 1) if str(n) in saved.get((p["count"], p["seed"]), {})) for p in picks)
        identity = {"old_picks": args.old_picks, "cases_with_the_same_old_pick": same, "cases": cases, "holds": same == cases}
    top = tally[tries]
    gain = top["both"]["contact"] - top["old"]["contact"]
    fall = top["old"]["counts_right"] - top["both"]["counts_right"]
    summary = {"stage": "d9-pick", "tries_dir": args.tries_dir, "max_tries": tries, "cases": cases,
               "rules": {"old": "the first of tries 0 to N-1 whose learned count is (k, k); try 0 when none",
                         "both": "the first of tries 0 to N-1 whose learned count is (k, k) and whose pixel contact holds; "
                                 "the old rule's pick when none"},
               "reads": "counts right by the learned counter; contact by paper1_sample.contact (the pixel rule). The 'both' "
                        "pick was made on these reads, so its contact here is optimistic; the blind round decides",
               "by_tries": {str(n): t for n, t in tally.items()},
               "gate_to_blind_round": {"min_contact_gain": MIN_CONTACT_GAIN, "max_counts_fall": MAX_COUNTS_FALL,
                                       "contact_gain_at_max_tries": gain, "counts_fall_at_max_tries": fall,
                                       "go": gain >= MIN_CONTACT_GAIN and fall <= MAX_COUNTS_FALL},
               "identity_old_rule": identity, "counter_checkpoint": counter.path, "counter_threshold": counter.thr,
               "seconds": round(time.time() - begin, 1), "device": ps.device_name(),
               "seed_choice": {"split": args.split, "set": args.set, "side": args.side, "limit": args.limit}}
    (folder / "picks.json").write_text(json.dumps(picks) + "\n")
    (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)
    if identity is not None and not identity["holds"]:
        raise SystemExit("identity check failed: the old rule here differs from the saved picks")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("pick")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--tries-dir", required=True, help="a saved try's folder with {j} for the try number, holding count-<k>/")
    p.add_argument("--max-tries", type=int, default=4)
    p.add_argument("--old-picks", help="a picks.json written by paper1_improved_sampler.py pick-saved over the same tries")
    p.add_argument("--counter-checkpoint", default=str(COUNTER))
    p.add_argument("--mean-empty", default=str(pcr.MEAN_EMPTY))
    p.add_argument("--counts", default="1,2,3")
    p.add_argument("--seeds")
    p.add_argument("--split")
    p.add_argument("--set", choices=ps.SEED_SETS)
    p.add_argument("--side", choices=["touching", "apart"], default="touching")
    p.add_argument("--limit", type=int)
    args = ap.parse_args(argv)
    cmd_pick(args)


if __name__ == "__main__":
    main()
