#!/usr/bin/env python3
"""Paper 1, P1-bh: every experts-alone, composed and joint-model read of P1-bh, by both counters side by side.

The supervisor found (2026-12-03) that on 4,500 lone drawings per expert the colour-blob counter (paper1_count_read.count_objects,
the read behind 411 and 527) rejects about a third of the count-3 drawings that the learned counter (P1-ai,
paper1-p1ai-counter/counter.pt, 0.9988 per colour on clean renders) reads as right. The bar (blob read, at least 560) is unchanged;
this file only adds the learned counter's read beside the blob read, on the same pictures and seeds.

  experts alone   per pair of lone folders (red, blue): red right (red count = k on the red picture), blue right (blue count = k on
                  the blue picture), both right on the same seed, by each counter. Pairs: the original lone experts (the 411), P1-r's
                  adapters at try 0 (the 527), and the experts' pick at each N in pick.json
  composed, joint per picture folder: counts right (red = k and blue = k) by each counter; contact (paper1_sample.contact, one read)

Output: <run>/both-counters.json (pooled and per asked count) and both-counters.md (the table), and the same numbers into the W&B
summary of a run in group "confounds".

  python paper1_p1bh_both_counters.py --run paper1-p1bh-decomp/both-counters --decomp /datasets/.../paper1-p1bh-decomp
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_count_read as pcr  # noqa: E402
import paper1_best_sampler as pbs  # noqa: E402

P = ps.PAPER1_ROOT
SPLIT = P / "paper1-first-lone-red" / "split.json"
WANDB = ("prime_lab", "poe-repair-animals-compose")


def counts(folder, seeds, empty, counter):
    pics = ps.load_pictures(folder, seeds)
    br, bb = pcr.count_objects(pics, empty)
    lr, lb = counter.counts(pics.numpy())
    return {"blob": list(zip(br, bb)), "learned": list(zip(lr, lb)), "contact": ps.contact(pics, empty).tolist()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--root", default=str(P))
    ap.add_argument("--decomp", required=True, help="the P1-bh decomposition run folder (pick/, composed-n<N>/, composed-try0/)")
    ap.add_argument("--ns", default="1,2,4,8")
    ap.add_argument("--n", type=int, default=8, help="the N of the composed and joint folders")
    ap.add_argument("--split", default=str(SPLIT))
    ap.add_argument("--set", default="evaluation")
    ap.add_argument("--side", default="touching")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--mean-empty", default=str(pcr.MEAN_EMPTY))
    ap.add_argument("--counter", default=str(pbs.COUNTER_DIR / "counter.pt"))
    ap.add_argument("--no-wandb", dest="wandb", action="store_false")
    a = ap.parse_args(argv)
    folder = ps.run_dir(a)
    D = Path(a.decomp)
    empty = ps.load_mean_empty(a.mean_empty)
    counter = pbs.LearnedCounter(a.counter)
    lone_pairs = [("original lone experts (the 411)", P / "paper1-first-lone-red", P / "paper1-first-lone-blue"),
                  ("P1-r adapters, try 0 (the 527)", P / "paper1-count-adapter-red" / "eval-s1", P / "paper1-count-adapter-blue" / "eval-s1")]
    lone_pairs += [(f"adapters + best of {n} lone pick", D / "pick" / f"experts-n{n}" / "red", D / "pick" / f"experts-n{n}" / "blue")
                   for n in (int(x) for x in a.ns.split(","))]
    n = a.n
    pictures = [("composed, plain experts (centre head twice per step)", P / "paper1-methodA-joint4-w192-u48k-centre-twice" / "rows"),
                ("composed, adapters only (try 0)", D / f"composed-try0"),
                (f"composed, adapters + best of {n} lone pick", D / f"composed-n{n}"),
                ("joint model alone, single try", P / "paper1-joint-rival" / "rows"),
                (f"joint model, best of {n} picked by the learned counter", D / "pick" / f"joint-n{n}"),
                (f"joint model at the experts' picked noise (N = {n})", D / "pick" / f"joint-at-expert-pick-n{n}")]
    out = {"counters": {"blob": "paper1_count_read.count_objects (the bar's read)", "learned": a.counter},
           "experts_alone": {}, "pictures": {}}
    for name, rd, bd in lone_pairs:
        row = {}
        for k in ps.COUNTS:
            seeds = ps.seeds_for(a, k)
            r, b = counts(rd / f"count-{k}", seeds, empty, counter), counts(bd / f"count-{k}", seeds, empty, counter)
            row[f"count-{k}"] = {"seeds": len(seeds)}
            for c in ("blob", "learned"):
                rr = [x[0] == k for x in r[c]]
                bb = [x[1] == k for x in b[c]]
                row[f"count-{k}"].update({f"{c}_red_right": sum(rr), f"{c}_blue_right": sum(bb),
                                          f"{c}_both_right": sum(x and y for x, y in zip(rr, bb))})
        row["pooled"] = {key: sum(row[f"count-{k}"][key] for k in ps.COUNTS) for key in row["count-1"]}
        out["experts_alone"][name] = row
        print(json.dumps({name: row["pooled"]}), flush=True)
    for name, pf in pictures:
        row = {}
        for k in ps.COUNTS:
            seeds = ps.seeds_for(a, k)
            c = counts(pf / f"count-{k}", seeds, empty, counter)
            row[f"count-{k}"] = {"seeds": len(seeds), "blob_counts_right": sum(x == (k, k) for x in c["blob"]),
                                 "learned_counts_right": sum(x == (k, k) for x in c["learned"]), "contact": sum(map(bool, c["contact"]))}
        row["pooled"] = {key: sum(row[f"count-{k}"][key] for k in ps.COUNTS) for key in row["count-1"]}
        out["pictures"][name] = row
        print(json.dumps({name: row["pooled"]}), flush=True)
    (folder / "both-counters.json").write_text(json.dumps(out, indent=1) + "\n")
    md = ["| Experts alone (626 touching evaluation seeds) | red right blob | red right learned | blue right blob | blue right learned "
          "| both right blob (the bar's read) | both right learned |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in out["experts_alone"].items():
        p = row["pooled"]
        md.append(f"| {name} | {p['blob_red_right']} | {p['learned_red_right']} | {p['blob_blue_right']} | {p['learned_blue_right']} "
                  f"| {p['blob_both_right']} | {p['learned_both_right']} |")
    md += ["", "| Composed and joint pictures (626) | counts right blob | counts right learned | contact |", "|---|---:|---:|---:|"]
    for name, row in out["pictures"].items():
        p = row["pooled"]
        md.append(f"| {name} | {p['blob_counts_right']} | {p['learned_counts_right']} | {p['contact']} |")
    (folder / "both-counters.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    if a.wandb:
        try:
            import wandb
            wb = wandb.init(entity=WANDB[0], project=WANDB[1], name="P1-bh: every read by both counters (blob and learned)",
                            job_type="paper1-read", group="confounds", tags=["P1-bh", "code:" + a.run], dir=str(folder),
                            notes="The blob counter undercounts count-3 lone drawings against the learned counter; every P1-bh read "
                                  "by both. Bar unchanged (blob, experts alone both right at least 560).")
            flat = {}
            for part in ("experts_alone", "pictures"):
                for name, row in out[part].items():
                    flat.update({f"{name}/{k}": v for k, v in row["pooled"].items()})
            wb.summary.update(flat)
            (folder / "wandb.json").write_text(json.dumps({"url": wb.url}) + "\n")
            wb.finish()
        except Exception as error:
            print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)


if __name__ == "__main__":
    main()
