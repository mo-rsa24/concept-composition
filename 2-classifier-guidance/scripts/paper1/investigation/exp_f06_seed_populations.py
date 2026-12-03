#!/usr/bin/env python3
"""EXP-F-06: test cases chosen by the experts' collisions, apart and unfiltered seeds (registered at commit 85829943, used verbatim).

Question: does the contact lead hold on starting noises not selected for lone-expert overlap?
Primary hypothesis: on fresh unfiltered seeds, Method A and the best version lead the joint model on contact rate by at least 0.05.
Competing: the lead is a selection artefact, under 0.02 on unfiltered seeds. Independent variable: seed population (touching 626,
apart 142, unfiltered 768). Baseline: joint model with and without repair. Negative control: paste on apart seeds (contact near 0).
Data: apart evaluation seeds (142); fresh unfiltered seeds 80,000 to 80,255 at counts 1 to 3 (768, development only). Single try.
Evaluation: pixel contact rule, learned counter. Success: lead at least 0.05 on unfiltered seeds with p below 0.05. Failure: under
0.02. Inconclusive: 0.02 to 0.05. Statistics: paired exact McNemar on the same cases; sign-flip test clustered by starting noise.

The pictures come from the project's samplers unchanged, run through paper1_gpu.sbatch (see the launcher beside this file):
  method_a      Method A, the correction twice per step (paper1_layout_repair.py sample --repair-step -1)
  b442          the best version: the centre-head correction twice per step, layout repair at step 14 held 8 (paper1_layout_repair.py)
  joint         the joint model, single try (paper1_rivals.py joint-sample --repair-step -1)
  joint_repair  the joint model with the same repair (paper1_rivals.py joint-sample)
  paste         the red lone picture with the blue lone picture laid over it, lower object on top (paper1_sample.py paste)
On the touching 626 the existing folders are read (Method A twice per step, P1-af, the joint model's rows, P1-ao, the lower-on-top
paste row). The lead is method minus joint, in contact rate, for each of the four method and baseline pairs.

  read   <run>/read.json and read.md: per population and method, contact and counts right (learned counter) with rates; the four
         leads with exact McNemar and the clustered sign-flip p (one-sided, method better); the paste negative control; on the
         unfiltered population, the same split by whether the experts' own lone pictures touch (paper1_sample.apart)
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import exp_f_common as fc  # noqa: E402
import paper1_sample as ps  # noqa: E402
import paper1_count_read as pcr  # noqa: E402

ROOT = ps.PAPER1_ROOT
RUN = "paper1-exp-f06-seed-populations"
UNFILTERED = list(range(80000, 80256))
METHODS = ("method_a", "b442")
BASELINES = ("joint", "joint_repair")


def folders(pop):
    if pop == "touching":
        return {"method_a": {k: ROOT / "paper1-methodA-joint4-w192-u48k-twice" / "rows" for k in ps.COUNTS},
                "b442": {k: ROOT / f"paper1-p1af-centre-repair-c{k}" / "rows" for k in ps.COUNTS},
                "joint": {k: ROOT / "paper1-joint-rival" / "rows" for k in ps.COUNTS},
                "joint_repair": {k: ROOT / "paper1-p1ao-joint-repair" / "rows" for k in ps.COUNTS},
                "paste": {k: ROOT / "paper1-first-row-paste-lower" for k in ps.COUNTS}}
    base = ROOT / RUN / pop
    return {m: {k: base / m for k in ps.COUNTS} for m in METHODS + BASELINES + ("paste",)}


def cases(pop):
    if pop == "touching":
        return [(k, s) for k in ps.COUNTS for s in fc.split_seeds(k)]
    if pop == "apart":
        return [(k, s) for k in ps.COUNTS for s in fc.split_seeds(k, side="apart")]
    return [(k, s) for k in ps.COUNTS for s in UNFILTERED]


def read_method(fold, cs, empty):
    rows = []
    for k in ps.COUNTS:
        sub = [c for c in cs if c[0] == k]
        if sub:
            rows += fc.read_folder(fold[k], sub, empty)
    return rows


def compare(a, b, cs):
    clusters = [c[1] for c in cs]
    ca, cb = [r["contact"] for r in a], [r["contact"] for r in b]
    n = max(1, len(cs))
    return {"lead_contact_rate": round((sum(ca) - sum(cb)) / n, 4), **fc.mcnemar(ca, cb),
            "sign_flip": fc.sign_flip(ca, cb, clusters),
            "counts_learned": fc.mcnemar([r["right_learned"] for r in a], [r["right_learned"] for r in b])}


def cmd_read(args):
    folder = ps.run_dir(args)
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    out = {"rule": "contact: some red pixel within 1 pixel of some blue pixel (paper1_sample.contact); counts right: learned counter "
                   "(P1-ai) reads (k, k)", "populations": {}}
    lines = []
    for pop in ("touching", "apart", "unfiltered"):
        cs = cases(pop)
        fold = folders(pop)
        reads = {m: read_method(fold[m], cs, empty) for m in METHODS + BASELINES + ("paste",)}
        entry = {"cases": len(cs), "distinct_noises": len({c[1] for c in cs}), "methods": {}, "leads": {}}
        for m, rows in reads.items():
            entry["methods"][m] = {"contact": sum(r["contact"] for r in rows), "contact_rate": round(sum(r["contact"] for r in rows) / len(cs), 4),
                                   "counts_right_learned": sum(r["right_learned"] for r in rows),
                                   "by_count_contact": [sum(r["contact"] for r in rows if r["case"][0] == k) for k in ps.COUNTS]}
        for m in METHODS:
            for b in BASELINES:
                entry["leads"][f"{m}_minus_{b}"] = compare(reads[m], reads[b], cs)
        if pop == "unfiltered":
            touch = []
            for k in ps.COUNTS:
                r = ps.load_pictures(ROOT / RUN / "unfiltered" / "lone-red" / f"count-{k}", UNFILTERED)
                b = ps.load_pictures(ROOT / RUN / "unfiltered" / "lone-blue" / f"count-{k}", UNFILTERED)
                touch += (~ps.apart(r, b, empty)).tolist()
            entry["experts_touch"] = {"touching": sum(touch), "apart": len(touch) - sum(touch)}
            for label, keep in (("experts_touching", True), ("experts_apart", False)):
                idx = [i for i, t in enumerate(touch) if t == keep]
                sub = [cs[i] for i in idx]
                entry[label] = {"cases": len(sub), "leads": {}}
                for m in METHODS:
                    for b in BASELINES:
                        entry[label]["leads"][f"{m}_minus_{b}"] = compare([reads[m][i] for i in idx], [reads[b][i] for i in idx], sub)
        out["populations"][pop] = entry
        lines.append(f"\n### {pop}: {len(cs)} cases, {entry['distinct_noises']} noises\n")
        lines.append("| method | contact | contact rate | counts right (learned) |\n|---|---:|---:|---:|")
        for m, v in entry["methods"].items():
            lines.append(f"| {m} | {v['contact']} | {v['contact_rate']} | {v['counts_right_learned']} |")
        lines.append("\n| lead | contact-rate lead | only method / only baseline | p McNemar | p sign-flip (clustered) |\n|---|---:|---|---:|---:|")
        for name, v in entry["leads"].items():
            lines.append(f"| {name} | {v['lead_contact_rate']} | {v['only_a']} / {v['only_b']} | {v['p_a_better']:.3g} | "
                         f"{v['sign_flip']['p_a_better']:.3g} |")
    fc.write_json(folder / "read.json", out)
    (folder / "read.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("read")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
