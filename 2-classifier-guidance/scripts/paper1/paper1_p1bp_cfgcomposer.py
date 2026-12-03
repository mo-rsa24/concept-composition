#!/usr/bin/env python3
"""Paper 1, P1-bp: the CFGComposer-style baseline rebuilt here, sampling only (supervisor page, 2026-12-03 11:35 UTC; bar there).

CFGComposer (arXiv 2611.15101) runs two frozen single-condition experts and a whole jointly trained model at sampling as
eps = eps_PoE + lambda (eps_joint - eps_PoE). In this project's denoised-picture form (paper-1-investigation/
02b-closest-methods-comparison.md):

  D = D_sum + lambda (D_joint - D_sum),   D_sum = D_red + D_blue - D_empty

D_red, D_blue, D_empty are the frozen experts called exactly as paper1_interaction.expert_guesses calls them (both experts told the
asked count k), and D_sum is paper1_interaction.combined's plain sum, the same floating-point operations. D_joint is the trained
joint rival (P1-p, paper1-joint-rival; its validation.json names the kept snapshot) called exactly as paper1_joint_model.cmd_sample
calls it: label paper1_joint_model.labels6(k, k), red's count one-hot then blue's, output cast to float. The sampler is
paper1_sample.heun over paper1_sample.sigmas (32 Heun steps, 63 evaluations), from paper1_sample.starting_noise at the case's seed,
the same as the composed sampler and the joint model's own sampler. Nothing is repaired and there is one try per case.

The mixture is computed as (1 - lambda) D_sum + lambda D_joint, which is the same quantity and makes both ends exact in floating
point: lambda 0 gives D_sum bit for bit (the plain sum's pictures) and lambda 1 gives D_joint bit for bit (the joint model's own
pictures). All four networks are called at every evaluation whatever lambda is, so the identity checks test the same code path.

Network calls per finished picture: 63 evaluations, each red, blue, empty and the joint model, 252 calls (Method A twice per step:
3 expert calls and 2 correction calls per evaluation, 315; the joint model alone: 63).

Subcommands:
  sample     the baseline at --lam (or the lambda named by --lam-from chosen.json); pictures in <run>/count-<k>/<seed:06d>.png and
             a timing record (seconds per picture, network calls per picture, the encoders' check)
  reference  pictures through the original code paths, for the identity checks: --kind plainsum is paper1_sample.cmd_plainsum's
             denoiser (paper1_sample.plainsum_denoiser), --kind joint is paper1_joint_model.cmd_sample's denoiser; same seeds and
             batches as sample
  table      per method, per asked count and pooled: counts right on the blob read (paper1_count_read read) and on the learned read
             (paper1_improved_sampler read-learned), and contact (paper1_sample.contact, one pixel read, the same in both files).
             With --choose: the bar's rule on these (tuning) reads, the method with the most counts right on the learned read, ties
             to the higher contact, a remaining tie to the method listed first; written to chosen.json with its lambda. With --pairs:
             paired comparisons on the shared cases, per line (counts right blob, counts right learned, contact): cases where only
             the first is right, only the second is right, and the one-sided exact McNemar p in each direction (binomial, n = the
             discordant cases, p 0.5). Writes table.json and table.md.

  python paper1_p1bp_cfgcomposer.py sample --run paper1-p1bp-cfgcomposer/tune-l0.7 --lam 0.7 \\
      --split /datasets/mmolefe/poe_repair_min/paper1/paper1-first-lone-red/split.json --set tuning --side touching --limit 128
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_joint_model as pj  # noqa: E402

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
JOINT_MODEL = ROOT / "paper1-joint-rival"
EVALS = 2 * ps.STEPS - 1                      # 63 evaluations per picture
CALLS_PER_EVAL = 4                            # red, blue, empty, joint
LINES = (("blob_counts_right", "counts right, blob read"), ("learned_counts_right", "counts right, learned read"),
         ("contact", "contact"))


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def joint_net(model):
    net_path = Path(json.loads((resolve(model) / "validation.json").read_text())["kept"])
    net, encoder = ps.load_net(net_path)
    return net, encoder, net_path


def encoder_record(enc):
    return {"type": type(enc).__name__, **{k: (v if isinstance(v, (int, float, str, bool)) else repr(v))
                                           for k, v in sorted(vars(enc).items()) if not k.startswith("_")}}


def baseline_denoiser(nets, joint, k, n, lam):
    """D = (1 - lam) D_sum + lam D_joint at count k for n pictures; the same as D_sum + lam (D_joint - D_sum)."""
    labels = ps.one_hot(k, n)
    kk = torch.full((n,), k, device=DEV)
    labels_joint = pj.labels6(kk, kk)

    def denoise(x, s, step, second=False):
        sv = s.expand(len(x))
        d_r, d_b, d_e = pi.expert_guesses(nets, x, sv, labels)
        d_sum = pi.combined(d_r, d_b, d_e)
        d_joint = joint(x, sv, labels_joint).float()
        return (1.0 - lam) * d_sum + lam * d_joint
    return denoise


@torch.no_grad()
def cmd_sample(args):
    lam = args.lam
    if args.lam_from:
        lam = float(json.loads(resolve(args.lam_from).read_text())["lambda"])
    if lam is None or not 0.0 <= lam <= 1.0:
        raise SystemExit("give --lam in 0 to 1, or --lam-from a chosen.json")
    folder = ps.run_dir(args)
    nets, encoder = ps.load_three(args)
    joint, joint_encoder, net_path = joint_net(args.model)
    enc_e, enc_j = encoder_record(encoder), encoder_record(joint_encoder)
    if enc_e != enc_j:
        raise SystemExit(f"the experts' and the joint model's encoders differ: {enc_e} against {enc_j}")
    t = ps.sigmas()
    counts = ps.parse_counts(args.counts)
    pictures, begin = 0, time.time()
    for k in counts:
        for batch in ps.batches(ps.seeds_for(args, k), args.batch):
            x, _ = ps.starting_noise(batch)
            x = ps.heun(baseline_denoiser(nets, joint, k, len(batch), lam), x, t)
            ps.save(ps.to_uint8(encoder, x), folder / f"count-{k}", batch)
            pictures += len(batch)
    seconds = time.time() - begin
    ps.log_json(folder, "timing", {
        "stage": "p1bp-cfgcomposer-baseline", "lambda": lam, "lambda_from": args.lam_from,
        "rule": "D = (1 - lambda) D_sum + lambda D_joint = D_sum + lambda (D_joint - D_sum), D_sum = D_red + D_blue - D_empty",
        "joint_net": str(net_path), "joint_label": "labels6(k, k)", "expert_label": "one_hot(k) to red and blue",
        "experts": [args.red_net, args.blue_net, args.empty_net], "encoder": enc_e, "counts": counts,
        "steps": ps.STEPS, "evaluations_per_picture": EVALS, "network_calls_per_evaluation": CALLS_PER_EVAL,
        "network_calls_per_picture": EVALS * CALLS_PER_EVAL, "tries": 1, "repair": None,
        "seed_choice": {"seeds": args.seeds, "split": args.split, "set": args.set, "side": args.side, "limit": args.limit},
        "batch": args.batch, "pictures": pictures, "seconds": round(seconds, 1),
        "seconds_per_picture": round(seconds / max(1, pictures), 4), "device": ps.device_name()})
    print(json.dumps({"lambda": lam, "pictures": pictures, "seconds_per_picture": round(seconds / max(1, pictures), 4)}), flush=True)


@torch.no_grad()
def cmd_reference(args):
    folder = ps.run_dir(args)
    if args.kind == "plainsum":
        nets, encoder = ps.load_three(args)
        calls, what = 3, "paper1_sample.plainsum_denoiser (cmd_plainsum's), both experts told k"
    else:
        ps.use_edm2(args.edm2)
        joint, encoder, net_path = joint_net(args.model)
        calls, what = 1, f"paper1_joint_model.cmd_sample's denoiser, {net_path}, labels6(k, k)"
    t = ps.sigmas()
    counts = ps.parse_counts(args.counts)
    pictures, begin = 0, time.time()
    for k in counts:
        for batch in ps.batches(ps.seeds_for(args, k), args.batch):
            x, _ = ps.starting_noise(batch)
            if args.kind == "plainsum":
                denoise = ps.plainsum_denoiser(nets, ps.one_hot(k, len(batch)), ps.one_hot(k, len(batch)))
            else:
                kk = torch.full((len(batch),), k, device=DEV)
                labels = pj.labels6(kk, kk)
                denoise = (lambda z, s, step, second, labels=labels: joint(z, s.expand(len(z)), labels).float())
            ps.save(ps.to_uint8(encoder, ps.heun(denoise, x, t)), folder / f"count-{k}", batch)
            pictures += len(batch)
    seconds = time.time() - begin
    ps.log_json(folder, "timing", {"stage": f"p1bp-reference-{args.kind}", "denoiser": what, "counts": counts,
                                   "network_calls_per_picture": EVALS * calls, "batch": args.batch,
                                   "seed_choice": {"seeds": args.seeds, "split": args.split, "set": args.set, "side": args.side,
                                                   "limit": args.limit},
                                   "pictures": pictures, "seconds": round(seconds, 1),
                                   "seconds_per_picture": round(seconds / max(1, pictures), 4), "device": ps.device_name()})


# ---------------------------------------------------------------------------------------------------------------------------------------
# The table, the choice and the paired comparison


def one_sided(wins, losses):
    """P(X >= wins) for X ~ Binomial(wins + losses, 0.5): the exact one-sided McNemar p that the first is better."""
    n = wins + losses
    if n == 0:
        return 1.0
    return sum(math.comb(n, i) for i in range(wins, n + 1)) / 2 ** n


def per_seed(read, key):
    """{(count, seed): row} for one picture folder of a count-read.json."""
    entry = read[key]
    return {(int(c.split("-")[1]), r["seed"]): r for c, v in entry["per_count"].items() for r in v["per_seed"]}


def method_rows(blob, learned):
    """Per case: blob_counts_right, learned_counts_right, contact (contact from the blob file; checked equal to the learned file's)."""
    out = {}
    for case, b in blob.items():
        l = learned[case]
        if bool(b["contact"]) != bool(l["contact"]):
            raise SystemExit(f"contact differs between the two reads at {case}")
        out[case] = {"blob_counts_right": bool(b["counts_right"]), "learned_counts_right": bool(l["counts_right"]),
                     "contact": bool(b["contact"])}
    return out


def tally(rows):
    per = {}
    for k in sorted({c for c, _ in rows}):
        sel = [r for (c, _), r in rows.items() if c == k]
        per[f"count-{k}"] = {"cases": len(sel), **{line: sum(r[line] for r in sel) for line, _ in LINES}}
    pooled = {"cases": len(rows), **{line: sum(r[line] for r in rows.values()) for line, _ in LINES}}
    return {"pooled": pooled, "per_count": per}


def paired(a_rows, b_rows):
    shared = sorted(set(a_rows) & set(b_rows))
    out = {"shared_cases": len(shared)}
    for line, _ in LINES:
        for scope in ["pooled"] + [f"count-{k}" for k in sorted({c for c, _ in shared})]:
            cases = shared if scope == "pooled" else [c for c in shared if f"count-{c[0]}" == scope]
            a_only = sum(a_rows[c][line] and not b_rows[c][line] for c in cases)
            b_only = sum(b_rows[c][line] and not a_rows[c][line] for c in cases)
            out.setdefault(line, {})[scope] = {
                "cases": len(cases), "first_right": sum(a_rows[c][line] for c in cases),
                "second_right": sum(b_rows[c][line] for c in cases), "only_first_right": a_only, "only_second_right": b_only,
                "p_first_better_one_sided": round(one_sided(a_only, b_only), 6),
                "p_second_better_one_sided": round(one_sided(b_only, a_only), 6)}
    return out


def cmd_table(args):
    folder = ps.run_dir(args)
    blob = json.loads(resolve(args.blob_read).read_text())
    learned = json.loads(resolve(args.learned_read).read_text())
    methods = []
    for part in args.methods.split(";"):
        name, rest = part.split("=", 1)
        key, _, lam = rest.partition("@")
        methods.append({"name": name.strip(), "key": key.strip(), "lambda": float(lam) if lam else None})
    rows = {m["name"]: method_rows(per_seed(blob, m["key"]), per_seed(learned, m["key"])) for m in methods}
    out = {"blob_read": str(resolve(args.blob_read)), "learned_read": str(resolve(args.learned_read)),
           "methods": [{**m, **tally(rows[m["name"]])} for m in methods]}
    md = ["| Method | cases | counts right, blob | counts right, learned | contact | blob by count (1, 2, 3) | learned by count | contact by count |",
          "|---|---:|---:|---:|---:|---|---|---|"]
    for m in out["methods"]:
        p, pc = m["pooled"], m["per_count"]
        by = {line: ", ".join(str(pc[c][line]) for c in sorted(pc)) for line, _ in LINES}
        md.append(f"| {m['name']} | {p['cases']} | {p['blob_counts_right']} | {p['learned_counts_right']} | {p['contact']} "
                  f"| {by['blob_counts_right']} | {by['learned_counts_right']} | {by['contact']} |")
    if args.choose:
        order = {m["name"]: i for i, m in enumerate(out["methods"])}
        best = max(out["methods"], key=lambda m: (m["pooled"]["learned_counts_right"], m["pooled"]["contact"], -order[m["name"]]))
        chosen = {"rule": "most counts right on the learned read; ties to the higher contact; a remaining tie to the method listed "
                          "first (supervisor page, 2026-12-03 11:35 UTC, P1-bp)", "chosen": best["name"], "lambda": best["lambda"],
                  "learned_counts_right": best["pooled"]["learned_counts_right"], "contact": best["pooled"]["contact"],
                  "candidates": {m["name"]: {"lambda": m["lambda"], "learned_counts_right": m["pooled"]["learned_counts_right"],
                                             "contact": m["pooled"]["contact"]} for m in out["methods"]}}
        out["chosen"] = chosen
        (folder / "chosen.json").write_text(json.dumps(chosen, indent=1) + "\n")
        md += ["", f"Chosen by the rule (learned counts right, ties to contact): **{best['name']}** (lambda {best['lambda']})."]
    if args.pairs:
        out["pairs"] = []
        md += ["", "| First against second | line | cases | first right | second right | only first right | only second right "
                   "| p first better (one-sided exact McNemar) | p second better |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for pair in args.pairs.split(";"):
            a, b = [x.strip() for x in pair.split("|")]
            res = {"first": a, "second": b, **paired(rows[a], rows[b])}
            out["pairs"].append(res)
            for line, label in LINES:
                for scope, v in res[line].items():
                    md.append(f"| {a} against {b} | {label}, {scope} | {v['cases']} | {v['first_right']} | {v['second_right']} "
                              f"| {v['only_first_right']} | {v['only_second_right']} | {v['p_first_better_one_sided']:.4g} "
                              f"| {v['p_second_better_one_sided']:.4g} |")
    (folder / "table.json").write_text(json.dumps(out, indent=1) + "\n")
    (folder / "table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p):
        p.add_argument("--run", required=True, help="outputs go to <root>/<run>/")
        p.add_argument("--root", default=str(ROOT))
        p.add_argument("--edm2", default=str(ps.EDM2_DIR))
        p.add_argument("--red-net", default=str(ps.RED_NET))
        p.add_argument("--blue-net", default=str(ps.BLUE_NET))
        p.add_argument("--empty-net", default=str(ps.EMPTY_NET))
        p.add_argument("--model", default=str(JOINT_MODEL), help="the joint model's training run; its validation.json names the kept snapshot")
        p.add_argument("--batch", type=int, default=ps.BATCH)
        p.add_argument("--counts", default="1,2,3")
        p.add_argument("--seeds")
        p.add_argument("--split")
        p.add_argument("--set", choices=ps.SEED_SETS)
        p.add_argument("--side", choices=["touching", "apart"], default="touching")
        p.add_argument("--limit", type=int)
        return p

    p = common(sub.add_parser("sample"))
    p.add_argument("--lam", type=float, help="lambda, 0 (the plain sum) to 1 (the joint model alone)")
    p.add_argument("--lam-from", help="a chosen.json from table --choose; its lambda is used")

    p = common(sub.add_parser("reference"))
    p.add_argument("--kind", choices=["plainsum", "joint"], required=True)

    p = sub.add_parser("table")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--blob-read", required=True, help="count-read.json from paper1_count_read.py read")
    p.add_argument("--learned-read", required=True, help="count-read.json from paper1_improved_sampler.py read-learned")
    p.add_argument("--methods", required=True,
                   help="'name=folder key[@lambda];name=key;...', keys as written in both reads (absolute picture folders)")
    p.add_argument("--choose", action="store_true", help="apply the bar's choice rule and write chosen.json")
    p.add_argument("--pairs", help="'first name|second name;...' paired comparisons with one-sided exact McNemar p")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"sample": cmd_sample, "reference": cmd_reference, "table": cmd_table}[args.stage](args)


if __name__ == "__main__":
    main()
