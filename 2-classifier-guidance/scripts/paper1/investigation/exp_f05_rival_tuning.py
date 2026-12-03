#!/usr/bin/env python3
"""EXP-F-05: a tuning pass for the joint model (registered at commit 85829943, used verbatim).

Question: does the rival improve with the tuning the correction had (EMA length, autoguidance, repair step)?
Primary hypothesis: best tuned setting gains under 20 counts and under 20 contact on the 384. Competing: tuning closes the contact gap
(contact up 40 or more). Independent variable: EMA (0.100, 0.050), snapshot (validation-best at 1.0 million images, final),
autoguidance with the 250-kimg snapshot (weights 1.5, 2), repair step (10, 12, 14, 16). Dependent: counts, contact, repair outcomes
'no room' and 'no template'. Baseline: joint as used (EMA 0.100, repair at 14). Negative control: autoguidance weight 1 equals no
guidance. Data: the 384 only (tuning touching seeds, the first 128 per count); best setting then read on the 626. Evaluation:
learned counter (repair trigger is blob). Success: measurement, the best setting becomes the rival everywhere after. Statistics:
paired McNemar for the chosen setting against the default.

The grid is the full product of the row's levels: 4 networks (EMA 0.100 or 0.050, at 1,003 kimg, the validation-best snapshot, or
2,759 kimg, the final one) x guidance (none, 1.5, 2) x repair step (10, 12, 14, 16) = 48 settings, plus weight 1 on each network at
repair step 14 (the negative control: the guided code path at weight 1 must give the unguided pictures). Hold stays 8 (B442's).

Autoguidance is EDM2's: D = D_guide + w (D_main - D_guide), the guide being the same training run's 250-kimg snapshot at the same
EMA length, given the same label. Each guided evaluation is 2 network calls.

The rule that picks "the best tuned setting", fixed here before any picture exists: the most counts right by the learned counter on
the 384, among settings whose contact (pixel rule) is at most 10 below the default's; ties broken by more contact, then by fewer
network calls. The grid's largest gain on counts and largest gain on contact are reported beside it, each at its own setting.

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/<run>/):
  sample      one or more networks' settings: <run>/<setting>/count-<k>/<seed>.png, repairs.jsonl, summary.json
  read        every setting folder under --screen: screen.json, screen.md, chosen.json (the rule above), negative-control.json
  final       the chosen setting on the 626 touching evaluation cases (<run>/<setting>/...)
  read-final  the chosen setting against the default (paper1-p1ao-joint-repair/rows) on the 626: final.json
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import exp_f_common as fc  # noqa: E402
import paper1_sample as ps  # noqa: E402
import paper1_count_read as pcr  # noqa: E402
import paper1_layout_repair as pl  # noqa: E402
import paper1_joint_model as pj  # noqa: E402

ROOT = ps.PAPER1_ROOT
SNAP = ROOT / "paper1-joint-rival" / "edm2"
NETS = {f"ema{e}-{kimg}": SNAP / f"network-snapshot-{kimg}-{e}.pkl" for e in ("0.100", "0.050") for kimg in ("0001003", "0002759")}
GUIDE_KIMG = "0000250"
DEFAULT = "ema0.100-0001003-gnone-r14"
P1AO_JOINT = ROOT / "paper1-p1ao-joint-repair" / "rows"
HOLD = 8
CONTACT_SLACK = 10                         # the pick rule: contact at most this many below the default's
EVALS = 2 * ps.STEPS - 1


def guide_path(net_name):
    ema = net_name.split("-")[0][3:]
    return SNAP / f"network-snapshot-{GUIDE_KIMG}-{ema}.pkl"


def setting_name(net, w, r):
    return f"{net}-g{'none' if w is None else w}-r{r}"


def parse_setting(name):
    parts = name.split("-")
    net = "-".join(parts[:2])
    w = None if parts[2] == "gnone" else float(parts[2][1:])
    return net, w, int(parts[3][1:])


@torch.no_grad()
def sample_setting(folder, net, guide, w, r, encoder, empty01, empty_model, prior, seeds_by_k, batch):
    t = ps.sigmas()
    rargs = SimpleNamespace(repair_step=r, hold=HOLD, strength=1.0, dry_run=False, preview_steps=pl.PREVIEW_STEPS, keep_extra=False)
    rows, secs, peak = [], 0.0, 0
    (folder / "repairs.jsonl").unlink(missing_ok=True)
    for k, seeds in seeds_by_k.items():
        for b in ps.batches(seeds, batch):
            labels = pj.labels6(torch.full((len(b),), k, device=ps.DEV), torch.full((len(b),), k, device=ps.DEV))

            def denoise(z, s, step, second, labels=labels):
                d = net(z, s.expand(len(z)), labels).float()
                if w is None:
                    return d
                g = guide(z, s.expand(len(z)), labels).float()
                return torch.lerp(g, d, w)                       # EDM2's autoguidance: g + w (d - g)
            with fc.gpu_clock() as g:
                x, _ = ps.starting_noise(b)
                x, recs = pl.repaired_heun(denoise, x, t, k, b, encoder, empty01, empty_model, prior, rargs, folder)
                ps.save(ps.to_uint8(encoder, x), folder / f"count-{k}", b)
            secs += g.seconds
            peak = max(peak, g.peak_mib or 0)
            with open(folder / "repairs.jsonl", "a") as f:
                for rec in recs:
                    f.write(json.dumps(rec) + "\n")
            rows += recs
    kinds = {}
    for rec in rows:
        for a in rec.get("actions", []):
            kinds[a["kind"]] = kinds.get(a["kind"], 0) + 1
    calls_per_eval = 1 if w is None else 2
    ev = float(np.mean([rec["evaluations"] for rec in rows]))
    summary = {"setting": folder.name, "guidance": w, "repair_step": r, "hold": HOLD, "cases": len(rows),
               "repaired": sum(rec["repaired"] for rec in rows), "actions": kinds, "evaluations_per_picture": round(ev, 4),
               "network_calls_per_picture": round(ev * calls_per_eval, 3), "seconds_per_picture": round(secs / len(rows), 5),
               "peak_mib_batch": peak, "batch": batch, "device": ps.device_name()}
    fc.write_json(folder / "summary.json", summary)
    print(json.dumps(summary), flush=True)


def common_setup():
    ps.use_edm2(ps.EDM2_DIR)
    empty01 = ps.load_mean_empty(pcr.MEAN_EMPTY)
    empty_model = ((empty01 * 255.0 - 128.0) / 127.5).permute(2, 0, 1).contiguous()
    prior, _ = pl.centre_prior(pl.SPLIT, empty01)
    return empty01, empty_model, prior


def seeds_for(set_name, limit):
    return {k: fc.split_seeds(k, set_name=set_name, limit=limit) for k in ps.COUNTS}


def cmd_sample(args):
    folder = ps.run_dir(args)
    empty01, empty_model, prior = common_setup()
    seeds = seeds_for(args.set, args.limit)
    guidance = [None if g == "none" else float(g) for g in args.guidance.split(",")]
    for net_name in args.nets.split(","):
        net, encoder = ps.load_net(NETS[net_name])
        guide = None
        if any(w is not None for w in guidance) or args.neg_control:
            guide, _ = ps.load_net(guide_path(net_name))
        for w in guidance:
            for r in (int(x) for x in args.repairs.split(",")):
                sample_setting(folder / setting_name(net_name, w, r), net, guide, w, r, encoder, empty01, empty_model, prior, seeds,
                               args.batch)
        if args.neg_control:
            sample_setting(folder / setting_name(net_name, 1.0, 14), net, guide, 1.0, 14, encoder, empty01, empty_model, prior, seeds,
                           args.batch)
        del net, guide
        torch.cuda.empty_cache()


def read_setting(folder, cases, empty):
    rows = fc.read_folder(folder, cases, empty)
    summ = json.loads((folder / "summary.json").read_text()) if (folder / "summary.json").exists() else {}
    return rows, {"counts_right_learned": sum(r["right_learned"] for r in rows), "counts_right_blob": sum(r["right_blob"] for r in rows),
                  "contact": sum(r["contact"] for r in rows),
                  "by_count_learned": [sum(r["right_learned"] for r in rows if r["case"][0] == k) for k in ps.COUNTS],
                  "no_room": summ.get("actions", {}).get("no-room", 0), "no_template": summ.get("actions", {}).get("no-template", 0),
                  "add": summ.get("actions", {}).get("add", 0), "remove": summ.get("actions", {}).get("remove", 0),
                  "network_calls_per_picture": summ.get("network_calls_per_picture"),
                  "seconds_per_picture": summ.get("seconds_per_picture")}


def max_grey(a, b, cases):
    worst, off = 0, 0
    for k, s in cases:
        d = np.abs(np.asarray(Image.open(a / f"count-{k}" / f"{s:06d}.png").convert("RGB"), np.int16)
                   - np.asarray(Image.open(b / f"count-{k}" / f"{s:06d}.png").convert("RGB"), np.int16))
        worst, off = max(worst, int(d.max())), off + int(d.max() > 0)
    return {"max_grey_levels": worst, "pictures_differing": off, "pictures": len(cases)}


def cmd_read(args):
    folder = ps.run_dir(args)
    screen = fc.resolve(args.screen)
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    cases = [(k, s) for k, ss in seeds_for("tuning", 128).items() for s in ss]
    names = sorted(p.name for p in screen.iterdir() if (p / "summary.json").exists())
    if DEFAULT not in names:
        raise SystemExit(f"the default setting {DEFAULT} is missing from {screen}")
    rows, table = {}, {}
    for n in names:
        rows[n], table[n] = read_setting(screen / n, cases, empty)
    d = table[DEFAULT]
    grid = [n for n in names if parse_setting(n)[1] != 1.0]                 # weight 1 is the negative control, not a candidate
    eligible = [n for n in grid if table[n]["contact"] >= d["contact"] - CONTACT_SLACK]
    chosen = sorted(eligible, key=lambda n: (-table[n]["counts_right_learned"], -table[n]["contact"],
                                             table[n]["network_calls_per_picture"] or 0))[0]
    best_counts = max(grid, key=lambda n: (table[n]["counts_right_learned"], table[n]["contact"]))
    best_contact = max(grid, key=lambda n: (table[n]["contact"], table[n]["counts_right_learned"]))
    clusters = [c[1] for c in cases]
    test = {"counts_learned": {**fc.mcnemar([r["right_learned"] for r in rows[chosen]], [r["right_learned"] for r in rows[DEFAULT]]),
                               "sign_flip": fc.sign_flip([r["right_learned"] for r in rows[chosen]],
                                                         [r["right_learned"] for r in rows[DEFAULT]], clusters)},
            "contact": {**fc.mcnemar([r["contact"] for r in rows[chosen]], [r["contact"] for r in rows[DEFAULT]]),
                        "sign_flip": fc.sign_flip([r["contact"] for r in rows[chosen]], [r["contact"] for r in rows[DEFAULT]], clusters)}}
    neg = {}
    for net in NETS:
        a, b = screen / setting_name(net, 1.0, 14), screen / setting_name(net, None, 14)
        if a.exists() and b.exists():
            neg[net] = max_grey(a, b, cases)
    out = {"cases": len(cases), "default": DEFAULT, "default_read": d,
           "pick_rule": f"most counts right (learned) among settings with contact >= default's - {CONTACT_SLACK}; ties: more contact, "
                        "then fewer network calls; weight-1 settings excluded (negative control)",
           "chosen": chosen, "chosen_read": table[chosen],
           "chosen_gain": {"counts_learned": table[chosen]["counts_right_learned"] - d["counts_right_learned"],
                           "contact": table[chosen]["contact"] - d["contact"]},
           "grid_largest_counts_gain": {"setting": best_counts,
                                        "gain": table[best_counts]["counts_right_learned"] - d["counts_right_learned"],
                                        "contact_change": table[best_counts]["contact"] - d["contact"]},
           "grid_largest_contact_gain": {"setting": best_contact, "gain": table[best_contact]["contact"] - d["contact"],
                                         "counts_change": table[best_contact]["counts_right_learned"] - d["counts_right_learned"]},
           "chosen_against_default": test, "negative_control_weight1_vs_none_r14": neg, "settings": table}
    fc.write_json(folder / "screen.json", out)
    fc.write_json(folder / "chosen.json", {"chosen": chosen, "default": DEFAULT})
    lines = ["| setting | counts right (learned) | counts right (blob) | contact | no room | no template | calls per picture | seconds per picture |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for n in names:
        v = table[n]
        lines.append(f"| {n}{' (default)' if n == DEFAULT else ''}{' (chosen)' if n == chosen else ''} | {v['counts_right_learned']} | "
                     f"{v['counts_right_blob']} | {v['contact']} | {v['no_room']} | {v['no_template']} | {v['network_calls_per_picture']} | "
                     f"{v['seconds_per_picture']} |")
    (folder / "screen.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: out[k] for k in ("chosen", "chosen_gain", "grid_largest_counts_gain", "grid_largest_contact_gain",
                                          "negative_control_weight1_vs_none_r14")}), flush=True)


def cmd_final(args):
    folder = ps.run_dir(args)
    chosen = json.loads(fc.resolve(args.chosen).read_text())["chosen"]
    net_name, w, r = parse_setting(chosen)
    empty01, empty_model, prior = common_setup()
    net, encoder = ps.load_net(NETS[net_name])
    guide = ps.load_net(guide_path(net_name))[0] if w is not None else None
    sample_setting(folder / chosen, net, guide, w, r, encoder, empty01, empty_model, prior, seeds_for("evaluation", None), args.batch)


def cmd_read_final(args):
    folder = ps.run_dir(args)
    chosen = json.loads(fc.resolve(args.chosen).read_text())["chosen"]
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    cases = [(k, s) for k, ss in seeds_for("evaluation", None).items() for s in ss]
    a, ta = read_setting(fc.resolve(args.final) / chosen, cases, empty)
    b, tb = read_setting(P1AO_JOINT, cases, empty)
    clusters = [c[1] for c in cases]
    out = {"chosen": chosen, "cases": len(cases), "chosen_read": ta, "default_read_p1ao": tb,
           "counts_learned": {**fc.mcnemar([r["right_learned"] for r in a], [r["right_learned"] for r in b]),
                              "sign_flip": fc.sign_flip([r["right_learned"] for r in a], [r["right_learned"] for r in b], clusters)},
           "contact": {**fc.mcnemar([r["contact"] for r in a], [r["contact"] for r in b]),
                       "sign_flip": fc.sign_flip([r["contact"] for r in a], [r["contact"] for r in b], clusters)}}
    fc.write_json(folder / "final.json", out)
    print(json.dumps(out), flush=True)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p):
        p.add_argument("--run", required=True)
        p.add_argument("--root", default=str(ROOT))
        return p
    p = common(sub.add_parser("sample"))
    p.add_argument("--nets", required=True, help=f"comma-separated among {sorted(NETS)}")
    p.add_argument("--guidance", default="none,1.5,2")
    p.add_argument("--repairs", default="10,12,14,16")
    p.add_argument("--neg-control", action="store_true", help="also weight 1 at repair step 14")
    p.add_argument("--set", default="tuning")
    p.add_argument("--limit", type=int, default=128)
    p.add_argument("--batch", type=int, default=ps.BATCH)
    p = common(sub.add_parser("read"))
    p.add_argument("--screen", required=True)
    p = common(sub.add_parser("final"))
    p.add_argument("--chosen", required=True)
    p.add_argument("--batch", type=int, default=ps.BATCH)
    p = common(sub.add_parser("read-final"))
    p.add_argument("--chosen", required=True)
    p.add_argument("--final", required=True)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"sample": cmd_sample, "read": cmd_read, "final": cmd_final, "read-final": cmd_read_final}[args.stage](args)


if __name__ == "__main__":
    main()
