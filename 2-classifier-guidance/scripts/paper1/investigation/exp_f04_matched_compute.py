#!/usr/bin/env python3
"""EXP-F-04: equal-compute rival and full compute accounting (registered at commit 85829943, used verbatim).

Question: at the best version's sampling cost, does the joint model with repair and best of N still trail?
Primary hypothesis: joint with repair and best of 4 (about 270 calls) stays below 442 blind counts and 562 blind contact.
Independent variable: tries N (1 to 5) for the joint model with repair, picked by the step-22 rule. Seeds s + j x 1,000,000, tries 0
to 4. Baseline: the best version single try (B442, paper1-p1af-centre-repair-c<k>/rows). Positive control: Method A best of 4 (474
blind, an existing measurement). Evaluation: learned counter (selection is blob), then blind on one sheet with the best version.
Success: best version above on blind contact with p below 0.05 at matched calls. Failure: joint at or above on contact.
Inconclusive: p 0.05 to 0.2. Statistics: paired exact McNemar on the same cases; sign-flip test clustered by starting noise.
Dependent variables include network calls, counter calls, preview calls, GPU seconds and peak memory per picture.

The joint model with repair is paper1_rivals.py joint-sample's sampler unchanged (paper1_layout_repair.repaired_heun with the joint
network at label (k, k), repair at step 14 held 8 steps); this file adds the tries and keeps step 22's first prediction, as
paper1_rivals.py tries does for Method A. The pick rule is paper1_rivals.py pick's: per case, the first of tries 0 to N-1 whose
(red, blue) colour-blob count on step 22's predicted clean picture is (k, k); try 0 when none is.

Matched calls: the best version costs 332.6 network calls per picture (63 evaluations of 5 calls plus the repair's preview); one
joint try with repair costs about 66.5. Best of 5 as run is the matched-call comparison; best of 4 is the registered hypothesis's.

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/<run>/):
  tries    try-<j>/count-<k>/<s + j * 1,000,000>.png, try-<j>/steps/step-22/..., try-<j>/repairs.jsonl, timing.jsonl (seconds and
           peak GPU memory per batch)
  timing   the best version, Method A twice per step and the joint model with repair on the first --limit touching evaluation
           cases per count, in one process on one card: seconds and peak memory per picture (timing-methods.json)
  pick     best-of-<N>/count-<k>/<s>.png for N = 1 to 5, picks.json, compute.json, try0-identity.json (try 0 against
           paper1-p1ao-joint-repair/rows)
  read     learned counter, blob counter and contact for every best-of-N set and the best version on the 626; McNemar and the
           clustered sign-flip test, best version against each set (read.json, read.md). Not the row's verdict: the row's
           evaluation is blind.
"""
import argparse
import json
import shutil
import sys
import time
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
import paper1_interaction as pi  # noqa: E402
import paper1_count_read as pcr  # noqa: E402
import paper1_layout_repair as pl  # noqa: E402
import paper1_joint_model as pj  # noqa: E402

ROOT = ps.PAPER1_ROOT
TRY_OFFSET = 1_000_000
PICK_STEP = 22
NS = (1, 2, 3, 4, 5)
EVALS = 2 * ps.STEPS - 1                     # 63
AFTER_PICK = EVALS - (2 * PICK_STEP + 1)     # 18 evaluations after step 22's first
JOINT_MODEL = ROOT / "paper1-joint-rival"
B442_ROWS = {k: ROOT / f"paper1-p1af-centre-repair-c{k}" / "rows" for k in ps.COUNTS}
B442_CHECKPOINT = ROOT / "paper1-methodA-joint4-w192-u48k-centre" / "interaction.pt"
METHOD_A = ROOT / "paper1-methodA-joint4-w192-u48k" / "interaction.pt"
P1AO_JOINT = ROOT / "paper1-p1ao-joint-repair" / "rows"
B442_HOLD = 8
CALLS_COMPOSED = 5                           # one composed evaluation: red, blue, empty experts and two correction calls


def repair_args(repair_step=pl.REPAIR_STEP, hold=B442_HOLD):
    return SimpleNamespace(repair_step=repair_step, hold=hold, strength=1.0, dry_run=False, preview_steps=pl.PREVIEW_STEPS,
                           keep_extra=False)


def joint_setup(net_path=None):
    ps.use_edm2(ps.EDM2_DIR)
    net_path = Path(net_path or json.loads((JOINT_MODEL / "validation.json").read_text())["kept"])
    net, encoder = ps.load_net(net_path)
    empty01 = ps.load_mean_empty(pcr.MEAN_EMPTY)
    empty_model = ((empty01 * 255.0 - 128.0) / 127.5).permute(2, 0, 1).contiguous()
    prior, _ = pl.centre_prior(pl.SPLIT, empty01)
    return net, net_path, encoder, empty01, empty_model, prior


def joint_denoiser(net, k, n, keep=None):
    labels = pj.labels6(torch.full((n,), k, device=ps.DEV), torch.full((n,), k, device=ps.DEV))

    def denoise(z, s, step, second=False):
        d = net(z, s.expand(len(z)), labels).float()
        if keep is not None and not second and step == PICK_STEP:
            keep[step] = d
        return d
    return denoise


@torch.no_grad()
def cmd_tries(args):
    folder = ps.run_dir(args)
    net, net_path, encoder, empty01, empty_model, prior = joint_setup()
    t = ps.sigmas()
    rargs = repair_args()
    for j in ps.parse_seeds(args.tries):
        tdir = folder / f"try-{j}"
        tdir.mkdir(parents=True, exist_ok=True)
        rec_path = tdir / "repairs.jsonl"
        rec_path.unlink(missing_ok=True)
        for k in ps.parse_counts(args.counts):
            for batch in ps.batches(fc.split_seeds(k, limit=args.limit), args.batch):
                seeds = [s + j * TRY_OFFSET for s in batch]
                with fc.gpu_clock() as g:
                    x, _ = ps.starting_noise(seeds)
                    keep = {}
                    x, recs = pl.repaired_heun(joint_denoiser(net, k, len(seeds), keep), x, t, k, seeds, encoder, empty01,
                                               empty_model, prior, rargs, tdir)
                    final = ps.to_uint8(encoder, x)
                    step22 = ps.to_uint8(encoder, keep[PICK_STEP])
                ps.save(final, tdir / f"count-{k}", seeds)
                ps.save(step22, tdir / "steps" / f"step-{PICK_STEP:02d}" / f"count-{k}", seeds)
                with open(rec_path, "a") as f:
                    for s, r in zip(batch, recs):
                        f.write(json.dumps({**r, "case_seed": s, "try": j}) + "\n")
                ps.log_json(folder, "timing", {"stage": "f04-joint-repair-try", "try": j, "count": k, "pictures": len(seeds),
                                               "seconds": round(g.seconds, 3), "seconds_per_picture": round(g.seconds / len(seeds), 5),
                                               "peak_mib": g.peak_mib, "batch": args.batch, "device": ps.device_name(),
                                               "net": str(net_path)})


@torch.no_grad()
def cmd_timing(args):
    """Seconds and peak memory per picture, each method in this one process on this one card, at the same batch size."""
    folder = ps.run_dir(args)
    t = ps.sigmas()
    out = {"device": ps.device_name(), "batch": args.batch, "limit_per_count": args.limit, "methods": {}}
    empty01 = ps.load_mean_empty(pcr.MEAN_EMPTY)
    empty_model = ((empty01 * 255.0 - 128.0) / 127.5).permute(2, 0, 1).contiguous()
    prior, _ = pl.centre_prior(pl.SPLIT, empty01)
    ns = SimpleNamespace(red_net=str(ps.RED_NET), blue_net=str(ps.BLUE_NET), empty_net=str(ps.EMPTY_NET), edm2=str(ps.EDM2_DIR))
    nets, encoder = ps.load_three(ns)
    jnet, jpath, _, _, _, _ = joint_setup()
    centre, _ = pi.load_interaction(B442_CHECKPOINT)
    method_a, _ = pi.load_interaction(METHOD_A)
    for name in args.methods.split(","):
        secs, peaks, pics, evals = 0.0, [], 0, []
        for k in ps.COUNTS:
            for batch in ps.batches(fc.split_seeds(k, limit=args.limit), args.batch):
                with fc.gpu_clock() as g:
                    x, _ = ps.starting_noise(batch)
                    if name == "b442":
                        den = pi.interaction_denoiser(nets, centre, k, len(batch), applications=2)
                        x, recs = pl.repaired_heun(den, x, t, k, batch, encoder, empty01, empty_model, prior, repair_args(),
                                                   folder / "timing-scratch" / name)
                        evals += [r["evaluations"] for r in recs]
                    elif name == "method_a_twice":
                        den = pi.interaction_denoiser(nets, method_a, k, len(batch), applications=2)
                        x = ps.heun(den, x, t)
                        evals += [EVALS] * len(batch)
                    elif name == "joint_repair":
                        x, recs = pl.repaired_heun(joint_denoiser(jnet, k, len(batch)), x, t, k, batch, encoder, empty01,
                                                   empty_model, prior, repair_args(), folder / "timing-scratch" / name)
                        evals += [r["evaluations"] for r in recs]
                    else:
                        raise SystemExit(f"unknown method {name}")
                    ps.to_uint8(encoder, x)
                secs += g.seconds
                peaks.append(g.peak_mib)
                pics += len(batch)
        calls_per_eval = 1 if name == "joint_repair" else CALLS_COMPOSED
        out["methods"][name] = {"pictures": pics, "seconds_per_picture": round(secs / pics, 5), "peak_mib_batch": max(peaks),
                                "peak_mib_per_picture": round(max(peaks) / args.batch, 2),
                                "evaluations_per_picture": round(float(np.mean(evals)), 4),
                                "network_calls_per_picture": round(float(np.mean(evals)) * calls_per_eval, 2)}
        print(json.dumps({name: out["methods"][name]}), flush=True)
    shutil.rmtree(folder / "timing-scratch", ignore_errors=True)
    fc.write_json(folder / "timing-methods.json", out)


def records(folder, j):
    return {(r["count"], r["case_seed"]): r for r in map(json.loads, open(folder / f"try-{j}" / "repairs.jsonl"))}


def cmd_pick(args):
    folder = ps.run_dir(args)
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    max_n = max(NS)
    recs = [records(folder, j) for j in range(max_n)]
    timing = [json.loads(line) for line in open(folder / "timing.jsonl")]
    sec_try = sum(r["seconds"] for r in timing if r["stage"] == "f04-joint-repair-try") / \
        sum(r["pictures"] for r in timing if r["stage"] == "f04-joint-repair-try")
    peak = max(r["peak_mib"] or 0 for r in timing if r["stage"] == "f04-joint-repair-try")
    batch = max(r["batch"] for r in timing if r["stage"] == "f04-joint-repair-try")
    picks, rows_all = {}, []
    for k in ps.COUNTS:
        seeds = fc.split_seeds(k)
        early = []
        for j in range(max_n):
            pics = ps.load_pictures(folder / f"try-{j}" / "steps" / f"step-{PICK_STEP:02d}" / f"count-{k}",
                                    [s + j * TRY_OFFSET for s in seeds])
            early.append(list(zip(*pcr.count_objects(pics, empty))))
        rows = []
        for i, s in enumerate(seeds):
            m = next((j for j in range(max_n) if early[j][i] == (k, k)), None)
            ev = [recs[j][(k, s)]["evaluations"] for j in range(max_n)]
            row = {"seed": s, "count": k, "first_match": m, "step22_counts": [list(early[j][i]) for j in range(max_n)],
                   "evaluations_per_try": ev}
            for n in NS:
                chosen = m if m is not None and m < n else 0
                examined = m + 1 if m is not None and m < n else n
                as_run = sum(ev[:n])
                stop = sum(e - AFTER_PICK for e in ev[:examined]) + AFTER_PICK
                row[f"best_of_{n}"] = {
                    "try": chosen, "examined": examined,
                    "network_calls_as_run": as_run, "network_calls_stop_at_first_match": stop,
                    "preview_calls_as_run": n * (pl.PREVIEW_STEPS - 1), "preview_calls_stop": examined * (pl.PREVIEW_STEPS - 1),
                    "counter_calls_as_run": n + (n if n > 1 else 0), "counter_calls_stop": examined + (examined if n > 1 else 0)}
                dst = folder / f"best-of-{n}" / f"count-{k}" / f"{s:06d}.png"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(folder / f"try-{chosen}" / f"count-{k}" / f"{s + chosen * TRY_OFFSET:06d}.png", dst)
            rows.append(row)
        picks[f"count-{k}"] = rows
        rows_all += rows
    tm = json.loads((folder / "timing" / "timing-methods.json").read_text()) if (folder / "timing" / "timing-methods.json").exists() else None
    compute = {"unit": "per finished picture, mean over the 626 cases; a joint evaluation is 1 network call; the repair adds "
                       f"{pl.PREVIEW_STEPS - 1} preview evaluations per try and 1 re-evaluation when it edits; counter calls are colour-blob "
                       "reads (one by the repair on its preview per try, one by the pick on step 22's prediction per try examined when N > 1)",
               "joint_try_seconds_per_picture": round(sec_try, 5), "joint_try_peak_mib_batch": peak, "batch": batch,
               "timing_methods_same_card": tm, "best_of_n": {}}
    for n in NS:
        keyed = [r[f"best_of_{n}"] for r in rows_all]
        mean = lambda f: round(float(np.mean([x[f] for x in keyed])), 3)
        nc_run, nc_stop = mean("network_calls_as_run"), mean("network_calls_stop_at_first_match")
        per_eval = sec_try / float(np.mean([r["evaluations_per_try"][0] for r in rows_all]))
        compute["best_of_n"][str(n)] = {
            "as_run": {"network_calls": nc_run, "preview_calls": mean("preview_calls_as_run"), "counter_calls": mean("counter_calls_as_run"),
                       "gpu_seconds": round(nc_run * per_eval, 4), "peak_mib_batch": peak},
            "stop_at_first_match": {"network_calls": nc_stop, "preview_calls": mean("preview_calls_stop"),
                                    "counter_calls": mean("counter_calls_stop"), "gpu_seconds": round(nc_stop * per_eval, 4),
                                    "peak_mib_batch": peak},
            "chosen_try_histogram": {str(j): sum(x["try"] == j for x in keyed) for j in range(n)},
            "cases_with_a_match": sum(r["first_match"] is not None and r["first_match"] < n for r in rows_all)}
    fc.write_json(folder / "picks.json", {"pick_rule": f"first of tries 0 to N-1 whose colour-blob (red, blue) count on step {PICK_STEP}'s "
                                                       "predicted clean picture is (k, k); try 0 when none (paper1_rivals.py pick's rule)",
                                          "try_seed_rule": f"s + j * {TRY_OFFSET}", "cases": picks})
    fc.write_json(folder / "compute.json", compute)
    ident = {}
    for k in ps.COUNTS:
        seeds = fc.split_seeds(k)
        diffs = [np.abs(np.asarray(Image.open(folder / "try-0" / f"count-{k}" / f"{s:06d}.png").convert("RGB"), np.int16)
                        - np.asarray(Image.open(P1AO_JOINT / f"count-{k}" / f"{s:06d}.png").convert("RGB"), np.int16)) for s in seeds]
        ident[f"count-{k}"] = {"pictures": len(seeds), "identical": int(sum(int(d.max()) == 0 for d in diffs)),
                               "max_grey_levels": int(max(int(d.max()) for d in diffs)),
                               "pictures_off_by_more_than_1": int(sum(int(d.max()) > 1 for d in diffs))}
    fc.write_json(folder / "try0-identity.json", {"a": str(folder / "try-0"), "b": str(P1AO_JOINT), "per_count": ident})
    print(json.dumps({"compute": compute["best_of_n"], "try0_identity": ident}), flush=True)


def cmd_read(args):
    folder = ps.run_dir(args)
    base = fc.resolve(args.base)
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    cases = [(k, s) for k in ps.COUNTS for s in fc.split_seeds(k)]
    sets = {"b442": None, **{f"joint_repair_best_of_{n}": base / f"best-of-{n}" for n in NS}, "joint_repair_p1ao": P1AO_JOINT}
    reads = {}
    for name, src in sets.items():
        if name == "b442":
            rows = []
            for k in ps.COUNTS:
                rows += fc.read_folder(B442_ROWS[k], [c for c in cases if c[0] == k], empty)
        else:
            rows = fc.read_folder(src, cases, empty)
        reads[name] = rows
    clusters = [c[1] for c in cases]
    out = {"cases": len(cases), "note": "automatic read; the row's evaluation is the blind sheet. learned = P1-ai counter; contact = pixel rule",
           "sets": {}, "b442_against": {}}
    for name, rows in reads.items():
        out["sets"][name] = {"counts_right_learned": sum(r["right_learned"] for r in rows),
                             "counts_right_blob": sum(r["right_blob"] for r in rows), "contact": sum(r["contact"] for r in rows),
                             "by_count_learned": [sum(r["right_learned"] for r, c in zip(rows, cases) if c[0] == k) for k in ps.COUNTS]}
    for name in reads:
        if name == "b442":
            continue
        a, b = reads["b442"], reads[name]
        out["b442_against"][name] = {
            "counts_learned": {**fc.mcnemar([r["right_learned"] for r in a], [r["right_learned"] for r in b]),
                               "sign_flip": fc.sign_flip([r["right_learned"] for r in a], [r["right_learned"] for r in b], clusters)},
            "contact": {**fc.mcnemar([r["contact"] for r in a], [r["contact"] for r in b]),
                        "sign_flip": fc.sign_flip([r["contact"] for r in a], [r["contact"] for r in b], clusters)}}
    fc.write_json(folder / "read.json", out)
    lines = ["| set | counts right (learned) | counts right (blob) | contact (pixel) | B442 better on contact, p (McNemar / sign-flip) |",
             "|---|---:|---:|---:|---|"]
    for name, v in out["sets"].items():
        cmp = out["b442_against"].get(name)
        p = f"{cmp['contact']['p_a_better']:.3g} / {cmp['contact']['sign_flip']['p_a_better']:.3g}" if cmp else ""
        lines.append(f"| {name} | {v['counts_right_learned']} | {v['counts_right_blob']} | {v['contact']} | {p} |")
    (folder / "read.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p):
        p.add_argument("--run", required=True)
        p.add_argument("--root", default=str(ROOT))
        return p
    p = common(sub.add_parser("tries"))
    p.add_argument("--tries", default="0-4")
    p.add_argument("--counts", default="1,2,3")
    p.add_argument("--limit", type=int)
    p.add_argument("--batch", type=int, default=ps.BATCH)
    p = common(sub.add_parser("timing"))
    p.add_argument("--methods", default="b442,method_a_twice,joint_repair")
    p.add_argument("--limit", type=int, default=32)
    p.add_argument("--batch", type=int, default=32)
    common(sub.add_parser("pick"))
    p = common(sub.add_parser("read"))
    p.add_argument("--base", required=True, help="the tries run folder holding best-of-<N>/")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"tries": cmd_tries, "timing": cmd_timing, "pick": cmd_pick, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
