#!/usr/bin/env python3
"""Paper 1, P1-ao and P1-an: the fair rivals given the same help as the best version, and the ablation table's pictures.

The best version, "B442" (supervisor page, 2026-12-02 02:20 UTC): Method A's correction trained with the object-centre head
(paper1-methodA-joint4-w192-u48k-centre/interaction.pt), applied twice per step, with layout repair at step 14 held 8 steps
(paper1_layout_repair.py). P1-ao gives its two rivals the same help:

  1. The joint model with layout repair. The joint-model rival (paper1_joint_model.py, P1-p: one EDM2 network trained directly on
     the joint scenes, told both counts) sampled through paper1_layout_repair.repaired_heun, unchanged: the same look-ahead preview
     (4 Euler steps from step 14 to sigma 0), the same counter (paper1_count_read.colour_pixels and its object rule), the same add
     (copy the median-size object to the free allowed centre nearest the scene's mean centre), remove (blank the smallest to the
     mean empty scene), shift x_r += (D' - D) and hold (D pulled onto D' inside the edited pixels for 8 steps). Only the denoiser
     differs: the joint network at label (k, k), one network call per evaluation, in place of the three experts and the
     correction. With --repair-step -1 the sampler's arithmetic is paper1_sample.heun's, so joint-compare checks that it reproduces
     the joint model's existing evaluation pictures (paper1-joint-rival/rows).
  2. Best of N for Method A. Method A's correction (paper1-methodA-joint4-w192-u48k/interaction.pt) twice per step, try j starting
     from the noise of seed s + j * 1,000,000 (try 0 is the seed itself), as dial probe D3 (paper1_dial_probes.py d3 and d3b). Per
     case, best of N takes the first of tries 0 to N-1 whose (red, blue) count, read by paper1_count_read.count_objects on step 22's
     predicted clean picture, is (k, k); try 0 when none is. D3 tuned this rule on the tuning set; here it runs on the 626
     evaluation cases for N = 1, 2, 4 and 8.

Compute, counted as network calls per finished picture. Method A twice per step is 63 evaluations, each 3 expert calls (red, blue,
empty) and 2 correction calls: 315 calls. The joint model is 63 evaluations of 1 call. B442 is Method A's arithmetic plus the
repair's extra evaluations (66.0 to 66.5 a case; its summaries are read from paper1-p1af-centre-repair-c<k>/rows/summary.json).
Best of N is reported two ways: as run (every try to the end, N * 63 evaluations), and as it would cost run in order and stopped
at the first match (each try examined costs the 45 evaluations up to step 22's first; the chosen try then finishes with 18 more).

Subcommands (folders absolute or under /datasets/mmolefe/poe_repair_min/paper1/):
  joint-sample   the joint model through the repair sampler, one or more asked counts; per-count records repairs-c<k>.jsonl and
                 summary-c<k>.json, so jobs split by asked count can share one folder
  joint-compare  pixel comparison of two picture folders over the same cases (the identity check)
  joint-finish   merges the per-count records into repairs.jsonl and summary.json; draws repair-sheet.png (paper1_layout_repair)
  tries          Method A twice per step for tries j at seeds s + j * 1,000,000; saves try-<j>/count-<k>/<seed>.png and step 22's
                 prediction try-<j>/steps/step-22/count-<k>/<seed>.png
  pick           best of N for each N: best-of-<N>/count-<k>/<s>.png (a copy of the chosen try's picture, keyed by the case's seed),
                 picks.json, compute.json, and try 0 against Method A twice per step's existing pictures (try0-identity.json)
  ablation       P1-an's rows as one folder of links, rows/<row>/count-<k> to the existing pictures, and rows.json naming each
  sheet-items    items.json for paper1_sheets.py build: every new set plus anchors already blind-called in P1-af; a picture shared by
                 several best-of-N sets appears once and lists every set it stands for; --ns picks the N carried, --extra adds
                 more sets as rows folders, --anchor-row picks the P1-af row the anchors come from
  sets           after paper1_sheets.py build: sets.json, per set the 626 cases by neutral picture name (written beside key.json)

  python paper1_rivals.py joint-sample --run paper1-p1ao-joint-repair/rows --counts 1 \\
      --split /datasets/mmolefe/poe_repair_min/paper1/paper1-first-lone-red/split.json --set evaluation --side touching
  python paper1_rivals.py tries --run paper1-p1ao-best-of-n --tries 0-3 --counts 1 --split ... --set evaluation --side touching
"""
import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_count_read as pcr  # noqa: E402
import paper1_layout_repair as pl  # noqa: E402
import paper1_joint_model as pj  # noqa: E402

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
SPLIT = ROOT / "paper1-first-lone-red" / "split.json"
JOINT_MODEL = "paper1-joint-rival"                       # its validation.json names the kept snapshot
METHOD_A = ROOT / "paper1-methodA-joint4-w192-u48k" / "interaction.pt"
METHOD_A_TWICE_ROWS = ROOT / "paper1-methodA-joint4-w192-u48k-twice" / "rows"
B442_ROWS = [ROOT / f"paper1-p1af-centre-repair-c{k}" / "rows" for k in ps.COUNTS]
P1AF_BLIND = ROOT / "paper1-p1af-blind-626"
B442_HOLD = 8                                            # B442's hold (P1-x's chosen setting; paper1_layout_repair's default is 4)
APPLICATIONS = 2                                         # Method A twice per step
TRY_OFFSET = 1_000_000                                   # D3's: try j starts from seed s + j * 1,000,000
PICK_STEP = 22                                           # D3's settle step (dial-probes/d3/count-settle.json)
NS = (1, 2, 4, 8)
EVALS = 2 * ps.STEPS - 1                                 # 63 evaluations per picture
EVALS_TO_PICK = 2 * PICK_STEP + 1                        # 45: steps 0 to 21 and step 22's first evaluation
CALLS_METHOD_A = 3 + APPLICATIONS                        # per evaluation: red, blue, empty experts and two correction calls
ANCHORS, ANCHOR_SEED = 126, 20261202


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


# ---------------------------------------------------------------------------------------------------------------------------------------
# 1. The joint model with layout repair


@torch.no_grad()
def cmd_joint_sample(args):
    if args.repair_step >= ps.STEPS or args.repair_step < -1 or args.hold < 0 or args.strength <= 0:
        raise SystemExit("--repair-step is -1 or a sampler step 0 to 31; --hold 0 or more; --strength above 0")
    folder = ps.run_dir(args)
    ps.use_edm2(args.edm2)
    net_path = Path(json.loads((resolve(args.model) / "validation.json").read_text())["kept"])
    net, encoder = ps.load_net(net_path)
    empty01 = ps.load_mean_empty(args.mean_empty)
    empty_model = ((empty01 * 255.0 - 128.0) / 127.5).permute(2, 0, 1).contiguous()   # as paper1_layout_repair.cmd_sample
    prior, prior_centres = pl.centre_prior(args.prior_split, empty01)
    t = ps.sigmas()
    counts = ps.parse_counts(args.counts)
    tag = "c" + "".join(map(str, counts))
    rec_path = folder / f"repairs-{tag}.jsonl"
    rec_path.unlink(missing_ok=True)
    rows, begin = [], time.time()
    for k in counts:
        for batch in ps.batches(ps.seeds_for(args, k), args.batch):
            x, _ = ps.starting_noise(batch)
            kk = torch.full((len(batch),), k, device=DEV)
            labels = pj.labels6(kk, kk)

            def denoise(z, s, step, second, labels=labels):      # paper1_joint_model.cmd_sample's denoiser
                return net(z, s.expand(len(z)), labels).float()
            x, recs = pl.repaired_heun(denoise, x, t, k, batch, encoder, empty01, empty_model, prior, args, folder)
            ps.save(ps.to_uint8(encoder, x), folder / f"count-{k}", batch)
            with open(rec_path, "a") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            rows += recs
    seconds = time.time() - begin
    summary = joint_summary(rows, args, net_path, prior_centres, t)
    summary.update({"counts": counts, "seconds": round(seconds, 1), "seconds_per_picture": round(seconds / max(1, len(rows)), 4),
                    "device": ps.device_name()})
    (folder / f"summary-{tag}.json").write_text(json.dumps(summary, indent=1) + "\n")
    ps.log_json(folder, "timing", summary)


def joint_summary(rows, args, net_path, prior_centres, t):
    kinds = {}
    for r in rows:
        for a in r.get("actions", []):
            kinds[a["kind"]] = kinds.get(a["kind"], 0) + 1
    evals = [r["evaluations"] for r in rows]
    return {"stage": "p1ao-joint-layout-repair", "net": str(net_path), "label": "(k, k)", "repair_step": args.repair_step,
            "sigma_repair_step": None if args.repair_step < 0 else round(float(t[args.repair_step]), 4), "hold": args.hold,
            "strength": args.strength, "dry_run": args.dry_run, "preview_steps": args.preview_steps,
            "preview_step_indices": None if args.repair_step < 0 else pl.preview_steps(args.repair_step, args.preview_steps),
            "remove_extra": not args.keep_extra, "gap": pl.GAP, "prior_radius": pl.PRIOR_RADIUS, "prior_centres": prior_centres,
            "prior_split": str(args.prior_split), "cases": len(rows), "repaired": sum(r["repaired"] for r in rows),
            "repaired_per_count": {str(k): sum(r["repaired"] for r in rows if r["count"] == k) for k in ps.COUNTS},
            "would_repair": sum(bool(r.get("would_repair")) for r in rows), "actions": kinds,
            "evaluations_per_case_mean": round(float(np.mean(evals)), 4), "evaluations_base": EVALS,
            "network_calls_per_evaluation": 1, "network_calls_per_case_mean": round(float(np.mean(evals)), 4),
            "seed_choice": {"seeds": args.seeds, "split": args.split, "set": args.set, "side": args.side, "limit": args.limit}}


def cmd_joint_compare(args):
    """Per asked count, the pictures of --a against --b at the same seeds: identical pictures, the largest difference in grey levels,
    and the share of pixel values that differ at all."""
    folder = ps.run_dir(args)
    a, b = resolve(args.a), resolve(args.b)
    out = {"a": str(a), "b": str(b), "per_count": {}}
    for k in ps.parse_counts(args.counts):
        seeds = ps.seeds_for(args, k)
        diffs = [np.abs(np.asarray(Image.open(a / f"count-{k}" / f"{s:06d}.png").convert("RGB"), np.int16)
                        - np.asarray(Image.open(b / f"count-{k}" / f"{s:06d}.png").convert("RGB"), np.int16)) for s in seeds]
        out["per_count"][f"count-{k}"] = {
            "pictures": len(seeds), "identical": int(sum(int(d.max()) == 0 for d in diffs)),
            "max_grey_levels": int(max(int(d.max()) for d in diffs)),
            "pictures_off_by_more_than_1": int(sum(int(d.max()) > 1 for d in diffs)),
            "share_of_values_differing": round(float(np.mean([float((d > 0).mean()) for d in diffs])), 6)}
    name = "identity-c" + "".join(map(str, ps.parse_counts(args.counts))) + ".json"
    (folder / name).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out), flush=True)


def cmd_joint_finish(args):
    folder = ps.run_dir(args)
    rows = []
    for p in sorted(folder.glob("repairs-c*.jsonl")):
        rows += [json.loads(line) for line in open(p)]
    rows.sort(key=lambda r: (r["count"], r["seed"]))
    with open(folder / "repairs.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    parts = [json.loads(p.read_text()) for p in sorted(folder.glob("summary-c*.json"))]
    kinds = {}
    for r in rows:
        for a in r.get("actions", []):
            kinds[a["kind"]] = kinds.get(a["kind"], 0) + 1
    evals = [r["evaluations"] for r in rows]
    summary = {**{k: v for k, v in parts[0].items() if k not in ("counts", "seconds", "seconds_per_picture", "device")},
               "counts": sorted({c for p in parts for c in p["counts"]}), "cases": len(rows), "repaired": sum(r["repaired"] for r in rows),
               "repaired_per_count": {str(k): sum(r["repaired"] for r in rows if r["count"] == k) for k in ps.COUNTS},
               "actions": kinds, "evaluations_per_case_mean": round(float(np.mean(evals)), 4),
               "network_calls_per_case_mean": round(float(np.mean(evals)), 4),
               "seconds": round(sum(p["seconds"] for p in parts), 1), "devices": sorted({p["device"] for p in parts}),
               "parts": [p.name for p in sorted(folder.glob("summary-c*.json"))]}
    (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    pl.make_sheet(folder)
    print(json.dumps({k: summary[k] for k in ("cases", "repaired", "repaired_per_count", "actions", "evaluations_per_case_mean")}))


# ---------------------------------------------------------------------------------------------------------------------------------------
# 2. Best of N for Method A


def parse_tries(text):
    return ps.parse_seeds(text)                                  # "0-3" or "0,1,2"


@torch.no_grad()
def cmd_tries(args):
    folder = ps.run_dir(args)
    nets, encoder = ps.load_three(args)
    model, record = pi.load_interaction(args.checkpoint)
    t = ps.sigmas()
    counts, tries = ps.parse_counts(args.counts), parse_tries(args.tries)
    pictures, begin = 0, time.time()
    for j in tries:
        for k in counts:
            seeds = [s + j * TRY_OFFSET for s in ps.seeds_for(args, k)]
            for batch in ps.batches(seeds, args.batch):
                x, _ = ps.starting_noise(batch)
                inner = pi.interaction_denoiser(nets, model, k, len(batch), applications=APPLICATIONS)
                preds = {}

                def denoise(z, s, step, second=False, inner=inner, preds=preds):   # keeps step 22's first evaluation only
                    d = inner(z, s, step, second)
                    if not second and step == PICK_STEP:
                        preds[step] = ps.to_uint8(encoder, d)
                    return d
                x = ps.heun(denoise, x, t)
                ps.save(ps.to_uint8(encoder, x), folder / f"try-{j}" / f"count-{k}", batch)
                ps.save(preds[PICK_STEP], folder / f"try-{j}" / "steps" / f"step-{PICK_STEP:02d}" / f"count-{k}", batch)
                pictures += len(batch)
    seconds = time.time() - begin
    ps.log_json(folder, "timing", {"stage": "p1ao-best-of-n-tries", "checkpoint": str(args.checkpoint),
                                   "checkpoint_update": record.get("update"), "delta_applications": APPLICATIONS,
                                   "tries": tries, "try_seed_rule": f"s + j * {TRY_OFFSET}", "counts": counts,
                                   "saved_step": PICK_STEP, "pictures": pictures, "seconds": round(seconds, 1),
                                   "seconds_per_picture": round(seconds / max(1, pictures), 4), "device": ps.device_name(),
                                   "seed_choice": {"split": args.split, "set": args.set, "side": args.side, "limit": args.limit}})


def counts_of(folder, seeds, empty):
    return list(zip(*pcr.count_objects(ps.load_pictures(folder, seeds), empty)))


def cmd_pick(args):
    folder = ps.run_dir(args)
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    max_n = max(NS)
    picks, per_count, ident = {}, {}, {}
    for k in ps.COUNTS:
        sd = ps.seeds_for(args, k)
        early = [counts_of(folder / f"try-{j}" / "steps" / f"step-{PICK_STEP:02d}" / f"count-{k}", [s + j * TRY_OFFSET for s in sd], empty)
                 for j in range(max_n)]
        first_match = [next((j for j in range(max_n) if early[j][i] == (k, k)), None) for i in range(len(sd))]
        rows = []
        for i, s in enumerate(sd):
            row = {"seed": s, "first_match": first_match[i], "step22_counts": [list(early[j][i]) for j in range(max_n)]}
            for n in NS:
                m = first_match[i]
                chosen = m if m is not None and m < n else 0
                examined = m + 1 if m is not None and m < n else n
                row[f"best_of_{n}"] = {"try": chosen, "evaluations_as_run": n * EVALS,
                                       "evaluations_stop_at_first_match": examined * EVALS_TO_PICK + (EVALS - EVALS_TO_PICK)}
                src = folder / f"try-{chosen}" / f"count-{k}" / f"{s + chosen * TRY_OFFSET:06d}.png"
                dst = folder / f"best-of-{n}" / f"count-{k}" / f"{s:06d}.png"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
            rows.append(row)
        picks[f"count-{k}"] = rows
        per_count[f"count-{k}"] = {f"best_of_{n}": {"chosen_try_histogram": {str(j): sum(r[f"best_of_{n}"]["try"] == j for r in rows)
                                                                             for j in range(n)},
                                                    "cases_with_a_match": sum(r["first_match"] is not None and r["first_match"] < n
                                                                              for r in rows)} for n in NS}
        diffs = [np.abs(np.asarray(Image.open(folder / "try-0" / f"count-{k}" / f"{s:06d}.png").convert("RGB"), np.int16)
                        - np.asarray(Image.open(METHOD_A_TWICE_ROWS / f"count-{k}" / f"{s:06d}.png").convert("RGB"), np.int16))
                 for s in sd]
        ident[f"count-{k}"] = {"pictures": len(sd), "identical": int(sum(int(d.max()) == 0 for d in diffs)),
                               "max_grey_levels": int(max(int(d.max()) for d in diffs)),
                               "pictures_off_by_more_than_1": int(sum(int(d.max()) > 1 for d in diffs)),
                               "share_of_values_differing": round(float(np.mean([float((d > 0).mean()) for d in diffs])), 6)}
    all_rows = [r for v in picks.values() for r in v]
    b442 = b442_compute()
    compute = {"unit": "network calls per finished picture; one evaluation of Method A is 3 expert calls and 2 correction calls",
               "method_a_twice_per_try": {"evaluations": EVALS, "network_calls": EVALS * CALLS_METHOD_A},
               "b442": b442, "best_of_n": {}}
    for n in NS:
        run = float(np.mean([r[f"best_of_{n}"]["evaluations_as_run"] for r in all_rows]))
        stop = float(np.mean([r[f"best_of_{n}"]["evaluations_stop_at_first_match"] for r in all_rows]))
        compute["best_of_n"][str(n)] = {
            "as_run": {"evaluations": round(run, 3), "network_calls": round(run * CALLS_METHOD_A, 1),
                       "times_method_a": round(run / EVALS, 4), "times_b442": round(run / b442["evaluations_per_case_mean"], 4)},
            "stop_at_first_match": {"evaluations": round(stop, 3), "network_calls": round(stop * CALLS_METHOD_A, 1),
                                    "times_method_a": round(stop / EVALS, 4), "times_b442": round(stop / b442["evaluations_per_case_mean"], 4)}}
    (folder / "picks.json").write_text(json.dumps({"pick_rule": f"first of tries 0 to N-1 whose (red, blue) count on step {PICK_STEP}'s "
                                                   "predicted clean picture is (k, k); try 0 when none (dial probe D3)",
                                                   "try_seed_rule": f"s + j * {TRY_OFFSET}", "per_count": per_count, "cases": picks},
                                                  indent=1) + "\n")
    (folder / "compute.json").write_text(json.dumps(compute, indent=1) + "\n")
    (folder / "try0-identity.json").write_text(json.dumps({"a": str(folder / "try-0"), "b": str(METHOD_A_TWICE_ROWS),
                                                           "per_count": ident}, indent=1) + "\n")
    print(json.dumps({"per_count": per_count, "try0_identity": ident}), flush=True)
    print(json.dumps(compute), flush=True)


def b442_compute():
    """B442's evaluations per case, pooled over its three per-count runs' summaries."""
    n, total = 0, 0.0
    for rows in B442_ROWS:
        s = json.loads((rows / "summary.json").read_text())
        n += s["cases"]
        total += s["evaluations_per_case_mean"] * s["cases"]
    ev = total / n
    return {"cases": n, "evaluations_per_case_mean": round(ev, 4), "network_calls_per_case_mean": round(ev * CALLS_METHOD_A, 2),
            "times_method_a": round(ev / EVALS, 4), "source": [str(r / "summary.json") for r in B442_ROWS]}


# ---------------------------------------------------------------------------------------------------------------------------------------
# 3. The ablation's rows (P1-an)


ABLATION_ROWS = {   # row: (what it is, folder per asked count)
    "plain_sum": ("the plain sum D_red + D_blue - D_empty, no correction (the first result's plain-sum row)",
                  {k: ROOT / "paper1-first-row-plainsum" / f"count-{k}" for k in ps.COUNTS}),
    "methodA_once": ("Method A, correction once per step", {k: ROOT / "paper1-methodA-joint4-w192-u48k-rows" / f"count-{k}" for k in ps.COUNTS}),
    "methodA_twice": ("Method A, correction twice per step", {k: METHOD_A_TWICE_ROWS / f"count-{k}" for k in ps.COUNTS}),
    "centre_twice": ("the correction trained with the object-centre head, twice per step",
                     {k: ROOT / "paper1-methodA-joint4-w192-u48k-centre-twice" / "rows" / f"count-{k}" for k in ps.COUNTS}),
    "repair": ("layout repair at step 14 held 8 on Method A twice per step (P1-x)",
               {k: ROOT / f"paper1-p1x-eval-r14-h8-c{k}" / "rows" / f"count-{k}" for k in ps.COUNTS}),
    "centre_repair": ("B442: the centre-head correction twice per step with layout repair (P1-af)",
                      {k: ROOT / f"paper1-p1af-centre-repair-c{k}" / "rows" / f"count-{k}" for k in ps.COUNTS}),
}


def cmd_ablation(args):
    folder = ps.run_dir(args)
    out = {}
    for row, (what, per) in ABLATION_ROWS.items():
        have = {}
        for k, src in per.items():
            link = folder / "rows" / row / f"count-{k}"
            link.parent.mkdir(parents=True, exist_ok=True)
            if not link.exists():
                link.symlink_to(src, target_is_directory=True)
            seeds = ps.seeds_for(args, k)
            have[f"count-{k}"] = {"source": str(src), "cases": len(seeds),
                                  "present": sum((src / f"{s:06d}.png").is_file() for s in seeds)}
        out[row] = {"what": what, "per_count": have,
                    "complete": all(v["present"] == v["cases"] for v in have.values())}
    (folder / "rows.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({r: v["complete"] for r, v in out.items()}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# 4. The blind sheet's items


def cmd_sheet_items(args):
    folder = ps.run_dir(args)
    joint = resolve(args.joint)
    best = resolve(args.best)
    picks = json.loads((best / "picks.json").read_text())["cases"]
    ns = [int(n) for n in args.ns.split(",")]
    extra = [pair.split("=", 1) for pair in args.extra.split(",")] if args.extra else []
    items = []
    for name, rows in [("joint_repair", joint)] + [(n, resolve(f)) for n, f in extra]:
        for k in ps.COUNTS:
            for s in ps.seeds_for(args, k):
                items.append({"row": name, "sets": [name], "seed": s, "count": k, "side": "touching",
                              "path": str(rows / f"count-{k}" / f"{s:06d}.png")})
    for k in ps.COUNTS:                                       # one picture per distinct try picked, listing every set it stands for
        for r in picks[f"count-{k}"]:
            by_try = {}
            for n in ns:
                by_try.setdefault(r[f"best_of_{n}"]["try"], []).append(f"best_of_{n}")
            for j, sets in sorted(by_try.items()):
                items.append({"row": "best_of_n", "sets": sets, "seed": r["seed"], "count": k, "side": "touching", "try": j,
                              "path": str(best / f"try-{j}" / f"count-{k}" / f"{r['seed'] + j * TRY_OFFSET:06d}.png")})
    p1af_key = json.loads((P1AF_BLIND / "key.json").read_text())["key"]
    pool = [e for e in p1af_key if e["row"] == args.anchor_row]
    anchor = "anchor_b442" if args.anchor_row == "centre_repair" else args.anchor_row
    per_k = {k: sorted((e for e in pool if e["count"] == k), key=lambda e: e["seed"]) for k in ps.COUNTS}
    total = sum(len(v) for v in per_k.values())
    if total == ANCHORS:                                      # the P1-af round's own anchors: all of them, as called there
        share = {k: len(per_k[k]) for k in ps.COUNTS}
        anchor_rule = f"every {args.anchor_row} picture blind-called in {P1AF_BLIND.name} ({ANCHORS})"
    else:
        share = {k: round(ANCHORS * len(per_k[k]) / total) for k in ps.COUNTS}
        share[3] += ANCHORS - sum(share.values())
        anchor_rule = (f"{args.anchor_row} pictures blind-called in {P1AF_BLIND.name}, sampled per asked count in proportion "
                       f"(random.Random({ANCHOR_SEED}))")
    rng = random.Random(ANCHOR_SEED)
    for k in ps.COUNTS:
        for e in sorted(rng.sample(per_k[k], share[k]), key=lambda e: e["seed"]):
            items.append({"row": anchor, "sets": [anchor], "seed": e["seed"], "count": k, "side": "touching",
                          "path": e["path"], "p1af_picture": e["picture"]})
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), "joint_repair": sum(it["row"] == "joint_repair" for it in items),
               **{name: sum(it["row"] == name for it in items) for name, _ in extra},
               "best_of_n_pictures": sum(it["row"] == "best_of_n" for it in items),
               "best_of_n_cases_per_set": {f"best_of_{n}": sum(f"best_of_{n}" in it["sets"] for it in items) for n in ns},
               "anchors": sum(it["row"] == anchor for it in items), "anchors_per_count": share, "anchor_rule": anchor_rule,
               "dedup_rule": "a best-of-N picture picked by several N appears once; its sets field lists every N it stands for",
               "missing_files": len(missing)}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        print("missing, first:", missing[0])
        raise SystemExit(1)


def cmd_sets(args):
    folder = ps.run_dir(args)
    key = json.loads((folder / "key.json").read_text())["key"]
    sets = {}
    for e in key:
        for name in e["sets"]:
            sets.setdefault(name, []).append({"picture": e["picture"], "seed": e["seed"], "count": e["count"],
                                              **({"p1af_picture": e["p1af_picture"]} if "p1af_picture" in e else {})})
    for v in sets.values():
        v.sort(key=lambda r: (r["count"], r["seed"]))
    (folder / "sets.json").write_text(json.dumps(sets, indent=1) + "\n")
    print(json.dumps({k: len(v) for k, v in sets.items()}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p, seeds=True):
        p.add_argument("--run", required=True)
        p.add_argument("--root", default=str(ROOT))
        if seeds:
            p.add_argument("--counts", default="1,2,3")
            p.add_argument("--seeds")
            p.add_argument("--split", default=str(SPLIT))
            p.add_argument("--set", choices=ps.SEED_SETS, default="evaluation")
            p.add_argument("--side", choices=["touching", "apart"], default="touching")
            p.add_argument("--limit", type=int)
        return p

    p = common(sub.add_parser("joint-sample"))
    p.add_argument("--model", default=JOINT_MODEL, help="the joint model's training run; its validation.json names the kept snapshot")
    p.add_argument("--edm2", default=str(ps.EDM2_DIR))
    p.add_argument("--batch", type=int, default=ps.BATCH)
    p.add_argument("--repair-step", type=int, default=pl.REPAIR_STEP, help="-1 turns the repair off (the identity check)")
    p.add_argument("--preview-steps", type=int, default=pl.PREVIEW_STEPS)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--hold", type=int, default=B442_HOLD)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--keep-extra", action="store_true")
    p.add_argument("--mean-empty", default=str(pcr.MEAN_EMPTY))
    p.add_argument("--prior-split", default=str(pl.SPLIT))

    p = common(sub.add_parser("joint-compare"))
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)

    common(sub.add_parser("joint-finish"), seeds=False)

    p = common(sub.add_parser("tries"))
    p.add_argument("--tries", required=True, help="try indices, such as 0-3")
    p.add_argument("--checkpoint", default=str(METHOD_A))
    p.add_argument("--batch", type=int, default=ps.BATCH)
    p.add_argument("--red-net", default=str(ps.RED_NET))
    p.add_argument("--blue-net", default=str(ps.BLUE_NET))
    p.add_argument("--empty-net", default=str(ps.EMPTY_NET))
    p.add_argument("--edm2", default=str(ps.EDM2_DIR))

    common(sub.add_parser("pick"))
    common(sub.add_parser("ablation"))

    p = common(sub.add_parser("sheet-items"))
    p.add_argument("--joint", default="paper1-p1ao-joint-repair/rows")
    p.add_argument("--best", default="paper1-p1ao-best-of-n")
    p.add_argument("--ns", default="2,4,8", help="which best-of-N sets the sheet carries, comma-separated")
    p.add_argument("--extra", help="more sets as name=folder pairs, comma-separated; each folder holds count-<k>/<seed:06d>.png")
    p.add_argument("--anchor-row", default="centre_repair",
                   help="the P1-af key row the anchors come from: centre_repair (126 of B442's, sampled) or anchor_repair (all 126)")

    common(sub.add_parser("sets"), seeds=False)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"joint-sample": cmd_joint_sample, "joint-compare": cmd_joint_compare, "joint-finish": cmd_joint_finish, "tries": cmd_tries,
     "pick": cmd_pick, "ablation": cmd_ablation, "sheet-items": cmd_sheet_items, "sets": cmd_sets}[args.stage](args)


if __name__ == "__main__":
    main()
