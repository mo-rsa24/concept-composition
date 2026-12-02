#!/usr/bin/env python3
"""Paper 1, queue item P1-ap: Langevin steps on the corrected score, on top of the best version's sampler (B442).

Why: the sum of the expert scores is not the score of the noised product at any noise level above zero, so plain PoE does not
sample the product. The learned correction is trained toward the joint score, so the corrected denoiser D (expert sum plus the
centre-head correction, applied twice per evaluation, as B442) should absorb that gap. If some of B442's count misses are sampling
error rather than layout, extra Langevin corrector steps that use D should fix some of them (supervisor page, 2026-12-02 05:03 UTC,
item 5: passes at +20 counts right over B442's 277 of 384 tuning touching cases, with contact down at most 10 from 356).

What it does: paper1_best_sampler.best_heun (B442's sampler: Heun, correction twice per step, layout repair at step 14 held for 8
steps) with one addition. At each sampler step i in --langevin-steps (default 8 to 20, inclusive), at that step's sigma and before
anything else the step does, k = --langevin-k unadjusted Langevin steps are taken on x:

    x <- x + (s / 2) * (D(x, sigma) - x) + sqrt(s) * sigma * z,        z standard normal,

which is x + eta * score + sqrt(2 eta) * z with score (D - x) / sigma^2 and eta = s sigma^2 / 2. s is --langevin-s (0.05 and 0.2,
fixed in advance). Then the step runs exactly as in B442: its first evaluation of D at the new x, and so on.

Choices, stated:
  - At step 14 the Langevin steps run first, then the step's first evaluation, then the repair's look-ahead preview and edit. The
    repair therefore sees the state after Langevin.
  - D inside a Langevin step is the sampler's own D at that step: the corrected denoiser with any active repair hold applied (the
    step-14 repair holds its edited pixels toward the edited picture for steps 14 to 21). So Langevin at steps 15 to 20 targets the
    same denoised picture the Heun update uses, and does not pull a held object back out.
  - z is drawn per case on the CPU from a generator seeded by (case seed, sampler step, Langevin step), so a picture does not
    depend on the batch it ran in, and reruns give the same noise.
  - With k = 0 no line of the Langevin block runs, and the pictures must equal B442's (subcommand `same` against
    paper1-p1ah-screen-b442/rows).

Cost: every Langevin step is one more evaluation of D (3 expert calls and 2 correction calls). summary.json counts them in
evaluations_per_picture, expert_calls_per_picture and delta_calls_per_picture, adds network_calls_per_picture (the two summed) and
the Langevin settings, and langevin.json holds, per sampler step, the root mean square per pixel of the drift term (s/2)(D - x) and
of the noise term sqrt(s) sigma z, averaged over cases, beside sigma.

Subcommands:
  sample   paper1_best_sampler.py sample's arguments, plus --langevin-k, --langevin-s, --langevin-steps.
  same     paper1_best_sampler.py same (the identity check).
  grid     B442 against the Langevin runs on the same cases: one row per folder, the first --per-count seeds of each asked count in
           seed order (not chosen by result), each tile labelled with the read red and blue counts from that folder's read.

  python paper1_langevin_corrected.py sample --run paper1-p1ap-langevin-s005/rows --langevin-s 0.05 \\
      --split /datasets/mmolefe/poe_repair_min/paper1/paper1-first-lone-red/split.json --set tuning --side touching --counts 1,2,3 \\
      --limit 128
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_layout_repair as lr  # noqa: E402
import paper1_best_sampler as pbs  # noqa: E402

LANGEVIN_STEPS = "8-20"
NOISE_SALT = 7_000_000_000       # the Langevin noise generators sit far from every starting-noise seed


def parse_range(text):
    out = set()
    for part in str(text).split(","):
        if "-" in part:
            a, b = (int(v) for v in part.split("-"))
            out |= set(range(a, b + 1))
        elif part.strip():
            out.add(int(part))
    if any(v < 0 or v >= ps.STEPS for v in out):
        raise SystemExit("--langevin-steps are sampler steps 0 to 31")
    return sorted(out)


def langevin_noise(seeds, step, j, shape, device):
    """z for each case: a CPU generator seeded by (seed, sampler step, Langevin step)."""
    zs = []
    for s in seeds:
        g = torch.Generator().manual_seed(NOISE_SALT + int(s) * 256 + int(step) * 8 + int(j))
        zs.append(torch.randn(shape, generator=g))
    return torch.stack(zs).to(device)


LOG = {}            # sampler step -> sums over cases of drift and noise rms per pixel, and the number of cases


@torch.no_grad()
def langevin_heun(denoise, x, t, k, seeds, encoder, empty01, empty_model, prior, args, folder, counter=None, read_at=None, tag=""):
    """paper1_best_sampler.best_heun, line for line, with the Langevin block at the top of each step in LANGEVIN. Only the paths
    B442 uses (single repair step, blob counter, one try) are needed here; the others are kept as they were."""
    n = len(x)
    steps = pbs.parse_steps(args.repair_steps)
    many = len(steps) > 1
    records = [{"seed": int(s), "count": k, "repaired": False, "evaluations": lr.EVALS_BASE, "repairs": [], "langevin_evaluations": 0}
               for s in seeds]
    hold_t = hold_m = None
    hold_from, hold_to = [-1] * n, [-1] * n
    save_prev = pbs.parse_steps(args.save_previews)
    read = None
    lv_steps = set(parse_range(args.langevin_steps)) if args.langevin_k > 0 else set()

    def held(d, i):
        active = [j for j in range(n) if hold_from[j] <= i < hold_to[j]]
        if not active:
            return d
        d = d.clone()
        d[active] = d[active] + hold_m[active] * (hold_t[active] - d[active])
        return d

    for i in range(ps.STEPS):
        t_cur, t_next = t[i], t[i + 1]
        if i in lv_steps:
            s = args.langevin_s
            for jj in range(args.langevin_k):
                dl = held(denoise(x, t_cur, i, False), i)
                drift = (s / 2) * (dl - x)
                noise = (s ** 0.5) * t_cur * langevin_noise(seeds, i, jj, x.shape[1:], x.device)
                x = x + drift + noise
                lg = LOG.setdefault(i, {"sigma": round(float(t_cur), 4), "drift_rms": 0.0, "noise_rms": 0.0, "cases": 0,
                                        "langevin_steps": args.langevin_k})
                lg["drift_rms"] += float(drift.pow(2).mean((1, 2, 3)).sqrt().sum()) / args.langevin_k
                lg["noise_rms"] += float(noise.pow(2).mean((1, 2, 3)).sqrt().sum()) / args.langevin_k
                if jj == 0:
                    lg["cases"] += n
                for r in records:
                    r["evaluations"] += 1
                    r["langevin_evaluations"] += 1
        d = denoise(x, t_cur, i, False)
        if read_at is not None and i == read_at:
            read = lr.to01(encoder, d)
        if i in save_prev:
            pv, extra = lr.look_ahead(denoise, x, held(d, i), t, i, args.preview_steps)
            for j in range(n):
                records[j]["evaluations"] += extra
                lr.save_one(encoder, pv[j], folder / "previews" / f"step-{i:02d}" / f"count-{k}" / f"{seeds[j]:06d}.png")
        if i in steps:
            d0 = held(d, i)
            preview, extra = lr.look_ahead(denoise, x, d0, t, i, args.preview_steps)
            p01 = lr.to01(encoder, preview)
            pks = counter.read(p01) if args.counter == "learned" else None
            edits, masks, chosen = d0.clone(), [], []
            for j in range(n):
                if args.counter == "learned":
                    out, edited, rec = pbs.plan_repair_learned(p01[j], preview[j].cpu(), d0[j].cpu(), k, empty01, empty_model, prior,
                                                               pks[j], not args.keep_extra)
                else:
                    out, edited, rec = lr.plan_repair(p01[j], preview[j].cpu(), d0[j].cpu(), k, empty01, empty_model, prior,
                                                      not args.keep_extra)
                records[j]["evaluations"] += extra
                rec = {"step": i, **rec}
                if rec["repaired"] and args.dry_run:
                    rec["repaired"], rec["would_repair"] = False, True
                records[j]["repairs"].append(rec)
                if len(records[j]["repairs"]) == 1:
                    records[j].update({kk: v for kk, v in rec.items() if kk not in ("step", "repaired")})
                if rec["repaired"]:
                    edits[j] = out.to(d.device)
                    masks.append(torch.from_numpy(edited).to(d.device))
                    chosen.append(j)
            if chosen:
                idx = chosen
                x = x.clone()
                x[idx] = x[idx] + args.strength * (edits[idx] - d[idx])
                d_again = denoise(x, t_cur, i, False)
                if hold_t is None:
                    hold_t, hold_m = torch.zeros_like(d), torch.zeros((n, 1, 64, 64), device=d.device)
                for j, m in zip(idx, masks):
                    records[j]["repaired"] = True
                    records[j]["evaluations"] += 1
                    records[j]["edited_pixels"] = records[j].get("edited_pixels", 0) + int(m.sum())
                    stem = folder / "repairs" / f"count-{k}" / f"{tag}{seeds[j]:06d}"
                    if many:
                        stem = Path(f"{stem}-s{i:02d}")
                    for part, img in (("before", d0[j]), ("preview", preview[j]), ("edited", edits[j]), ("after", d_again[j])):
                        lr.save_one(encoder, img, Path(f"{stem}-{part}.png"))
                    still = hold_from[j] <= i < hold_to[j]
                    new_m = m[None].float()
                    hold_m[j] = torch.maximum(hold_m[j], new_m) if still else new_m
                    hold_t[j] = edits[j]
                    hold_from[j], hold_to[j] = i, i + args.hold
                d = d.clone()
                d[idx] = d_again[idx]
        d = held(d, i)
        d_cur = (x - d) / t_cur
        x_next = x + (t_next - t_cur) * d_cur
        if i < ps.STEPS - 1:
            d_eval = held(denoise(x_next, t_next, i, True), i)
            x_next = x + (t_next - t_cur) * 0.5 * (d_cur + (x_next - d_eval) / t_next)
        x = x_next
    return x, records, read


def cmd_sample(args):
    if args.langevin_k < 0 or args.langevin_s <= 0:
        raise SystemExit("--langevin-k 0 or more; --langevin-s above 0")
    if args.tries != 1:
        raise SystemExit("P1-ap runs one try per case")
    pbs.best_heun = langevin_heun                 # cmd_sample looks best_heun up at call time
    pbs.cmd_sample(args)
    folder = Path(args.root) / args.run
    summary = json.loads((folder / "summary.json").read_text())
    rows = [json.loads(line) for line in (folder / "repairs.jsonl").read_text().splitlines() if line.strip()]
    summary.update({
        "stage": "p1-langevin-corrected", "sampler": "paper1_best_sampler.best_heun with Langevin steps (paper1_langevin_corrected)",
        "langevin_k": args.langevin_k, "langevin_s": args.langevin_s,
        "langevin_steps": parse_range(args.langevin_steps) if args.langevin_k > 0 else [],
        "langevin_rule": "x <- x + (s/2)(D(x, sigma) - x) + sqrt(s) sigma z at each listed step's sigma, before the step's first "
                         "evaluation (at step 14 before the repair's preview); D is the corrected denoiser with any active hold",
        "langevin_noise": f"per case, CPU generator seeded {NOISE_SALT} + seed * 256 + step * 8 + Langevin step",
        "langevin_evaluations_per_picture": round(float(np.mean([r["langevin_evaluations"] for r in rows])), 3),
        "network_calls_per_picture": round(summary["expert_calls_per_picture"] + summary["delta_calls_per_picture"], 2),
        "network_call_rule": f"each evaluation = {lr.EXPERT_CALLS_PER_EVAL} expert calls + {lr.DELTA_CALLS_PER_EVAL} correction calls"})
    (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    log = {str(i): {**v, "drift_rms": round(v["drift_rms"] / max(1, v["cases"]), 5),
                    "noise_rms": round(v["noise_rms"] / max(1, v["cases"]), 5)} for i, v in sorted(LOG.items())}
    (folder / "langevin.json").write_text(json.dumps({"per_step": log, "scale": "model pixel space, -1 to 1"}, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("langevin_k", "langevin_s", "evaluations_per_picture", "network_calls_per_picture",
                                              "seconds")}))


def read_rows(read_file, folder):
    """count-read.json's per-seed rows for one picture folder: {(asked count, seed): row}."""
    data = json.loads(Path(read_file).read_text())
    entry = next((e for e in data.values() if Path(e["pictures"]).resolve() == Path(folder).resolve()), None)
    if entry is None:
        raise SystemExit(f"{read_file} has no read of {folder}")
    return {(int(kname.split("-")[-1]), int(r["seed"])): r for kname, v in entry["per_count"].items() for r in v["per_seed"]}


def cmd_grid(args):
    folders = args.folders.split(",")
    reads = args.reads.split(",")
    labels = args.labels.split(",")
    seeds_by_k = {k: ps.seeds_for(args, k)[:args.per_count] for k in ps.parse_counts(args.counts)}
    cases = [(k, s) for k, ss in seeds_by_k.items() for s in ss]
    tile, lab, side = 128, 22, 120
    W, H = side + len(cases) * tile, len(folders) * (tile + lab) + lab
    sheet = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(sheet)
    for c, (k, s) in enumerate(cases):
        dr.text((side + c * tile + 4, 4), f"asked {k}+{k}  seed {s}", fill="black")
    for r, (fo, rd, la) in enumerate(zip(folders, reads, labels)):
        rows = read_rows(rd, fo)
        y = lab + r * (tile + lab)
        dr.text((4, y + tile // 2), la, fill="black")
        for c, (k, s) in enumerate(cases):
            img = Image.open(Path(fo) / f"count-{k}" / f"{s:06d}.png").convert("RGB").resize((tile, tile), Image.NEAREST)
            sheet.paste(img, (side + c * tile, y))
            row = rows.get((k, s), {})
            ok = row.get("counts_right")
            txt = f"red {row.get('red_count', '?')} blue {row.get('blue_count', '?')}" + ("" if row.get("contact", True) else " apart")
            dr.text((side + c * tile + 4, y + tile + 4), txt, fill=(0, 130, 0) if ok else (200, 0, 0))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(args.out)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "sample":
        extra = argparse.ArgumentParser(add_help=False)
        extra.add_argument("--langevin-k", type=int, default=2)
        extra.add_argument("--langevin-s", type=float, required=True)
        extra.add_argument("--langevin-steps", default=LANGEVIN_STEPS)
        mine, rest = extra.parse_known_args(argv[1:])
        args = pbs.build_parser().parse_args(["sample"] + rest)
        for kk, v in vars(mine).items():
            setattr(args, kk, v)
        cmd_sample(args)
    elif argv and argv[0] == "same":
        pbs.main(argv)
    elif argv and argv[0] == "grid":
        ap = argparse.ArgumentParser()
        ap.add_argument("--folders", required=True, help="comma-separated picture folders (count-<k>/<seed:06d>.png)")
        ap.add_argument("--reads", required=True, help="comma-separated count-read.json, one per folder")
        ap.add_argument("--labels", required=True)
        ap.add_argument("--out", required=True)
        ap.add_argument("--per-count", type=int, default=4)
        ap.add_argument("--counts", default="1,2,3")
        ap.add_argument("--split", required=True)
        ap.add_argument("--set", default="tuning")
        ap.add_argument("--side", default="touching")
        ap.add_argument("--limit", type=int)
        ap.add_argument("--seeds")
        cmd_grid(ap.parse_args(argv[1:]))
    else:
        raise SystemExit("subcommands: sample, same, grid (see the docstring)")


if __name__ == "__main__":
    main()
