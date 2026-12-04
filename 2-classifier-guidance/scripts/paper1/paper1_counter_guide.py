#!/usr/bin/env python3
"""Paper 1, P1-bx: counter-guided relayout in one try (supervisor page, 2026-12-04 02:27 UTC; bar and prediction there).

B442's single-try sampler unchanged (centre head, correction twice per step, layout repair at step 14 held 8), plus, at every
sampler step in --guide-steps (10 to 20), one gradient step on the noisy state x that pushes the accurate counter's reading of
the step's corrected guess toward the asked count:

  1. D_new, the step's first evaluation of the composed denoiser (experts and correction, the correction applied twice), is
     computed with the gradient on, from x.
  2. D_new is turned into a picture on 0 to 1 the way a saved picture is ((D_new * 127.5 + 128) clipped to 0..255, over 255),
     without the rounding to 8 bits, and read by the P1-ai counter (paper1-p1ai-counter/counter.pt): sigmoid centre maps,
     red and blue, 64 by 64.
  3. A target per picture and colour, from the map itself (no gradient): its 5 by 5 local maxima, strongest first. The k
     strongest (k the asked count) keep their values, except that one at or below the counter's peak threshold is raised to 1
     (so a colour with fewer than k peaks gets its strongest sub-threshold maxima raised, as many as are missing); every
     further local maximum has its 5 by 5 neighbourhood set to 0. Everything else keeps the map's own value.
  4. loss = the mean squared distance between map and target over the 2 x 64 x 64 values of one picture, summed over the
     pictures of the batch (so each picture's gradient does not depend on the batch size or the chunk it was computed in).
  5. x <- x - eta * d loss / d x, the gradient through the counter and the composed denoiser (every network frozen).
  6. The step then continues as B442's: D is evaluated again at the moved x (no gradient) and everything after it, including
     the repair at step 14 and its hold, runs unchanged.

eta 0 skips 2 to 6 entirely, so the sampler runs B442's operations in B442's order (the identity check against B442's screen
rows). The guidance is computed in chunks of --guide-chunk pictures to fit the card; the per-picture loss makes that exact.

Records (repairs.jsonl, one row per case): B442's repair record, plus "guide": one entry per guided step with the loss before
the step, the loss on the re-evaluated D after it, the counter's peaks (its own 3 by 3 rule at its threshold, red and blue)
before and after, and the gradient's root-mean-square. summary.json adds the guidance settings, the mean loss and peak counts per
step, and the cost: one forward and one backward pass of the composed denoiser and the counter per guided step, plus one
re-evaluation, beside B442's evaluations.

Subcommands:
  sample   the sampler (--guide-eta 0 is B442). --guide-eta-from <choice.json> takes eta from the tuning choice.
  choose   after sampling the --guide-grid on the check cases and reading them with paper1_improved_sampler.py read-learned:
           picks eta by counts right on the learned read among the settings whose contact (pixel rule) is not below eta 0's,
           ties to the smaller eta, and writes choice.json with the whole grid.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_layout_repair as lr  # noqa: E402
import paper1_best_sampler as pbs  # noqa: E402

ROOT = ps.PAPER1_ROOT
COUNTER = ROOT / "paper1-p1ai-counter" / "counter.pt"
GUIDE = {}                       # the guidance settings and counter, set by cmd_sample before pbs.cmd_sample runs


def to_picture(d):
    """Predicted pictures (n, 3, 64, 64) on -1 to 1 to the counter's input on 0 to 1, differentiably (no 8-bit rounding)."""
    return (d * 127.5 + 128.0).clamp(0.0, 255.0) / 255.0


def targets(heat, k, thr):
    """The target maps for heat (n, 2, 64, 64) on 0 to 1, no gradient (module docstring, item 3)."""
    heat = heat.detach()
    target = heat.clone()
    local = (heat == F.max_pool2d(heat, 5, 1, 2))
    n = heat.shape[0]
    for i in range(n):
        for c in range(2):
            ys, xs = torch.nonzero(local[i, c], as_tuple=True)
            vals = heat[i, c, ys, xs]
            order = torch.argsort(vals, descending=True)
            ys, xs, vals = ys[order].tolist(), xs[order].tolist(), vals[order].tolist()
            for y, x in zip(ys[k:], xs[k:]):
                target[i, c, max(0, y - 2):y + 3, max(0, x - 2):x + 3] = 0.0
            for y, x, v in zip(ys[:k], xs[:k], vals[:k]):
                target[i, c, y, x] = 1.0 if v <= thr else v
    return target


def peak_counts(heat, thr):
    return [[len(p[0]), len(p[1])] for p in pbs.peaks(heat.detach().cpu(), thr)]


def guide_step(denoise, x, t_cur, i, k):
    """One counter-guided step at sampler step i: returns the moved x and one record per picture."""
    counter, eta, chunk = GUIDE["counter"], GUIDE["eta"], GUIDE["chunk"]
    thr = counter.thr
    new_x, recs = x.clone(), []
    for a in range(0, len(x), chunk):
        xs = x[a:a + chunk].detach().clone().requires_grad_(True)
        part = GUIDE["make"](k, len(xs))           # the composed denoiser built for this chunk's size (its count labels are per picture)
        with torch.enable_grad():
            d = part(xs, t_cur, i, False)
            heat = torch.sigmoid(counter.net(to_picture(d)))
            tgt = targets(heat, k, thr)
            per = ((heat - tgt) ** 2).mean((1, 2, 3))
            grad, = torch.autograd.grad(per.sum(), xs)
        moved = (xs - eta * grad).detach()
        new_x[a:a + chunk] = moved
        with torch.no_grad():
            heat_after = torch.sigmoid(counter.net(to_picture(part(moved, t_cur, i, False))))
            per_after = ((heat_after - tgt) ** 2).mean((1, 2, 3))
        before, after = peak_counts(heat, thr), peak_counts(heat_after, thr)
        rms = grad.pow(2).mean((1, 2, 3)).sqrt()
        for m in range(len(xs)):
            recs.append({"step": i, "loss": round(float(per[m]), 6), "loss_after": round(float(per_after[m]), 6),
                         "peaks_before": before[m], "peaks_after": after[m], "grad_rms": float(rms[m])})
    return new_x, recs


def bx_hook(denoise, x, d, t_cur, i, k, records):
    """P1-bx at a guided step: the gradient step on x (guide_step), then D evaluated again at the moved x."""
    x, grecs = guide_step(denoise, x, t_cur, i, k)
    d = denoise(x, t_cur, i, False)
    for j in range(len(x)):
        records[j]["guide"].append(grecs[j])
        records[j]["guide_steps"] = records[j].get("guide_steps", 0) + 1
        records[j]["evaluations"] += 1                    # the re-evaluation at the moved x
    return x, d


@torch.no_grad()
def guided_heun(denoise, x, t, k, seeds, encoder, empty01, empty_model, prior, args, folder, counter=None, read_at=None, tag=""):
    """paper1_best_sampler.best_heun line for line, with GUIDE["hook"] (bx_hook for P1-bx with eta above 0; paper1_expert_maps.py
    sets its own) called after the first evaluation of each step in GUIDE["steps"]; no hook runs B442's lines only."""
    n = len(x)
    steps = pbs.parse_steps(args.repair_steps)
    many = len(steps) > 1
    records = [{"seed": int(s), "count": k, "repaired": False, "evaluations": lr.EVALS_BASE, "repairs": [], "guide": []}
               for s in seeds]
    hold_t = hold_m = None
    hold_from, hold_to = [-1] * n, [-1] * n
    save_prev = pbs.parse_steps(args.save_previews)
    read = None
    hook = GUIDE.get("hook")

    def held(d, i):
        active = [j for j in range(n) if hold_from[j] <= i < hold_to[j]]
        if not active:
            return d
        d = d.clone()
        d[active] = d[active] + hold_m[active] * (hold_t[active] - d[active])
        return d

    for i in range(ps.STEPS):
        t_cur, t_next = t[i], t[i + 1]
        d = denoise(x, t_cur, i, False)
        if hook is not None and i in GUIDE["steps"]:
            x, d = hook(denoise, x, d, t_cur, i, k, records)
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
                    out, edited, rec = pbs.plan_repair_learned(p01[j], preview[j].cpu(), d0[j].cpu(), k, empty01, empty_model,
                                                               prior, pks[j], not args.keep_extra)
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


def parse_range(text):
    first, last = (int(v) for v in text.split("-")) if "-" in text else (int(text), int(text))
    if not 0 <= first <= last < ps.STEPS:
        raise SystemExit("--guide-steps: sampler steps 0 to 31, as a-b")
    return set(range(first, last + 1))


def cmd_sample(args, rest):
    eta = args.guide_eta
    if args.guide_eta_from:
        eta = json.loads(Path(args.guide_eta_from).read_text())["chosen_eta"]
    base = pbs.build_parser().parse_args(["sample", "--run", args.run, "--root", args.root] + rest)
    if base.tries != 1 or base.counter != "blob" or pbs.parse_steps(base.repair_steps) != [14] or base.hold != 8:
        raise SystemExit("P1-bx is B442 single try: blob counter in the repair, repair at step 14 held 8; leave those at defaults")
    if eta < 0:
        raise SystemExit("--guide-eta 0 or more")
    GUIDE.clear()
    GUIDE.update({"eta": float(eta), "steps": parse_range(args.guide_steps), "chunk": args.guide_chunk})
    if eta > 0:
        GUIDE["counter"] = pbs.LearnedCounter(args.counter_checkpoint)
        GUIDE["hook"] = bx_hook
    original, original_load = pbs.best_heun, pbs.load_correction

    def load_correction(a, nets):                   # keeps the denoiser factory, so a chunk gets a denoiser of its own size
        make, loaded = original_load(a, nets)
        GUIDE["make"], GUIDE["nets"] = make, nets
        return make, loaded
    pbs.best_heun = guided_heun                     # pbs.cmd_sample calls best_heun and load_correction through its module
    pbs.load_correction = load_correction
    begin = time.time()
    try:
        pbs.cmd_sample(base)
    finally:
        pbs.best_heun, pbs.load_correction = original, original_load
    folder = Path(args.root) / args.run
    rows = [json.loads(line) for line in (folder / "repairs.jsonl").read_text().splitlines()]
    per_step = {}
    for r in rows:
        for g in r.get("guide", []):
            e = per_step.setdefault(str(g["step"]), {"n": 0, "loss": 0.0, "loss_after": 0.0, "right_before": 0, "right_after": 0,
                                                    "grad_rms": 0.0})
            e["n"] += 1
            e["loss"] += g["loss"]
            e["loss_after"] += g["loss_after"]
            e["grad_rms"] += g["grad_rms"]
            e["right_before"] += int(g["peaks_before"] == [r["count"], r["count"]])
            e["right_after"] += int(g["peaks_after"] == [r["count"], r["count"]])
    for e in per_step.values():
        for key in ("loss", "loss_after", "grad_rms"):
            e[key] = e[key] / max(1, e["n"])
    s = json.loads((folder / "summary.json").read_text())
    guided_steps = sum(r.get("guide_steps", 0) for r in rows) / max(1, len(rows))
    s.update({"wrapper": "paper1_counter_guide.py sample", "guide_eta": float(eta), "guide_eta_from": args.guide_eta_from,
              "guide_steps": sorted(GUIDE["steps"]), "guide_chunk": args.guide_chunk,
              "guide_counter": str(args.counter_checkpoint) if eta > 0 else None,
              "guide_counter_threshold": GUIDE["counter"].thr if eta > 0 else None,
              "guide_rule": "target: 5x5 local maxima strongest first; the asked count's strongest kept at their values (raised to 1 "
                            "when at or below the threshold); every further maximum's 5x5 neighbourhood 0; loss = per-picture mean "
                            "squared distance summed over pictures; x <- x - eta * grad",
              "guide_per_step_mean": per_step,
              "guided_steps_per_picture": guided_steps,
              "guide_backward_passes_per_picture": guided_steps,
              "evaluations_per_picture_note": "evaluations count forward passes without gradient (B442's, the repair's preview "
                                              "and re-evaluation, and one re-evaluation per guided step); each guided step also "
                                              "runs one forward and one backward pass with gradient, counted in "
                                              "guide_backward_passes_per_picture; seconds_per_picture is the wall clock",
              "wall_seconds_with_guidance": round(time.time() - begin, 1)})
    (folder / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps({k: s[k] for k in ("guide_eta", "evaluations_per_picture", "guided_steps_per_picture", "seconds_per_picture",
                                        "actions", "device")}), flush=True)


def cmd_choose(args):
    """eta by counts right on the learned read among the grid settings whose pixel contact is not below eta 0's; ties to the
    smaller eta. The read keys are the grid folders, <grid-root>/eta-<value>."""
    read = json.loads(Path(args.learned_read).read_text())
    grid = []
    for v in args.grid.split(","):
        key = f"{args.grid_root}/eta-{v}"
        if key not in read:
            raise SystemExit(f"{key} is not in {args.learned_read}")
        pooled = read[key]["pooled"]
        summ = json.loads((Path(key) / "summary.json").read_text())
        grid.append({"eta": float(v), "folder": key, "counts_right": pooled["counts_right"], "contact": pooled["contact"],
                     "cases": pooled["seeds"], "seconds_per_picture": summ.get("seconds_per_picture"),
                     "evaluations_per_picture": summ.get("evaluations_per_picture")})
    base = next((g for g in grid if g["eta"] == 0), None)
    if base is None:
        raise SystemExit("the grid must hold eta 0 (B442)")
    allowed = [g for g in grid if g["contact"] >= base["contact"]]
    best = sorted(allowed, key=lambda g: (-g["counts_right"], g["eta"]))[0]
    out = {"rule": "highest counts right (learned read) among settings with pixel contact not below eta 0's; ties to the smaller "
                   "eta", "cases": "check set, touching, first 11 per asked count (33)", "grid": grid, "chosen_eta": best["eta"]}
    folder = Path(args.root) / args.run
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "choice.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("sample", help="B442 with counter guidance; other flags go to paper1_best_sampler.py sample")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--guide-eta", type=float, default=0.0)
    p.add_argument("--guide-eta-from", help="choice.json from choose; its chosen_eta replaces --guide-eta")
    p.add_argument("--guide-steps", default="10-20")
    p.add_argument("--guide-chunk", type=int, default=16)
    p.add_argument("--counter-checkpoint", default=str(COUNTER))
    p = sub.add_parser("choose")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--learned-read", required=True)
    p.add_argument("--grid", required=True, help="the eta values sampled, comma-separated, as in the folder names")
    p.add_argument("--grid-root", required=True, help="the folder holding eta-<value>/ for each grid value")
    args, rest = ap.parse_known_args(argv)
    if args.stage == "sample":
        cmd_sample(args, rest)
        return
    if rest:
        ap.error(f"unrecognised arguments: {' '.join(rest)}")
    cmd_choose(args)


if __name__ == "__main__":
    main()
