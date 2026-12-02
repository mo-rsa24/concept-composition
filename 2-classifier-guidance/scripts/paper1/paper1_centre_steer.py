#!/usr/bin/env python3
"""Paper 1, queue item P1-av: the centre-steering dial, sampling only, over the best version's sampler (B442).

Why: B442's correction was trained with an object-centre head (paper1-methodA-joint4-w192-u48k-centre/centre-head.pt, a 1 by 1
convolution from the correction's last 64 by 64 block to a red map and a blue map, each a bump of peak 1 at every object's centre;
paper1_centre_maps.py). The head is never used when sampling. If it knows where the objects should be while the picture is still
forming, steering the picture toward one object per predicted centre, and away from extra or merged blobs, could fix count misses
(supervisor page, 2026-12-02 07:48 UTC, item P1-av: passes at +20 counts right over B442's 277 of 384 tuning touching cases, with
contact down at most 10 from 356).

What it does, in plain words. At each sampler step 8 to 16 (sigma 16.6 down to 2.2), the step's first evaluation of the corrected
denoiser also hands back the head's two maps, read from the first of its two correction passes (the pass the head was trained on).
For each colour:
  - keep:   the k strongest peaks (k the asked count), a peak being a 5 by 5 local maximum of height at least PEAK_FLOOR (0.2).
            A colour with fewer such peaks keeps what it has.
  - extra:  every further peak of height at least EXTRA_MIN (0.4): the head sees one object more than asked there.
  - merged: every two kept peaks closer than MIN_SEP (6) pixels: the head sees two objects whose blobs run together; the cut point is
            the midpoint between them.
Then a term is added to the denoised picture D (model space, -1 to 1) before the Heun update, at both of the step's evaluations:

    D <- D + g * c_out(sigma) * sum over colours c of [ K_c (1 - s_other) (v_c - D)  +  W_c s_c (e - D) ]

  K_c   1 inside a disc of KEEP_R (3) pixels around each kept peak of colour c, 0 elsewhere, and 0 wherever W_c is 1.
  W_c   1 inside a disc of DROP_R (4) pixels around each extra peak and of SPLIT_R (1.5) pixels around each merged pair's midpoint.
  v_c   the colour's CLEVR palette value (red 173,35,35; blue 42,75,215) in model space.
  e     the mean empty scene in model space (the floor).
  s_c   how much a pixel of D already looks colour c: (R - B) / 0.4 for red, (B - R) / 0.4 for blue, clipped to 0 to 1, on model
        space (paper1_count_read calls a pixel red at R - B above 0.1 on the 0 to 1 scale, 0.2 here; full weight at twice that).
So inside a kept disc the picture is pulled toward that colour, except where the pixel already looks like the other colour (so a
touching neighbour is not painted over); at an extra peak or a merged pair's midpoint, that colour's pixels are pulled toward the floor
(so extras fade and merged blobs split), and pixels of the other colour are left alone.

Peak rule (--peak-rule). "fixed" (default, P1-av) is the rule above: kept peaks need height PEAK_FLOOR, extras EXTRA_MIN.
"relative" (P1-aw, supervisor page 2026-12-02 08:27 UTC): kept peaks are the asked count's strongest 5 by 5 local maxima whatever
their height; extra peaks are any further local maximum at least EXTRA_SHARE (0.5) of the weakest kept peak's height; merged pairs
as above. Everything else is the same.

Units of g: g = 1 moves D, inside a disc, c_out(sigma) of the way from its current value to the target per evaluation, with c_out the
factor EDM2 and the correction multiply their network output by (sigma 0.5 / sqrt(sigma^2 + 0.25), 0.487 to 0.500 over steps 8 to
16). So g = 1 is about half the gap per evaluation, g = 0.5 about a quarter. Two values, fixed in advance: 0.5 and 1.0.

Choices, stated:
  - Layout repair at step 14 stays as in B442. Its preview and edit read the step's first evaluation before any steering. When a
    case is repaired, the maps for step 14 are read again from the evaluation after the repair's shift (the one B442 already makes),
    so steering does not pull a removed object back or fade an added one by stale peaks.
  - The steering is added before the repair's hold, so inside held pixels the hold wins, as in B442.
  - The same discs serve both of a step's evaluations; the second uses its own c_out(sigma) and its own D.
  - Reading the head is one 1 by 1 convolution on features the correction already computed: no extra expert or correction call.
    summary.json counts it apart from the network calls (head_readouts_per_picture).
  - With g = 0 no line of the steering runs and the pictures must equal B442's (subcommand `same` against
    paper1-p1ah-screen-b442/rows).

Outputs beside paper1_best_sampler.py sample's: steer.json, per steered step, the mean over cases of kept peaks per colour, cases
with fewer kept peaks than asked, extra peaks, merged pairs, the highest peak height, and the root mean square per pixel of the
added term.

Subcommands:
  sample   paper1_best_sampler.py sample's arguments, plus --steer-g (required) and --steer-steps (default 8-16).
  same     paper1_best_sampler.py same (the identity check).
  grid     paper1_langevin_corrected.py grid (one row per folder, first --per-count seeds of each asked count, read counts labelled).

  python paper1_centre_steer.py sample --run paper1-p1av-steer-g05/rows --steer-g 0.5 \\
      --split /datasets/mmolefe/poe_repair_min/paper1/paper1-first-lone-red/split.json --set tuning --side touching --counts 1,2,3 \\
      --limit 128
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_layout_repair as lr  # noqa: E402
import paper1_best_sampler as pbs  # noqa: E402
import paper1_langevin_corrected as plc  # noqa: E402

STEER_STEPS = "8-16"
PEAK_FLOOR = 0.2       # a kept peak's least height on the head's map (trained peak height 1)
EXTRA_MIN = 0.4        # an extra peak's least height
PEAK_WINDOW = 5        # local maximum over a 5 by 5 window, so one bump of width 1.5 gives one peak
MIN_SEP = 6.0          # two kept peaks of one colour closer than this (pixels) are a merged pair
KEEP_R, DROP_R, SPLIT_R = 3.0, 4.0, 1.5   # disc radii in pixels (median object 45 pixels, radius about 3.8, in B442's previews)
EXTRA_SHARE = 0.5      # --peak-rule relative: an extra peak is at least this share of the weakest kept peak's height
COLOUR_SCALE = 0.4     # s_c = clip((R - B) / 0.4, 0, 1) on model space
PALETTE = {"red": (173, 35, 35), "blue": (42, 75, 215)}   # CLEVR's colour values

CAP = {"on": False, "heat": None, "head": None}
LOG = {}


def attach_head(model, head_path):
    """Load the centre head and hook it on the correction's last 64 by 64 block; it computes only while CAP["on"] and only on the
    first pass after CAP["heat"] is cleared."""
    sd = torch.load(head_path, map_location="cpu")
    head = nn.Conv2d(sd["weight"].shape[1], 2, 1)
    head.load_state_dict(sd)
    CAP["head"] = head.to(pi.DEV).eval().requires_grad_(False)

    def hook(module, inputs, out):
        if CAP["on"] and CAP["heat"] is None:
            CAP["heat"] = CAP["head"](out.float())
    model.dec[-1].register_forward_hook(hook)


def with_heat(call):
    """Run one evaluation and return (D, the head's maps (n, 2, 64, 64) from its first correction pass)."""
    CAP.update(on=True, heat=None)
    try:
        d = call()
    finally:
        CAP["on"] = False
    return d, CAP["heat"]


def disc(cy, cx, r, yy, xx):
    return ((yy - cy) ** 2 + (xx - cx) ** 2 <= r * r).float()


def plan_discs(heat, k, rule="fixed"):
    """The keep and fade maps K, W (n, 2, 64, 64) and a per-case record, from the head's maps, by --peak-rule."""
    n = len(heat)
    dev = heat.device
    yy, xx = torch.meshgrid(torch.arange(64, device=dev, dtype=torch.float32),
                            torch.arange(64, device=dev, dtype=torch.float32), indexing="ij")
    local = heat == F.max_pool2d(heat, PEAK_WINDOW, 1, PEAK_WINDOW // 2)
    if rule == "fixed":
        local = local & (heat >= PEAK_FLOOR)
    K, W = torch.zeros_like(heat), torch.zeros_like(heat)
    recs = []
    h_cpu, loc_cpu = heat.cpu(), local.cpu()
    for i in range(n):
        rec = {"kept": [0, 0], "extra": [0, 0], "merged": [0, 0], "top": [0.0, 0.0]}
        for c in range(2):
            ys, xs = torch.nonzero(loc_cpu[i, c], as_tuple=True)
            vals = h_cpu[i, c, ys, xs]
            order = torch.argsort(vals, descending=True)
            pk = [(float(ys[o]), float(xs[o]), float(vals[o])) for o in order]
            kept = pk[:k]
            if rule == "fixed":
                extra = [p for p in pk[k:] if p[2] >= EXTRA_MIN]
            else:
                extra = [p for p in pk[k:] if kept and p[2] >= EXTRA_SHARE * kept[-1][2]]
            rec["top"][c] = round(pk[0][2], 3) if pk else round(float(h_cpu[i, c].max()), 3)
            rec["kept"][c], rec["extra"][c] = len(kept), len(extra)
            for (y, x, _) in kept:
                K[i, c] = torch.maximum(K[i, c], disc(y, x, KEEP_R, yy, xx))
            for (y, x, _) in extra:
                W[i, c] = torch.maximum(W[i, c], disc(y, x, DROP_R, yy, xx))
            for a in range(len(kept)):
                for b in range(a + 1, len(kept)):
                    (y1, x1, _), (y2, x2, _) = kept[a], kept[b]
                    if ((y1 - y2) ** 2 + (x1 - x2) ** 2) ** 0.5 < MIN_SEP:
                        W[i, c] = torch.maximum(W[i, c], disc((y1 + y2) / 2, (x1 + x2) / 2, SPLIT_R, yy, xx))
                        rec["merged"][c] += 1
        recs.append(rec)
    K = K * (1 - W)
    return K, W, recs


def steer(d, sigma, plan, g, empty_model, palette):
    """D plus g c_out(sigma) [K_c (1 - s_other)(v_c - D) + W_c s_c (e - D)], summed over red and blue."""
    K, W = plan
    s_red = ((d[:, 0] - d[:, 2]) / COLOUR_SCALE).clamp(0, 1)[:, None]
    s_blue = ((d[:, 2] - d[:, 0]) / COLOUR_SCALE).clamp(0, 1)[:, None]
    e = empty_model[None]
    term = (K[:, 0:1] * (1 - s_blue) * (palette[0] - d) + W[:, 0:1] * s_red * (e - d)
            + K[:, 1:2] * (1 - s_red) * (palette[1] - d) + W[:, 1:2] * s_blue * (e - d))
    add = g * pi.c_out(sigma.float()) * term
    return d + add, add


def log_step(i, sigma, recs, add, k):
    lg = LOG.setdefault(i, {"sigma": round(float(sigma), 4), "cases": 0, "kept_red": 0.0, "kept_blue": 0.0,
                            "cases_short_of_asked": 0, "extra_red": 0, "extra_blue": 0, "merged_red": 0, "merged_blue": 0,
                            "top_red": 0.0, "top_blue": 0.0, "term_rms": 0.0})
    lg["cases"] += len(recs)
    for r in recs:
        lg["kept_red"] += r["kept"][0]
        lg["kept_blue"] += r["kept"][1]
        lg["cases_short_of_asked"] += int(min(r["kept"]) < k)
        lg["extra_red"] += r["extra"][0]
        lg["extra_blue"] += r["extra"][1]
        lg["merged_red"] += r["merged"][0]
        lg["merged_blue"] += r["merged"][1]
        lg["top_red"] += r["top"][0]
        lg["top_blue"] += r["top"][1]
    lg["term_rms"] += float(add.pow(2).mean((1, 2, 3)).sqrt().sum())


@torch.no_grad()
def steer_heun(denoise, x, t, k, seeds, encoder, empty01, empty_model, prior, args, folder, counter=None, read_at=None, tag=""):
    """paper1_best_sampler.best_heun, line for line, with the steering at each step in --steer-steps. Only the paths B442 uses
    (single repair step, blob counter, one try) are needed here; the others are kept as they were."""
    n = len(x)
    steps = pbs.parse_steps(args.repair_steps)
    many = len(steps) > 1
    records = [{"seed": int(s), "count": k, "repaired": False, "evaluations": lr.EVALS_BASE, "repairs": [], "head_readouts": 0}
               for s in seeds]
    hold_t = hold_m = None
    hold_from, hold_to = [-1] * n, [-1] * n
    save_prev = pbs.parse_steps(args.save_previews)
    read = None
    st_steps = set(plc.parse_range(args.steer_steps)) if args.steer_g > 0 else set()
    e_model = empty_model.to(x.device)
    palette = [((torch.tensor(PALETTE[c], dtype=torch.float32, device=x.device) - 128.0) / 127.5).view(3, 1, 1)
               for c in ("red", "blue")]

    def held(d, i):
        active = [j for j in range(n) if hold_from[j] <= i < hold_to[j]]
        if not active:
            return d
        d = d.clone()
        d[active] = d[active] + hold_m[active] * (hold_t[active] - d[active])
        return d

    for i in range(ps.STEPS):
        t_cur, t_next = t[i], t[i + 1]
        steering = i in st_steps
        if steering:
            d, heat = with_heat(lambda: denoise(x, t_cur, i, False))
            for r in records:
                r["head_readouts"] += 1
        else:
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
                if steering:
                    d_again, heat_again = with_heat(lambda: denoise(x, t_cur, i, False))
                    heat = heat.clone()
                    heat[idx] = heat_again[idx]           # repaired cases: the maps after the repair's shift
                    for j in idx:
                        records[j]["head_readouts"] += 1
                else:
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
        if steering:
            Kc, Wc, recs = plan_discs(heat, k, args.peak_rule)
            d, add = steer(d, t_cur, (Kc, Wc), args.steer_g, e_model, palette)
            log_step(i, t_cur, recs, add, k)
        d = held(d, i)
        d_cur = (x - d) / t_cur
        x_next = x + (t_next - t_cur) * d_cur
        if i < ps.STEPS - 1:
            d_eval = denoise(x_next, t_next, i, True)
            if steering:
                d_eval, _ = steer(d_eval, t_next, (Kc, Wc), args.steer_g, e_model, palette)
            d_eval = held(d_eval, i)
            x_next = x + (t_next - t_cur) * 0.5 * (d_cur + (x_next - d_eval) / t_next)
        x = x_next
    return x, records, read


def cmd_sample(args):
    if args.steer_g < 0:
        raise SystemExit("--steer-g 0 or more")
    if args.tries != 1 or args.correction != "centre":
        raise SystemExit("P1-av runs one try per case on the centre-head correction")
    head_path = Path(args.head) if args.head else Path(args.checkpoint).parent / "centre-head.pt"
    load = pi.load_interaction

    def load_and_hook(path):
        model, rec = load(path)
        attach_head(model, head_path)
        return model, rec
    pi.load_interaction = load_and_hook             # paper1_best_sampler.load_correction looks it up at call time
    pbs.best_heun = steer_heun                      # cmd_sample looks best_heun up at call time
    pbs.cmd_sample(args)
    folder = Path(args.root) / args.run
    summary = json.loads((folder / "summary.json").read_text())
    rows = [json.loads(line) for line in (folder / "repairs.jsonl").read_text().splitlines() if line.strip()]
    summary.update({
        "stage": "p1-centre-steer", "sampler": "paper1_best_sampler.best_heun with centre steering (paper1_centre_steer)",
        "steer_g": args.steer_g, "peak_rule": args.peak_rule, "steer_steps": plc.parse_range(args.steer_steps) if args.steer_g > 0 else [],
        "centre_head": str(head_path),
        "steer_rule": "D <- D + g c_out(sigma) sum_c [K_c (1 - s_other)(v_c - D) + W_c s_c (e - D)] at both evaluations of each "
                      "steered step, before the repair's hold; K_c discs of KEEP_R at colour c's k strongest head peaks (5 by 5 local "
                      "maxima of height >= PEAK_FLOOR), W_c discs of DROP_R at further peaks of height >= EXTRA_MIN and of SPLIT_R at "
                      "the midpoint of two kept peaks closer than MIN_SEP; v_c CLEVR palette, e mean empty scene, s_c colour score",
        "steer_constants": {"PEAK_FLOOR": PEAK_FLOOR, "EXTRA_MIN": EXTRA_MIN, "EXTRA_SHARE": EXTRA_SHARE, "PEAK_WINDOW": PEAK_WINDOW, "MIN_SEP": MIN_SEP,
                            "KEEP_R": KEEP_R, "DROP_R": DROP_R, "SPLIT_R": SPLIT_R, "COLOUR_SCALE": COLOUR_SCALE,
                            "PALETTE": PALETTE},
        "g_units": "g = 1 moves D c_out(sigma) (about 0.5 at steps 8 to 16) of the way to the target inside a disc per evaluation",
        "head_readouts_per_picture": round(float(np.mean([r["head_readouts"] for r in rows])), 3),
        "network_calls_per_picture": round(summary["expert_calls_per_picture"] + summary["delta_calls_per_picture"], 2),
        "network_call_rule": f"each evaluation = {lr.EXPERT_CALLS_PER_EVAL} expert calls + {lr.DELTA_CALLS_PER_EVAL} correction "
                             "calls; a head readout is one 1 by 1 convolution on features already computed, counted apart"})
    (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    per = {}
    for i, v in sorted(LOG.items()):
        c = max(1, v["cases"])
        per[str(i)] = {"sigma": v["sigma"], "cases": v["cases"],
                       **{kk: round(v[kk] / c, 4) for kk in ("kept_red", "kept_blue", "top_red", "top_blue", "term_rms")},
                       **{kk: v[kk] for kk in ("cases_short_of_asked", "extra_red", "extra_blue", "merged_red", "merged_blue")}}
    (folder / "steer.json").write_text(json.dumps({"per_step": per, "scale": "term_rms in model pixel space, -1 to 1; kept and top "
                                                   "are means over cases; the others are totals over cases"}, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("steer_g", "evaluations_per_picture", "network_calls_per_picture",
                                              "head_readouts_per_picture", "seconds")}))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "sample":
        extra = argparse.ArgumentParser(add_help=False)
        extra.add_argument("--steer-g", type=float, required=True)
        extra.add_argument("--steer-steps", default=STEER_STEPS)
        extra.add_argument("--peak-rule", choices=["fixed", "relative"], default="fixed",
                           help="fixed: P1-av's height floors (default); relative: P1-aw's rule (see the docstring)")
        extra.add_argument("--head", help="the centre head (default: centre-head.pt beside --checkpoint)")
        mine, rest = extra.parse_known_args(argv[1:])
        args = pbs.build_parser().parse_args(["sample"] + rest)
        for kk, v in vars(mine).items():
            setattr(args, kk, v)
        cmd_sample(args)
    elif argv and argv[0] in ("same", "grid"):
        (pbs.main if argv[0] == "same" else plc.main)(argv)
    else:
        raise SystemExit("subcommands: sample, same, grid (see the docstring)")


if __name__ == "__main__":
    main()
