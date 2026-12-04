#!/usr/bin/env python3
"""Paper 1, P1-de (supervisor page, 2026-12-04 15:56 UTC, entry 'the owner chose P1-cz as the paper's method; P1-de registered to
recover its contact, before any build'; bar there): P1-cz's sampler (paper1_halved_look_undo.py --late-weight 0.5, commit 6db97342)
with one change on sampler steps 16 to 31: the second application of the centre-head correction at weight 1.0 inside P1-cm's
contact band and at 0.5 outside it. P1-cz is 0.5 everywhere on those steps. Steps 0 to 15 are B442's two applications, unchanged.

The band is P1-cm's (paper1_late_band.band_mask, commit 4aeab4eb), computed per evaluation (each call of the denoiser) from that
evaluation's own pass-1 guess d1: d1 decoded to 0 to 1, red and blue pixels by paper1_sample.colour_masks against the mean empty
scene, the red pixels with a blue pixel within 2 pixels (5 by 5 window) plus the blue pixels with a red pixel within 2 pixels,
grown by 3 pixels (7 by 7 max pool). One value per pixel, shared by the 3 channels.

  d1 = (D_red + D_blue - D_empty) + delta(x, sigma, k, D_red, D_blue, D_empty)            pass 1, the pass-1 guess
  c2 = delta(x, sigma, k, D_red + (d1 - plain) / 2, D_blue + (d1 - plain) / 2, D_empty)    pass 2's contribution
  D  = d1 + c2                                    on steps 0 to 15 (B442)
  D  = d1 + where(band, c2 * w, c2 * 0.5)         on steps 16 to 31; w = --band-weight

How: this file changes nothing in paper1_late_band.py, paper1_halved_look_undo.py or paper1_look_undo.py. As P1-cz does, it swaps
paper1_best_sampler.load_correction for one returning band_denoiser below and hands the remaining arguments to paper1_look_undo.main,
so the rule is used everywhere P1-ct's sampler evaluates the denoiser, each at its own sampler step: both Heun evaluations of every
main-path step, the step-14 repair's look-ahead preview and re-evaluation, P1-ct's step-18 preview, each tried removal's
re-evaluation and look-ahead, and the commit re-evaluation. The denoiser body is paper1_late_band.late_masked_denoiser's line for
line, with only the late-step weighting replaced.

--band-weight 1.0 is P1-de. --band-weight 0.5 is the identity: both branches of the where are then c2 * 0.5, the same operation in
the same dtype as P1-cz's, so the pictures must equal P1-cz's 384 screen rows (paper1-p1cz-screen/rows) byte for byte. The band is
computed at either weight, so the identity also exercises the mask code.

Band area: <run>/mask_area.json, the mean share of the 64 by 64 picture inside the band per sampler step 16 to 31, over the run's
pictures, for the main path's first Heun evaluation, its second, and over every evaluation at that step (previews included), as
paper1_late_band.write_mask_area writes it, with this file's rule.

Usage (co3 python):
  python paper1_band_look_undo.py --band-weight 1 sample --run paper1-p1de-screen/rows --mode b442-look-undo-both \
      --split <split.json> --set tuning --side touching --counts 1,2,3 --limit 128
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_layout_repair as lr  # noqa: E402
import paper1_best_sampler as pbs  # noqa: E402
import paper1_late_band as plb  # noqa: E402
import paper1_look_undo as plu  # noqa: E402

OUTSIDE = 0.5                 # the second application's weight outside the band on steps 16 to 31 (P1-cz's everywhere)
WEIGHTS = (0.5, 1.0)          # inside the band: 1.0 is P1-de, 0.5 the identity against P1-cz
USAGE = "usage: paper1_band_look_undo.py --band-weight {0.5,1} sample --mode b442-look-undo-both <paper1_look_undo.py sample flags>"


def rule_text(w):
    return (f"steps {plb.LATE.start} to {plb.LATE.stop - 1}: D = d1 + where(band, c2 * {w}, c2 * {OUTSIDE}), d1 the pass-1 guess, "
            "c2 pass 2's contribution; band per evaluation from d1 as paper1_late_band.band_mask (red within "
            f"{plb.NEAR_PIXELS} pixels of blue plus blue within {plb.NEAR_PIXELS} pixels of red, grown by {plb.GROW_PIXELS} pixels); "
            "steps 0 to 15 B442's two applications")


def band_denoiser(nets, model, k, n, w, empty, log):
    """paper1_late_band.late_masked_denoiser with the late-step rule D = d1 + where(band, c2 * w, c2 * 0.5)."""
    if getattr(model, "two_count", False) or getattr(model, "inputs", "experts") != "experts":
        raise SystemExit("P1-de runs the one-count centre-head correction with expert inputs only")
    labels = ps.one_hot(k, n)
    count = torch.full((n,), k, device=pi.DEV)
    scale = 1.0
    record = {"first": {}, "second": {}, "all": {}}
    log.append(record)

    def denoise(x, s, step, second=False):
        sv = s.expand(len(x))
        d_r, d_b, d_e = pi.expert_guesses(nets, x, sv, labels, None)
        d = pi.combined(d_r, d_b, d_e, model(x, sv, count, d_r, d_b, d_e), scale)
        plain = pi.combined(d_r, d_b, d_e)
        half = (d - plain) / 2
        c2 = scale * model(x, sv, count, d_r + half, d_b + half, d_e)
        i = int(step)
        if i in plb.LATE:
            m = plb.band_mask(d, empty)
            area = float(m.flatten(1).mean(1).sum())
            record["second" if second else "first"][i] = (area, len(x))
            a, c = record["all"].get(i, (0.0, 0))
            record["all"][i] = (a + area, c + len(x))
            c2 = torch.where(m > 0, c2 * w, c2 * OUTSIDE)
        return d + c2
    return denoise


def write_band_area(folder, log, w):
    out = {"rule": rule_text(w), "area": "share of the 64 by 64 picture inside the band (where the weight is the inside weight)",
           "steps": {}}
    for i in plb.LATE:
        row = {}
        for kind in ("first", "second", "all"):
            got = [r[kind][i] for r in log if i in r[kind]]
            pics = sum(c for _, c in got)
            row[f"mean_area_{kind}"] = round(sum(a for a, _ in got) / pics, 5) if pics else None
            row[f"pictures_{kind}"] = pics
        row["mean_area_pixels_first"] = round(row["mean_area_first"] * 64 * 64, 1) if row["mean_area_first"] is not None else None
        out["steps"][str(i)] = row
    target = folder / "mask_area.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({s: r["mean_area_first"] for s, r in out["steps"].items()}), flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 3 or argv[0] != "--band-weight" or argv[2] != "sample":
        raise SystemExit(USAGE)
    w, rest = float(argv[1]), argv[2:]
    if w not in WEIGHTS:
        raise SystemExit(f"--band-weight is 1 (P1-de) or 0.5 (identity against P1-cz); got {argv[1]}")
    if "--mode" not in rest or rest[rest.index("--mode") + 1] != "b442-look-undo-both":
        raise SystemExit("P1-de runs P1-ct's mode only: --mode b442-look-undo-both")
    log, seen = [], {}

    def load_correction(args, nets):
        if args.correction != "centre":
            raise SystemExit("P1-de weights the centre-head correction only (--correction centre)")
        if lr.APPLICATIONS != 2:
            raise SystemExit(f"P1-de is written for B442's two applications; paper1_layout_repair.APPLICATIONS is {lr.APPLICATIONS}")
        model, rec = pi.load_interaction(args.checkpoint)
        empty = ps.load_mean_empty(args.mean_empty)
        seen["folder"] = Path(args.root) / args.run
        return (lambda k, n: band_denoiser(nets, model, k, n, w, empty, log)), \
            {"correction": "centre", "checkpoint": str(args.checkpoint), "checkpoint_update": rec.get("update"),
             "late_pass2": "band-weighted", "band_weight": w, "outside_weight": OUTSIDE,
             "late_steps": f"{plb.LATE.start}-{plb.LATE.stop - 1}", "late_rule": rule_text(w),
             "wrapper_outer": "paper1_band_look_undo.py (P1-de)"}

    pbs.load_correction = load_correction
    plu.main(rest)
    write_band_area(seen["folder"], log, w)


if __name__ == "__main__":
    main()
