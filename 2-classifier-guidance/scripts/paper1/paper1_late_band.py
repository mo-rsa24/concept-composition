#!/usr/bin/env python3
"""Paper 1, P1-cm (supervisor page, entry 'P1-ck (QI9), twice early and once late', 2026-12-04 05:47 UTC; bar there: P1-ck's bar
against B442, unchanged). B442's sampler (the centre-head correction applied twice per evaluation, layout repair at step 14 held 8
steps, the blob counter's plan, single try) with the second application's contribution multiplied by a mask on sampler steps 16 to
31. Steps 0 to 15 run B442's two applications unchanged.

Why: P1-ck (paper1_pass_schedule.py) showed that dropping the second application after step 15 restores colour (classifier 0.580
against B442's 0.9975, KID halved, ghosts 0.091 to 0.008) but loses 15 touching pictures of 384. QI8b's diagnosis: late second
passes help at the joins and over-correct the object bodies. P1-cm keeps the late second pass only at the joins (band arm) or at
half weight everywhere (halved arm).

How: this file wraps paper1_best_sampler.py sample and changes nothing in it or in paper1_interaction.py. It swaps
paper1_best_sampler.load_correction for the run, so the denoiser is late_masked_denoiser below: paper1_interaction.
interaction_denoiser's lines at applications=2, delta_scale 1, no count guidance, one count (the only path B442 runs), written out
so the second application's term can be multiplied before it is added:

  d1 = (D_red + D_blue - D_empty) + delta(x, sigma, k, D_red, D_blue, D_empty)            pass 1, the pass-1 guess
  c2 = delta(x, sigma, k, D_red + (d1 - plain) / 2, D_blue + (d1 - plain) / 2, D_empty)    pass 2's contribution
  D  = d1 + c2                  on steps 0 to 15 (B442's arithmetic, same operations in the same order)
  D  = d1 + c2 * m              on steps 16 to 31

The step is the sampler step the denoiser is called with: both Heun evaluations of step i (the second is called with i, as in
paper1_best_sampler.best_heun) and the repair's look-ahead preview evaluations at their own steps, so the preview follows the same
rule.

Modes (--mode):
  band    m is computed per evaluation (each call of the denoiser, so separately for the first and second Heun evaluation of a step
          and for each preview evaluation) from that evaluation's own pass-1 guess d1: d1 decoded to 0 to 1 as
          paper1_guidance_head.band_read decodes D_new ((d1 * 127.5 + 128) / 255, clamped, channels last, on the CPU); red and blue
          pixels by paper1_sample.colour_masks against the mean empty scene (foreground more than 0.1 from it; red where R - B > 0.1,
          blue the other way); the contact band as P1-cf's band read: every red pixel with a blue pixel within 2 pixels (5 by 5
          window) plus every blue pixel with a red pixel within 2 pixels; then grown by 3 pixels in every direction (7 by 7 max
          pool). m = 1 inside the grown band, 0 elsewhere, one value per pixel shared by the 3 channels.
  halved  m = 0.5 everywhere.
  ones    m = 1 everywhere: the identity check, must equal B442's screen rows (paper1-p1ah-screen-b442/rows) byte for byte.
  zeros   m = 0 everywhere: the identity check, must equal P1-ck's 0-15 arm (paper1-p1ck-screen/rows-0-15) byte for byte. Pass 2
          is still computed and multiplied by 0.

Mask area (band mode): <run>/mask_area.json, the mean share of the 64 by 64 picture inside m per sampler step 16 to 31, over the
run's pictures, for the main path's first Heun evaluation, its second, and over every evaluation at that step (previews included).
The first-evaluation value is the main path's own: a preview evaluation at a later step happens earlier in time and is overwritten
when the main path reaches that step.

Usage:
  python paper1_late_band.py --mode band sample --run paper1-p1cm-screen/rows-band --split <split.json> --set tuning \
      --side touching --counts 1,2,3 --limit 128
  python paper1_late_band.py identical --a <folder> --b <folder> --run paper1-p1cm-screen/identity-ones-same --expect 384
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_layout_repair as lr  # noqa: E402
import paper1_best_sampler as pbs  # noqa: E402

MODES = ("band", "halved", "ones", "zeros")
LATE = range(16, 32)          # sampler steps on which pass 2's contribution is multiplied by m
NEAR_PIXELS = 2               # red within 2 pixels of blue (and blue of red): P1-cf's band
GROW_PIXELS = 3               # the band grown by 3 pixels
HALF = 0.5
MASK_RULE = ("steps 16 to 31: D = d1 + c2 * m, d1 the pass-1 guess, c2 pass 2's contribution; band: per evaluation, d1 decoded to "
             "0 to 1 ((d1 * 127.5 + 128) / 255, clamped), red and blue by paper1_sample.colour_masks against the mean empty scene, "
             f"band = red pixels with a blue pixel within {NEAR_PIXELS} pixels plus blue pixels with a red pixel within {NEAR_PIXELS} "
             f"pixels, grown by {GROW_PIXELS} pixels (square); m = 1 inside, 0 outside; halved: m = {HALF}; ones: m = 1; zeros: m = 0")
USAGE = ("usage: paper1_late_band.py --mode {band,halved,ones,zeros} sample <paper1_best_sampler.py sample flags>\n"
         "       paper1_late_band.py identical --a <folder> --b <folder> --run <run> --expect <pictures>")


def band_mask(d1, empty):
    """(n, 1, 64, 64) float on d1's device: 1 inside the grown contact band of the pass-1 guess d1 (n, 3, 64, 64; -1 to 1)."""
    img = ((d1.detach().float() * 127.5 + 128) / 255).clamp(0, 1).permute(0, 2, 3, 1).cpu()
    red, blue = ps.colour_masks(img, empty)
    k = 2 * NEAR_PIXELS + 1
    near = lambda m: F.max_pool2d(m.float()[:, None], k, 1, NEAR_PIXELS)[:, 0] > 0  # noqa: E731
    band = (red & near(blue)) | (blue & near(red))
    grown = F.max_pool2d(band.float()[:, None], 2 * GROW_PIXELS + 1, 1, GROW_PIXELS) > 0
    return grown.float().to(d1.device)


def late_masked_denoiser(nets, model, k, n, mode, empty, log):
    """B442's twice-per-evaluation denoiser with pass 2's contribution multiplied by m on steps 16 to 31 (see the docstring)."""
    if getattr(model, "two_count", False) or getattr(model, "inputs", "experts") != "experts":
        raise SystemExit("P1-cm runs the one-count centre-head correction with expert inputs only")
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
        if i in LATE:
            if mode == "band":
                m = band_mask(d, empty)
                area = float(m.flatten(1).mean(1).sum())
                record["second" if second else "first"][i] = (area, len(x))
                a, c = record["all"].get(i, (0.0, 0))
                record["all"][i] = (a + area, c + len(x))
            elif mode == "halved":
                m = HALF
            elif mode == "ones":
                m = torch.ones((len(x), 1, 64, 64), device=d.device)
            else:
                m = torch.zeros((len(x), 1, 64, 64), device=d.device)
            c2 = c2 * m
        return d + c2
    return denoise


def write_mask_area(folder, log):
    out = {"rule": MASK_RULE, "steps": {}}
    for i in LATE:
        row = {}
        for kind in ("first", "second", "all"):
            got = [r[kind][i] for r in log if i in r[kind]]
            pics = sum(c for _, c in got)
            row[f"mean_area_{kind}"] = round(sum(a for a, _ in got) / pics, 5) if pics else None
            row[f"pictures_{kind}"] = pics
        row["mean_area_pixels_first"] = round(row["mean_area_first"] * 64 * 64, 1) if row["mean_area_first"] is not None else None
        out["steps"][str(i)] = row
    (folder / "mask_area.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({s: r["mean_area_first"] for s, r in out["steps"].items()}), flush=True)


def cmd_identical(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--expect", type=int, required=True)
    ap.add_argument("--root", default=str(pbs.ROOT))
    a = ap.parse_args(argv)
    pbs.main(["same", "--a", a.a, "--b", a.b, "--counts", "1,2,3", "--run", a.run, "--root", a.root])
    tot = json.loads((Path(a.root) / a.run / "same.json").read_text())["total"]
    if not (tot["pictures"] == a.expect and tot["identical"] == a.expect):
        raise SystemExit(f"IDENTITY FAILED: {tot['identical']} of {tot['pictures']} identical, expected {a.expect}")
    print(f"identity holds: {tot['identical']} of {a.expect} pictures identical", flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["identical"]:
        return cmd_identical(argv[1:])
    if len(argv) < 3 or argv[0] != "--mode" or argv[1] not in MODES or argv[2] != "sample":
        raise SystemExit(USAGE)
    mode, rest = argv[1], argv[2:]
    log, seen = [], {}

    def load_correction(args, nets):
        if args.correction != "centre":
            raise SystemExit("P1-cm masks the centre-head correction only (--correction centre)")
        if lr.APPLICATIONS != 2:
            raise SystemExit(f"P1-cm is written for B442's two applications; paper1_layout_repair.APPLICATIONS is {lr.APPLICATIONS}")
        model, rec = pi.load_interaction(args.checkpoint)
        empty = ps.load_mean_empty(args.mean_empty)
        seen["folder"] = Path(args.root) / args.run
        return (lambda k, n: late_masked_denoiser(nets, model, k, n, mode, empty, log)), \
            {"correction": "centre", "checkpoint": str(args.checkpoint), "checkpoint_update": rec.get("update"),
             "late_pass2": mode, "late_steps": f"{LATE.start}-{LATE.stop - 1}", "late_rule": MASK_RULE}

    pbs.load_correction = load_correction
    pbs.main(rest)
    if mode == "band":
        write_mask_area(seen["folder"], log)


if __name__ == "__main__":
    main()
