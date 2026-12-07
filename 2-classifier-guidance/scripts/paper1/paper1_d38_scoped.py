#!/usr/bin/env python3
"""Paper 1, D38: each expert sees only its own objects (scoped inputs) (artifacts/notes/paper-1-investigation/review-experiment-
designs.md, section 'D38: each expert sees only its own objects (scoped inputs)', design commit 465652b1). Nothing here changes the
design; this file writes down how D38 is drawn, checked and read, committed before any D38 picture exists and before any reviewer.

Question (the design's). D33's arm (a) routed each expert's output to its layout regions while both experts looked at the same noisy
picture. If each expert is also shown a version of the noisy picture with the other colour's objects removed, does it stop fighting
over them?

The base is D33's arm (a), imported from paper1_d33_regions.py and not copied: its experts, its 32-step Heun sampler (63 evaluations),
its starting noise per case seed, D15's rule layout for try 0, its fixed weights W (d33.start_weights: the layout's disks at D15's
radii, Gaussian edge 1 pixel, floor 0.01, normalised over red, blue, empty) and its case list (the 626).

The scoped views, at every evaluation (both evaluations of every Heun step), on the shared state x:
    1. the three calls of D33 (a): D_R(x), D_B(x) (each with the count label k) and D_E(x);
    2. x_R = x - M_B * (D_B(x) - D_E(x))   and   x_B = x - M_R * (D_R(x) - D_E(x));
    3. two more calls: D_R(x_R) and D_B(x_B), label k;
    4. the output is D33 (a)'s fixed routing of the second predictions,
           D_E(x) + W_R * (D_R(x_R) - D_E(x)) + W_B * (D_B(x_B) - D_E(x)),
       written as D33 (a) writes it, W_R D_R + W_B D_B + (1 - W_R - W_B) D_E in float32 (the same sum, in the same order of
       operations as d33.weighted_denoiser, so that with zero masks the arithmetic is D33 (a)'s exactly).
    Five calls an evaluation in place of three: 5 x 63 = 315 network calls a picture (D33 (a): 189).
    M_B (scope_masks): D15's blue disks dilated by DILATE = 3 pixels, Gaussian edge MASK_EDGE = 1 pixel: 1 where the distance d to
    the nearest blue centre is at most R_BLUE + 3, exp(-(d - R_BLUE - 3)^2 / 2) outside. M_R the same for red at R_RED.

The comparison (the design's). D33 (a) (shared input, routed output) against this (scoped input, the same routed output), D15's rule
layouts, one try, no pick, no repair, no removal, no correction, the same seeds, the same batches of 128 in the same order. Only the
experts' input differs.

Identity (`identity`, seeds 0 to 7, counts 1 to 3, one batch of 8 per count, before any 626 picture):
  code identity (the gate): with M_R = M_B = 0, the scoped sampler's pictures equal D33 (a)'s, drawn by d33.weighted_denoiser in the
    same job, as uint8 arrays (registered: exact). Fails: exit 1, nothing else runs.
  stored identity: the same zero-mask pictures equal D33 (a)'s stored pictures at seeds 0 to 7
    (paper1-d33-identity/fixed/count-<k>/, drawn by D33's code at 5f1b1fa6 on an RTX 3060), byte for byte.
  seeds match: D33 (a)'s 626 (paper1-d33-626/fixed) were drawn by the code with sha256 D33_PICTURE_SHA (5f1b1fa6; 74a2213a changed
    only the sheet's leak words), in batches of 128, and hold exactly this file's 626 cases, per count, by file name.
  D33 (a)'s 626 pictures are reused only when all three hold (identity.json 'reuse_d33_fixed'); otherwise `sample --arm fixed`
  redraws (a) with D33's denoiser into paper1-d38-626/fixed.
  Also in identity.json, deciding nothing: network calls counted per batch for each sampler, the largest grey difference between the
  scoped sampler with its real masks and D33 (a) at seeds 0 to 7, and views.png (count 2, seeds 0 to 3, at sampler steps 8, 16 and
  24: D_R(x), D_R(x_R), D_B(x), D_B(x_B) decoded, so one can see what each expert's guess becomes once the other colour is removed).

The 626 (`sample --arm scoped`, and `sample --arm fixed` which redraws (a) only when reuse is refused; when reuse holds it writes
paper1-d38-626/fixed-source.json naming D33 (a)'s folder and draws nothing).

The automatic read (`auto`, before any reviewer), on the 626: contact by the pixel rule (paper1_sample.contact) and counts by the
learned counter (P1-ai), as D33 reads them (d33.pixel_and_counts). Sets: scoped, fixed (D33 (a) or its redraw), and beside them the
paste of lone pictures at the same case seeds (paper1-first-row-paste, paper1-first-row-paste-lower). Both readings, in pictures:
  reading 1, scoped against (a):
    scoping helps   scoped ahead by more than LINE_AHEAD (10) on counts right or on contact, and neither more than LINE_BEHIND (5)
                    behind
    no help         within LINE_WITHIN (10) on both
  reading 2, the zero-joint-data line, scoped against the paste (counts 207 to 236, contact 517 to 546 of 626 in earlier reads):
    raised          scoped counts right above RAISED_COUNTS_ABOVE (246) and scoped contact at least RAISED_CONTACT_AT_LEAST (507)
  The reader reports which line tests hold; it writes no verdict word. Also deciding nothing: per count, paired tables, too few, too
  many, wrong split, network calls per picture, the strip picture.

The blind round (items, build, lists, recheck, read): D33's sheet with this design's draw, seeds, rows and leak words.
random.Random(CASE_DRAW_SEED 1523) draws 150 distinct cases of the 626 in one sample; the first 75 drawn show their scoped picture,
the other 75 their (a) picture. P1-da's brief word for word, 8x nearest neighbour to 512 x 512, P1-dd's 60 renderer-known controls,
fresh letter-only names (SHUFFLE_SEED 1520, assignment random.Random(1521)) checked against every earlier sheet's names, 3 lists of
70 dealt from LIST_SEED 1524, overlap lists o1 and o2 (OVERLAP_SEED 1522). `build` refuses if any of 1520 to 1524 appears as an
earlier */key.json shuffle seed or in an earlier */lists.json 'seeds'. The leak check searches sheet/ and calls/ for row names, item
paths and file names, case numbers, and the source folder names in SOURCE_NAMES. The sheet folder's own name (paper1-d38-blind-150,
which P1-da's brief prints) and generic words (scoped, fixed, mask, view) are not leak words.

Folders (under /datasets/mmolefe/poe_repair_min/paper1/):
  paper1-d38-identity       identity.json, the identity pictures, views.png
  paper1-d38-626            scoped/ (count-<k>/, summary.json), fixed-source.json or fixed/, auto-read/auto-read.json and strip.png
  paper1-d38-blind-150      the blind sheet and blind-read.json

  python paper1_d38_scoped.py identity --run paper1-d38-identity
  python paper1_d38_scoped.py sample --arm {scoped,fixed} --run paper1-d38-626/<arm>
  python paper1_d38_scoped.py auto --run paper1-d38-626/auto-read
  python paper1_d38_scoped.py items|build|lists|recheck|read --run paper1-d38-blind-150
  python paper1_d38_scoped.py selftest     (CPU, stand-in networks: the masks and the zero-mask identity)
"""
import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "investigation"))
import paper1_d15_rule as rule  # noqa: E402
import paper1_d33_regions as d33  # noqa: E402

DESIGN = "review-experiment-designs.md, D38: each expert sees only its own objects (scoped inputs), commit 465652b1"
ROOT = rule.PAPER1_ROOT
RUNS = ROOT / "paper1-d38-626"
IDENT = ROOT / "paper1-d38-identity"
D33_FIXED = ROOT / "paper1-d33-626" / "fixed"
D33_IDENTITY_FIXED = ROOT / "paper1-d33-identity" / "fixed"
D33_IDENTITY_JSON = ROOT / "paper1-d33-identity" / "identity.json"
# sha256 of paper1_d33_regions.py at 5f1b1fa6, the code that drew D33's identity pictures and its 626; 74a2213a changed only the
# sheet's leak words (SOURCE_NAMES), not the sampler.
D33_PICTURE_SHA = "b65486e6cb0f774d192629e7845d142482ca4e2d80c04cd4a4078fe3e649c6c9"
COUNTS = (1, 2, 3)
BATCH = 128
IDENTITY_SEEDS = tuple(range(8))
# ---- the design's settings, fixed before any D38 picture ------------------------------------------------------------------------
DILATE = 3.0                 # pixels: each colour's disks dilated by this before masking
MASK_EDGE = 1.0              # pixels: the masks' Gaussian edge
CALLS_PER_EVALUATION = 5     # D_R(x), D_B(x), D_E(x), D_R(x_R), D_B(x_B)
VIEW_STEPS = (8, 16, 24)     # views.png (deciding nothing): the first evaluation of these sampler steps
# ---- the design's lines, counted in pictures --------------------------------------------------------------------------------------
LINE_AHEAD = 10              # scoping helps: scoped ahead by more than 10 on counts right or contact
LINE_BEHIND = 5              # ... and neither more than 5 behind
LINE_WITHIN = 10             # no help: within 10 on both
RAISED_COUNTS_ABOVE = 246    # raised: scoped counts right above 246 ...
RAISED_CONTACT_AT_LEAST = 507  # ... with scoped contact at least 507
PREDICTION = ("Scoping helps (counts about 100 to 200) but stays below the paste: the views hide the other colour's objects only "
              "where the layout put them, and an expert that starts an object elsewhere is not hidden from.")
# ---- the blind sheet ----------------------------------------------------------------------------------------------------------------
BLIND_CASES, BLIND_PER_SIDE = 150, 75
SHUFFLE_SEED, OVERLAP_SEED, CASE_DRAW_SEED, LIST_SEED = 1520, 1522, 1523, 1524     # 1521 = SHUFFLE_SEED + 1, the name assignment
OWN_SEEDS = tuple(range(1520, 1525))
N_LISTS = 3
SCOPED_ROW, FIXED_ROW = "scoped_one_try", "fixed_one_try"
ROWS = (SCOPED_ROW, FIXED_ROW)
ROW_ARM = {SCOPED_ROW: "scoped", FIXED_ROW: "fixed"}
# Leak words: the run folders and their arm folders, the row names (ROWS) and the item paths (paper1_sheets). Not leak words: the
# sheet folder's own name, which P1-da's brief prints, and the generic words scoped, fixed, mask and view.
SOURCE_NAMES = ("paper1-d38-626", "paper1-d38-identity", "paper1-d38-626/scoped", "paper1-d38-626/fixed", "paper1-d33-626",
                "paper1-d33-identity", "paper1-d33-626/fixed", "paper1-first-row-paste", "paper1-first-row-paste-lower", "auto-read",
                "fixed-source")

sha_file, resolve, write_new, cases, check_seeds = d33.sha_file, d33.resolve, d33.write_new, d33.cases, d33.check_seeds


# ---------------------------------------------------------------------------------------------------------------------------------------
# the masks and the scoped denoiser


def scope_masks(k, seeds, device):
    """(n, 2, 64, 64) float32 masks (M_R, M_B): D15's disks for try 0 dilated by DILATE, Gaussian edge MASK_EDGE."""
    import torch
    rows, cols = torch.meshgrid(torch.arange(rule.SIZE, dtype=torch.float64), torch.arange(rule.SIZE, dtype=torch.float64),
                                indexing="ij")
    out = []
    for s in seeds:
        c = rule.centres(k, s)
        ms = []
        for colour, radius in (("red", rule.R_RED), ("blue", rule.R_BLUE)):
            d = torch.stack([torch.sqrt((rows - r) ** 2 + (cols - cc) ** 2) for r, cc in c[colour]]).min(0).values
            r = radius + DILATE
            ms.append(torch.where(d <= r, torch.ones_like(d), torch.exp(-(d - r) ** 2 / (2 * MASK_EDGE ** 2))))
        out.append(torch.stack(ms))
    return torch.stack(out).float().to(device)


class Calls:
    """Counts network calls (each call is one call for every picture of the batch)."""

    def __init__(self):
        self.n = 0

    def wrap(self, net):
        def f(*a):
            self.n += 1
            return net(*a)
        return f


def scoped_denoiser(nets, labels, weights, masks, calls=None, record=None):
    """D33 (a)'s routing of the experts' second predictions on their scoped views. masks (n, 2, 64, 64): M_R, M_B. record: a dict
    that receives, at the first evaluation of each step in VIEW_STEPS, the four clean guesses (cpu)."""
    red, blue, empty = nets
    if calls is not None:
        red, blue, empty = calls.wrap(red), calls.wrap(blue), calls.wrap(empty)
    m_r, m_b = masks[:, 0:1], masks[:, 1:2]

    def denoise(x, s, step, second=False):
        sv = s.expand(len(x))
        d_r, d_b, d_e = red(x, sv, labels), blue(x, sv, labels), empty(x, sv, None)
        x_r = x - m_b * (d_b - d_e)
        x_b = x - m_r * (d_r - d_e)
        d_r2, d_b2 = red(x_r, sv, labels), blue(x_b, sv, labels)
        if record is not None and not second and step in VIEW_STEPS:
            record[step] = {"d_r": d_r.float().cpu(), "d_r_scoped": d_r2.float().cpu(), "d_b": d_b.float().cpu(),
                            "d_b_scoped": d_b2.float().cpu()}
        qr, qb = weights.qr, weights.qb
        return (qr * d_r2 + qb * d_b2 + (1 - qr - qb) * d_e).float()
    return denoise


def counted_d33(nets, labels, weights, calls):
    return d33.weighted_denoiser([calls.wrap(n) for n in nets], labels, weights)


def settings():
    import paper1_sample as ps
    return {"design": DESIGN, "base": "paper1_d33_regions.py arm (a) fixed (weights d33.start_weights, routing d33.weighted_denoiser's sum)",
            "dilate_pixels": DILATE, "mask_edge_pixels": MASK_EDGE, "d33_floor": d33.FLOOR, "d33_edge_pixels": d33.EDGE,
            "experts": {"red": str(ps.RED_NET), "blue": str(ps.BLUE_NET), "empty": str(ps.EMPTY_NET)},
            "sampler": f"paper1_sample.heun, {ps.STEPS} steps, sigma {ps.SIGMA_MAX} to {ps.SIGMA_MIN}, rho {ps.RHO}, no added noise",
            "network_calls_per_picture": {"scoped": CALLS_PER_EVALUATION * (2 * ps.STEPS - 1), "fixed": 3 * (2 * ps.STEPS - 1)},
            "layout": "paper1_d15_rule.centres(k, case seed): D15's rule layout for try 0",
            "rule_constants": rule.constants_record(), "source_sha256": sha_file(Path(__file__)),
            "d33_source_sha256_now": sha_file(Path(d33.__file__)), "d33_picture_sha256": D33_PICTURE_SHA}


# ---------------------------------------------------------------------------------------------------------------------------------------
# identity


def load_png(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"))


def d33_fixed_seeds_match():
    """D33 (a)'s 626: drawn by the code at D33_PICTURE_SHA in batches of 128, and holding exactly this file's cases by name."""
    cs = cases()
    s = json.loads((D33_FIXED / "summary.json").read_text())
    ident = json.loads(D33_IDENTITY_JSON.read_text())
    per = {}
    for k in COUNTS:
        want = sorted(f"{x:06d}.png" for kk, x in cs if kk == k)
        have = sorted(p.name for p in (D33_FIXED / f"count-{k}").glob("*.png"))
        per[str(k)] = {"cases": len(want), "files": len(have), "same_names": want == have}
    facts = {"summary_arm": s.get("arm"), "summary_pictures": s.get("pictures"), "summary_batch": s.get("batch"),
             "summary_source_sha256": s["settings"]["source_sha256"], "summary_gpu": s.get("gpu"),
             "d33_identity_pass": ident.get("pass"), "d33_identity_source_sha256": ident["settings"]["source_sha256"],
             "per_count": per}
    facts["match"] = (s.get("arm") == "fixed" and s.get("pictures") == 626 and s.get("batch") == BATCH
                      and s["settings"]["source_sha256"] == D33_PICTURE_SHA and ident.get("pass") is True
                      and ident["settings"]["source_sha256"] == D33_PICTURE_SHA and all(v["same_names"] for v in per.values()))
    return facts


def views_sheet(encoder, record, path):
    """views.png: count 2, seeds 0 to 3; per step in VIEW_STEPS four tiles D_R(x), D_R(x_R), D_B(x), D_B(x_B), 2x nearest."""
    from PIL import Image, ImageDraw
    scale, gap, label = 2, 3, 14
    cell = rule.SIZE * scale
    heads = ("D_R(x)", "D_R(x_R)", "D_B(x)", "D_B(x_B)")
    keys = ("d_r", "d_r_scoped", "d_b", "d_b_scoped")
    n = 4
    W = len(VIEW_STEPS) * (len(heads) * (cell + gap) + 3 * gap) + gap
    H = 2 * label + n * (cell + gap) + gap
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for j, step in enumerate(VIEW_STEPS):
        x0 = gap + j * (len(heads) * (cell + gap) + 3 * gap)
        d.text((x0, 1), f"step {step}", fill=(0, 0, 0))
        for h, (head, key) in enumerate(zip(heads, keys)):
            d.text((x0 + h * (cell + gap), label), head, fill=(0, 0, 0))
            imgs = encoder.decode(record[step][key][:n].to(encoder_device(encoder))).permute(0, 2, 3, 1).cpu().numpy()
            for i in range(n):
                tile = Image.fromarray(imgs[i], "RGB").resize((cell, cell), Image.NEAREST)
                sheet.paste(tile, (x0 + h * (cell + gap), 2 * label + i * (cell + gap)))
    sheet.save(path)


def encoder_device(encoder):
    import paper1_sample as ps
    return ps.DEV


def cmd_identity(args):
    import torch
    folder = resolve(args.run)
    target = folder / "identity.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    seeds = list(IDENTITY_SEEDS)
    check_seeds(seeds)
    ps, nets, encoder = d33.load_models()
    t = ps.sigmas()
    per, record = {}, {}
    with torch.no_grad():
        for k in COUNTS:
            x0, _ = ps.starting_noise(seeds)
            labels = ps.one_hot(k, len(seeds))
            q0 = d33.start_weights(k, seeds, ps.DEV)
            masks = scope_masks(k, seeds, ps.DEV)
            calls = {m: Calls() for m in ("d33_fixed", "scoped_zero", "scoped")}
            xs = {"d33_fixed": ps.heun(counted_d33(nets, labels, d33.Weights(q0, "fixed"), calls["d33_fixed"]), x0.clone(), t),
                  "scoped_zero": ps.heun(scoped_denoiser(nets, labels, d33.Weights(q0, "fixed"), torch.zeros_like(masks),
                                                         calls["scoped_zero"]), x0.clone(), t),
                  "scoped": ps.heun(scoped_denoiser(nets, labels, d33.Weights(q0, "fixed"), masks, calls["scoped"],
                                                    record if k == 2 else None), x0.clone(), t)}
            imgs = {}
            for mode, x in xs.items():
                imgs[mode] = ps.to_uint8(encoder, x)
                ps.save(imgs[mode], folder / mode / f"count-{k}", seeds)
            stored = np.stack([load_png(D33_IDENTITY_FIXED / f"count-{k}" / f"{s:06d}.png") for s in seeds])
            eq = lambda a, b: sum(bool(np.array_equal(u, v)) for u, v in zip(a, b))  # noqa: E731
            per[str(k)] = {"pictures": len(seeds),
                           "scoped_zero_vs_d33_fixed_this_job_identical": eq(imgs["scoped_zero"], imgs["d33_fixed"]),
                           "scoped_zero_vs_d33_fixed_largest_x_difference": float((xs["scoped_zero"] - xs["d33_fixed"]).abs().max()),
                           "scoped_zero_vs_d33_stored_identical": eq(imgs["scoped_zero"], stored),
                           "d33_fixed_this_job_vs_d33_stored_identical": eq(imgs["d33_fixed"], stored),
                           "network_calls_per_picture": {m: c.n for m, c in calls.items()},
                           "deciding_nothing_scoped_vs_d33_fixed_largest_grey_difference":
                               int(np.abs(imgs["scoped"].astype(int) - imgs["d33_fixed"].astype(int)).max()),
                           "deciding_nothing_scoped_vs_d33_fixed_identical": eq(imgs["scoped"], imgs["d33_fixed"]),
                           "mask_mean": {"red": float(masks[:, 0].mean()), "blue": float(masks[:, 1].mean())}}
    views_sheet(encoder, record, folder / "views.png")
    code = all(v["scoped_zero_vs_d33_fixed_this_job_identical"] == v["pictures"] for v in per.values())
    stored_ok = all(v["scoped_zero_vs_d33_stored_identical"] == v["pictures"] for v in per.values())
    seeds_match = d33_fixed_seeds_match()
    out = {"design": DESIGN, "seeds": seeds, "counts": list(COUNTS),
           "code_identity": "zero masks: scoped pictures equal D33 (a)'s drawn by d33.weighted_denoiser in this job, as uint8 arrays",
           "stored_identity": f"zero masks: scoped pictures equal D33 (a)'s stored pictures in {D33_IDENTITY_FIXED}, byte for byte",
           "per_count": per, "code_identity_pass": code, "stored_identity_pass": stored_ok, "d33_fixed_626_seeds_match": seeds_match,
           "reuse_d33_fixed": bool(code and stored_ok and seeds_match["match"]),
           "reuse_rule": "D33 (a)'s 626 reused only if the code identity, the stored identity and the seeds all match; otherwise "
                         "sample --arm fixed redraws (a) into paper1-d38-626/fixed",
           "views": str(folder / "views.png"), "settings": settings(), "device": str(ps.DEV),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    write_new(target, out)
    print(json.dumps({kk: out[kk] for kk in ("per_count", "code_identity_pass", "stored_identity_pass", "reuse_d33_fixed")}),
          flush=True)
    print(json.dumps({"seeds_match": seeds_match["match"]}), flush=True)
    if not code:
        raise SystemExit("D38 CODE IDENTITY FAILED")


# ---------------------------------------------------------------------------------------------------------------------------------------
# sample


def identity_record():
    ident = json.loads((IDENT / "identity.json").read_text())
    if not ident.get("code_identity_pass") or ident["settings"]["source_sha256"] != sha_file(Path(__file__)):
        raise SystemExit("the D38 code identity has not passed with this file's code")
    return ident


def cmd_sample(args):
    import torch
    folder = resolve(args.run)
    ident = identity_record()
    if args.arm == "fixed" and ident["reuse_d33_fixed"]:
        note = RUNS / "fixed-source.json"
        write_new(note, {"arm": "fixed", "reused": True, "source": str(D33_FIXED), "identity": str(IDENT / "identity.json"),
                         "why": ident["reuse_rule"], "seeds_match": ident["d33_fixed_626_seeds_match"]})
        print(json.dumps({"arm": "fixed", "reused": str(D33_FIXED)}), flush=True)
        return
    if (folder / "summary.json").exists():
        raise SystemExit(f"{folder / 'summary.json'} exists; refusing to overwrite")
    cs = cases()
    counts = [int(c) for c in args.counts.split(",")]
    ps, nets, encoder = d33.load_models()
    t = ps.sigmas()
    begin, pictures, calls_seen = time.time(), 0, set()
    with torch.no_grad():
        for k in counts:
            seeds = [s for kk, s in cs if kk == k]
            check_seeds(seeds)
            for batch in ps.batches(seeds, args.batch):
                if any((folder / f"count-{k}" / f"{s:06d}.png").exists() for s in batch):
                    raise SystemExit(f"count {k} batch from {batch[0]}: pictures exist; never overwrite")
                x0, _ = ps.starting_noise(batch)
                labels = ps.one_hot(k, len(batch))
                w = d33.Weights(d33.start_weights(k, batch, ps.DEV), "fixed")
                calls = Calls()
                if args.arm == "scoped":
                    den = scoped_denoiser(nets, labels, w, scope_masks(k, batch, ps.DEV), calls)
                else:
                    den = counted_d33(nets, labels, w, calls)
                x = ps.heun(den, x0, t)
                ps.save(ps.to_uint8(encoder, x), folder / f"count-{k}", batch)
                calls_seen.add(calls.n)
                pictures += len(batch)
                print(json.dumps({"arm": args.arm, "count": k, "batch": [batch[0], batch[-1]], "pictures": pictures,
                                  "network_calls_per_picture": calls.n, "seconds": round(time.time() - begin, 1)}), flush=True)
    summary = {"arm": args.arm, "counts": counts, "cases": {str(k): sum(kk == k for kk, _ in cs) for k in counts},
               "pictures": pictures, "seconds": round(time.time() - begin, 1), "batch": args.batch, "settings": settings(),
               "network_calls_per_picture_counted": sorted(calls_seen),
               "identity": str(IDENT / "identity.json"), "device": str(ps.DEV),
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    write_new(folder / "summary.json", summary)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the automatic read


def fixed_dir():
    ident = json.loads((IDENT / "identity.json").read_text())
    if ident.get("reuse_d33_fixed"):
        return D33_FIXED
    s = json.loads((RUNS / "fixed" / "summary.json").read_text())
    if s.get("arm") != "fixed" or s.get("pictures") != 626 or s["settings"]["source_sha256"] != sha_file(Path(__file__)):
        raise SystemExit("reuse was refused and paper1-d38-626/fixed is not a full redraw by this code")
    return RUNS / "fixed"


def source_path(name, k, s):
    if name == "scoped":
        return RUNS / "scoped" / f"count-{k}" / f"{s:06d}.png"
    if name == "fixed":
        return fixed_dir() / f"count-{k}" / f"{s:06d}.png"
    return d33.PASTES[name] / f"count-{k}" / f"{s:06d}.png"


def reading_1(counts_s, counts_f, contact_s, contact_f):
    dc, dt = counts_s - counts_f, contact_s - contact_f
    return {"scoped_minus_fixed_counts_right": dc, "scoped_minus_fixed_contact": dt,
            "scoping_helps_line_holds": (dc > LINE_AHEAD or dt > LINE_AHEAD) and dc >= -LINE_BEHIND and dt >= -LINE_BEHIND,
            "no_help_line_holds": abs(dc) <= LINE_WITHIN and abs(dt) <= LINE_WITHIN,
            "lines": {"ahead": LINE_AHEAD, "behind": LINE_BEHIND, "within": LINE_WITHIN, "unit": "pictures"}}


def reading_2(counts_s, contact_s):
    return {"scoped_counts_right": counts_s, "scoped_contact": contact_s,
            "raised_line_holds": counts_s > RAISED_COUNTS_ABOVE and contact_s >= RAISED_CONTACT_AT_LEAST,
            "lines": {"counts_right_above": RAISED_COUNTS_ABOVE, "contact_at_least": RAISED_CONTACT_AT_LEAST, "unit": "pictures of 626"}}


def paired(a, b):
    return {"both": sum(x and y for x, y in zip(a, b)), "only_fixed": sum(x and not y for x, y in zip(a, b)),
            "only_scoped": sum(y and not x for x, y in zip(a, b)), "neither": sum(not x and not y for x, y in zip(a, b))}


def cmd_auto(args):
    folder = resolve(args.run)
    target = folder / "auto-read.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    identity_record()
    cs = cases()
    ks = [k for k, _ in cs]
    s = json.loads((RUNS / "scoped" / "summary.json").read_text())
    if s.get("arm") != "scoped" or s.get("pictures") != 626 or s["settings"]["source_sha256"] != sha_file(Path(__file__)):
        raise SystemExit(f"{RUNS / 'scoped' / 'summary.json'}: arm {s.get('arm')}, {s.get('pictures')} pictures, or other code")
    names = ("scoped", "fixed") + tuple(d33.PASTES)
    reads = {}
    for name in names:
        paths = [source_path(name, k, x) for k, x in cs]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} pictures missing, first {missing[:2]}")
        touch, counts = d33.pixel_and_counts(paths)
        reads[name] = {"touch": touch, "counts": counts, "kinds": d33.kinds(counts, ks)}
    table = {}
    for name, r in reads.items():
        table[name] = {"counts_right_learned": r["kinds"].count("right"), "contact_pixel": sum(r["touch"]),
                       "too_few": r["kinds"].count("too few"), "too_many": r["kinds"].count("too many"),
                       "wrong_split": r["kinds"].count("wrong split"),
                       "per_count": {str(k): {"cases": ks.count(k),
                                              "counts_right": sum(x == "right" for x, kk in zip(r["kinds"], ks) if kk == k),
                                              "contact": sum(x for x, kk in zip(r["touch"], ks) if kk == k)} for k in COUNTS}}
    sc, fx = table["scoped"], table["fixed"]
    out = {"design": DESIGN, "cases": len(cs),
           "reads": "contact: paper1_sample.contact (pixel rule, some red pixel within 1 pixel of some blue pixel); counts: the learned "
                    "counter (P1-ai) as paper1_d33_regions.pixel_and_counts reads them; counts right = (red, blue) == (k, k)",
           "sources": {"scoped": str(RUNS / "scoped"), "fixed": str(fixed_dir()), **{p: str(v) for p, v in d33.PASTES.items()}},
           "table": table,
           "reading_1_scoped_against_fixed_626": reading_1(sc["counts_right_learned"], fx["counts_right_learned"],
                                                           sc["contact_pixel"], fx["contact_pixel"]),
           "reading_2_scoped_against_paste_626": {**reading_2(sc["counts_right_learned"], sc["contact_pixel"]),
                                                  "paste_beside": {p: {kk: table[p][kk] for kk in ("counts_right_learned", "contact_pixel")}
                                                                   for p in d33.PASTES}},
           "paired_deciding_nothing": {"contact": paired(reads["fixed"]["touch"], reads["scoped"]["touch"]),
                                       "counts_right": paired([x == "right" for x in reads["fixed"]["kinds"]],
                                                              [x == "right" for x in reads["scoped"]["kinds"]])},
           "network_calls_per_picture": settings()["network_calls_per_picture"],
           "network_calls_per_picture_counted_scoped": s.get("network_calls_per_picture_counted"),
           "prediction_deciding_nothing": PREDICTION,
           "per_case": [{"count": k, "seed": x, **{f"{n}_contact": reads[n]["touch"][i] for n in reads},
                         **{f"{n}_learned": list(reads[n]["counts"][i]) for n in reads}} for i, (k, x) in enumerate(cs)]}
    strip(folder, cs)
    out["strip"] = str(folder / "strip.png")
    write_new(target, out)
    print(json.dumps({kk: out[kk] for kk in ("table", "reading_1_scoped_against_fixed_626", "reading_2_scoped_against_paste_626",
                                             "paired_deciding_nothing", "network_calls_per_picture")}, indent=1), flush=True)


def strip(folder, cs):
    """The first 6 cases of each count, one row each: the masks (M_R red, M_B blue), the weights (W_R red, W_B blue), (a) fixed,
    scoped, and the blue-over-red paste. 4x nearest neighbour."""
    from PIL import Image, ImageDraw
    scale, gap, label = 4, 4, 14
    cell = rule.SIZE * scale
    chosen = [(k, s) for k in COUNTS for s in sorted(x for kk, x in cs if kk == k)[:6]]
    heads = ["masks (M_R, M_B)", "weights (W_R, W_B)", "(a) fixed", "scoped", "paste (blue over red)"]
    W = len(heads) * (cell + gap) + gap
    H = label + len(chosen) * (cell + gap + label) + gap
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for j, h in enumerate(heads):
        d.text((gap + j * (cell + gap), 2), h, fill=(0, 0, 0))

    def two(r, b):
        a = np.zeros((rule.SIZE, rule.SIZE, 3), np.float32)
        a[..., 0], a[..., 2] = r, b
        return Image.fromarray((a.clip(0, 1) * 255).round().astype(np.uint8)).resize((cell, cell), Image.NEAREST)

    for i, (k, s) in enumerate(chosen):
        y = label + i * (cell + gap + label)
        d.text((gap, y), f"count {k}, case seed {s}", fill=(0, 0, 0))
        y += label
        m = scope_masks(k, [s], "cpu")[0].numpy()
        q = d33.start_weights(k, [s], "cpu")[0].float().numpy()
        tiles = [two(m[0], m[1]), two(q[0], q[1])] + [
            Image.open(source_path(n, k, s)).convert("RGB").resize((cell, cell), Image.NEAREST)
            for n in ("fixed", "scoped", "paste_blue_over_red")]
        for j, tile in enumerate(tiles):
            sheet.paste(tile, (gap + j * (cell + gap), y))
    sheet.save(folder / "strip.png")


# ---------------------------------------------------------------------------------------------------------------------------------------
# the blind sheet: items, build, lists, recheck (D33's, with this design's draw, seeds, rows and leak words)


def drawn_cases():
    rng = random.Random(CASE_DRAW_SEED)
    drawn = rng.sample(cases(), BLIND_CASES)
    return {SCOPED_ROW: sorted(drawn[:BLIND_PER_SIDE]), FIXED_ROW: sorted(drawn[BLIND_PER_SIDE:])}


def cmd_items(args):
    import paper1_cy_blind as cy
    folder = resolve(args.run)
    if (folder / "items.json").exists():
        raise SystemExit(f"{folder / 'items.json'} exists; refusing to overwrite")
    auto = json.loads((RUNS / "auto-read" / "auto-read.json").read_text())
    if auto.get("cases") != 626:
        raise SystemExit("the automatic read is not in place")
    draw = drawn_cases()
    items = []
    for row, cl in draw.items():
        for k, s in cl:
            items.append({"row": row, "sets": [row], "seed": s, "count": k, "side": "touching",
                          "path": str(source_path(ROW_ARM[row], k, s)), "arm": ROW_ARM[row]})
    ctl = cy.controls()
    dd = cy.ROOT / "paper1-p1dd-blind-626" / "items.json"
    if sorted(c["path"] for c in ctl) != sorted(it["path"] for it in json.loads(dd.read_text())["items"] if it["row"] == cy.CTL):
        raise SystemExit("the 60 controls differ from P1-dd's")
    items += ctl
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), **{r: sum(it["row"] == r for it in items) for r in ROWS}, cy.CTL: len(ctl),
               "draw": f"random.Random({CASE_DRAW_SEED}).sample(the 626 in count-then-seed order, {BLIND_CASES}); the first "
                       f"{BLIND_PER_SIDE} drawn show the scoped picture, the rest the (a) fixed picture; no case twice",
               "per_count": {r: {k: sum(kk == k for kk, _ in v) for k in COUNTS} for r, v in draw.items()},
               "missing_files": len(missing), "control": {"source": str(cy.F08_TRUTH), "same_as_p1dd": True,
                                                          "touching": sum(c["truth_touching"] for c in ctl)},
               "sources": {"scoped": str(RUNS / "scoped"), "fixed": str(fixed_dir())}}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        raise SystemExit(f"missing, first: {missing[:1]}")


def cmd_build(args):
    import paper1_cy_blind as cy
    import paper1_da_blind as da
    import paper1_sheets as sh
    from PIL import Image
    folder = resolve(args.run)
    sheet, key_path = folder / sh.SHEET_DIR, folder / "key.json"
    if key_path.exists() or (sheet.exists() and any(sheet.iterdir())):
        raise SystemExit(f"{folder} already holds a sheet; never overwrite")
    used = d33.earlier_seeds(folder)
    clash_seeds = {s: used[s] for s in OWN_SEEDS if s in used}
    if clash_seeds:
        raise SystemExit(f"seeds {sorted(clash_seeds)} were used by an earlier sheet: {clash_seeds}")
    items = json.loads((folder / "items.json").read_text())["items"]
    names = [f"{n}.png" for n in sh.neutral_names(len(items), SHUFFLE_SEED)]
    clash = sorted(set(names) & cy.earlier_names(folder))
    if clash:
        raise SystemExit(f"{len(clash)} names repeat an earlier sheet's, first {clash[:3]}")
    order = list(range(len(items)))
    random.Random(SHUFFLE_SEED + 1).shuffle(order)
    sheet.mkdir(parents=True, exist_ok=True)
    key = []
    for name, i in zip(names, order):
        item = items[i]
        pixels = np.asarray(Image.open(item["path"]).convert("RGB"))
        if pixels.shape != (64, 64, 3):
            raise SystemExit(f"{item['path']}: shape {pixels.shape}, expected 64 x 64")
        Image.fromarray(pixels.repeat(da.SCALE, 0).repeat(da.SCALE, 1), "RGB").save(sheet / name)
        key.append({"picture": name, **item})
    key_path.write_text(json.dumps({"rule": "D38: P1-da's brief (P1-cy contact rule and P1-cx count rules); 75 scoped and 75 (a) "
                                            "fixed one-try pictures of 150 distinct cases, and P1-dd's 60 controls", "scale": da.SCALE,
                                    "shuffle_seed": SHUFFLE_SEED, "key": key}, indent=1) + "\n")
    print(json.dumps({"pictures": len(key), "sheet": str(sheet), "key": str(key_path), "size": 64 * da.SCALE,
                      "names_checked_against_earlier_sheets": True, "seeds_1520_to_1524_unused_before": True,
                      "earlier_key_and_lists_files_scanned": len({p for v in used.values() for p in v})}), flush=True)


def leak_patterns(key):
    import paper1_sheets as sh
    pats = sh.leak_patterns(key)
    for s in SOURCE_NAMES + ROWS:
        pats[f"source {s}"] = re.compile(rf"(?<![A-Za-z0-9]){re.escape(s)}(?![A-Za-z0-9])", re.I)
    return pats


def cmd_lists(args):
    import paper1_cy_blind as cy
    import paper1_da_blind as da
    import paper1_sheets as sh
    folder = resolve(args.run)
    sheet, calls = folder / sh.SHEET_DIR, folder / "calls"
    if calls.exists() and any(calls.iterdir()):
        raise SystemExit(f"{calls} is not empty; never overwrite")
    calls.mkdir(exist_ok=True)
    key = json.loads((folder / "key.json").read_text())["key"]
    rng = random.Random(LIST_SEED)
    ctl = sorted(e["picture"] for e in key if e["row"] == cy.CTL)
    main = sorted(e["picture"] for e in key if e["row"] != cy.CTL)
    rng.shuffle(ctl)
    rng.shuffle(main)
    lists = [[] for _ in range(N_LISTS)]
    for j, name in enumerate(ctl + main):
        lists[j % N_LISTS].append(name)
    written = {}
    for n, names in enumerate(lists, 1):
        (calls / f"list-{n:02d}.txt").write_text("\n".join(sorted(names)) + "\n")
        written[f"list-{n:02d}"] = sorted(names)
    orng = random.Random(OVERLAP_SEED)
    om = sorted(orng.sample(sorted(main), math.ceil(len(main) * da.OVERLAP_PERCENT / 100)))
    oc = sorted(orng.sample(sorted(ctl), math.ceil(len(ctl) * da.OVERLAP_PERCENT / 100)))
    hm, hc = -(-len(om) // 2), -(-len(oc) // 2)
    for tag, part in (("o1", om[:hm] + oc[:hc]), ("o2", om[hm:] + oc[hc:])):
        (calls / f"list-{tag}.txt").write_text("\n".join(sorted(part)) + "\n")
        written[f"list-{tag}"] = sorted(part)
    (calls / "reviewer-brief.md").write_text(da.BRIEF.format(folder=folder, root=ROOT))
    sets = {}
    for e in key:
        sets.setdefault(e["row"], []).append({"picture": e["picture"], "seed": e["seed"], "count": e["count"],
                                              **({"truth_touching": e["truth_touching"]} if e["row"] == cy.CTL else {})})
    for v in sets.values():
        v.sort(key=lambda r: (r["count"], r["seed"]))
    (folder / "sets.json").write_text(json.dumps(sets, indent=1) + "\n")
    pats = leak_patterns(key)
    sheet_hits, calls_hits = cy.leak_hits(folder, sh.SHEET_DIR, pats), cy.leak_hits(folder, "calls", pats)
    on_sheet = sorted(p.name for p in sheet.iterdir())
    listed = sorted(x for n, v in written.items() if not n.startswith("list-o") for x in v)
    row_of = {e["picture"]: e["row"] for e in key}
    csv_in_calls = sorted(p.name for p in calls.rglob("*.csv"))
    out = {"lists": {n: {"pictures": len(v), "controls": sum(row_of[x] == cy.CTL for x in v),
                         **{r: sum(row_of[x] == r for x in v) for r in ROWS}} for n, v in written.items()},
           "assignment": written, "pictures_on_sheet": len(on_sheet), "pictures_listed": len(listed),
           "every_picture_once": listed == on_sheet, "sheet_holds_only_png": all(n.endswith(".png") for n in on_sheet),
           "overlap": len(om) + len(oc), "overlap_controls": len(oc), "rows": {k: len(v) for k, v in sets.items()},
           "seeds": {"shuffle": SHUFFLE_SEED, "name_assignment": SHUFFLE_SEED + 1, "overlap": OVERLAP_SEED, "case_draw": CASE_DRAW_SEED,
                     "control": f"{cy.CONTROL_SEED} (P1-cy's draw, reused)", "list": LIST_SEED},
           "leak_patterns": len(pats), "sheet_leak_hit_count": len(sheet_hits), "calls_leak_hit_count": len(calls_hits),
           "sheet_leak_hits": sheet_hits[:20], "calls_leak_hits": calls_hits[:20], "csv_in_calls": csv_in_calls}
    (folder / "lists.json").write_text(json.dumps(out, indent=1) + "\n")
    (folder / "check.json").write_text(json.dumps({k: out[k] for k in ("leak_patterns", "sheet_leak_hit_count", "calls_leak_hit_count",
                                                                       "sheet_leak_hits", "calls_leak_hits", "csv_in_calls")},
                                                  indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "assignment"}), flush=True)
    bad = sheet_hits or calls_hits or csv_in_calls or not out["every_picture_once"] or not out["sheet_holds_only_png"]
    raise SystemExit(1 if bad else 0)


def cmd_recheck(args):
    import paper1_cy_blind as cy
    import paper1_da_blind as da
    import paper1_sheets as sh
    folder = resolve(args.run)
    out_path = folder / "check-recheck.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    key = json.loads((folder / "key.json").read_text())["key"]
    assignment = json.loads((folder / "lists.json").read_text())["assignment"]
    pats = leak_patterns(key)
    sheet_hits, calls_hits = cy.leak_hits(folder, sh.SHEET_DIR, pats), cy.leak_hits(folder, "calls", pats)
    on_sheet = sorted(p.name for p in (folder / sh.SHEET_DIR).iterdir())
    listed = sorted(x for n, v in assignment.items() if not n.startswith("list-o") for x in v)
    on_disk = {n: sorted((folder / "calls" / f"{n}.txt").read_text().split()) for n in assignment}
    csv_in_calls = sorted(p.name for p in (folder / "calls").rglob("*.csv"))
    out = {"leak_patterns": len(pats), "source_names": list(SOURCE_NAMES + ROWS), "sheet_leak_hit_count": len(sheet_hits),
           "calls_leak_hit_count": len(calls_hits), "sheet_leak_hits": sheet_hits[:20], "calls_leak_hits": calls_hits[:20],
           "csv_in_calls": csv_in_calls, "pictures_on_sheet": len(on_sheet), "every_picture_once": listed == on_sheet,
           "list_files_match_lists_json": all(on_disk[n] == sorted(v) for n, v in assignment.items()),
           "brief_is_p1da_brief": (folder / "calls" / "reviewer-brief.md").read_text() == da.BRIEF.format(folder=folder, root=ROOT)}
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "source_names"}), flush=True)
    bad = (sheet_hits or calls_hits or csv_in_calls or not out["every_picture_once"] or not out["list_files_match_lists_json"]
           or not out["brief_is_p1da_brief"])
    raise SystemExit(1 if bad else 0)


# ---------------------------------------------------------------------------------------------------------------------------------------
# read (the blind 150, after every reviewer has written its calls)


def cmd_read(args):
    import csv
    import exp_f_blind as eb
    import paper1_cx_blind as cx
    import paper1_cy_blind as cy
    import paper1_da_blind as da
    import paper1_sheets as sh
    folder = resolve(args.run)
    out_path = folder / "blind-read.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    fields = da.NUMBERS + da.YESNO
    key = json.loads((folder / "key.json").read_text())["key"]
    assignment = json.loads((folder / "lists.json").read_text())["assignment"]
    by_list, problems = {}, []
    for name, pictures in assignment.items():
        path = folder / "calls" / f"calls-{name}.csv"
        if not path.is_file():
            problems.append(f"{path.name} missing")
            continue
        with open(path, newline="") as f:
            rows = [{"picture": (r.get("picture") or "").strip(), **{k: sh.normalise(r.get(k)) for k in fields}}
                    for r in csv.DictReader(f)]
        got = [r["picture"] for r in rows]
        if sorted(got) != sorted(pictures) or len(set(got)) != len(got):
            problems.append(f"{path.name}: pictures differ from {name}.txt")
        bad = [r["picture"] for r in rows if not (all(r[k] in ("yes", "no") for k in da.YESNO)
                                                   and all(re.fullmatch(r"\d+", r[k] or "") for k in da.NUMBERS))]
        if bad:
            problems.append(f"{path.name}: {len(bad)} malformed calls, first {bad[:3]}")
        by_list[name] = {r["picture"]: r for r in rows if r["picture"] in set(pictures)}
    if problems:
        raise SystemExit("cannot read: " + "; ".join(problems))
    calls = {p: c for n, v in by_list.items() if not n.startswith("list-o") for p, c in v.items()}
    second = {p: c for n, v in by_list.items() if n.startswith("list-o") for p, c in v.items()}
    missing = [e["picture"] for e in key if e["picture"] not in calls]
    if missing:
        raise SystemExit(f"{len(missing)} pictures without a call, first {missing[:3]}")
    yes = lambda c, f: c[f] == "yes"  # noqa: E731
    out = {"sheet": str(folder), "design": DESIGN,
           "call_rule": "list reviewer's call; contact = touching yes; counts right = (red_count, blue_count) == (k, k); overlap calls "
                        "for agreement and their lists' control accuracy only",
           "rows": {}}
    for row in ROWS:
        es = sorted((e for e in key if e["row"] == row), key=lambda e: (e["count"], e["seed"]))
        c = [calls[e["picture"]] for e in es]
        blind = np.array([yes(x, "touching") for x in c], bool)
        pix, learned = d33.pixel_and_counts([e["path"] for e in es])
        pix = np.array(pix, bool)
        kd = [cx.kind(x, e["count"], eb.to_int) for x, e in zip(c, es)]
        lk = d33.kinds(learned, [e["count"] for e in es])
        out["rows"][row] = {"arm": ROW_ARM[row], "pictures": len(es), "blind_contact": int(blind.sum()),
                            "blind_counts_right": kd.count("right"), "too_many": kd.count("too many"), "too_few": kd.count("too few"),
                            "wrong_split": kd.count("wrong split"), "blended": sum(yes(x, "blended") for x in c),
                            "pixel_contact_same_pictures": int(pix.sum()), "learned_counts_right_same_pictures": lk.count("right"),
                            "pixel_yes_blind_yes": int((pix & blind).sum()), "pixel_yes_blind_no": int((pix & ~blind).sum()),
                            "pixel_no_blind_yes": int((~pix & blind).sum()), "pixel_no_blind_no": int((~pix & ~blind).sum()),
                            "pictures_by_count": [sum(e["count"] == k for e in es) for k in COUNTS],
                            "blind_contact_by_count": [int(sum(b for b, e in zip(blind, es) if e["count"] == k)) for k in COUNTS],
                            "blind_counts_right_by_count": [sum(x == "right" for x, e in zip(kd, es) if e["count"] == k) for k in COUNTS]}
    rs, rf = out["rows"][SCOPED_ROW], out["rows"][FIXED_ROW]
    out["reading_1_150"] = {**reading_1(rs["blind_counts_right"], rf["blind_counts_right"], rs["blind_contact"], rf["blind_contact"]),
                            "note": f"{BLIND_PER_SIDE} different cases per side, so these differences carry case-to-case spread the "
                                    f"paired 626 read does not"}
    out["reading_2_note"] = ("the raised line is counted in pictures of 626 and is read on the automatic 626; the blind scoped row "
                             "is reported above out of 75")
    ap = RUNS / "auto-read" / "auto-read.json"
    if ap.is_file():
        a = json.loads(ap.read_text())
        out["automatic_626"] = {"table": {n: {kk: v[kk] for kk in ("counts_right_learned", "contact_pixel")} for n, v in a["table"].items()},
                                "reading_1": a["reading_1_scoped_against_fixed_626"],
                                "reading_2": a["reading_2_scoped_against_paste_626"], "source": str(ap)}
    ctl = [e for e in key if e["row"] == cy.CTL]
    right = lambda e, c: yes(c, "touching") == e["truth_touching"]  # noqa: E731
    hits = sum(right(e, calls[e["picture"]]) for e in ctl)
    ctl_by_pic = {e["picture"]: e for e in ctl}
    per_list = {}
    for name, pictures in assignment.items():
        here = [ctl_by_pic[p] for p in pictures if p in ctl_by_pic]
        h = sum(right(e, by_list[name][e["picture"]]) for e in here)
        acc = h / len(here) if here else None
        per_list[name] = {"controls": len(here), "right": h, "accuracy": None if acc is None else round(acc, 4),
                          "flagged_below_0_85": acc is not None and acc < da.CONTROL_FLAG}
    out["control"] = {"pictures": len(ctl), "right": hits, "accuracy": round(hits / len(ctl), 4), "interval_exact": cy.interval(hits, len(ctl)),
                      "touching_truth": {"n": sum(e["truth_touching"] for e in ctl),
                                         "called_touching": sum(right(e, calls[e["picture"]]) for e in ctl if e["truth_touching"])},
                      "apart_truth": {"n": sum(not e["truth_touching"] for e in ctl),
                                      "called_apart": sum(right(e, calls[e["picture"]]) for e in ctl if not e["truth_touching"])},
                      "per_list": per_list, "flagged_lists": [n for n, v in per_list.items() if v["flagged_below_0_85"]]}
    both = sorted(p for p in second if p in calls)
    row_of = {e["picture"]: e["row"] for e in key}
    out["overlap_agreement"] = {"pictures": len(both), "same_touching": sum(calls[p]["touching"] == second[p]["touching"] for p in both),
                                "per_row": {r: {"pictures": sum(row_of[p] == r for p in both),
                                                "same_touching": sum(row_of[p] == r and calls[p]["touching"] == second[p]["touching"]
                                                                     for p in both)} for r in ROWS + (cy.CTL,)}}
    out["prediction_deciding_nothing"] = PREDICTION
    write_new(out_path, out)
    print(json.dumps({k: out[k] for k in ("rows", "reading_1_150", "overlap_agreement")}, indent=1), flush=True)
    print(json.dumps({k: out["control"][k] for k in ("right", "accuracy", "interval_exact", "flagged_lists")}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# selftest (CPU, stand-in networks): the masks, and zero masks giving D33 (a)'s arithmetic exactly


def cmd_selftest(args):
    import torch
    torch.manual_seed(0)
    seeds = [20000, 20001]
    m = scope_masks(2, seeds, "cpu").double()
    c = rule.centres(2, seeds[0])
    r0, c0 = c["blue"][0]
    checks = {"masks_in_0_1": bool(((m >= 0) & (m <= 1)).all()),
              "blue_mask_one_at_centre": float(m[0, 1, int(round(r0)), int(round(c0))]) == 1.0,
              }
    rows, cols = torch.meshgrid(torch.arange(64, dtype=torch.float64), torch.arange(64, dtype=torch.float64), indexing="ij")
    db = torch.stack([torch.sqrt((rows - r) ** 2 + (cols - cc) ** 2) for r, cc in c["blue"]]).min(0).values
    disk = torch.where(db <= rule.R_BLUE, torch.ones_like(db), torch.exp(-(db - rule.R_BLUE) ** 2 / 2))
    checks["blue_mask_at_least_the_undilated_disk"] = bool((m[0, 1] >= disk - 1e-6).all())
    checks["blue_mask_one_out_to_radius_plus_3"] = bool((m[0, 1][db <= rule.R_BLUE + DILATE] == 1).all())
    # pixels about one pixel beyond the dilated edge of the first blue disk: exp(-(d - R_BLUE - 3)^2 / 2), near exp(-1/2)
    d = torch.sqrt((rows - r0) ** 2 + (cols - c0) ** 2)
    others = torch.stack([torch.sqrt((rows - r) ** 2 + (cols - cc) ** 2) for r, cc in c["blue"][1:]]).min(0).values
    ring = (d - (rule.R_BLUE + DILATE) - 1).abs() < 0.05
    ring &= others > d + 1
    if ring.any():
        got = m[0, 1][ring]
        want = torch.exp(-(d[ring].double() - rule.R_BLUE - DILATE) ** 2 / 2)
        checks["blue_mask_edge_gaussian"] = bool((got - want).abs().max() < 1e-6)

    # stand-in networks: fixed random 1x1 convolutions with a label and sigma dependence, deterministic
    conv = [torch.nn.Conv2d(3, 3, 3, padding=1) for _ in range(3)]

    def net(i):
        def f(x, s, labels):
            y = conv[i](x) * (1 + 0.1 * (labels.argmax(1).view(-1, 1, 1, 1).float() if labels is not None else 0))
            return (y / (1 + s.view(-1, 1, 1, 1))).half()
        return f
    nets = [net(0), net(1), net(2)]
    labels = torch.nn.functional.one_hot(torch.full((2,), 1), 3).float()
    q0 = d33.start_weights(2, seeds, "cpu")
    with torch.no_grad():
        x = torch.randn(2, 3, 64, 64) * 10
        s = torch.tensor(5.0)
        a = d33.weighted_denoiser(nets, labels, d33.Weights(q0, "fixed"))(x, s, 0)
        calls = Calls()
        b = scoped_denoiser(nets, labels, d33.Weights(q0, "fixed"), torch.zeros(2, 2, 64, 64), calls)(x, s, 0)
        cc = scoped_denoiser(nets, labels, d33.Weights(q0, "fixed"), scope_masks(2, seeds, "cpu"))(x, s, 0)
    checks["zero_masks_equal_d33_fixed_exactly"] = bool(torch.equal(a, b))
    checks["five_calls_an_evaluation"] = calls.n == CALLS_PER_EVALUATION
    checks["real_masks_change_the_output"] = not bool(torch.equal(a, cc))
    print(json.dumps({"checks": checks}), flush=True)
    raise SystemExit(0 if all(checks.values()) else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--run", required=True)
    p.add_argument("--arm", required=True, choices=("scoped", "fixed"))
    p.add_argument("--counts", default="1,2,3")
    p.add_argument("--batch", type=int, default=BATCH)
    for stage in ("identity", "auto", "items", "build", "lists", "recheck", "read", "selftest"):
        sub.add_parser(stage).add_argument("--run", required=stage != "selftest")
    args = ap.parse_args(argv)
    {"identity": cmd_identity, "sample": cmd_sample, "auto": cmd_auto, "items": cmd_items, "build": cmd_build, "lists": cmd_lists,
     "recheck": cmd_recheck, "read": cmd_read, "selftest": cmd_selftest}[args.stage](args)


if __name__ == "__main__":
    main()
