#!/usr/bin/env python3
"""Paper 1, D42: where the count label acts in an expert's output (condition sensitivity). The design and its lines are in
artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D42: where the count label acts in an expert's output
(condition sensitivity)', in the '2026-12-07 09:10 UTC' section. Nothing here changes the design; every choice it leaves open is fixed
below, before any number.

The inputs are exactly D37's (d37_colour_counts.py, commits d1bc95bf and 200cd19d): its 200 scenes in four colour versions
(paper1-d37-renders: r3b0, r2b1, r1b2, r0b3, geometry identical across versions), its 64-pixel masks (one per object, cover >= 0.5,
from the r3b0 file, identical across versions), and its noisy pictures. Those follow D32's scheme (paper1_d32_lift, commit 74d335c9):
D32's sealed experts, D32's NOISE_LEVELS (8, geometric 0.2 to 5) and DRAWS = 4 unit Gaussian draws per level, here from D37's CPU
torch.Generator seeded 37,000,000 + scene number, shared by the scene's four versions, both experts and both labels. Using D37's seeds
rather than D32's own makes every noisy picture here one D37 already read, so the identity below can check this pipeline against
D37's saved numbers.

Why not reuse D37's reads/errors.npz: it holds mean((D - x0) ** 2), the clean guess's error against the picture, per region. The
quantity here is D(x, sigma, 3) - D(x, sigma, 1), which needs the two clean guesses themselves; it cannot be recovered from their
errors, so it is recomputed.

The quantity. For expert c (red or blue) and one noisy picture x at noise sigma: delta = D_c(x, sigma, 3) - D_c(x, sigma, 1), in the
network's pixel scale (pixel / 127.5 - 1, so -1 to 1). Squared, averaged over the 3 colour channels, gives one change map (64 x 64);
averaged over the pixels of a region gives that region's per-pixel change. Regions, from D37's region_masks (imported unchanged):
red = union of the red objects' masks in that version, blue = union of the blue objects' masks, floor = pixels no object covers at all.
Per scene and version, the region values are averaged over READ_LEVELS and the 4 draws.

Batch shape, fixed: every network call is one scene's 4 versions x 8 levels x 4 draws = 128 pictures, one expert, one label (D37's
call shape; D37 found that the fp16 network's output moves slightly with batch shape, so all calls here share this one).

The lines, fixed here before any number (the design's):
  For each expert, on the mixed versions MIXED_VERSIONS = r2b1 and r1b2 (both colours present), pooled over the 200 scenes and both
  versions with equal weight: ratio = mean other-colour per-pixel change / mean own-colour per-pixel change.
    global                    ratio >= GLOBAL_MIN = 0.5
    local to its own objects  ratio <= LOCAL_MAX = 0.2
    inconclusive              between
  Read per expert (red, blue). The levels: READ_LEVELS, D32's levels from 0.5 to 2.0: 0.5017, 0.7946, 1.2585, 1.9932.
  Reported with it, deciding nothing: the reference version where every object is the expert's own (r3b0 for red, r0b3 for blue), its
  own-colour change and floor change; the floor ratio (floor / own) on the mixed versions; each mixed version alone; each level alone;
  every level outside the read range; the median of per-scene ratios; root-mean-square changes in grey levels (sqrt(change) x 127.5).

Identity (decides whether the pipeline reproduces D37, not the read): mean((D - x0) ** 2) per version, level and draw, for labels 1 and
3 and both experts, against D37's errors.npz, within IDENTITY_REL_TOL = 1e-4 relative (D37's identity-diag.json found 3.4e-7 between
two runs of this same call shape; fp16 inside the network).

Floor of numerical noise (deciding nothing): on the first JITTER_SCENES scenes, label 1, each version called alone (32 pictures per
call, D32's shape) against the 128-picture call; the same per-region squared difference, so the label change can be set beside the
change a batch shape alone makes.

  python d42_label_sensitivity.py reads --run paper1-d42-label --renders paper1-d37-renders --d37 paper1-d37-reads    (GPU)
  python d42_label_sensitivity.py sheet --run paper1-d42-label --renders paper1-d37-renders
Outputs go to /datasets/mmolefe/poe_repair_min/paper1/<run>/; no existing file is overwritten.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "method_search"))

import d37_colour_counts as d37  # noqa: E402

ROOT = d37.ROOT
# ---- fixed before any number ----------------------------------------------------------------------------------------------------
LABELS = (1, 3)
READ_RANGE = (0.5, 2.0)
READ_LEVELS = (0.5017, 0.7946, 1.2585, 1.9932)        # D32's NOISE_LEVELS inside READ_RANGE, rounded to 4 places
MIXED_VERSIONS = ("r2b1", "r1b2")
REFERENCE = {"red": "r3b0", "blue": "r0b3"}
GLOBAL_MIN = 0.5
LOCAL_MAX = 0.2
IDENTITY_REL_TOL = 1e-4
JITTER_SCENES = 10
SHEET_SCENES = d37.SHEET_SCENES                        # (0, 1, 100, 101): two r2b1-saved scenes, two r1b2-saved scenes
# -----------------------------------------------------------------------------------------------------------------------------------
VERSIONS = d37.VERSIONS
COLOURS = d37.COLOURS
REGIONS = d37.REGIONS
assert not any(90_000 <= d37.DRAW_SEED_BASE + s <= 91_999 for s in range(200))


def line_of(ratio):
    return "global" if ratio >= GLOBAL_MIN else "local to its own objects" if ratio <= LOCAL_MAX else "inconclusive"


def grey(v):
    """Root-mean-square change in grey levels (0-255 scale) from a mean squared change on the network's -1 to 1 scale."""
    return round(float(np.sqrt(v) * 127.5), 3)


def cmd_reads(args):
    import torch
    import paper1_sample as ps
    import paper1_d32_lift as d32
    from clevr_data import to_64
    begin = time.time()
    d = d37.out_dir(args.run, ["changes.npz", "read.json"])
    items = d37.load_items(args.renders)
    n = len(items)
    if n != 2 * d37.PER_SOURCE:
        raise SystemExit(f"{n} scenes, expected {2 * d37.PER_SOURCE}")
    levels = np.array(d32.NOISE_LEVELS)
    rl = np.where((levels >= READ_RANGE[0]) & (levels <= READ_RANGE[1]))[0]
    if tuple(round(float(levels[i]), 4) for i in rl) != READ_LEVELS:
        raise SystemExit(f"read levels {levels[rl]} differ from READ_LEVELS {READ_LEVELS}")
    saved = np.load(ROOT / args.d37 / "errors.npz")
    if list(saved["stems"]) != [it["stem"] for it in items] or list(saved["versions"]) != [v for v, _ in VERSIONS]:
        raise SystemExit("D37's errors.npz does not list these scenes and versions in this order")
    d37_err = saved["denoiser_sq_error"]                                        # (n, 4, 2, 3 labels, 8, 4)
    qi = [list(d32.COUNTS).index(k) for k in LABELS]
    experts = d32.sealed_experts()
    ps.use_edm2(args.edm2)
    nets, enc = {}, None
    for c in COLOURS:
        nets[c], enc = ps.load_net(experts[c]["path"])
    nv, nl, nd = len(VERSIONS), len(levels), d32.DRAWS
    reg = np.full((n, nv, 2, nl, nd, len(REGIONS)), np.nan, np.float32)        # per-pixel squared label change inside each region
    maps = np.zeros((n, nv, 2, 64, 64), np.float32)                             # change map, mean over READ_LEVELS and draws
    region_px = np.zeros((n, nv, len(REGIONS)), np.int32)
    ident = np.zeros((n, nv, 2, len(LABELS), nl, nd), np.float64)
    jit = np.full((JITTER_SCENES, nv, 2, nl, nd, len(REGIONS)), np.nan, np.float32)
    sig = torch.tensor(levels, device=ps.DEV, dtype=torch.float32)
    for s, it in enumerate(items):
        pics = np.stack([np.round(to_64(d37.vpath(args.renders, it["stem"], v, "images")) * 255).astype(np.uint8) for v, _ in VERSIONS])
        u8 = torch.from_numpy(pics).permute(0, 3, 1, 2)
        x0 = enc.encode_latents(u8)
        if not torch.equal(enc.decode(x0), u8):
            raise SystemExit(f"{it['stem']}: encoder round trip fails")
        x0 = x0.to(ps.DEV)
        m64 = np.load(d37.vpath(args.renders, it["stem"], "r3b0", "masks"))["masks"]
        objm, floor = d37.region_masks(m64)
        regs = []
        for vi, (v, n_red) in enumerate(VERSIONS):
            red = objm[:n_red].any(0) if n_red else np.zeros((64, 64), bool)
            blue = objm[n_red:].any(0) if n_red < 3 else np.zeros((64, 64), bool)
            r = np.stack([objm[0], objm[1], objm[2], red, blue, floor])
            region_px[s, vi] = r.reshape(len(REGIONS), -1).sum(1)
            regs.append(r)
        regs_t = torch.from_numpy(np.stack(regs)).to(ps.DEV).float()            # (4, 6, 64, 64)
        den = regs_t.sum((2, 3))[:, None, None, :]
        g = torch.Generator(device="cpu").manual_seed(d37.DRAW_SEED_BASE + s)
        eps = torch.randn((nl, nd, 3, 64, 64), generator=g, dtype=torch.float32).to(ps.DEV)
        x = x0[:, None, None] + sig[None, :, None, None, None, None] * eps[None]   # (4, 8, 4, 3, 64, 64)
        xb = x.reshape(-1, 3, 64, 64)                                              # 128 pictures: D37's call shape
        sv = sig[None, :, None].expand(nv, nl, nd).reshape(-1)
        x0e = x0[:, None, None].expand_as(x).reshape(-1, 3, 64, 64)
        for c, colour in enumerate(COLOURS):
            out = {}
            for j, k in enumerate(LABELS):
                with torch.no_grad():
                    out[k] = nets[colour](xb, sv, ps.one_hot(k, len(sv))).float()
                e = ((out[k] - x0e) ** 2).mean(1).reshape(nv, nl, nd, 64, 64).mean((3, 4)).cpu().numpy()   # as D37 computed it
                ident[s, :, c, j] = np.abs(e.astype(np.float64) - d37_err[s, :, c, qi[j]]) / np.abs(d37_err[s, :, c, qi[j]].astype(np.float64))
            ch = ((out[LABELS[1]] - out[LABELS[0]]) ** 2).mean(1).reshape(nv, nl, nd, 64, 64)
            num = torch.einsum("vldhw,vrhw->vldr", ch, regs_t)
            reg[s, :, c] = torch.where(den > 0, num / den.clamp(min=1), torch.full_like(num, float("nan"))).cpu().numpy()
            maps[s, :, c] = ch[:, torch.as_tensor(rl, device=ch.device)].mean((1, 2)).cpu().numpy()
            if s < JITTER_SCENES:
                for vi in range(nv):
                    a = slice(vi * nl * nd, (vi + 1) * nl * nd)                    # one version alone, 32 pictures
                    with torch.no_grad():
                        lone = nets[colour](xb[a], sv[a], ps.one_hot(LABELS[0], nl * nd)).float()
                    jc = ((lone - out[LABELS[0]][a]) ** 2).mean(1).reshape(nl, nd, 64, 64)
                    jn = torch.einsum("ldhw,rhw->ldr", jc, regs_t[vi])
                    jd = regs_t[vi].sum((1, 2))[None, None, :]
                    jit[s, vi, c] = torch.where(jd > 0, jn / jd.clamp(min=1), torch.full_like(jn, float("nan"))).cpu().numpy()
        if s % 20 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] scene {s + 1}/{n}, {time.time() - begin:.0f} s, identity max rel {ident[:s + 1].max():.2e}",
                  flush=True)
    np.savez_compressed(d / "changes.npz", region_sq_change=reg, change_maps_read_levels=maps, region_pixels=region_px,
                        identity_rel_diff=ident.astype(np.float32), batch_shape_sq_change=jit,
                        regions=np.array(REGIONS), versions=np.array([v for v, _ in VERSIONS]), colours=np.array(COLOURS),
                        labels=np.array(LABELS), noise_levels=levels, read_level_index=rl,
                        stems=np.array([it["stem"] for it in items]))
    vidx = {v: i for i, (v, _) in enumerate(VERSIONS)}
    per = np.nanmean(reg[:, :, :, rl], (3, 4))                                  # (n, 4 versions, 2 experts, 6 regions)
    res = {"design": "review-experiment-designs.md, 'D42: where the count label acts in an expert's output (condition sensitivity)'",
           "experts": experts, "renders": str(ROOT / args.renders), "scenes": n, "images": n * nv,
           "network_calls": int(n * nv * 2 * len(LABELS) * nl * nd), "call_shape": f"{nv * nl * nd} pictures per call",
           "noise_levels_computed": [round(float(v), 4) for v in levels], "read_levels": list(READ_LEVELS), "draws_per_level": nd,
           "draws": f"D37's: CPU torch.Generator seeded {d37.DRAW_SEED_BASE} + scene number; shared by versions, experts and labels",
           "quantity": "per-pixel (D(x, sigma, 3) - D(x, sigma, 1))^2, mean over 3 channels, on the -1 to 1 pixel scale; mean inside "
                       "each region, then over read levels and draws per scene and version",
           "regions": "red / blue: union of that colour's object masks (64-pixel, cover >= 0.5, D37's); floor: pixels no object covers",
           "identity": {"what": "mean((D - x0)^2) per version, level, draw, both experts, labels 1 and 3, against D37's errors.npz",
                        "max_relative_difference": float(ident.max()), "tolerance": IDENTITY_REL_TOL,
                        "within_tolerance": bool(ident.max() <= IDENTITY_REL_TOL), "bitwise_equal_share": float((ident == 0).mean())}}
    lines = {}
    for c, colour in enumerate(COLOURS):
        own, other, fl = REGIONS.index(colour), REGIONS.index(COLOURS[1 - c]), REGIONS.index("floor")
        mv = [vidx[v] for v in MIXED_VERSIONS]
        mix = per[:, mv, c].reshape(-1, len(REGIONS))                           # (2n, 6): scene-version rows
        e_own, e_oth, e_fl = (float(np.nanmean(mix[:, r])) for r in (own, other, fl))
        ratio = e_oth / e_own
        ref = per[:, vidx[REFERENCE[colour]], c]
        by_version = {}
        for v in MIXED_VERSIONS:
            p = per[:, vidx[v], c]
            by_version[v] = {"own": float(np.nanmean(p[:, own])), "other": float(np.nanmean(p[:, other])),
                             "floor": float(np.nanmean(p[:, fl])),
                             "other_over_own": round(float(np.nanmean(p[:, other]) / np.nanmean(p[:, own])), 4),
                             "floor_over_own": round(float(np.nanmean(p[:, fl]) / np.nanmean(p[:, own])), 4)}
        by_level = {}
        for i in range(nl):
            pl = np.nanmean(reg[:, mv, c, i], 2).reshape(-1, len(REGIONS))
            by_level[f"{levels[i]:.4f}"] = {"own": float(np.nanmean(pl[:, own])), "other": float(np.nanmean(pl[:, other])),
                                            "floor": float(np.nanmean(pl[:, fl])),
                                            "other_over_own": round(float(np.nanmean(pl[:, other]) / np.nanmean(pl[:, own])), 4),
                                            "in_read_range": bool(i in rl)}
        lines[colour] = {
            "mixed_versions": list(MIXED_VERSIONS), "scene_version_rows": int(len(mix)),
            "rows_with_empty_own_or_other_region": int(np.isnan(mix[:, [own, other]]).any(1).sum()),
            "own_per_pixel_change": e_own, "other_per_pixel_change": e_oth, "floor_per_pixel_change": e_fl,
            "own_rms_grey_levels": grey(e_own), "other_rms_grey_levels": grey(e_oth), "floor_rms_grey_levels": grey(e_fl),
            "other_over_own": round(ratio, 4), "line": line_of(ratio),
            "deciding_nothing": {
                "floor_over_own": round(e_fl / e_own, 4),
                "median_per_row_other_over_own": round(float(np.nanmedian(mix[:, other] / mix[:, own])), 4),
                "reference": {"version": REFERENCE[colour], "own_per_pixel_change": float(np.nanmean(ref[:, own])),
                              "own_rms_grey_levels": grey(float(np.nanmean(ref[:, own]))),
                              "floor_per_pixel_change": float(np.nanmean(ref[:, fl])),
                              "floor_over_own": round(float(np.nanmean(ref[:, fl]) / np.nanmean(ref[:, own])), 4),
                              "mixed_own_over_reference_own": round(e_own / float(np.nanmean(ref[:, own])), 4)},
                "by_mixed_version": by_version, "by_level": by_level,
                "batch_shape_floor": {"what": f"first {JITTER_SCENES} scenes, label 1, mixed versions: each version called alone "
                                              "(32 pictures) against the 128-picture call, same per-pixel squared difference, read levels",
                                      "own": float(np.nanmean(jit[:, mv, c][:, :, rl][..., own])),
                                      "other": float(np.nanmean(jit[:, mv, c][:, :, rl][..., other])),
                                      "label_change_own_same_scenes": float(np.nanmean(reg[:JITTER_SCENES, mv, c][:, :, rl][..., own]))}}}
    res["lines"] = {"global": f"other / own >= {GLOBAL_MIN}", "local to its own objects": f"other / own <= {LOCAL_MAX}",
                    "inconclusive": "between", "read_on": f"mixed versions {MIXED_VERSIONS}, 200 scenes each, pooled with equal weight"}
    res["read"] = lines
    res["seconds"] = round(time.time() - begin, 1)
    res["device"] = ps.device_name()
    (d / "read.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "experts"}, indent=1), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
def outline(img, mask, colour, scale):
    """Draw the edge of a 64-pixel mask, upscaled by `scale`, onto img in place."""
    m = np.kron(mask.astype(np.uint8), np.ones((scale, scale), np.uint8)).astype(bool)
    inner = m.copy()
    inner[1:, :] &= m[:-1, :]; inner[:-1, :] &= m[1:, :]; inner[:, 1:] &= m[:, :-1]; inner[:, :-1] &= m[:, 1:]
    img[m & ~inner] = colour


def cmd_sheet(args):
    from PIL import Image, ImageDraw
    from clevr_data import to_64
    d = d37.out_dir(args.run, ["sheet.png", "read.md"])
    items = d37.load_items(args.renders)
    z = np.load(d / "changes.npz")
    maps = z["change_maps_read_levels"]
    rd = json.loads((d / "read.json").read_text())
    S = 4                                                       # 64 -> 256 pixels per panel
    P, pad, top, side = 64 * S, 8, 44, 190
    vidx = {v: i for i, (v, _) in enumerate(VERSIONS)}
    sheet = Image.new("RGB", (4 * (P + pad) + pad + side, len(SHEET_SCENES) * (P + top) + 70), "white")
    dr = ImageDraw.Draw(sheet)
    dr.text((pad, 8), "D42: one scene per row, its saved colours. Panels: the 64-pixel picture; the regions read (red objects, blue objects, "
                      "floor = no object; grey = partly covered, not read);\nthe red expert's and the blue expert's change map, "
                      "(D(x, s, 3) - D(x, s, 1))^2 mean over channels, noise 0.5 to 2.0 and 4 draws. Both maps in a row share one "
                      "scale (black 0, white = the 99th percentile\nof the two maps, printed, brighter clipped), linear. Outlines: orange = red object, cyan = blue object.", fill="black")
    for row, s in enumerate(SHEET_SCENES):
        it = items[s]
        v = it["saved_version"]
        vi, n_red = vidx[v], dict(VERSIONS)[v]
        y = 70 + row * (P + top)
        m64 = np.load(d37.vpath(args.renders, it["stem"], "r3b0", "masks"))["masks"]
        objm, floor = d37.region_masks(m64)
        red = objm[:n_red].any(0)
        blue = objm[n_red:].any(0)
        pic = np.round(to_64(d37.vpath(args.renders, it["stem"], v, "images")) * 255).astype(np.uint8)
        panels = [np.kron(pic, np.ones((S, S, 1), np.uint8))]
        regmap = np.full((64, 64, 3), 150, np.uint8)
        regmap[floor] = (40, 40, 40); regmap[red] = (220, 40, 40); regmap[blue] = (40, 90, 230)
        panels.append(np.kron(regmap, np.ones((S, S, 1), np.uint8)))
        mr, mb = maps[s, vi, 0], maps[s, vi, 1]
        scale = float(np.percentile(np.stack([mr, mb]), 99))        # white: the 99th percentile of the row's two maps, clipped above
        for m in (mr, mb):
            g = np.clip(m / scale, 0, 1)
            panels.append(np.kron(np.stack([np.round(g * 255).astype(np.uint8)] * 3, -1), np.ones((S, S, 1), np.uint8)))
        for p in (panels[0], panels[2], panels[3]):
            for i in range(3):
                outline(p, objm[i], (255, 150, 0) if i < n_red else (0, 230, 255), S)
        titles = [f"{it['stem']} ({v}: {n_red} red, {3 - n_red} blue)", "regions read",
                  f"red expert, label 3 vs 1", f"blue expert, label 3 vs 1"]
        for col, (p, t) in enumerate(zip(panels, titles)):
            x = pad + col * (P + pad)
            sheet.paste(Image.fromarray(p), (x, y + top))
            dr.text((x, y + 24), t, fill="black")
        own = lambda c, r: z["region_sq_change"][s, vi, c][z["read_level_index"]][..., REGIONS.index(r)].mean()
        dr.text((4 * (P + pad) + pad, y + top + 4),
                f"white (99th pct): {scale:.2e}\n\nper-pixel change, mean\nred expert:\n red {own(0, 'red'):.2e}\n blue {own(0, 'blue'):.2e}\n"
                f" floor {own(0, 'floor'):.2e}\nblue expert:\n red {own(1, 'red'):.2e}\n blue {own(1, 'blue'):.2e}\n floor {own(1, 'floor'):.2e}\n\n"
                f"from {it['source_set']}\nindex {it['source_index']}", fill="black")
    sheet.save(d / "sheet.png")
    r = rd["read"]
    lines = ["# D42: where the count label acts in an expert's output", "",
             "Design: `artifacts/notes/paper-1-investigation/review-experiment-designs.md`, section 'D42: where the count label acts in an "
             "expert's output (condition sensitivity)'. Code: `2-classifier-guidance/scripts/paper1/investigation/d42_label_sensitivity.py`. "
             f"Numbers from `read.json` beside this file; {rd['scenes']} scenes, {rd['images']} images (D37's renders), "
             f"{rd['network_calls']:,} network calls of {rd['call_shape']}, on {rd['device']}.", "",
             "The quantity: per pixel, (D(x, sigma, 3) - D(x, sigma, 1))^2 averaged over the 3 channels, on the network's -1 to 1 pixel "
             f"scale, averaged inside each region, over noise levels {', '.join(map(str, READ_LEVELS))} and 4 draws. RMS grey levels = "
             "sqrt(change) x 127.5 on 0-255.", "",
             f"## The read: other colour's objects against own, on the mixed versions ({' and '.join(MIXED_VERSIONS)}, pooled)", "",
             "| expert | own objects | other colour's objects | floor | other / own | floor / own | code's line (global >= 0.5, local <= 0.2) |",
             "|---|---|---|---|---|---|---|"]
    for c in COLOURS:
        x = r[c]
        lines.append(f"| {c} | {x['own_per_pixel_change']:.3e} ({x['own_rms_grey_levels']} grey) | {x['other_per_pixel_change']:.3e} "
                     f"({x['other_rms_grey_levels']} grey) | {x['floor_per_pixel_change']:.3e} ({x['floor_rms_grey_levels']} grey) | "
                     f"{x['other_over_own']} | {x['deciding_nothing']['floor_over_own']} | {x['line']} |")
    lines += ["", "## Deciding nothing", "",
              "| expert | reference version (all own) | own change there | floor / own there | mixed own / reference own | "
              "median per-row other / own | r2b1 other / own | r1b2 other / own |", "|---|---|---|---|---|---|---|---|"]
    for c in COLOURS:
        dn = r[c]["deciding_nothing"]
        rf = dn["reference"]
        lines.append(f"| {c} | {rf['version']} | {rf['own_per_pixel_change']:.3e} ({rf['own_rms_grey_levels']} grey) | {rf['floor_over_own']} | "
                     f"{rf['mixed_own_over_reference_own']} | {dn['median_per_row_other_over_own']} | "
                     f"{dn['by_mixed_version']['r2b1']['other_over_own']} | {dn['by_mixed_version']['r1b2']['other_over_own']} |")
    lines += ["", "Other / own per noise level (mixed versions; levels outside 0.5 to 2.0 are not read):", "",
              "| expert | " + " | ".join(r["red"]["deciding_nothing"]["by_level"]) + " |",
              "|---|" + "---|" * len(r["red"]["deciding_nothing"]["by_level"])]
    for c in COLOURS:
        lines.append(f"| {c} | " + " | ".join(str(v["other_over_own"]) for v in r[c]["deciding_nothing"]["by_level"].values()) + " |")
    lines += ["", "Batch-shape floor (first 10 scenes, label 1, one version per call against four per call), per-pixel squared change "
              "inside own objects: " + ", ".join(f"{c} {r[c]['deciding_nothing']['batch_shape_floor']['own']:.2e} against the label "
                                                  f"change {r[c]['deciding_nothing']['batch_shape_floor']['label_change_own_same_scenes']:.2e}"
                                                  for c in COLOURS) + ".", "",
              f"Identity: mean((D - x0)^2) for labels 1 and 3, both experts, every version, level and draw, against D37's errors.npz: "
              f"largest relative difference {rd['identity']['max_relative_difference']:.2e} (tolerance {IDENTITY_REL_TOL}); "
              f"{rd['identity']['bitwise_equal_share']:.1%} bitwise equal.", "",
              "![four scenes: picture, regions read, red and blue experts' label-change maps](sheet.png)", ""]
    (d / "read.md").write_text("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("reads"); p.add_argument("--run", required=True); p.add_argument("--renders", required=True)
    p.add_argument("--d37", required=True)
    p.add_argument("--edm2", default="/home-mscluster/mmolefe/Playground/PhD/projective-composition/reference/edm2")
    p = sub.add_parser("sheet"); p.add_argument("--run", required=True); p.add_argument("--renders", required=True)
    args = ap.parse_args(argv)
    {"reads": cmd_reads, "sheet": cmd_sheet}[args.stage](args)


if __name__ == "__main__":
    main()
