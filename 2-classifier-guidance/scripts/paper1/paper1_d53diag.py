#!/usr/bin/env python3
"""Paper 1, D53 diagnostics: what the two split VAEs' decoders do when one block of the code moves.

Diagnostics only. They decide nothing, so nothing here is a bar; every number is written to diag.json with the code path
and the commit that made it. Asked for by the owner on 10 December ("Both, diagnostics first"). Trains nothing; CPU.

The two VAEs (one code: 20 numbers, numbers 0 to 15 the shape block, numbers 16 to 19 the colour block):
  leaky   study 4's supervised split VAE, paper1-d53v/vae-split/vae.pt
  strong  the stronger-adversary split VAE, paper1-d53v2/vae-strong/vae.pt
Codes are each VAE's stored encoder mean codes (codes.npz, train = D44's train_idx, val = val_idx); a re-encode of the first
VERIFY_N validation pictures on this machine is compared with them and the largest difference is written down.

Every picture is read by D44's scorer (paper1_d44.score: the digit classifier on the stroke mask, colour = mean stroke RGB
mapped to the nearest PALETTE colour). Seen and unseen pairs are D44's seen table (paper1-d44-seen-combinations.json).

1. Shape traversals. PATHS_PER_SOURCE_COLOUR real validation pictures per source colour (600 paths). Each path keeps the
   source's colour block and moves the shape block in STEPS linear steps (weights 0, 1/7, ..., 1) from the source's own
   shape block to the shape block of a validation picture of another digit (target digit uniform over the other nine).
   Read: colour kept (scorer colour equals the source's colour label) per step and over the path, digit reached at the last
   step (scorer digit equals the target digit), and the stroke's mean RGB drift per step: the Euclidean distance, on the 0
   to 255 scale, between the step's mean stroke RGB and the step-0 decode's.
2. Colour traversals. PATHS_PER_SOURCE_DIGIT validation pictures per source digit (600 paths), half with a target colour
   unseen with the source digit and half with one seen with it (never the source's own colour). The shape block stays; the
   colour block moves to a validation picture of the target colour. Read: digit kept per step and over the path, colour
   reached at the last step, and the classifier's confidence drift: softmax probability of the source digit at the step
   minus at step 0. Seen and unseen targets are reported apart.
3. Label-only baseline, no diffusion. For each of the 50 unseen pairs (d, c): the mean shape block over digit d's training
   pictures joined to the mean colour block over colour c's training pictures, decoded once. And the variety version:
   VARIETY_PER_PAIR draws per pair of a random digit-d training picture's shape block with a random colour-c training
   picture's colour block. Both read for both right; beside, the mean-code version on the 50 seen pairs, and the registered
   swap gate (validation pictures, 20 per pair, paper1_d53v.swap_sources) re-decoded here and checked against swap.npz.
4. Decoder error split. Swap decoding on the 50 unseen pairs (paper1_d53v.swap_sources's construction, SPLIT_SWAP_PER_PAIR
   per pair, own seed) and reconstruction of the 6,000 seen-pair validation pictures: both right, digit right and colour
   right per digit and per colour, and both right per (digit, colour) cell (unseen cells from swap decoding, seen cells from
   reconstruction).
5. Figures: two traversal strips per VAE, the label-only sheet, the heat map.

Usage (run from a worktree pinned at the committed code; CUDA_VISIBLE_DEVICES= keeps it on the CPU):
  CUDA_VISIBLE_DEVICES= python paper1_d53diag.py [--out paper1-d53diag] [--smoke]
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_d44 as d44  # noqa: E402
import paper1_d53v as v  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT, DEV = v.ROOT, v.DEV
SH, CO = np.arange(v.SHAPE_DIM), np.arange(v.SHAPE_DIM, v.LATENT)
VAES = {"leaky": ("paper1-d53v", "split", "Study 4's split VAE"),
        "strong": ("paper1-d53v2", "strong", "Stronger-adversary split VAE")}
REGISTERED_SWAP = {"leaky": 0.855, "strong": 0.853}      # d53v-read.md and d53v2-read.md, swap gate both right
REGISTERED_RECON = {"leaky": 0.93367, "strong": 0.936}   # the same reads, reconstructions of the validation pictures

# Fixed here, before anything is decoded
STEPS = 8
PATHS_PER_SOURCE_COLOUR = 60
PATHS_PER_SOURCE_DIGIT = 60
VARIETY_PER_PAIR = 100
SPLIT_SWAP_PER_PAIR = 100
SHAPE_PATH_SEED, COLOUR_PATH_SEED, VARIETY_SEED, SPLIT_SWAP_SEED = 5310, 5311, 5312, 5313
VERIFY_N = 500
# strip rows: shape paths are ordered by source colour (60 each), colour paths by source digit (60 each, even i unseen target)
SHAPE_STRIP_ROWS = (0, 120, 240, 360, 480, 540)          # source colours red, blue, magenta, orange, violet, grey
COLOUR_STRIP_ROWS = (0, 121, 240, 361, 480, 541)         # source digits 0, 2, 4, 6, 8, 9; unseen, seen, unseen, seen, ...
NAMES = [n for n, _ in d44.PALETTE]


def set_smoke():
    global PATHS_PER_SOURCE_COLOUR, PATHS_PER_SOURCE_DIGIT, VARIETY_PER_PAIR, SPLIT_SWAP_PER_PAIR, SHAPE_STRIP_ROWS, COLOUR_STRIP_ROWS
    PATHS_PER_SOURCE_COLOUR, PATHS_PER_SOURCE_DIGIT, VARIETY_PER_PAIR, SPLIT_SWAP_PER_PAIR = 6, 6, 4, 4
    SHAPE_STRIP_ROWS, COLOUR_STRIP_ROWS = (0, 12, 24, 36, 48, 54), (0, 13, 24, 37, 48, 55)


def r5(x):
    return round(float(x), 5)


def seen_set():
    return {tuple(x) for x in json.loads(d44.SEEN_JSON.read_text())["seen"]}


def provenance():
    script = Path(__file__).resolve()
    repo = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip()
    if not repo:
        return {"script": str(script), "worktree": None, "branch": None, "commit": None, "uncommitted_changes_in_scripts": True,
                "device": str(DEV), "started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    branch = subprocess.run(["git", "-C", repo, "branch", "--show-current"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", repo, "status", "--porcelain", "--untracked-files=no", "--",
                            "2-classifier-guidance/scripts/paper1"], capture_output=True, text=True).stdout.strip()
    return {"script": str(script.relative_to(repo)), "worktree": repo, "branch": branch, "commit": head,
            "uncommitted_changes_in_scripts": bool(dirty), "device": str(DEV),
            "started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}


@torch.no_grad()
def read(net, x):
    """D44's scorer plus what it does not return: the softmax over digits and the stroke's mean RGB (NaN with no stroke)."""
    digit, colour = d44.score(net, x)
    stroke = d44.stroke_of(x)
    probs = []
    for i in range(0, len(x), 1000):
        probs.append(F.softmax(net(torch.from_numpy(stroke[i:i + 1000]).float()[:, None].to(DEV)), 1).cpu())
    p = torch.cat(probs).numpy()
    assert (p.argmax(1) == digit).all(), "softmax argmax disagrees with d44.score"
    n = stroke.sum((1, 2))
    rgb = (x.astype(np.float64) * stroke[..., None]).sum((1, 2)) / np.maximum(n, 1)[:, None]
    rgb[n == 0] = np.nan
    return digit, colour, p, rgb


# ---------------------------------------------------------------------------------------------------------------------------------------
# the paths, fixed by labels and seeds only, so both VAEs walk the same ones


def shape_paths():
    D = v.data()
    rng = np.random.default_rng(SHAPE_PATH_SEED)
    rows = []
    for c in range(10):
        pool = np.flatnonzero(D["va_c"] == c)
        for _ in range(PATHS_PER_SOURCE_COLOUR):
            s = int(pool[rng.integers(len(pool))])
            ds = int(D["va_d"][s])
            dt = int(rng.choice([d for d in range(10) if d != ds]))
            tpool = np.flatnonzero(D["va_d"] == dt)
            rows.append((s, int(tpool[rng.integers(len(tpool))]), ds, c, dt))
    return np.array(rows)          # source index, target index, source digit, source colour, target digit


def colour_paths(seen):
    D = v.data()
    rng = np.random.default_rng(COLOUR_PATH_SEED)
    rows = []
    for d in range(10):
        pool = np.flatnonzero(D["va_d"] == d)
        for i in range(PATHS_PER_SOURCE_DIGIT):
            s = int(pool[rng.integers(len(pool))])
            cs = int(D["va_c"][s])
            unseen = i % 2 == 0
            options = [c for c in range(10) if c != cs and ((d, c) not in seen) == unseen]
            ct = int(rng.choice(options))
            tpool = np.flatnonzero(D["va_c"] == ct)
            rows.append((s, int(tpool[rng.integers(len(tpool))]), d, cs, ct, int(unseen)))
    return np.array(rows)          # source index, target index, source digit, source colour, target colour, target unseen


def variety_rows():
    D = v.data()
    rng = np.random.default_rng(VARIETY_SEED)
    rows = []
    for d, c in v.unseen_pairs():
        a, b = np.flatnonzero(D["tr_d"] == d), np.flatnonzero(D["tr_c"] == c)
        for _ in range(VARIETY_PER_PAIR):
            rows.append((d, c, int(a[rng.integers(len(a))]), int(b[rng.integers(len(b))])))
    return np.array(rows)          # digit, colour, shape source (training index), colour source (training index)


def split_swap_rows():
    D = v.data()
    rng = np.random.default_rng(SPLIT_SWAP_SEED)
    rows = []
    for d, c in v.unseen_pairs():
        a, b = np.flatnonzero(D["va_d"] == d), np.flatnonzero(D["va_c"] == c)
        for _ in range(SPLIT_SWAP_PER_PAIR):
            rows.append((d, c, int(a[rng.integers(len(a))]), int(b[rng.integers(len(b))])))
    return np.array(rows)          # digit, colour, shape source (validation index), colour source (validation index)


def traverse(vae, codes, src, tgt, block):
    a = np.linspace(0.0, 1.0, STEPS)
    z0, z1 = codes[src], codes[tgt]
    z = np.repeat(z0[:, None, :], STEPS, 1).copy()
    z[:, :, block] = (1 - a)[None, :, None] * z0[:, None, block] + a[None, :, None] * z1[:, None, block]
    return v.decode_all(vae, z.reshape(-1, v.LATENT).astype(np.float32)).reshape(len(src), STEPS, 28, 28, 3)


def read_paths(net, pics):
    n = len(pics)
    d, c, p, rgb = read(net, pics.reshape(-1, 28, 28, 3))
    return d.reshape(n, STEPS), c.reshape(n, STEPS), p.reshape(n, STEPS, 10), rgb.reshape(n, STEPS, 3)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the diagnostics, one VAE at a time


def diag_shape(vae, codes, net, rows, seen):
    pics = traverse(vae, codes["val"], rows[:, 0], rows[:, 1], SH)
    d, c, _, rgb = read_paths(net, pics)
    kept = c == rows[:, 3:4]
    reached = d[:, -1] == rows[:, 4]
    drift = np.linalg.norm(rgb - rgb[:, :1], axis=2)
    to_palette = np.linalg.norm(rgb - d44.RGB[rows[:, 3]][:, None, :].astype(np.float64), axis=2)
    end_unseen = np.array([(int(dt), int(cs)) not in seen for dt, cs in zip(rows[:, 4], rows[:, 3])])
    res = {"paths": len(rows), "steps": STEPS,
           "colour_kept_along_path": r5(kept.mean()),
           "colour_kept_per_step": [r5(x) for x in kept.mean(0)],
           "colour_kept_at_every_step": r5(kept.all(1).mean()),
           "digit_reached_at_end": r5(reached.mean()),
           "digit_reached_at_end_end_pair_unseen": {"paths": int(end_unseen.sum()), "share": r5(reached[end_unseen].mean())},
           "digit_reached_at_end_end_pair_seen": {"paths": int((~end_unseen).sum()), "share": r5(reached[~end_unseen].mean())},
           "source_digit_read_at_step_0": r5((d[:, 0] == rows[:, 2]).mean()),
           "stroke_rgb_drift_per_step": [r5(x) for x in np.nanmean(drift, 0)],
           "stroke_rgb_drift_largest_along_path_mean": r5(np.nanmean(np.nanmax(drift, 1))),
           "stroke_rgb_distance_to_source_palette_per_step": [r5(x) for x in np.nanmean(to_palette, 0)],
           "no_stroke_pictures": int(np.isnan(rgb[..., 0]).sum()),
           "per_source_colour": [{"colour": NAMES[k], "paths": int((rows[:, 3] == k).sum()),
                                  "colour_kept_along_path": r5(kept[rows[:, 3] == k].mean()),
                                  "colour_kept_at_last_step": r5(kept[rows[:, 3] == k, -1].mean()),
                                  "stroke_rgb_drift_at_last_step": r5(np.nanmean(drift[rows[:, 3] == k, -1]))} for k in range(10)]}
    return res, pics, d, c


def diag_colour(vae, codes, net, rows):
    pics = traverse(vae, codes["val"], rows[:, 0], rows[:, 1], CO)
    d, c, p, _ = read_paths(net, pics)
    kept = d == rows[:, 2:3]
    reached = c[:, -1] == rows[:, 4]
    conf = p[np.arange(len(rows))[:, None], np.arange(STEPS)[None, :], rows[:, 2:3]]
    drift = conf - conf[:, :1]
    res = {"paths": len(rows), "steps": STEPS}
    for name, m in (("unseen_target", rows[:, 5] == 1), ("seen_target", rows[:, 5] == 0), ("all", np.ones(len(rows), bool))):
        res[name] = {"paths": int(m.sum()),
                     "digit_kept_along_path": r5(kept[m].mean()),
                     "digit_kept_per_step": [r5(x) for x in kept[m].mean(0)],
                     "digit_kept_at_every_step": r5(kept[m].all(1).mean()),
                     "colour_reached_at_end": r5(reached[m].mean()),
                     "source_digit_confidence_at_step_0": r5(conf[m, 0].mean()),
                     "confidence_drift_per_step": [r5(x) for x in drift[m].mean(0)],
                     "confidence_drift_along_path_mean": r5(drift[m].mean()),
                     "confidence_drift_largest_drop_mean": r5(drift[m].min(1).mean())}
    return res, pics, d, c


def diag_label_only(vae, codes, net, seen, vrows):
    D = v.data()
    tr = codes["train"]
    ms = np.stack([tr[D["tr_d"] == d][:, SH].mean(0) for d in range(10)])
    mc = np.stack([tr[D["tr_c"] == c][:, CO].mean(0) for c in range(10)])
    out = {}
    pairs = {"unseen": v.unseen_pairs(), "seen": sorted(seen)}
    mean_pics = {}
    for name, pl in pairs.items():
        z = np.concatenate([ms[[d for d, _ in pl]], mc[[c for _, c in pl]]], 1).astype(np.float32)
        x = v.decode_all(vae, z)
        pd_, pc_ = d44.score(net, x)
        dt, ct = np.array([d for d, _ in pl]), np.array([c for _, c in pl])
        both = (pd_ == dt) & (pc_ == ct)
        out[f"mean_code_{name}"] = {"pairs": len(pl), "both_right": r5(both.mean()), "digit_right": r5((pd_ == dt).mean()),
                                    "colour_right": r5((pc_ == ct).mean()), "pairs_both_right": int(both.sum()),
                                    "per_pair": [{"digit": int(a), "colour": NAMES[b], "read_digit": int(e),
                                                  "read_colour": NAMES[f] if f >= 0 else None, "both_right": bool(g)}
                                                 for a, b, e, f, g in zip(dt, ct, pd_, pc_, both)]}
        mean_pics[name] = (x, pd_, pc_)
    z = np.concatenate([tr[vrows[:, 2]][:, SH], tr[vrows[:, 3]][:, CO]], 1).astype(np.float32)
    x = v.decode_all(vae, z)
    pd_, pc_ = d44.score(net, x)
    both = (pd_ == vrows[:, 0]) & (pc_ == vrows[:, 1])
    per = d44.per_combo_shares(both, vrows[:, 0], vrows[:, 1], v.unseen_pairs())
    out["variety_unseen"] = {"pairs": 50, "per_pair": VARIETY_PER_PAIR, "pictures": len(vrows), "both_right": r5(both.mean()),
                             "digit_right": r5((pd_ == vrows[:, 0]).mean()), "colour_right": r5((pc_ == vrows[:, 1]).mean()),
                             "per_pair_min_max": [r5(per.min()), r5(per.max())]}
    return out, mean_pics


def table_rows(key, labels, pd_, pc_, dt, ct):
    rows = []
    for k in range(10):
        m = labels == k
        rows.append({key: NAMES[k] if key == "colour" else k, "pictures": int(m.sum()),
                     "both_right": r5(((pd_ == dt) & (pc_ == ct))[m].mean()) if m.any() else None,
                     "digit_right": r5((pd_ == dt)[m].mean()) if m.any() else None,
                     "colour_right": r5((pc_ == ct)[m].mean()) if m.any() else None})
    return rows


def diag_errors(vae, codes, net, seen, srows, stored_swap):
    D = v.data()
    va = codes["val"]
    out = {}
    # the registered swap gate, re-decoded here
    reg = v.swap_sources()
    z = va[reg[:, 3]].copy()
    z[:, SH] = va[reg[:, 2]][:, SH]
    x = v.decode_all(vae, z)
    pd_, pc_ = d44.score(net, x)
    diff = np.abs(x.astype(int) - stored_swap["pictures"].astype(int))
    out["registered_swap_redecoded"] = {"pictures": len(reg), "both_right": r5(((pd_ == reg[:, 0]) & (pc_ == reg[:, 1])).mean()),
                                        "same_sources_as_swap_npz": bool((reg[:, 2] == stored_swap["shape_source"]).all()
                                                                         and (reg[:, 3] == stored_swap["colour_source"]).all()),
                                        "pixels_differing_from_swap_npz": int((diff > 0).sum()),
                                        "largest_pixel_difference": int(diff.max())}
    # swap decoding on unseen pairs, SPLIT_SWAP_PER_PAIR each
    z = va[srows[:, 3]].copy()
    z[:, SH] = va[srows[:, 2]][:, SH]
    x = v.decode_all(vae, z)
    sd, sc = d44.score(net, x)
    # reconstruction of seen validation pictures
    rx = v.decode_all(vae, va)
    rd, rc = d44.score(net, rx)
    vd, vc = D["va_d"], D["va_c"]
    out["swap_unseen"] = {"pictures": len(srows), "per_pair": SPLIT_SWAP_PER_PAIR,
                          "both_right": r5(((sd == srows[:, 0]) & (sc == srows[:, 1])).mean()),
                          "digit_right": r5((sd == srows[:, 0]).mean()), "colour_right": r5((sc == srows[:, 1]).mean()),
                          "per_digit": table_rows("digit", srows[:, 0], sd, sc, srows[:, 0], srows[:, 1]),
                          "per_colour": table_rows("colour", srows[:, 1], sd, sc, srows[:, 0], srows[:, 1])}
    out["reconstruction_seen"] = {"pictures": len(vd), "both_right": r5(((rd == vd) & (rc == vc)).mean()),
                                  "digit_right": r5((rd == vd).mean()), "colour_right": r5((rc == vc).mean()),
                                  "per_digit": table_rows("digit", vd, rd, rc, vd, vc),
                                  "per_colour": table_rows("colour", vc, rd, rc, vd, vc)}
    cells = np.full((10, 10), np.nan)
    counts = np.zeros((10, 10), int)
    for dd in range(10):
        for cc in range(10):
            if (dd, cc) in seen:
                m = (vd == dd) & (vc == cc)
                cells[dd, cc] = ((rd == vd) & (rc == vc))[m].mean() if m.any() else np.nan
            else:
                m = (srows[:, 0] == dd) & (srows[:, 1] == cc)
                cells[dd, cc] = ((sd == srows[:, 0]) & (sc == srows[:, 1]))[m].mean()
            counts[dd, cc] = int(m.sum())
    out["cells"] = {"both_right": [[None if np.isnan(x) else r5(x) for x in row] for row in cells], "pictures": counts.tolist(),
                    "rows": "digit 0 to 9", "columns": NAMES, "seen_cells_from": "reconstruction",
                    "unseen_cells_from": "swap decoding"}
    worst = lambda rows_, key: sorted(rows_, key=lambda r: r["both_right"])[:3]  # noqa: E731
    out["worst"] = {"swap_unseen_digits": [(r["digit"], r["both_right"]) for r in worst(out["swap_unseen"]["per_digit"], "d")],
                    "swap_unseen_colours": [(r["colour"], r["both_right"]) for r in worst(out["swap_unseen"]["per_colour"], "c")],
                    "reconstruction_digits": [(r["digit"], r["both_right"]) for r in worst(out["reconstruction_seen"]["per_digit"], "d")],
                    "reconstruction_colours": [(r["colour"], r["both_right"]) for r in worst(out["reconstruction_seen"]["per_colour"], "c")]}
    return out, cells


# ---------------------------------------------------------------------------------------------------------------------------------------
# figures


def strip_figure(path, title, pics, d, c, rows, which, kind_rows):
    n = len(which)
    fig, axes = plt.subplots(n, STEPS, figsize=(STEPS * 1.15 + 2.4, n * 1.45 + 0.9))
    for i, k in enumerate(which):
        for j in range(STEPS):
            ax = axes[i, j]
            ax.imshow(pics[k, j], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            col = NAMES[c[k, j]] if c[k, j] >= 0 else "none"
            broke = (c[k, j] != rows[k, 3]) if kind_rows == "shape" else (d[k, j] != rows[k, 2])
            for s in ax.spines.values():
                s.set_color("#d62728" if broke else "#bbbbbb")
                s.set_linewidth(2.5 if broke else 0.6)
            ax.set_xlabel(f"{d[k, j]} {col}", fontsize=7, labelpad=2)
            if i == 0:
                ax.set_title("step 0\n(source)" if j == 0 else (f"step {j}\n(target block)" if j == STEPS - 1 else f"step {j}"),
                             fontsize=8)
        if kind_rows == "shape":
            lab = f"{rows[k, 2]} {NAMES[rows[k, 3]]}\nshape to {rows[k, 4]}"
        else:
            lab = f"{rows[k, 2]} {NAMES[rows[k, 3]]}\ncolour to {NAMES[rows[k, 4]]}\n({'unseen' if rows[k, 5] else 'seen'} with {rows[k, 2]})"
        axes[i, 0].set_ylabel(lab, fontsize=7.5, rotation=0, ha="right", va="center", labelpad=6)
    fig.suptitle(title, fontsize=9.5)
    fig.text(0.5, 0.005, "Under each picture: the scorer's digit and colour. Red frame: the "
             + ("colour no longer reads as the source colour." if kind_rows == "shape" else "digit no longer reads as the source digit."),
             ha="center", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def label_only_figure(path, per_vae, seen):
    tile, gap = 28, 4
    side = 10 * tile + 11 * gap
    fig, axes = plt.subplots(1, 2, figsize=(15, 8.2))
    lookup = {pair: i for i, pair in enumerate(v.unseen_pairs())}
    for ax, key in zip(axes, ("leaky", "strong")):
        x, pd_, pc_ = per_vae[key]["unseen"]
        canvas = np.full((side, side, 3), 255, np.uint8)
        for dd in range(10):
            for cc in range(10):
                y0, x0 = gap + dd * (tile + gap), gap + cc * (tile + gap)
                canvas[y0:y0 + tile, x0:x0 + tile] = 235 if (dd, cc) in seen else x[lookup[(dd, cc)]]
        ax.imshow(canvas, interpolation="nearest")
        for dd in range(10):
            for cc in range(10):
                y0, x0 = gap + dd * (tile + gap), gap + cc * (tile + gap)
                if (dd, cc) in seen:
                    ax.text(x0 + tile / 2, y0 + tile / 2, "seen", ha="center", va="center", fontsize=6, color="#999999")
                    continue
                i = lookup[(dd, cc)]
                ok = pd_[i] == dd and pc_[i] == cc
                ax.add_patch(Rectangle((x0 - 1.5, y0 - 1.5), tile + 2, tile + 2, fill=False,
                                       edgecolor="#2ca02c" if ok else "#d62728", linewidth=1.6))
                if not ok:
                    ax.text(x0 + tile - 1, y0 + tile - 1, f"{pd_[i]} {NAMES[pc_[i]] if pc_[i] >= 0 else 'none'}",
                            ha="right", va="bottom", fontsize=5.5, color="white")
        centres = [gap + k * (tile + gap) + tile / 2 for k in range(10)]
        ax.set_xticks(centres)
        ax.set_xticklabels(NAMES, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(centres)
        ax.set_yticklabels([str(k) for k in range(10)], fontsize=9)
        ax.set_xlabel("colour")
        ax.set_ylabel("digit")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(VAES[key][2], fontsize=10)
    fig.suptitle("Label-only baseline, no diffusion: the mean shape code of the digit's training pictures joined to the mean "
                 "colour code of the colour's training pictures,\ndecoded once per unseen pair", fontsize=10)
    fig.text(0.5, 0.01, "Green frame: the scorer reads both right. Red frame: it does not, and the corner text is what it "
             "read. Grey: a seen pair, not drawn.", ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def heat_figure(path, cells_by_vae, seen):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    for ax, key in zip(axes, ("leaky", "strong")):
        m = cells_by_vae[key]
        im = ax.imshow(m, vmin=0, vmax=1, cmap="viridis")
        for dd in range(10):
            for cc in range(10):
                val = m[dd, cc]
                tc = "black" if val > 0.6 else "white"
                if (dd, cc) in seen:
                    ax.text(cc, dd - 0.12, "" if np.isnan(val) else f"{val:.2f}", ha="center", va="center", fontsize=6.5,
                            color=tc, style="italic")
                    ax.text(cc, dd + 0.26, "seen", ha="center", va="center", fontsize=5, color=tc)
                else:
                    ax.text(cc, dd, "" if np.isnan(val) else f"{val:.2f}", ha="center", va="center", fontsize=7.5,
                            color=tc, weight="bold")
        ax.set_xticks(range(10))
        ax.set_xticklabels(NAMES, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(10))
        ax.set_ylabel("digit")
        ax.set_xlabel("colour")
        ax.set_title(VAES[key][2], fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.8, label="share read both right by the scorer")
    fig.suptitle("Both right per (digit, colour), read by D44's scorer.\nUnseen pairs (bold): swap decoding, shape block from a "
                 f"digit-d picture and colour block from a colour-c picture, {SPLIT_SWAP_PER_PAIR} per pair.\nSeen pairs (marked "
                 "seen): reconstructions of the held-out validation pictures of that pair.", fontsize=9.5)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the markdown


def write_md(path, res):
    P = res["provenance"]
    L = []
    a = L.append
    a("# D53 diagnostics: what the split VAEs' decoders do when one block of the code moves")
    a("")
    a(f"Made by `{P['script']}` on branch `{P['branch']}`, commit `{P['commit']}`, on {P['device']} "
      f"(started {P['started_utc']} UTC). Every number below is in `diag.json` beside this file. These are diagnostics: they "
      "decide nothing and carry no bar.")
    a("")
    a("**The two VAEs.** Both encode a 28 by 28 coloured digit into 20 numbers: numbers 0 to 15 are the shape block, "
      "16 to 19 the colour block. \"Study 4's split VAE\" is `paper1-d53v/vae-split/vae.pt`; \"the stronger-adversary split "
      "VAE\" is `paper1-d53v2/vae-strong/vae.pt`. Codes are each VAE's stored encoder means (`codes.npz`). Re-encoding the first "
      f"{VERIFY_N} validation pictures here reproduces them to within "
      + ", ".join(f"{res[k]['codes_check_largest_difference']:.2g} ({VAES[k][2]})" for k in VAES) + ".")
    a("")
    a("**The scorer.** D44's: the digit classifier reads the stroke mask (pixels whose largest channel exceeds 0.25 of 255); "
      "the colour is the stroke's mean RGB mapped to the nearest of the ten palette colours. Seen and unseen pairs are D44's "
      "seen table, 50 each; every digit is seen in 5 colours.")
    a("")
    a("**The pictures.** Sources and targets are D44's held-out validation pictures of seen pairs (6,000, never trained on), "
      "except the label-only baseline, which uses the 54,000 training pictures. Both VAEs walk the same paths.")
    a("")
    a("## Headline")
    a("")
    a("| | " + " | ".join(VAES[k][2] for k in VAES) + " |")
    a("|---|---|---|")
    npaths = res["leaky"]["shape_traversal"]["paths"]
    hl = [(f"Shape traversal: colour kept, over all {STEPS} steps of {npaths} paths", lambda r: r["shape_traversal"]["colour_kept_along_path"]),
          ("Shape traversal: colour kept at every step of a path", lambda r: r["shape_traversal"]["colour_kept_at_every_step"]),
          ("Shape traversal: target digit reached at the last step", lambda r: r["shape_traversal"]["digit_reached_at_end"]),
          ("Shape traversal: stroke RGB drift at the last step (0 to 255 scale)", lambda r: r["shape_traversal"]["stroke_rgb_drift_per_step"][-1]),
          ("Colour traversal, seen target: digit kept over all 8 steps", lambda r: r["colour_traversal"]["seen_target"]["digit_kept_along_path"]),
          ("Colour traversal, unseen target: digit kept over all 8 steps", lambda r: r["colour_traversal"]["unseen_target"]["digit_kept_along_path"]),
          ("Colour traversal, seen target: colour reached at the last step", lambda r: r["colour_traversal"]["seen_target"]["colour_reached_at_end"]),
          ("Colour traversal, unseen target: colour reached at the last step", lambda r: r["colour_traversal"]["unseen_target"]["colour_reached_at_end"]),
          ("Label-only, mean codes: both right over the 50 unseen pairs", lambda r: r["label_only"]["mean_code_unseen"]["both_right"]),
          ("Label-only, variety (100 per pair): both right", lambda r: r["label_only"]["variety_unseen"]["both_right"]),
          ("Registered swap gate (validation pictures, 20 per pair)", lambda r: r["errors"]["registered_swap_redecoded"]["both_right"]),
          ("Swap decoding, unseen pairs, 100 per pair: both right", lambda r: r["errors"]["swap_unseen"]["both_right"]),
          ("Reconstruction, seen validation pictures: both right", lambda r: r["errors"]["reconstruction_seen"]["both_right"])]
    for name, f in hl:
        a(f"| {name} | " + " | ".join(f"{f(res[k]):.3f}" for k in VAES) + " |")
    a("")
    for k in VAES:
        R = res[k]
        a(f"## {VAES[k][2]}")
        a("")
        s = R["shape_traversal"]
        a("### 1. Shape traversals")
        a("")
        a(f"{s['paths']} paths, {PATHS_PER_SOURCE_COLOUR} per source colour. The colour block stays the source's; the shape block "
          f"moves in {STEPS} equal steps (step 0 is the source's own code decoded, step 7 is the target's shape block) to a "
          "validation picture of a different digit. **Colour kept** is the share of decoded steps whose scorer colour equals "
          "the source's colour label. **Digit reached** is the share of last steps whose scorer digit equals the target digit. "
          "**Stroke RGB drift** is the distance, on the 0 to 255 scale, between the step's mean stroke RGB and the step-0 "
          "decode's, averaged over paths.")
        a("")
        a("| Step | " + " | ".join(str(j) for j in range(STEPS)) + " |")
        a("|---|" + "---|" * STEPS)
        a("| Colour kept | " + " | ".join(f"{x:.3f}" for x in s["colour_kept_per_step"]) + " |")
        a("| Stroke RGB drift | " + " | ".join(f"{x:.1f}" for x in s["stroke_rgb_drift_per_step"]) + " |")
        a("| Distance to the palette colour | " + " | ".join(f"{x:.1f}" for x in s["stroke_rgb_distance_to_source_palette_per_step"]) + " |")
        a("")
        a(f"Digit reached at the last step: {s['digit_reached_at_end']:.3f} overall; "
          f"{s['digit_reached_at_end_end_pair_unseen']['share']:.3f} on the {s['digit_reached_at_end_end_pair_unseen']['paths']} paths "
          "whose end (target digit, source colour) is an unseen pair, "
          f"{s['digit_reached_at_end_end_pair_seen']['share']:.3f} on the {s['digit_reached_at_end_end_pair_seen']['paths']} whose end "
          f"is seen. The source digit reads right at step 0 on {s['source_digit_read_at_step_0']:.3f}. Largest drift along a "
          f"path, mean over paths: {s['stroke_rgb_drift_largest_along_path_mean']:.1f}. Pictures with no stroke: "
          f"{s['no_stroke_pictures']}.")
        a("")
        a("| Source colour | Paths | Colour kept along the path | Colour kept at the last step | Stroke RGB drift at the last step |")
        a("|---|---|---|---|---|")
        for row in s["per_source_colour"]:
            a(f"| {row['colour']} | {row['paths']} | {row['colour_kept_along_path']:.3f} | {row['colour_kept_at_last_step']:.3f} | "
              f"{row['stroke_rgb_drift_at_last_step']:.1f} |")
        a("")
        cdat = R["colour_traversal"]
        a("### 2. Colour traversals")
        a("")
        a(f"{cdat['paths']} paths, {PATHS_PER_SOURCE_DIGIT} per source digit, half to a target colour unseen with the source "
          "digit and half to one seen with it (never the source's own colour). The shape block stays; the colour block moves to "
          "a validation picture of the target colour. **Digit kept** is the share of decoded steps whose scorer digit equals the "
          "source digit. **Colour reached** is the share of last steps whose scorer colour is the target colour. **Confidence "
          "drift** is the classifier's softmax probability of the source digit at the step minus at step 0.")
        a("")
        a("| Target | Paths | Digit kept along the path | Digit kept at every step | Colour reached at the end | Confidence at step 0 | Drift, mean over steps | Largest drop, mean over paths |")
        a("|---|---|---|---|---|---|---|---|")
        for name in ("seen_target", "unseen_target", "all"):
            t = cdat[name]
            a(f"| {name.replace('_target', '').replace('all', 'all targets')} | {t['paths']} | {t['digit_kept_along_path']:.3f} | "
              f"{t['digit_kept_at_every_step']:.3f} | {t['colour_reached_at_end']:.3f} | {t['source_digit_confidence_at_step_0']:.3f} | "
              f"{t['confidence_drift_along_path_mean']:+.4f} | {t['confidence_drift_largest_drop_mean']:+.4f} |")
        a("")
        a("| Step | " + " | ".join(str(j) for j in range(STEPS)) + " |")
        a("|---|" + "---|" * STEPS)
        for name in ("seen_target", "unseen_target"):
            a(f"| Digit kept, {name.replace('_target', '')} target | " + " | ".join(f"{x:.3f}" for x in cdat[name]["digit_kept_per_step"]) + " |")
            a(f"| Confidence drift, {name.replace('_target', '')} target | " + " | ".join(f"{x:+.4f}" for x in cdat[name]["confidence_drift_per_step"]) + " |")
        a("")
        lo = R["label_only"]
        a("### 3. The label-only baseline")
        a("")
        a("No diffusion. **Mean codes**: for each unseen pair (d, c), the mean shape block over the training pictures of digit d "
          "(D44's 54,000) joined to the mean colour block over the training pictures of colour c, decoded once. **Variety**: "
          f"{VARIETY_PER_PAIR} per pair, a random digit-d training picture's shape block with a random colour-c training "
          "picture's colour block. The registered swap gate is the same construction from validation pictures, 20 per pair.")
        a("")
        a("| Read | Pictures | Both right | Digit right | Colour right |")
        a("|---|---|---|---|---|")
        for name, lab in (("mean_code_unseen", "Mean codes, 50 unseen pairs"), ("variety_unseen", "Variety, 50 unseen pairs"),
                          ("mean_code_seen", "Mean codes, 50 seen pairs (beside)")):
            t = lo[name]
            a(f"| {lab} | {t.get('pictures', t['pairs'])} | {t['both_right']:.3f} | {t['digit_right']:.3f} | {t['colour_right']:.3f} |")
        rs = R["errors"]["registered_swap_redecoded"]
        a(f"| Registered swap gate, re-decoded here | {rs['pictures']} | {rs['both_right']:.3f} | | |")
        a("")
        wrong = [p for p in lo["mean_code_unseen"]["per_pair"] if not p["both_right"]]
        a(f"Mean-code pairs read wrong ({len(wrong)}): " + (", ".join(
            f"{p['digit']} {p['colour']} read as {p['read_digit']} {p['read_colour']}" for p in wrong) or "none") + ".")
        a(f"Variety, per-pair both right ranges from {lo['variety_unseen']['per_pair_min_max'][0]:.2f} to "
          f"{lo['variety_unseen']['per_pair_min_max'][1]:.2f}. The registered gate's figure in its read was "
          f"{REGISTERED_SWAP[k]}; re-decoded here on the CPU it is {rs['both_right']:.3f}, from the same sources as `swap.npz` "
          f"({rs['same_sources_as_swap_npz']}), with {rs['pixels_differing_from_swap_npz']} of "
          f"{rs['pictures'] * 28 * 28 * 3:,} pixel values differing from the stored pictures by at most "
          f"{rs['largest_pixel_difference']} of 255.")
        a("")
        e = R["errors"]
        a("### 4. Where the decoder errs")
        a("")
        a(f"Swap decoding on the 50 unseen pairs, {SPLIT_SWAP_PER_PAIR} per pair (a validation picture of digit d gives the shape "
          "block, one of colour c the colour block), and reconstruction of the 6,000 seen validation pictures. Reconstruction "
          f"both right here: {e['reconstruction_seen']['both_right']:.5f} (its read: {REGISTERED_RECON[k]}).")
        a("")
        for key, lab in (("digit", "Digit"), ("colour", "Colour")):
            a(f"| {lab} | Swap pictures | Swap both | Swap digit | Swap colour | Reconstruction pictures | Reconstruction both | Reconstruction digit | Reconstruction colour |")
            a("|---|---|---|---|---|---|---|---|---|")
            for sw, rc in zip(e["swap_unseen"][f"per_{key}"], e["reconstruction_seen"][f"per_{key}"]):
                a(f"| {sw[key]} | {sw['pictures']} | {sw['both_right']:.3f} | {sw['digit_right']:.3f} | {sw['colour_right']:.3f} | "
                  f"{rc['pictures']} | {rc['both_right']:.3f} | {rc['digit_right']:.3f} | {rc['colour_right']:.3f} |")
            a("")
        w = e["worst"]
        a("Worst three by both right. Swap decoding: digits " + ", ".join(f"{d} ({x:.3f})" for d, x in w["swap_unseen_digits"])
          + "; colours " + ", ".join(f"{c} ({x:.3f})" for c, x in w["swap_unseen_colours"]) + ". Reconstruction: digits "
          + ", ".join(f"{d} ({x:.3f})" for d, x in w["reconstruction_digits"]) + "; colours "
          + ", ".join(f"{c} ({x:.3f})" for c, x in w["reconstruction_colours"]) + ".")
        a("")
    a("## Figures")
    a("")
    for f, what in res["figures"].items():
        a(f"- `{f}`: {what}")
    a("")
    a("## The fixed choices")
    a("")
    a(f"Steps per path {STEPS} (linear weights 0 to 1). Path seeds: shape {SHAPE_PATH_SEED}, colour {COLOUR_PATH_SEED}; variety "
      f"{VARIETY_SEED}; swap decoding for the error split {SPLIT_SWAP_SEED}; the registered gate's own seed is "
      f"{v.SWAP_SEED} (`paper1_d53v.swap_sources`). Strip rows are fixed by index before any picture is decoded: shape paths "
      f"{list(SHAPE_STRIP_ROWS)}, colour paths {list(COLOUR_STRIP_ROWS)}.")
    path.write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper1-d53diag")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    if args.smoke:
        set_smoke()
    out = ROOT / args.out
    if (out / "diag.json").exists():
        raise SystemExit(f"{out / 'diag.json'} exists; nothing is overwritten")
    out.mkdir(parents=True, exist_ok=True)
    prov = provenance()
    if prov["uncommitted_changes_in_scripts"] and not args.smoke:
        raise SystemExit("uncommitted changes in 2-classifier-guidance/scripts/paper1; commit before the run")
    t0 = time.time()
    seen = seen_set()
    net = d44.load_scorer()
    srows, crows, vrows, swrows = shape_paths(), colour_paths(seen), variety_rows(), split_swap_rows()
    res = {"provenance": prov, "smoke": args.smoke,
           "choices": {"steps": STEPS, "paths_per_source_colour": PATHS_PER_SOURCE_COLOUR,
                       "paths_per_source_digit": PATHS_PER_SOURCE_DIGIT, "variety_per_pair": VARIETY_PER_PAIR,
                       "split_swap_per_pair": SPLIT_SWAP_PER_PAIR,
                       "seeds": {"shape_paths": SHAPE_PATH_SEED, "colour_paths": COLOUR_PATH_SEED, "variety": VARIETY_SEED,
                                 "split_swap": SPLIT_SWAP_SEED, "registered_swap": v.SWAP_SEED},
                       "shape_strip_rows": list(SHAPE_STRIP_ROWS), "colour_strip_rows": list(COLOUR_STRIP_ROWS),
                       "registered_swap_from_reads": REGISTERED_SWAP, "registered_reconstruction_from_reads": REGISTERED_RECON},
           "figures": {}}
    np.savez(out / "paths.npz", shape=srows, colour=crows, variety=vrows, split_swap=swrows)
    label_pics, cells = {}, {}
    for key, (run, arm, title) in VAES.items():
        vae = v.load_vae(run, arm)
        codes = dict(np.load(ROOT / run / f"vae-{arm}" / "codes.npz"))
        D = v.data()
        re_enc = v.encode_all(vae, D["va_x"][:VERIFY_N])
        R = {"vae": f"{run}/vae-{arm}/vae.pt", "title": title,
             "codes_check_largest_difference": float(np.abs(re_enc - codes["val"][:VERIFY_N]).max())}
        stored_swap = dict(np.load(ROOT / run / f"vae-{arm}" / "swap.npz"))
        R["shape_traversal"], spics, sd, sc = diag_shape(vae, codes, net, srows, seen)
        R["colour_traversal"], cpics, cd, cc = diag_colour(vae, codes, net, crows)
        R["label_only"], label_pics[key] = diag_label_only(vae, codes, net, seen, vrows)
        R["errors"], cells[key] = diag_errors(vae, codes, net, seen, swrows, stored_swap)
        f1, f2 = f"shape-traversal-strip-{key}.png", f"colour-traversal-strip-{key}.png"
        strip_figure(out / f1, f"{title}: the colour block held, the shape block moved from the source's code to another "
                     "digit's in 8 steps", spics, sd, sc, srows, SHAPE_STRIP_ROWS, "shape")
        strip_figure(out / f2, f"{title}: the shape block held, the colour block moved from the source's code to another "
                     "colour's in 8 steps", cpics, cd, cc, crows, COLOUR_STRIP_ROWS, "colour")
        res["figures"][f1] = (f"{title}, six shape traversals (rows), every step decoded (columns); under each picture the "
                              "scorer's reading; red frame where the colour stops reading as the source's")
        res["figures"][f2] = (f"{title}, six colour traversals, three to a colour unseen with the source digit and three to a "
                              "seen one; red frame where the digit stops reading as the source's")
        res[key] = R
        print(json.dumps({"vae": key, "seconds": round(time.time() - t0, 1),
                          "colour_kept": R["shape_traversal"]["colour_kept_along_path"],
                          "digit_kept_seen": R["colour_traversal"]["seen_target"]["digit_kept_along_path"],
                          "digit_kept_unseen": R["colour_traversal"]["unseen_target"]["digit_kept_along_path"],
                          "label_mean": R["label_only"]["mean_code_unseen"]["both_right"],
                          "label_variety": R["label_only"]["variety_unseen"]["both_right"]}), flush=True)
    label_only_figure(out / "label-only-baseline-sheet.png", label_pics, seen)
    res["figures"]["label-only-baseline-sheet.png"] = ("the mean-code picture for each of the 50 unseen pairs, both VAEs side by "
                                                       "side, framed green where the scorer reads both right")
    heat_figure(out / "both-right-heat-map.png", cells, seen)
    res["figures"]["both-right-heat-map.png"] = ("both right per (digit, colour) for both VAEs; seen cells (white frame) from "
                                                 "reconstruction, unseen cells from swap decoding at 100 per pair")
    res["seconds"] = round(time.time() - t0, 1)
    v.write_json(out / "diag.json", res)
    write_md(out / "diag.md", res)
    print(json.dumps({"done": str(out), "seconds": res["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
