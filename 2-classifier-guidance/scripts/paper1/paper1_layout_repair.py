#!/usr/bin/env python3
"""Paper 1, run P1-x: layout repair during sampling, after Make It Count (CountGen, Binyamin et al., CVPR 2025, arXiv 2406.10210).

What Make It Count does (read from the paper's HTML, arxiv.org/html/2406.10210): SDXL runs to t = 500, where instances can already
be counted; instances are found by clustering self-attention features inside the object tokens' cross-attention mask; too many
instances are fixed by deleting the smallest; too few by a small trained U-Net that adds one instance mask at a time to the layout;
the corrected layout is then imposed on the generation by a loss on the cross-attention maps over the early steps.

The same idea in this project's pixel EDM2 setting, kept training-free and simple. Per case (asked count k for each colour):
  1. Sample with Method A, the correction applied twice per step (paper1_interaction.interaction_denoiser with applications=2), from
     paper1_sample.starting_noise at the case's seed, with the same Heun arithmetic as paper1_sample.heun, up to sampler step r.
  2. At step r, take the step's first evaluation D (the predicted clean picture) and a look-ahead preview of the finished picture:
     PREVIEW_STEPS deterministic Euler steps of the same composed denoiser from x_r down to sigma 0, over sampler steps spread
     evenly from r to the end (r = 14 gives steps 14, 18, 23, 28 and sigma 0), reusing D as the first evaluation; x_r is not
     changed. The preview is read with the automatic counter's own rules (paper1_count_read.colour_pixels: foreground against the
     mean empty scene by FG, red where R - B > MARGIN, blue the other way; objects are 8-neighbour components of at least MIN_SIZE
     pixels). D itself is too blurry to count at the steps where a layout can still move: in dial probe D3
     (dial-probes/d3/count-settle.md) only 10 percent of cases show their final counts in D at step 14, and a smoke run reading D
     directly fired on 13 of 16 cases, adding objects to scenes that ended right. Make It Count reads its instances at t = 500 of
     1000, mid-way; the preview is this setting's way of reading the layout a trajectory is heading for.
  3. The repair, planned on the preview and written into D in the sampler's -1 to 1 scale, giving a repaired picture D':
       too few objects of a colour: copy one of that colour's objects in the preview (the one of median size; its pixels are the
         component grown by 1 pixel, kept where the preview differs from the empty scene and off the other colour's pixels) to a new place. The new place is the
         one, among allowed centres, whose copy touches nothing already drawn (any foreground pixel of the preview, grown by GAP
         pixels, and anything pasted before it) and lies nearest the mean centre of the objects already there, so the scene stays
         compact as the joint training scenes are. Allowed centres are the floor positions where the lone experts put object
         centres on the check seed set (split.json "check", both colours, counts 1 to 3), each grown by PRIOR_RADIUS pixels. One
         copy per missing object. A colour with no object at all has nothing to copy and is left alone (recorded as no-template);
         a copy with no free place is left out (recorded as no-room). Copies keep their size (no perspective rescaling).
       too many objects of a colour (on unless --keep-extra): the smallest of that colour's objects are blanked to the mean empty
         scene (the component grown by 2 pixels, keeping the other colour's pixels), as Make It Count deletes the smallest instance.
       merged objects (one component holding two) are not separated: the copy above already restores the count, and an erosion
         rule would need its own threshold. Component sizes are recorded so a later look can tell.
  4. Steering: the noisy state is shifted by the edit, x_r <- x_r + strength * (D' - D). With strength 1 this is exactly
     re-noising D' to sigma_r with the noise the sampler already holds (x_r = D + sigma_r * eps, so x_r' = D' + sigma_r * eps).
     Step r's first evaluation is then taken again at the shifted x (one extra evaluation for a repaired case). The shift alone is
     washed out (the smoke run's re-evaluated D showed no trace of the pasted object), so for steps r to r + H - 1 (--hold H,
     default HOLD) the denoiser's output is also pulled onto D' inside the edited pixels (D <- D + m * (D' - D), m the edited
     pixels), as the region sampler and inpainting hold a known region; this is the spatial bias, and the analogue of Make It
     Count imposing its corrected layout over a band of steps.
  5. Continue sampling from step r to the end with Method A twice per step. Cases with nothing to repair are sampled exactly as
     Method A twice per step (their pictures equal paper1_interaction.py sample --delta-applications 2 up to GPU batch numerics;
     checked on 8 count-1 tuning seeds against the P1-u uniform run: at most 1 grey level on under 0.6 percent of pixels).

Compute. One composed evaluation is 3 expert calls (red, blue, empty) and 2 delta calls. Method A twice per step uses 63 evaluations
per picture (189 expert calls, 126 delta calls). With the repair on, every case pays PREVIEW_STEPS - 1 extra evaluations for the
preview, and a repaired case one more for the re-evaluation: 66 or 67 at the defaults. The reading and editing runs on the CPU and is
not counted. timing.jsonl and repairs.jsonl record the evaluations per case.

Outputs in <root>/<run>/: count-<k>/<seed:06d>.png (final pictures, the layout paper1_count_read.py read takes), repairs.jsonl (one
row per case: step-r counts, what was done, evaluations), repairs/count-<k>/<seed>-{before,preview,edited,after}.png for repaired cases
(D at step r, the preview, D', and D re-evaluated at the shifted x), repair-sheet.png (16 repaired cases: those four and the final
picture), summary.json.

Subcommands:
  tune-split  writes a split file holding the tuning touching seeds after the first --skip per count (default 128, the screen's
              cases), at most --take per count, so repair settings are chosen on cases the 384-case screen never sees.
  sample      the sampler above. --repair-step -1 turns the repair off (Method A twice per step through this code, the base);
              --dry-run reads and plans at step r but changes nothing, so it also measures how often the preview's counts are the
              final picture's.
  sheet       rebuilds repair-sheet.png from a run folder.

Usage (the GPU job, paper1_gpu.sbatch):
  python paper1_layout_repair.py tune-split --run paper1-p1x-tune
  python paper1_layout_repair.py sample --run paper1-p1x-tune/r14-h0 --repair-step 14 --hold 0 \
      --split /datasets/mmolefe/poe_repair_min/paper1/paper1-p1x-tune/split-tune.json --set tuning --side touching
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_count_read as pcr  # noqa: E402

DEV = ps.DEV
CHECKPOINT = ps.PAPER1_ROOT / "paper1-methodA-joint4-w192-u48k" / "interaction.pt"
SPLIT = ps.PAPER1_ROOT / "paper1-first-lone-red" / "split.json"
APPLICATIONS = 2              # Method A's best setting: the correction twice per step
REPAIR_STEP = 14              # default r (sigma 3.83); chosen among 12, 14, 16 on the tuning slice
PREVIEW_STEPS = 4             # Euler steps of the look-ahead from step r to sigma 0 (3 extra evaluations; step r's own is reused)
HOLD = 4                      # steps from r over which D is pulled onto the repaired picture inside the edited pixels
GAP = 2                       # pixels of clearance between a pasted copy and anything already drawn
PRIOR_RADIUS = 3              # allowed centres: lone experts' object centres on the check seeds, grown by this many pixels
TEMPLATE_GROW = 1             # a copied object is its component grown by this many pixels, kept on foreground pixels
REMOVE_GROW = 2               # a removed object is its component grown by this many pixels, kept off the other colour
EVALS_BASE = 2 * ps.STEPS - 1
EXPERT_CALLS_PER_EVAL, DELTA_CALLS_PER_EVAL = 3, APPLICATIONS
EIGHT = np.ones((3, 3), bool)


# ---------------------------------------------------------------------------------------------------------------------------------------
# Reading and editing one predicted picture (CPU, numpy)


def objects(mask):
    """8-neighbour components of a boolean (64, 64) mask with at least pcr.MIN_SIZE pixels, as a list of boolean masks."""
    labels, n = ndimage.label(mask, EIGHT)
    out = []
    for lab in range(1, n + 1):
        comp = labels == lab
        if comp.sum() >= pcr.MIN_SIZE:
            out.append(comp)
    return out


def centre_of(mask):
    ys, xs = np.nonzero(mask)
    return float(ys.mean()), float(xs.mean())


def centre_prior(split_path, empty01):
    """Allowed centres (64, 64) bool: object centres of the lone red and blue pictures at the check seeds, counts 1 to 3, each grown
    by PRIOR_RADIUS pixels. Returns the map and how many centres went into it."""
    seeds_all = json.loads(Path(split_path).read_text())["check"]
    hits = np.zeros((64, 64), bool)
    n = 0
    for k in ps.COUNTS:
        entry = seeds_all[f"count-{k}"]
        seeds = sorted(entry["touching"] + entry["apart"])
        for lone, colour in ((pcr.LONE_RED, 0), (pcr.LONE_BLUE, 1)):
            images = ps.load_pictures(lone / f"count-{k}", seeds)
            masks = pcr.colour_pixels(images, empty01)[colour]
            for m in masks:
                for comp in objects(m):
                    cy, cx = centre_of(comp)
                    hits[int(round(cy)), int(round(cx))] = True
                    n += 1
    return ndimage.binary_dilation(hits, EIGHT, iterations=PRIOR_RADIUS), n


def place(template, occupied, prior, target):
    """Where to put a copy of `template` (bool 64x64): the shift (dy, dx) whose copy stays in frame, misses `occupied`, has its centre
    on `prior`, and lands nearest `target` (y, x). None when no such place exists."""
    ys, xs = np.nonzero(template)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = torch.from_numpy(template[y0:y1, x0:x1].astype(np.float32))
    hit = F.conv2d(torch.from_numpy(occupied.astype(np.float32))[None, None], crop[None, None])[0, 0].numpy()  # top-left placements
    cy, cx = centre_of(template)
    oy, ox = cy - y0, cx - x0
    tops, lefts = np.nonzero(hit < 0.5)
    if len(tops) == 0:
        return None
    centres_y, centres_x = tops + oy, lefts + ox
    on_prior = prior[np.clip(np.round(centres_y).astype(int), 0, 63), np.clip(np.round(centres_x).astype(int), 0, 63)]
    if not on_prior.any():
        return None
    tops, lefts, centres_y, centres_x = tops[on_prior], lefts[on_prior], centres_y[on_prior], centres_x[on_prior]
    best = int(np.argmin((centres_y - target[0]) ** 2 + (centres_x - target[1]) ** 2))
    return int(tops[best] - y0), int(lefts[best] - x0)


def plan_repair(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra=True):
    """The repair of one case. p01 (64, 64, 3) is the look-ahead preview on 0 to 1 as the counter reads it, p_model (3, 64, 64) the
    same preview on the sampler's -1 to 1 scale, d_model (3, 64, 64) the predicted clean picture D at step r. Objects, free space and
    copied pixels come from the preview; the edit is written into D. Returns (edited D, edited-pixel mask (64, 64) bool, record)."""
    red, blue = pcr.colour_pixels(p01[None], empty01)
    red, blue = red[0], blue[0]
    front = (torch.as_tensor(p01) - torch.as_tensor(empty01)).abs().amax(-1).numpy() > pcr.FG
    objs = {"red": objects(red), "blue": objects(blue)}
    record = {"preview_counts": [len(objs["red"]), len(objs["blue"])],
              "preview_sizes": {c: sorted(int(o.sum()) for o in v) for c, v in objs.items()}, "actions": []}
    out, edited = d_model.clone(), np.zeros((64, 64), bool)
    occupied = ndimage.binary_dilation(front, EIGHT, iterations=GAP)
    every = objs["red"] + objs["blue"]
    target = tuple(np.mean([centre_of(o) for o in every], 0)) if every else (32.0, 32.0)
    for colour, other in (("red", blue), ("blue", red)):
        have = objs[colour]
        if len(have) < k:
            if not have:
                record["actions"].append({"colour": colour, "kind": "no-template", "missing": k})
                continue
            src = sorted(have, key=lambda o: o.sum())[len(have) // 2]                  # the median-size object
            template = ndimage.binary_dilation(src, EIGHT, iterations=TEMPLATE_GROW) & front & ~other
            for _ in range(k - len(have)):
                shift = place(template, occupied, prior, target)
                if shift is None:
                    record["actions"].append({"colour": colour, "kind": "no-room"})
                    break
                dy, dx = shift
                ys, xs = (torch.from_numpy(v) for v in np.nonzero(template))
                out[:, ys + dy, xs + dx] = p_model[:, ys, xs]
                new = np.zeros((64, 64), bool)
                new[ys.numpy() + dy, xs.numpy() + dx] = True
                edited |= new
                occupied |= ndimage.binary_dilation(new, EIGHT, iterations=GAP)
                cy, cx = centre_of(new)
                record["actions"].append({"colour": colour, "kind": "add", "from": [round(v, 1) for v in centre_of(src)],
                                          "to": [round(cy, 1), round(cx, 1)], "pixels": int(new.sum())})
        elif len(have) > k and remove_extra:
            for comp in sorted(have, key=lambda o: o.sum())[:len(have) - k]:
                gone = ndimage.binary_dilation(comp, EIGHT, iterations=REMOVE_GROW) & ~other
                ys, xs = (torch.from_numpy(v) for v in np.nonzero(gone))
                out[:, ys, xs] = empty_model[:, ys, xs]
                edited |= gone
                record["actions"].append({"colour": colour, "kind": "remove", "at": [round(v, 1) for v in centre_of(comp)],
                                          "pixels": int(comp.sum())})
    record["repaired"] = bool(edited.any())
    return out, edited, record


# ---------------------------------------------------------------------------------------------------------------------------------------
# The sampler


def to01(encoder, d):
    """Predicted pictures (n, 3, 64, 64) on -1 to 1 to (n, 64, 64, 3) on 0 to 1, through the same uint8 rounding as a saved picture."""
    return ps.to_uint8(encoder, d).astype(np.float32) / 255.0


def save_one(encoder, d, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(ps.to_uint8(encoder, d[None])[0], "RGB").save(path)


def preview_steps(r, n_steps):
    """The look-ahead's sampler steps: n_steps + 1 step indices from r to STEPS (sigma 0), evenly spaced and rounded."""
    return sorted({int(round(v)) for v in np.linspace(r, ps.STEPS, n_steps + 1)})


def look_ahead(denoise, x, d_r, t, r, n_steps):
    """A cheap guess of the finished picture from x at step r: deterministic Euler over preview_steps(r, n_steps), reusing D at step
    r (d_r) as the first evaluation; the last step lands at sigma 0, where x equals D. x itself is not changed.
    Returns the preview (-1 to 1) and the number of extra evaluations it took."""
    idx = preview_steps(r, n_steps)
    xp, d, extra = x, d_r, 0
    for a, b in zip(idx[:-1], idx[1:]):
        if a != r:
            d = denoise(xp, t[a], a, False)
            extra += 1
        xp = d if b == ps.STEPS else xp + (t[b] - t[a]) * (xp - d) / t[a]
    return xp, extra


@torch.no_grad()
def repaired_heun(denoise, x, t, k, seeds, encoder, empty01, empty_model, prior, args, folder):
    """paper1_sample.heun's arithmetic with the repair at step args.repair_step (-1: never). Returns final x and one record per case.
    --dry-run reads and plans the repair at step r but changes nothing, so its pictures are Method A's."""
    n = len(x)
    records = [{"seed": int(s), "count": k, "repaired": False, "evaluations": EVALS_BASE} for s in seeds]
    held_target, held_mask, idx = None, None, []

    def held(d, i):
        if held_target is None or not idx or not (args.repair_step <= i < args.repair_step + args.hold):
            return d
        d = d.clone()
        d[idx] = d[idx] + held_mask * (held_target - d[idx])
        return d

    for i in range(ps.STEPS):
        t_cur, t_next = t[i], t[i + 1]
        d = denoise(x, t_cur, i, False)
        if i == args.repair_step:
            preview, extra = look_ahead(denoise, x, d, t, i, args.preview_steps)
            p01 = to01(encoder, preview)
            edits, masks, chosen = d.clone(), [], []
            for j in range(n):
                out, edited, rec = plan_repair(p01[j], preview[j].cpu(), d[j].cpu(), k, empty01, empty_model, prior,
                                               not args.keep_extra)
                records[j].update(rec)
                records[j]["evaluations"] = EVALS_BASE + extra
                if rec["repaired"] and args.dry_run:
                    records[j]["repaired"], records[j]["would_repair"] = False, True
                elif rec["repaired"]:
                    edits[j] = out.to(d.device)
                    masks.append(torch.from_numpy(edited).to(d.device))
                    chosen.append(j)
            if chosen:
                idx = chosen
                x = x.clone()
                x[idx] = x[idx] + args.strength * (edits[idx] - d[idx])
                d_again = denoise(x, t_cur, i, False)
                for j, m in zip(idx, masks):
                    records[j]["evaluations"] = EVALS_BASE + extra + 1
                    records[j]["edited_pixels"] = int(m.sum())
                    stem = folder / "repairs" / f"count-{k}" / f"{seeds[j]:06d}"
                    save_one(encoder, d[j], Path(f"{stem}-before.png"))
                    save_one(encoder, preview[j], Path(f"{stem}-preview.png"))
                    save_one(encoder, edits[j], Path(f"{stem}-edited.png"))
                    save_one(encoder, d_again[j], Path(f"{stem}-after.png"))
                d = d.clone()
                d[idx] = d_again[idx]
                held_target = edits[idx]
                held_mask = torch.stack(masks)[:, None].float()
        d = held(d, i)
        d_cur = (x - d) / t_cur
        x_next = x + (t_next - t_cur) * d_cur
        if i < ps.STEPS - 1:
            d_eval = held(denoise(x_next, t_next, i, True), i)
            x_next = x + (t_next - t_cur) * 0.5 * (d_cur + (x_next - d_eval) / t_next)
        x = x_next
    return x, records


def cmd_sample(args):
    if args.repair_step >= ps.STEPS or args.repair_step < -1 or args.hold < 0 or args.strength <= 0:
        raise SystemExit("--repair-step is -1 or a sampler step 0 to 31; --hold 0 or more; --strength above 0")
    folder = ps.run_dir(args)
    nets, encoder = ps.load_three(args)
    model, record = pi.load_interaction(args.checkpoint)
    empty01 = ps.load_mean_empty(args.mean_empty)
    empty_model = (empty01 * 255.0 - 128.0) / 127.5                              # the inverse of the encoder's decode
    empty_model = empty_model.permute(2, 0, 1).contiguous()
    prior, prior_centres = centre_prior(args.prior_split, empty01)
    t = ps.sigmas()
    counts = ps.parse_counts(args.counts)
    rows, begin = [], time.time()
    (folder / "repairs.jsonl").unlink(missing_ok=True)
    for k in counts:
        for batch in ps.batches(ps.seeds_for(args, k), args.batch):
            x, _ = ps.starting_noise(batch)
            denoise = pi.interaction_denoiser(nets, model, k, len(batch), applications=APPLICATIONS)
            x, recs = repaired_heun(denoise, x, t, k, batch, encoder, empty01, empty_model, prior, args, folder)
            ps.save(ps.to_uint8(encoder, x), folder / f"count-{k}", batch)
            with open(folder / "repairs.jsonl", "a") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            rows += recs
    seconds = time.time() - begin
    kinds = {}
    for r in rows:
        for a in r.get("actions", []):
            kinds[a["kind"]] = kinds.get(a["kind"], 0) + 1
    evals = [r["evaluations"] for r in rows]
    summary = {"stage": "p1x-layout-repair", "checkpoint": str(args.checkpoint), "checkpoint_update": record.get("update"),
               "delta_applications": APPLICATIONS, "repair_step": args.repair_step,
               "sigma_repair_step": None if args.repair_step < 0 else round(float(t[args.repair_step]), 4),
               "hold": args.hold, "strength": args.strength, "dry_run": args.dry_run,
               "preview_steps": args.preview_steps,
               "preview_step_indices": None if args.repair_step < 0 else preview_steps(args.repair_step, args.preview_steps),
               "would_repair": sum(bool(r.get("would_repair")) for r in rows), "remove_extra": not args.keep_extra, "gap": GAP,
               "prior_radius": PRIOR_RADIUS, "prior_centres": prior_centres, "prior_split": str(args.prior_split),
               "counts": counts, "cases": len(rows), "repaired": sum(r["repaired"] for r in rows),
               "repaired_per_count": {k: sum(r["repaired"] for r in rows if r["count"] == k) for k in counts},
               "actions": kinds,
               "evaluations_per_case_mean": round(float(np.mean(evals)), 4), "evaluations_base": EVALS_BASE,
               "expert_calls_per_case_mean": round(float(np.mean(evals)) * EXPERT_CALLS_PER_EVAL, 3),
               "delta_calls_per_case_mean": round(float(np.mean(evals)) * DELTA_CALLS_PER_EVAL, 3),
               "seed_choice": {"seeds": args.seeds, "split": args.split, "set": args.set, "side": args.side, "limit": args.limit},
               "seconds": round(seconds, 1), "seconds_per_picture": round(seconds / max(1, len(rows)), 4), "device": ps.device_name()}
    (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    ps.log_json(folder, "timing", summary)
    make_sheet(folder)


def make_sheet(folder, n=16):
    """repair-sheet.png: up to n repaired cases spread over the counts, one row each: D at step r, the look-ahead preview (its red and
    blue counts under it), the edited D', D re-evaluated after the shift, and the final picture."""
    folder = Path(folder)
    rows = [json.loads(line) for line in open(folder / "repairs.jsonl")] if (folder / "repairs.jsonl").exists() else []
    rep = [r for r in rows if r.get("repaired")]
    if not rep:
        return
    by_k = {}
    for r in rep:
        by_k.setdefault(r["count"], []).append(r)
    chosen, i = [], 0
    while len(chosen) < n and any(i < len(v) for v in by_k.values()):     # round robin over counts, in seed order
        for k in sorted(by_k):
            if i < len(by_k[k]) and len(chosen) < n:
                chosen.append(by_k[k][i])
        i += 1
    paths, labels = [], []
    for r in chosen:
        stem = folder / "repairs" / f"count-{r['count']}" / f"{r['seed']:06d}"
        what = "+".join(f"{a['kind'][:3]}-{a['colour'][0]}" for a in r["actions"])
        for part, label in (("before", f"k{r['count']} {r['seed']}"), ("preview", "preview " + "".join(map(str, r["preview_counts"]))),
                            ("edited", what[:14]), ("after", "after shift"), (None, "final")):
            paths.append(Path(f"{stem}-{part}.png") if part else folder / f"count-{r['count']}" / f"{r['seed']:06d}.png")
            labels.append(label)
    ps.sheet(paths, 5, scale=2, labels=labels).save(folder / "repair-sheet.png")


def cmd_sheet(args):
    make_sheet(ps.run_dir(args))


def cmd_tune_split(args):
    folder = ps.run_dir(args)
    split = json.loads(Path(args.split).read_text())
    out = {"rule": f"tuning touching seeds in seed order after the first {args.skip} per count (the screen's cases), at most "
                   f"{args.take} per count; from {args.split}", "tuning": {}}
    for k in ps.COUNTS:
        seeds = sorted(split["tuning"][f"count-{k}"]["touching"])[args.skip:args.skip + args.take]
        out["tuning"][f"count-{k}"] = {"touching": seeds, "apart": []}
    path = folder / "split-tune.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"split": str(path), **{c: len(v["touching"]) for c, v in out["tuning"].items()}}), flush=True)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ps.PAPER1_ROOT))
    p.add_argument("--red-net", default=str(ps.RED_NET))
    p.add_argument("--blue-net", default=str(ps.BLUE_NET))
    p.add_argument("--empty-net", default=str(ps.EMPTY_NET))
    p.add_argument("--edm2", default=str(ps.EDM2_DIR))
    p.add_argument("--batch", type=int, default=ps.BATCH)
    p.add_argument("--checkpoint", default=str(CHECKPOINT))
    p.add_argument("--counts", default="1,2,3")
    p.add_argument("--seeds")
    p.add_argument("--split")
    p.add_argument("--set", choices=ps.SEED_SETS)
    p.add_argument("--side", choices=["touching", "apart"], default="touching")
    p.add_argument("--limit", type=int)
    p.add_argument("--repair-step", type=int, default=REPAIR_STEP, help="sampler step r of the repair; -1 turns it off")
    p.add_argument("--preview-steps", type=int, default=PREVIEW_STEPS, help="Euler steps of the look-ahead from r to sigma 0")
    p.add_argument("--dry-run", action="store_true", help="read and plan the repair at step r, change nothing (Method A's pictures)")
    p.add_argument("--hold", type=int, default=HOLD, help="steps from r over which D is pulled onto the repaired picture (0: none)")
    p.add_argument("--strength", type=float, default=1.0, help="x_r += strength * (D' - D); 1 re-noises D' with the held noise")
    p.add_argument("--keep-extra", action="store_true", help="do not remove extra objects (adding missing ones only)")
    p.add_argument("--mean-empty", default=str(pcr.MEAN_EMPTY))
    p.add_argument("--prior-split", default=str(SPLIT), help="split.json whose check set's lone pictures give the allowed centres")
    p = sub.add_parser("tune-split")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ps.PAPER1_ROOT))
    p.add_argument("--split", default=str(SPLIT))
    p.add_argument("--skip", type=int, default=128)
    p.add_argument("--take", type=int, default=48)
    p = sub.add_parser("sheet")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ps.PAPER1_ROOT))
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"sample": cmd_sample, "tune-split": cmd_tune_split, "sheet": cmd_sheet}[args.stage](args)


if __name__ == "__main__":
    main()
