#!/usr/bin/env python3
"""Paper 1, queue items P1-ah, P1-ai, P1-aj and the P1-al hook: the best version's sampler with four switches.

The best version, "B442" (supervisor page, 2026-12-02 02:00 and 02:20 UTC): the correction trained with the object-centre head
(paper1-methodA-joint4-w192-u48k-centre/interaction.pt), applied twice per step, with layout repair at sampler step 14 held for 8
steps (paper1_layout_repair.py at commit 20d1c4da; 442 of 626 evaluation cases with both counts right by blind count). This file
imports paper1_layout_repair.py, paper1_interaction.py and paper1_sample.py and changes none of them. Its sampler is
paper1_layout_repair.repaired_heun generalised; with every switch at its default it runs the same operations in the same order and
gives B442's pictures (the identity check: subcommand `same`, against paper1-p1af-centre-repair-c<k>/rows).

The four switches of `sample`:

  --repair-steps 14,18 (P1-ah, repair twice). Layout repair at each listed sampler step, the same rule at each (look-ahead preview of
      the finished picture, count each colour, copy a median-size object into free floor space for a missing one, blank the smallest
      for an extra one, shift the noisy state by the edit, hold the edited pixels for --hold steps). At a later repair step the
      preview and the edit start from the denoised picture the sampler actually uses there, so an earlier repair's held pixels are
      part of it. The noisy state is shifted by (edited picture minus the model's own prediction), as at the first repair. A case
      repaired again holds to its newest edited picture over the union of its still-active held pixels and the new edits, for --hold
      steps from the new repair; a case not repaired again keeps its earlier hold to its end. Default "14" is B442.

  --counter learned (P1-ai). A small convolutional network (CentreCounter below) reads a 64 by 64 picture and returns, per colour, a
      map of object centres; its peaks are the objects. Inside the repair it replaces the colour-blob counter's decision: the count of
      a colour is its number of peaks, and the pixels of each object are that colour's pixels nearest each peak (within
      REGION_RADIUS pixels), so two touching same-colour objects the blob counter reads as one are two. A missing object is a copy of
      the median-size peak region; an extra one is the smallest peak region, blanked. Placement, growth, shift and hold are
      paper1_layout_repair's. Default "blob" is B442 (paper1_count_read's rules on the preview).
      Training data (counter-data): every joint and mixed-count render with its scene file and per-object masks (paper1-render-joint2,
      -joint3, -joint4, paper1-first-render-joint, paper1-render-mixed-r<a>b<b>), squashed to 64 pixels with the experts' own
      Lanczos squash; an object's centre is the mean of its visible mask pixels (mask cover at least 0.5, as paper1_centre_maps.py);
      an object with no visible pixel has no centre and is not counted. Renders split by index: index mod 10 = 0 held out (test),
      = 1 validation (the peak threshold is chosen there), the rest train. Training adds preview-like blur and noise.
      counter-check reports agreement with true counts per colour on the held-out renders (bar 0.95), on the 384 hand-counted check
      pictures of the P1-x blind sheet (the reviewers' counts), and on step-14 and step-18 previews of the same 192 check cases drawn
      by `sample --save-previews` (truth: the reviewers' count of the finished picture), each beside the blob counter.

  --tries N (P1-aj, best of N on top). N tries per case; try j starts from seed + 1,000,000 times j (dial probe D3). Each try is the
      full sampler above. At --pick-step (22) the step's first clean-picture prediction (before any hold, rounded to 8 bits as a saved
      picture) is counted, and the chosen picture is the first try whose (red, blue) count there equals the asked count, try 0 when
      none does (D3's rule). --pick-counter blob (default, D3's counter) or learned chooses which folder is the run's own; both picks
      are written (pick-blob/, pick-learned/ when the learned counter is loaded) with every try's picture under tries/try-<j>/.
      Compute per picture is N times one try's evaluations, reported in summary.json; finishing only the chosen try from step 22
      would cost N times the evaluations to step 22 plus one try's remaining steps, also reported.

  --correction {centre,slots,global} (P1-al hook). centre: --checkpoint through paper1_interaction (default, B442). slots: the
      object-slot correction (paper1_slots.load_slots, --correction-checkpoint, default paper1-p1y-slots/interaction.pt) through the
      same twice-per-step denoiser. global: the global branch over its own frozen correction (paper1_global_branch.load_composite,
      default paper1-p1ae-global-branch/g.pt; that branch was trained over Method A's correction, not the centre head's), through its
      own two-pass chain. Each stacks with every switch above.
      layout (D11, paper1_d11_layout.py): --checkpoint as a LayoutNet (a D11 checkpoint, or an ordinary correction checkpoint with
      the layout input at zero, the identity) through the same twice-per-step denoiser, with --layout given: each case is given
      paper1_d11_layout.layouts_for(k, its seed), the centre map of a training scene of its count, held on the network for every
      call on its batch (each call here is on all of the batch's pictures; with --tries the layout follows the case's base seed);
      --layout none: no layout, the second arm. The scenes given are listed in summary.json (layout_scenes).

Other subcommands:
  same            pixel comparison of two picture folders (the identity check).
  counter-data    builds the counter's training arrays (CPU).
  counter-train   trains the counter and picks its peak threshold on the validation renders.
  counter-check   the counter's validation numbers.

Outputs (sample) in <root>/<run>/: count-<k>/<seed:06d>.png, repairs.jsonl (one row per case and try), summary.json, timing.jsonl,
repair images under repairs/ (single repair step: paper1_layout_repair's names; several: <seed>-s<step>-<part>.png), previews/
(--save-previews), tries/ and pick-*/ (--tries above 1).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_count_read as pcr  # noqa: E402
import paper1_layout_repair as lr  # noqa: E402

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
B442_CHECKPOINT = ROOT / "paper1-methodA-joint4-w192-u48k-centre" / "interaction.pt"
SLOTS_CHECKPOINT = ROOT / "paper1-p1y-slots" / "interaction.pt"
GLOBAL_CHECKPOINT = ROOT / "paper1-p1ae-global-branch" / "g.pt"
COUNTER_DIR = ROOT / "paper1-p1ai-counter"
TRY_OFFSET = 1_000_000        # dial probe D3: try j starts from seed + TRY_OFFSET * j
PICK_STEP = 22                # D3: the first step where 0.9 of seeds hold their final counts
REGION_RADIUS = 8             # learned counter: a colour pixel belongs to its nearest peak within this many pixels
BLOB = 1.5                    # centre-map bump width in pixels (paper1_centre_maps.BLOB)
COVER = 0.5                   # a mask pixel is an object's when at least half covered (paper1_centre_maps.COVER)
RENDER_SETS = [("joint2", ROOT / "paper1-render-joint2/renders/joint"), ("joint3", ROOT / "paper1-render-joint3/renders/joint"),
               ("joint4", ROOT / "paper1-render-joint4/renders/joint"), ("first", ROOT / "paper1-first-render-joint/renders/joint")] + \
              [(f"mixed-{s}", ROOT / f"paper1-render-mixed-{s}/renders/mixed-{s}")
               for s in ("r1b2", "r1b3", "r2b1", "r2b3", "r3b1", "r3b2")]
BLIND_SHEET = ROOT / "paper1-p1x-blind-sheet"     # 384 check pictures (Method A and layout repair, 192 cases) with reviewers' counts


# ---------------------------------------------------------------------------------------------------------------------------------------
# The learned counter (P1-ai)


class CentreCounter(nn.Module):
    """A small U-Net: picture (n, 3, 64, 64) on 0 to 1 and its difference from the mean empty scene in, logits of two centre maps
    (red, blue) at 64 by 64 out."""

    def __init__(self, w=32):
        super().__init__()

        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU(),
                                 nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU())
        self.e1, self.e2, self.e3 = block(6, w), block(w, 2 * w), block(2 * w, 4 * w)
        self.mid = block(4 * w, 4 * w)
        self.d2, self.d1 = block(6 * w, 2 * w), block(3 * w, w)
        self.out = nn.Conv2d(w, 2, 1)
        nn.init.constant_(self.out.bias, -4.0)
        self.register_buffer("empty", torch.zeros(3, 64, 64))

    def forward(self, img):
        x = torch.cat([img * 2 - 1, (img - self.empty) * 4], 1)
        a = self.e1(x)
        b = self.e2(F.avg_pool2d(a, 2))
        c = self.mid(self.e3(F.avg_pool2d(b, 2)))
        b = self.d2(torch.cat([F.interpolate(c, scale_factor=2), b], 1))
        a = self.d1(torch.cat([F.interpolate(b, scale_factor=2), a], 1))
        return self.out(a)


def peaks(heat, thr):
    """Local maxima (3 by 3) above thr of heat (n, 2, 64, 64) on 0 to 1: per picture, per colour, a list of (y, x)."""
    hm = F.max_pool2d(heat, 3, 1, 1)
    keep = (heat == hm) & (heat > thr)
    out = []
    for i in range(len(heat)):
        out.append([[tuple(int(v) for v in p) for p in torch.nonzero(keep[i, c]).tolist()] for c in range(2)])
    return out


class LearnedCounter:
    def __init__(self, path):
        ck = torch.load(path, map_location="cpu")
        self.net = CentreCounter(ck["width"])
        self.net.load_state_dict(ck["net"])
        self.net = self.net.to(DEV).eval().requires_grad_(False)
        self.thr = ck["threshold"]
        self.path = str(path)

    @torch.no_grad()
    def read(self, p01, batch=256):
        """p01 (n, 64, 64, 3) numpy or tensor on 0 to 1: per picture [[red peaks], [blue peaks]]."""
        x = torch.as_tensor(np.asarray(p01), dtype=torch.float32).permute(0, 3, 1, 2)
        out = []
        for i in range(0, len(x), batch):
            out += peaks(torch.sigmoid(self.net(x[i:i + batch].to(DEV))).cpu(), self.thr)
        return out

    def counts(self, p01):
        pk = self.read(p01)
        return [len(p[0]) for p in pk], [len(p[1]) for p in pk]


def peak_regions(mask, pk):
    """Split a colour's pixel mask (64, 64) among its peaks: each pixel to its nearest peak within REGION_RADIUS. One mask per peak."""
    if not pk:
        return []
    ys, xs = np.nonzero(mask)
    regions = [np.zeros((64, 64), bool) for _ in pk]
    if len(ys) == 0:
        return regions
    P = np.array(pk, float)
    d2 = (ys[:, None] - P[None, :, 0]) ** 2 + (xs[:, None] - P[None, :, 1]) ** 2
    near = d2.argmin(1)
    ok = d2.min(1) <= REGION_RADIUS ** 2
    for j in range(len(pk)):
        sel = ok & (near == j)
        regions[j][ys[sel], xs[sel]] = True
    return regions


def plan_repair_learned(p01, p_model, d_model, k, empty01, empty_model, prior, pk, remove_extra=True):
    """paper1_layout_repair.plan_repair with the learned counter's peaks `pk` ([red peaks, blue peaks]) deciding the counts and where
    each object is. Same placement, growth and blanking rules."""
    red, blue = pcr.colour_pixels(p01[None], empty01)
    red, blue = red[0], blue[0]
    front = (torch.as_tensor(p01) - torch.as_tensor(empty01)).abs().amax(-1).numpy() > pcr.FG
    regs = {"red": peak_regions(red, pk[0]), "blue": peak_regions(blue, pk[1])}
    record = {"preview_counts": [len(pk[0]), len(pk[1])], "counter": "learned",
              "preview_blob_counts": [len(lr.objects(red)), len(lr.objects(blue))],
              "preview_sizes": {c: sorted(int(o.sum()) for o in v) for c, v in regs.items()}, "actions": []}
    out, edited = d_model.clone(), np.zeros((64, 64), bool)
    occupied = ndimage.binary_dilation(front, lr.EIGHT, iterations=lr.GAP)
    every = [tuple(map(float, p)) for p in pk[0] + pk[1]]
    target = tuple(np.mean(every, 0)) if every else (32.0, 32.0)
    for colour, other in (("red", blue), ("blue", red)):
        have = regs[colour]
        usable = [o for o in have if o.sum() >= pcr.MIN_SIZE]
        if len(have) < k:
            if not usable:
                record["actions"].append({"colour": colour, "kind": "no-template", "missing": k - len(have)})
                continue
            src = sorted(usable, key=lambda o: o.sum())[len(usable) // 2]
            template = ndimage.binary_dilation(src, lr.EIGHT, iterations=lr.TEMPLATE_GROW) & front & ~other
            for _ in range(k - len(have)):
                shift = lr.place(template, occupied, prior, target)
                if shift is None:
                    record["actions"].append({"colour": colour, "kind": "no-room"})
                    break
                dy, dx = shift
                ys, xs = (torch.from_numpy(v) for v in np.nonzero(template))
                out[:, ys + dy, xs + dx] = p_model[:, ys, xs]
                new = np.zeros((64, 64), bool)
                new[ys.numpy() + dy, xs.numpy() + dx] = True
                edited |= new
                occupied |= ndimage.binary_dilation(new, lr.EIGHT, iterations=lr.GAP)
                cy, cx = lr.centre_of(new)
                record["actions"].append({"colour": colour, "kind": "add", "from": [round(v, 1) for v in lr.centre_of(src)],
                                          "to": [round(cy, 1), round(cx, 1)], "pixels": int(new.sum())})
        elif len(have) > k and remove_extra:
            extra = len(have) - k
            for comp in sorted(usable, key=lambda o: o.sum())[:extra]:
                gone = ndimage.binary_dilation(comp, lr.EIGHT, iterations=lr.REMOVE_GROW) & ~other
                ys, xs = (torch.from_numpy(v) for v in np.nonzero(gone))
                out[:, ys, xs] = empty_model[:, ys, xs]
                edited |= gone
                record["actions"].append({"colour": colour, "kind": "remove", "at": [round(v, 1) for v in lr.centre_of(comp)],
                                          "pixels": int(comp.sum())})
            if len(usable) < extra:
                record["actions"].append({"colour": colour, "kind": "no-pixels", "extra": extra - len(usable)})
    record["repaired"] = bool(edited.any())
    return out, edited, record


# ---------------------------------------------------------------------------------------------------------------------------------------
# The sampler


def parse_steps(text):
    if text is None or str(text).strip() in ("", "-1", "none"):
        return []
    steps = sorted({int(v) for v in str(text).split(",")})
    if any(s < 0 or s >= ps.STEPS for s in steps):
        raise SystemExit("--repair-steps are sampler steps 0 to 31, comma separated, or -1 for none")
    return steps


@torch.no_grad()
def best_heun(denoise, x, t, k, seeds, encoder, empty01, empty_model, prior, args, folder, counter=None, read_at=None,
              tag=""):
    """paper1_sample.heun's arithmetic with layout repair at every step in args.repair_steps (paper1_layout_repair.repaired_heun's
    lines when there is one repair step). read_at: a sampler step whose first clean-picture prediction (before holds) is returned
    as 8-bit pictures on 0 to 1, for best of N. Returns final x, records, and that read (or None)."""
    n = len(x)
    steps = parse_steps(args.repair_steps)
    many = len(steps) > 1
    records = [{"seed": int(s), "count": k, "repaired": False, "evaluations": lr.EVALS_BASE, "repairs": []} for s in seeds]
    hold_t = hold_m = None
    hold_from, hold_to = [-1] * n, [-1] * n
    save_prev = parse_steps(args.save_previews)
    read = None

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
                    out, edited, rec = plan_repair_learned(p01[j], preview[j].cpu(), d0[j].cpu(), k, empty01, empty_model, prior,
                                                           pks[j], not args.keep_extra)
                else:
                    out, edited, rec = lr.plan_repair(p01[j], preview[j].cpu(), d0[j].cpu(), k, empty01, empty_model, prior,
                                                      not args.keep_extra)
                records[j]["evaluations"] += extra
                rec = {"step": i, **rec}
                if rec["repaired"] and args.dry_run:
                    rec["repaired"], rec["would_repair"] = False, True
                records[j]["repairs"].append(rec)
                if len(records[j]["repairs"]) == 1:                      # the first repair's fields at the top, as repairs.jsonl had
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


def load_correction(args, nets):
    """The denoiser factory for the chosen correction: f(k, n) -> denoise (layout: f(k, n, seeds)), and a record of what was
    loaded."""
    if args.correction == "layout":
        import paper1_d11_layout as pdl
        model, rec = pdl.load_layout(args.checkpoint)
        loaded = {"correction": "layout", "checkpoint": str(args.checkpoint), "checkpoint_update": rec.get("update"),
                  "layout_in_trained": rec["layout_in_trained"], "layout": args.layout,
                  "layout_rule": "paper1_d11_layout.layouts_for(k, case seed): a training scene of count k by a fixed shuffle"
                  if args.layout == "given" else "no layout (net.layout None)", "layout_scenes": {}}

        def make(k, n, seeds):
            layout = None
            if args.layout == "given":
                layout, names = pdl.layouts_for(k, seeds)
                loaded["layout_scenes"].update({f"count-{k}/{int(s):06d}": nm for s, nm in zip(seeds, names)})
            return pdl.layout_denoiser(nets, model, k, n, layout, lr.APPLICATIONS)
        return make, loaded
    if args.correction == "centre":
        model, rec = pi.load_interaction(args.checkpoint)
        return (lambda k, n: pi.interaction_denoiser(nets, model, k, n, applications=lr.APPLICATIONS)), \
            {"correction": "centre", "checkpoint": str(args.checkpoint), "checkpoint_update": rec.get("update")}
    if args.correction == "slots":
        import paper1_slots as psl
        path = args.correction_checkpoint or SLOTS_CHECKPOINT
        model, rec = psl.load_slots(path)
        return (lambda k, n: pi.interaction_denoiser(nets, model, k, n, applications=lr.APPLICATIONS)), \
            {"correction": "slots", "checkpoint": str(path), "checkpoint_update": rec.get("update")}
    import paper1_global_branch as pgb
    path = args.correction_checkpoint or GLOBAL_CHECKPOINT
    composite, rec = pgb.load_composite(path)
    return (lambda k, n: pgb.denoiser(nets, composite, k, n)), \
        {"correction": "global", "checkpoint": str(path), "checkpoint_update": rec.get("update"),
         "delta_checkpoint": rec.get("delta_checkpoint"), "applications": rec.get("applications")}


def blob_counts(p01, empty01):
    rc, bc = pcr.count_objects(p01, empty01)
    return list(zip(rc, bc))


def cmd_sample(args):
    if args.hold < 0 or args.strength <= 0 or args.tries < 1:
        raise SystemExit("--hold 0 or more; --strength above 0; --tries 1 or more")
    steps = parse_steps(args.repair_steps)
    folder = ps.run_dir(args)
    nets, encoder = ps.load_three(args)
    make, loaded = load_correction(args, nets)
    counter = None
    if args.counter == "learned" or (args.tries > 1 and Path(args.counter_checkpoint).exists()):
        counter = LearnedCounter(args.counter_checkpoint)
    if args.pick_counter == "learned" and counter is None:
        raise SystemExit(f"--pick-counter learned needs {args.counter_checkpoint}")
    empty01 = ps.load_mean_empty(args.mean_empty)
    empty_model = ((empty01 * 255.0 - 128.0) / 127.5).permute(2, 0, 1).contiguous()
    prior, prior_centres = lr.centre_prior(args.prior_split, empty01)
    t = ps.sigmas()
    counts = ps.parse_counts(args.counts)
    rows, picks, begin = [], [], time.time()
    (folder / "repairs.jsonl").unlink(missing_ok=True)
    best_of = args.tries > 1
    for k in counts:
        for batch in ps.batches(ps.seeds_for(args, k), args.batch):
            finals, reads = [], []
            for j in range(args.tries):
                seeds_j = [s + TRY_OFFSET * j for s in batch]
                x, _ = ps.starting_noise(seeds_j)
                denoise = make(k, len(batch), batch) if args.correction == "layout" else make(k, len(batch))
                x, recs, read = best_heun(denoise, x, t, k, seeds_j, encoder, empty01, empty_model, prior, args, folder, counter,
                                          read_at=args.pick_step if best_of else None)
                pics = ps.to_uint8(encoder, x)
                for r, s in zip(recs, batch):
                    r.update({"try": j, "base_seed": int(s)})
                if best_of:
                    ps.save(pics, folder / "tries" / f"try-{j}" / f"count-{k}", seeds_j)
                    rd = {"blob": blob_counts(read, empty01)}
                    if counter is not None:
                        rc, bc = counter.counts(read)
                        rd["learned"] = list(zip(rc, bc))
                    for r, m in zip(recs, range(len(batch))):
                        r["pick_read"] = {c: list(v[m]) for c, v in rd.items()}
                    reads.append(rd)
                    finals.append(pics)
                else:
                    ps.save(pics, folder / f"count-{k}", batch)
                with open(folder / "repairs.jsonl", "a") as f:
                    for r in recs:
                        f.write(json.dumps(r) + "\n")
                rows += recs
            if best_of:
                for name in reads[0]:
                    pick = [next((j for j in range(args.tries) if tuple(reads[j][name][m]) == (k, k)), 0)
                            for m in range(len(batch))]
                    chosen = np.stack([finals[pick[m]][m] for m in range(len(batch))])
                    ps.save(chosen, folder / f"pick-{name}" / f"count-{k}", batch)
                    if name == args.pick_counter:
                        ps.save(chosen, folder / f"count-{k}", batch)
                    for m, s in enumerate(batch):
                        picks.append({"seed": int(s), "count": k, "counter": name, "try": pick[m]})
    if picks:
        (folder / "picks.json").write_text(json.dumps(picks) + "\n")
    seconds = time.time() - begin
    kinds = {}
    for r in rows:
        for rep in r.get("repairs", []):
            for a in rep.get("actions", []):
                kinds[a["kind"]] = kinds.get(a["kind"], 0) + 1
    cases = len(rows) // args.tries
    evals = float(np.sum([r["evaluations"] for r in rows])) / max(1, cases)
    one_try = float(np.mean([r["evaluations"] for r in rows])) if rows else 0.0
    to_pick = 2 * args.pick_step + (sum(1 for s in steps if s < args.pick_step) * (args.preview_steps - 1))
    summary = {"stage": "p1-best-sampler", **loaded, "delta_applications": lr.APPLICATIONS, "repair_steps": steps,
               "sigma_repair_steps": [round(float(t[s]), 4) for s in steps], "hold": args.hold, "strength": args.strength,
               "counter": args.counter, "counter_checkpoint": counter.path if counter else None,
               "counter_threshold": counter.thr if counter else None, "dry_run": args.dry_run, "preview_steps": args.preview_steps,
               "save_previews": parse_steps(args.save_previews), "remove_extra": not args.keep_extra,
               "tries": args.tries, "try_offset": TRY_OFFSET, "pick_step": args.pick_step if best_of else None,
               "pick_counter": args.pick_counter if best_of else None,
               "pick_rule": "first try whose (red, blue) count in the pick step's first clean-picture prediction is (k, k); try 0 "
                            "when none" if best_of else None,
               "pick_try_histogram": {name: {str(j): sum(1 for p in picks if p["counter"] == name and p["try"] == j)
                                             for j in range(args.tries)} for name in {p["counter"] for p in picks}},
               "prior_centres": prior_centres, "counts": counts, "cases": cases,
               "repaired_tries": sum(r["repaired"] for r in rows), "actions": kinds,
               "evaluations_per_picture": round(evals, 3), "evaluations_per_try_mean": round(one_try, 3),
               "evaluations_base": lr.EVALS_BASE,
               "evaluations_if_only_chosen_finished": round(args.tries * to_pick + (one_try - to_pick), 1) if best_of else None,
               "expert_calls_per_picture": round(evals * lr.EXPERT_CALLS_PER_EVAL, 2),
               "delta_calls_per_picture": round(evals * lr.DELTA_CALLS_PER_EVAL, 2),
               "seed_choice": {"seeds": args.seeds, "split": args.split, "set": args.set, "side": args.side, "limit": args.limit},
               "seconds": round(seconds, 1), "seconds_per_picture": round(seconds / max(1, cases), 4), "device": ps.device_name()}
    (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    ps.log_json(folder, "timing", summary)
    if len(steps) == 1 and not best_of:
        lr.make_sheet(folder)


# ---------------------------------------------------------------------------------------------------------------------------------------
# Identity check


def cmd_same(args):
    a, b = Path(args.a), Path(args.b)
    out, total = {}, {"pictures": 0, "identical": 0, "max_grey_diff": 0, "pixels_differing": 0}
    for k in ps.parse_counts(args.counts):
        names = sorted(p.name for p in (a / f"count-{k}").glob("*.png"))
        same = diff_px = mx = 0
        for nm in names:
            x = np.asarray(Image.open(a / f"count-{k}" / nm)).astype(int)
            y = np.asarray(Image.open(b / f"count-{k}" / nm)).astype(int)
            d = np.abs(x - y)
            same += int(d.max() == 0)
            diff_px += int((d.max(-1) > 0).sum())
            mx = max(mx, int(d.max()))
        out[f"count-{k}"] = {"pictures": len(names), "identical": same, "max_grey_diff": mx, "pixels_differing": diff_px}
        for kk in total:
            total[kk] = max(total[kk], out[f"count-{k}"][kk]) if kk == "max_grey_diff" else total[kk] + out[f"count-{k}"][kk]
    res = {"a": str(a), "b": str(b), "total": total, **out}
    print(json.dumps(res, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------------------------
# Counter data, training and checks


def _one_render(job):
    name, folder, stem = job
    sys.path.insert(0, str(HERE.parent / "method_search"))
    from clevr_data import to_64
    scene = json.loads((folder / "scenes" / f"{stem}.json").read_text())
    masks = np.load(folder / "masks" / f"{stem}.npz")["masks"].astype(np.float32) / 255.0 >= COVER
    img = np.round(to_64(folder / "images" / f"{stem}.png") * 255).astype(np.uint8)
    cols = [o["color"] for o in scene["objects"]]
    centres, asked = [[], []], [cols.count("red"), cols.count("blue")]
    for col, m in zip(cols, masks):
        if col not in ("red", "blue") or not m.any():
            continue
        cy, cx = np.argwhere(m).mean(0)
        centres[0 if col == "red" else 1].append((float(cy), float(cx)))
    return img, centres, asked


def cmd_counter_data(args):
    from multiprocessing import Pool
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs, meta = [], []
    for name, folder in RENDER_SETS:
        stems = sorted(p.stem for p in (folder / "scenes").glob("*.json"))
        stems = [s for s in stems if (folder / "images" / f"{s}.png").exists() and (folder / "masks" / f"{s}.npz").exists()]
        for s in stems:
            idx = int(s.rsplit("_", 1)[1])
            jobs.append((name, folder, s))
            meta.append({"set": name, "index": idx, "split": "test" if idx % 10 == 0 else "val" if idx % 10 == 1 else "train"})
    with Pool(args.workers) as pool:
        res = pool.map(_one_render, jobs, chunksize=64)
    imgs = np.stack([r[0] for r in res])
    data = {"images": torch.from_numpy(imgs), "centres": [r[1] for r in res], "asked": [r[2] for r in res], "meta": meta,
            "rule": "index mod 10 = 0 test, = 1 validation, else train; centre = mean visible mask pixel (cover >= 0.5)"}
    torch.save(data, out_dir / "data.pt")
    per = {}
    for m in meta:
        per.setdefault(m["set"], {"train": 0, "val": 0, "test": 0})[m["split"]] += 1
    print(json.dumps({"renders": len(meta), "per_set": per, "hidden_objects": int(sum(sum(a) for a in data["asked"]) -
                                                                                   sum(len(c[0]) + len(c[1]) for c in data["centres"]))}))


def centre_targets(centres, flip):
    """Gaussian bump maps (2, 64, 64), peak 1 at each object's rounded centre (CenterNet's target)."""
    yy, xx = np.mgrid[0:64, 0:64]
    m = np.zeros((2, 64, 64), np.float32)
    for c in range(2):
        for cy, cx in centres[c]:
            if flip:
                cx = 63 - cx
            ry, rx = int(round(cy)), int(round(cx))
            m[c] = np.maximum(m[c], np.exp(-((yy - ry) ** 2 + (xx - rx) ** 2) / (2 * BLOB ** 2)))
    return m


def augment(x, gen):
    """Preview-like damage on a batch (n, 3, 64, 64) on 0 to 1: blur of random width, additive noise, small contrast change."""
    n = len(x)
    out = x.clone()
    for i in range(n):
        if torch.rand(1, generator=gen).item() < 0.7:
            s = 0.3 + 1.2 * torch.rand(1, generator=gen).item()
            r = int(np.ceil(2.5 * s))
            k = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32) ** 2 / (2 * s * s))
            k = (k / k.sum()).to(x.device)
            o = F.conv2d(F.pad(out[i:i + 1], (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
            out[i:i + 1] = F.conv2d(F.pad(o, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)
    noise = torch.randn(out.shape, generator=gen).to(x.device) * (0.04 * torch.rand(n, 1, 1, 1, generator=gen)).to(x.device)
    c = (0.85 + 0.3 * torch.rand(n, 1, 1, 1, generator=gen)).to(x.device)
    mean = out.mean((1, 2, 3), keepdim=True)
    return ((out - mean) * c + mean + noise).clamp(0, 1)


def focal(logits, target):
    """CenterNet's penalty-reduced focal loss (alpha 2, beta 4), averaged over the number of centres."""
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    neg = 1 - pos
    lp = torch.log(p) * (1 - p) ** 2 * pos
    ln = torch.log(1 - p) * p ** 2 * (1 - target) ** 4 * neg
    return -(lp.sum() + ln.sum()) / pos.sum().clamp(min=1)


def true_counts(centres):
    return [(len(c[0]), len(c[1])) for c in centres]


@torch.no_grad()
def heat_of(net, imgs, batch=512):
    hs = []
    for i in range(0, len(imgs), batch):
        hs.append(torch.sigmoid(net(imgs[i:i + batch].to(DEV))).cpu())
    return torch.cat(hs)


def agreement(pred, truth):
    """Per-colour exact agreement share, both-colours share, and n."""
    pred, truth = np.array(pred), np.array(truth)
    return {"per_colour": round(float((pred == truth).mean()), 4), "both": round(float((pred == truth).all(1).mean()), 4),
            "red": round(float((pred[:, 0] == truth[:, 0]).mean()), 4), "blue": round(float((pred[:, 1] == truth[:, 1]).mean()), 4),
            "n": int(len(truth))}


def cmd_counter_train(args):
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    out_dir = Path(args.out)
    data = torch.load(out_dir / "data.pt")
    imgs = data["images"].permute(0, 3, 1, 2).float() / 255.0
    split = np.array([m["split"] for m in data["meta"]])
    tr, va = np.nonzero(split == "train")[0], np.nonzero(split == "val")[0]
    empty01 = ps.load_mean_empty(args.mean_empty)
    net = CentreCounter(args.width)
    net.empty.copy_(torch.as_tensor(empty01).permute(2, 0, 1))
    net = net.to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    total = args.epochs * (len(tr) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=total, pct_start=0.05)
    step, log, begin = 0, [], time.time()
    for ep in range(args.epochs):
        perm = tr[torch.randperm(len(tr), generator=gen).numpy()]
        net.train()
        for b in range(len(tr) // args.batch):
            ids = perm[b * args.batch:(b + 1) * args.batch]
            flips = (torch.rand(len(ids), generator=gen) < 0.5).numpy()
            x = imgs[ids].clone()
            x[flips] = x[flips].flip(-1)
            y = torch.from_numpy(np.stack([centre_targets(data["centres"][i], f) for i, f in zip(ids, flips)]))
            x = augment(x.to(DEV), gen)
            loss = focal(net(x), y.to(DEV))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
        net.eval()
        h = heat_of(net, imgs[va])
        truth = true_counts([data["centres"][i] for i in va])
        row = {"epoch": ep, "loss": round(float(loss), 4), "seconds": round(time.time() - begin, 1)}
        for thr in (0.3, 0.4, 0.5):
            pk = peaks(h, thr)
            row[f"val_per_colour@{thr}"] = agreement([(len(p[0]), len(p[1])) for p in pk], truth)["per_colour"]
        print(json.dumps(row), flush=True)
        log.append(row)
    h = heat_of(net, imgs[va])
    truth = true_counts([data["centres"][i] for i in va])
    grid = {}
    for thr in np.round(np.arange(0.1, 0.81, 0.05), 2):
        pk = peaks(h, float(thr))
        grid[float(thr)] = agreement([(len(p[0]), len(p[1])) for p in pk], truth)["per_colour"]
    best = max(grid, key=lambda v: (grid[v], -abs(v - 0.4)))
    torch.save({"net": {k: v.cpu() for k, v in net.state_dict().items()}, "width": args.width, "threshold": best,
                "threshold_grid_val": grid, "log": log, "settings": vars(args) | {"out": str(out_dir)},
                "weights": sum(p.numel() for p in net.parameters())}, out_dir / "counter.pt")
    print(json.dumps({"threshold": best, "val_per_colour": grid[best], "weights": sum(p.numel() for p in net.parameters()),
                      "seconds": round(time.time() - begin, 1)}))


def blind_labels(sheet=BLIND_SHEET):
    """Settled reviewers' counts on the P1-x blind sheet: {path: (red, blue)}; the first reviewer's call per picture."""
    key = {e["picture"]: e for e in json.loads((sheet / "key.json").read_text())["key"]}
    out = {}
    for f in sorted((sheet / "calls").glob("calls-r*.csv")):
        for line in f.read_text().splitlines()[1:]:
            parts = line.split(",")
            if len(parts) < 3 or not parts[1].strip() or not parts[2].strip() or parts[0] not in key:
                continue
            e = key[parts[0]]
            out.setdefault(e["path"], {"red": int(parts[1]), "blue": int(parts[2]), "row": e["row"], "seed": e["seed"],
                                       "count": e["count"]})
    return out


def cmd_counter_check(args):
    out_dir = Path(args.out)
    counter = LearnedCounter(out_dir / "counter.pt")
    empty01 = ps.load_mean_empty(args.mean_empty)
    res = {"counter": str(out_dir / "counter.pt"), "threshold": counter.thr, "bar": "per-colour agreement with true counts >= 0.95"}
    # 1. held-out renders
    data = torch.load(out_dir / "data.pt")
    te = [i for i, m in enumerate(data["meta"]) if m["split"] == "test"]
    p01 = data["images"][te].float() / 255.0
    truth = true_counts([data["centres"][i] for i in te])
    asked = [tuple(data["asked"][i]) for i in te]
    lc = list(zip(*counter.counts(p01)))
    bc = blob_counts(p01, empty01)
    res["heldout_renders"] = {"learned_vs_visible": agreement(lc, truth), "blob_vs_visible": agreement(bc, truth),
                              "learned_vs_all_objects": agreement(lc, asked), "blob_vs_all_objects": agreement(bc, asked)}
    per_set = {}
    for name in sorted({data["meta"][i]["set"] for i in te}):
        sel = [j for j, i in enumerate(te) if data["meta"][i]["set"] == name]
        per_set[name] = {"learned": agreement([lc[j] for j in sel], [truth[j] for j in sel])["per_colour"],
                         "blob": agreement([bc[j] for j in sel], [truth[j] for j in sel])["per_colour"], "n": len(sel)}
    res["heldout_renders"]["per_set_per_colour"] = per_set
    # 2. hand-counted generated pictures (P1-x blind sheet, check set)
    labels = blind_labels()
    paths = sorted(labels)
    pics = pcr.load_paths(paths)
    truth = [(labels[p]["red"], labels[p]["blue"]) for p in paths]
    lc, bc = list(zip(*counter.counts(pics))), blob_counts(pics, empty01)
    res["blind_check_pictures"] = {"learned": agreement(lc, truth), "blob": agreement(bc, truth),
                                   "by_row": {row: {"learned": agreement([lc[i] for i, p in enumerate(paths) if labels[p]["row"] == row],
                                                                         [truth[i] for i, p in enumerate(paths) if labels[p]["row"] == row]),
                                                    "blob": agreement([bc[i] for i, p in enumerate(paths) if labels[p]["row"] == row],
                                                                      [truth[i] for i, p in enumerate(paths) if labels[p]["row"] == row])}
                                              for row in sorted({labels[p]["row"] for p in paths})}}
    # 3. previews of the Method A check cases, against the reviewers' count of the finished picture
    if args.previews:
        pv = Path(args.previews)
        ma = {(labels[p]["count"], labels[p]["seed"]): (labels[p]["red"], labels[p]["blue"]) for p in paths
              if labels[p]["row"] == "methodA"}
        res["previews"] = {"folder": str(pv), "truth": "reviewers' (red, blue) count of the finished Method A picture"}
        fin_same = []
        for step_dir in sorted((pv / "previews").glob("step-*")):
            keys, files = [], []
            for (k, s) in sorted(ma):
                f = step_dir / f"count-{k}" / f"{s:06d}.png"
                if f.exists():
                    keys.append((k, s))
                    files.append(f)
            pics = pcr.load_paths(files)
            truth = [ma[key] for key in keys]
            lc, bc = list(zip(*counter.counts(pics))), blob_counts(pics, empty01)
            res["previews"][step_dir.name] = {"learned": agreement(lc, truth), "blob": agreement(bc, truth)}
        files = [pv / f"count-{k}" / f"{s:06d}.png" for (k, s) in sorted(ma)]
        if all(f.exists() for f in files):
            here = blob_counts(pcr.load_paths(files), empty01)
            orig = blob_counts(pcr.load_paths([ROOT.parent / "dial-probes" / "d3-blind" / "try-0" / f"count-{k}" / f"{s:06d}.png"
                                               for (k, s) in sorted(ma)]), empty01)
            res["previews"]["finals_blob_count_same_as_blind_pictures"] = [sum(a == b for a, b in zip(here, orig)), len(orig)]
    res["passes_bar_on_heldout_renders"] = res["heldout_renders"]["learned_vs_visible"]["per_colour"] >= 0.95
    (out_dir / "check.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--red-net", default=str(ps.RED_NET))
    p.add_argument("--blue-net", default=str(ps.BLUE_NET))
    p.add_argument("--empty-net", default=str(ps.EMPTY_NET))
    p.add_argument("--edm2", default=str(ps.EDM2_DIR))
    p.add_argument("--batch", type=int, default=ps.BATCH)
    p.add_argument("--correction", choices=["centre", "slots", "global", "layout"], default="centre")
    p.add_argument("--layout", choices=["given", "none"], default="given", help="--correction layout: each case's layout, or none")
    p.add_argument("--checkpoint", default=str(B442_CHECKPOINT), help="the correction for --correction centre")
    p.add_argument("--correction-checkpoint", help="the slots or global-branch checkpoint (defaults in the docstring)")
    p.add_argument("--counts", default="1,2,3")
    p.add_argument("--seeds")
    p.add_argument("--split")
    p.add_argument("--set", choices=ps.SEED_SETS)
    p.add_argument("--side", choices=["touching", "apart"], default="touching")
    p.add_argument("--limit", type=int)
    p.add_argument("--repair-steps", default=str(lr.REPAIR_STEP), help="comma-separated repair steps; -1 for none (default 14)")
    p.add_argument("--hold", type=int, default=8, help="steps each repair holds its edited pixels (B442: 8)")
    p.add_argument("--preview-steps", type=int, default=lr.PREVIEW_STEPS)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--keep-extra", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--counter", choices=["blob", "learned"], default="blob")
    p.add_argument("--counter-checkpoint", default=str(COUNTER_DIR / "counter.pt"))
    p.add_argument("--tries", type=int, default=1)
    p.add_argument("--pick-step", type=int, default=PICK_STEP)
    p.add_argument("--pick-counter", choices=["blob", "learned"], default="blob")
    p.add_argument("--save-previews", default=None, help="steps at which to save a look-ahead preview without changing anything")
    p.add_argument("--mean-empty", default=str(pcr.MEAN_EMPTY))
    p.add_argument("--prior-split", default=str(lr.SPLIT))
    p = sub.add_parser("same")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--counts", default="1,2,3")
    p.add_argument("--out")
    p.add_argument("--run", help="also write <root>/<run>/same.json")
    p.add_argument("--root", default=str(ROOT))
    p = sub.add_parser("counter-data")
    p.add_argument("--out", default=str(COUNTER_DIR))
    p.add_argument("--run", help="the counter folder under --root (in place of --out)")
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("counter-train")
    p.add_argument("--out", default=str(COUNTER_DIR))
    p.add_argument("--run", help="the counter folder under --root (in place of --out)")
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mean-empty", default=str(pcr.MEAN_EMPTY))
    p = sub.add_parser("counter-check")
    p.add_argument("--out", default=str(COUNTER_DIR))
    p.add_argument("--run", help="the counter folder under --root (in place of --out)")
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--previews", help="a sample run folder made with --save-previews on the 192 check cases (Method A)")
    p.add_argument("--mean-empty", default=str(pcr.MEAN_EMPTY))
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.stage.startswith("counter-") and args.run:
        args.out = str(Path(args.root) / args.run)
    if args.stage == "same" and args.run and not args.out:
        (Path(args.root) / args.run).mkdir(parents=True, exist_ok=True)
        args.out = str(Path(args.root) / args.run / "same.json")
    {"sample": cmd_sample, "same": cmd_same, "counter-data": cmd_counter_data, "counter-train": cmd_counter_train,
     "counter-check": cmd_counter_check}[args.stage](args)


if __name__ == "__main__":
    main()
