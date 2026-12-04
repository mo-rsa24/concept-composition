#!/usr/bin/env python3
"""Paper 1, P1-cc and P1-cd: count fixes driven by each colour expert's own count label (supervisor page, 2026-12-04 03:02 UTC,
"the count programme"; bars and predictions there).

A colour expert's count-difference map at a state x and noise level sigma is |D_c(x, sigma, told k') - D_c(x, sigma, told k)|,
summed over the three channels: where that expert's guess changes when it is told one more (k' = k + 1) or one fewer (k' = k - 1)
object. The experts' labels are counts 1 to 3, so one fewer at count 1 and one more at count 3 cannot be asked for.

  sample-swap (P1-cc, the per-colour local label swap)  B442's single-try sampler (paper1_counter_guide.guided_heun, which is
      paper1_best_sampler.best_heun line for line), with a hook after the first evaluation of each step from 10 to 20:
        1. the accurate counter (P1-ai) reads the corrected guess D_new, rounded to 8 bits as a saved picture;
        2. per picture and colour c, with p the counter's peaks of c and k the asked count:
             p > k and k >= 2: told one fewer. p < k and k <= 2: told one more. p > k at k = 1 and p < k at k = 3: logged as
             unreachable, nothing done. Otherwise nothing;
        3. for an acted colour: D_c(k') at the same x and sigma; mask = the count-difference map kept where it is at least half
           its maximum, grown by 2 pixels; for one fewer, also limited to colour c's pixels of D_new grown by 2 pixels (one more
           has no colour limit); D_c <- D_c + mask * (D_c(k') - D_c);
        4. D_new <- D_red' + D_blue' - D_empty + c, where c = D_new - (D_red + D_blue - D_empty) is the step's own correction,
           taken from the step's evaluation and NOT recomputed for the swapped guesses. The three expert guesses are evaluated
           again at x for this (they equal the ones inside the step's evaluation: same networks, inputs and batch);
        5. the step continues with the new D_new (x unchanged), including the repair at step 14 when it is on.
      A picture with no action keeps the step's D_new exactly. --repair on is B442's repair at step 14 held 8; --repair off has no
      repair. --swap off runs B442's lines only (the identity check). Records per case per step: each colour's action, mask
      pixels, the counter's peaks before and after.

  sample-maps (P1-cd, the repair placed by the experts' maps)  P1-bs's decision path (paper1_improved_sampler.py sample --rule
      late-remove: at step 14 paste min(k-b, k-l) copies only when both counters read a colour short; at step 18 remove the l-k
      learned objects of a colour the accurate counter reads as having extras), with where to paste and what to remove taken from
      the experts' maps at the planning step's x and sigma:
        paste: the strongest point of the colour expert's one-more map outside the preview's drawn pixels grown by GAP (B442's
          occupied area); the copy goes to the valid placement (in frame, touching nothing drawn) whose centre is nearest that
          point; B442's placement rule when the map has no point outside the occupied area or no placement is valid. No
          one-more map at count 3 (no label for 4): never short there by construction of the counts asked, B442's rule if so.
        remove: of the colour's learned objects (counter peak regions), those the one-fewer map covers most (sum of the map over
          the object's pixels), as many as the counter reads extra; at count 1 (no label for 0) the smallest, as P1-bs.
      --maps off delegates every decision to P1-bs's own rule (the identity check against paper1-p1bs-screen/rows).

  sample-agree (P1-cg)  P1-bs's path with one change: at step 18 a colour's learned objects are removed only when the blob
      counter, on the same step-18 preview, also reads that colour as over. --agree off is P1-bs (identity against its rows).
  sample-once (P1-ch)  the label swap decided once per case at step 14 from the accurate counter's read of the 4-step look-ahead
      preview, applied with that fixed decision at every evaluation of steps 14 to 20; one-more mask = the largest connected
      region of the half-maximum count-difference map, grown 2 pixels; no layout repair. --swap off is B442 with the repair off.
  sample-confident (P1-cl)  P1-bs's path with one change: at step 18 each of the objects P1-bs would remove (a colour's l-k
      smallest learned objects) is removed only if the accurate counter's sigmoid centre-map value at that object's peak is at
      least --threshold t; otherwise it is kept and logged. --threshold 0 is P1-bs (identity against its rows). Writes
      removal-log.json (removals made, skipped for low confidence, every peak value).
  choose-confident (P1-cl)  t from the check-case grid: highest counts right on the learned read among the t values whose too
      few is not above B442's on the same cases; ties to the higher t.

Cost: expert calls beyond B442's are counted per picture (summary.json "extra_expert_calls_per_picture"); one composed
evaluation is 3 expert calls and 2 correction calls.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_count_read as pcr  # noqa: E402
import paper1_layout_repair as lr  # noqa: E402
import paper1_best_sampler as pbs  # noqa: E402
import paper1_improved_sampler as pis  # noqa: E402
import paper1_counter_guide as pcg  # noqa: E402

ROOT = ps.PAPER1_ROOT
COUNTER = ROOT / "paper1-p1ai-counter" / "counter.pt"
STATE = {"extra_expert_calls": 0}


def to01(d):
    """Predicted pictures (n, 3, 64, 64) on -1 to 1 to (n, 64, 64, 3) on 0 to 1 through the 8-bit rounding of a saved picture."""
    return ((d.float() * 127.5 + 128).clip(0, 255).to(torch.uint8).float() / 255.0).permute(0, 2, 3, 1)


def grow(mask, px):
    """Boolean masks (m, 64, 64) grown by px pixels (square neighbourhood)."""
    return F.max_pool2d(mask.float()[:, None], 2 * px + 1, 1, px)[:, 0] > 0


def expert(nets, c, x, sv, k):
    STATE["extra_expert_calls"] += len(x)
    return nets[c](x, sv, ps.one_hot(k, len(x)))


def count_map(nets, c, x, sv, k, k2):
    """|D_c(k2) - D_c(k)| summed over channels, (n, 64, 64), and both guesses."""
    a, b = expert(nets, c, x, sv, k), expert(nets, c, x, sv, k2)
    return (b - a).abs().sum(1), a, b


# ---------------------------------------------------------------------------------------------------------------------------------------
# P1-cc


def wants(p, k):
    if p > k:
        return "fewer" if k >= 2 else "unreachable-too-many"
    if p < k:
        return "more" if k <= 2 else "unreachable-too-few"
    return "none"


def cc_hook(denoise, x, d, t_cur, i, k, records):
    counter, nets, empty01 = pcg.GUIDE["counter"], pcg.GUIDE["nets"], pcg.GUIDE["empty01"]
    n = len(x)
    p01 = to01(d)
    before = counter.read(p01.cpu().numpy())
    plan = [[wants(len(before[j][c]), k) for c in range(2)] for j in range(n)]
    acted = [j for j in range(n) if any(a in ("fewer", "more") for a in plan[j])]
    entries = [{"step": i, "actions": plan[j], "peaks_before": [len(before[j][0]), len(before[j][1])], "mask_pixels": [0, 0]}
               for j in range(n)]
    if acted:
        sv = t_cur.expand(n)
        d_r, d_b, d_e = pi.expert_guesses(nets, x, sv, ps.one_hot(k, n))
        STATE["extra_expert_calls"] += 3 * n
        plain = pi.combined(d_r, d_b, d_e)
        corr = d - plain
        guesses = [d_r.clone(), d_b.clone()]
        red, blue = pcr.colour_pixels(p01.cpu(), torch.as_tensor(empty01))
        colour_px = [torch.from_numpy(red).to(x.device), torch.from_numpy(blue).to(x.device)]
        for c in range(2):
            for direction, k2 in (("fewer", k - 1), ("more", k + 1)):
                idx = [j for j in acted if plan[j][c] == direction]
                if not idx:
                    continue
                alt = expert(nets, c, x[idx], sv[idx], k2)
                cur = guesses[c][idx]
                diff = (alt - cur).abs().sum(1)
                mask = diff >= 0.5 * diff.amax((1, 2), keepdim=True)
                mask = grow(mask, 2)
                if direction == "fewer":
                    mask = mask & grow(colour_px[c][idx], 2)
                guesses[c][idx] = cur + mask[:, None].float() * (alt - cur)
                for m, j in enumerate(idx):
                    entries[j]["mask_pixels"][c] = int(mask[m].sum())
        d = d.clone()
        d[acted] = pi.combined(guesses[0][acted], guesses[1][acted], d_e[acted]) + corr[acted]
        after = counter.read(to01(d[acted]).cpu().numpy())
        for m, j in enumerate(acted):
            entries[j]["peaks_after"] = [len(after[m][0]), len(after[m][1])]
    for j in range(n):
        records[j].setdefault("swap", []).append(entries[j])
    return x, d


def cmd_sample_swap(args, rest):
    base = pbs.build_parser().parse_args(["sample", "--run", args.run, "--root", args.root, "--repair-steps",
                                          "14" if args.repair == "on" else "-1"] + rest)
    if base.tries != 1 or base.counter != "blob" or base.hold != 8 or "--repair-steps" in rest:
        raise SystemExit("P1-cc is B442 single try (blob counter in the repair, hold 8); --repair on|off sets the repair step")
    run_patched(args, base, swap=args.swap == "on")
    folder = Path(args.root) / args.run
    rows = [json.loads(line) for line in (folder / "repairs.jsonl").read_text().splitlines()]
    tally, per_step = {}, {}
    for r in rows:
        for e in r.get("swap", []):
            st = per_step.setdefault(str(e["step"]), {"acted_cases": 0, "right_before": 0, "right_after": 0})
            if any(a in ("fewer", "more") for a in e["actions"]):
                st["acted_cases"] += 1
                st["right_before"] += int(e["peaks_before"] == [r["count"], r["count"]])
                st["right_after"] += int(e.get("peaks_after") == [r["count"], r["count"]])
            for a in e["actions"]:
                tally[a] = tally.get(a, 0) + 1
    finish(folder, args, {"variant": f"P1-cc, swap {args.swap}, repair {args.repair}", "swap": args.swap, "repair": args.repair,
                          "swap_steps": sorted(pcg.GUIDE.get("steps", [])), "swap_actions_per_colour_step": tally,
                          "swap_per_step_acted": per_step,
                          "swap_rule": "per colour at steps 10-20: counter peaks > k (k >= 2) told k-1, < k (k <= 2) told k+1; mask = "
                                       "count-difference map >= half its max, grown 2 px, for fewer also within the colour's pixels "
                                       "of D_new grown 2 px; D_c <- D_c + mask (D_c(k') - D_c); D_new = D_red' + D_blue' - D_empty "
                                       "+ the step's own correction (not recomputed)"}, len(rows))


# ---------------------------------------------------------------------------------------------------------------------------------------
# P1-cd


def place_by_map(template, occupied, prior, target, emap):
    """(shift, how, point): the valid placement nearest the map's strongest point outside `occupied`; B442's rule otherwise."""
    free = None if emap is None else np.where(occupied, 0.0, emap)
    if free is None or free.max() <= 0:
        return lr.place(template, occupied, prior, target), "b442-rule", None
    py, px = np.unravel_index(int(np.argmax(free)), free.shape)
    ys, xs = np.nonzero(template)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = torch.from_numpy(template[y0:y1, x0:x1].astype(np.float32))
    hit = F.conv2d(torch.from_numpy(occupied.astype(np.float32))[None, None], crop[None, None])[0, 0].numpy()
    cy, cx = lr.centre_of(template)
    tops, lefts = np.nonzero(hit < 0.5)
    if len(tops) == 0:
        return lr.place(template, occupied, prior, target), "b442-rule", [int(py), int(px)]
    centres_y, centres_x = tops + (cy - y0), lefts + (cx - x0)
    best = int(np.argmin((centres_y - py) ** 2 + (centres_x - px) ** 2))
    return (int(tops[best] - y0), int(lefts[best] - x0)), "map", [int(py), int(px)]


def plan_first_maps(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra, pk, more):
    """P1-bs's step-14 plan (pis.plan_late_first) with the paste placed by the one-more maps `more` ([red map, blue map] or None)."""
    learned = (len(pk[0]), len(pk[1]))
    red, blue = pcr.colour_pixels(p01[None], empty01)
    red, blue = red[0], blue[0]
    front = (torch.as_tensor(p01) - torch.as_tensor(empty01)).abs().amax(-1).numpy() > pcr.FG
    objs = {"red": lr.objects(red), "blue": lr.objects(blue)}
    record = {"preview_counts": [len(objs["red"]), len(objs["blue"])], "preview_learned_counts": [int(v) for v in learned],
              "rule": "maps, paste step", "preview_sizes": {c: sorted(int(o.sum()) for o in v) for c, v in objs.items()},
              "actions": []}
    out, edited = d_model.clone(), np.zeros((64, 64), bool)
    occupied = ndimage.binary_dilation(front, lr.EIGHT, iterations=lr.GAP)
    every = objs["red"] + objs["blue"]
    target = tuple(np.mean([lr.centre_of(o) for o in every], 0)) if every else (32.0, 32.0)
    for ci, (colour, other) in enumerate((("red", blue), ("blue", red))):
        have = objs[colour]
        b, lc = len(have), learned[ci]
        if b < k and lc < k:
            if not have:
                record["actions"].append({"colour": colour, "kind": "no-template", "missing": k, "learned": lc})
                continue
            src = sorted(have, key=lambda o: o.sum())[len(have) // 2]
            template = ndimage.binary_dilation(src, lr.EIGHT, iterations=lr.TEMPLATE_GROW) & front & ~other
            for _ in range(min(k - b, k - lc)):
                shift, how, point = place_by_map(template, occupied, prior, target, None if more is None else more[ci])
                if shift is None:
                    record["actions"].append({"colour": colour, "kind": "no-room", "placed_by": how})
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
                                          "to": [round(cy, 1), round(cx, 1)], "pixels": int(new.sum()), "blob": b, "learned": lc,
                                          "placed_by": how, "map_point": point})
        elif lc > k:
            record["actions"].append({"colour": colour, "kind": "remove-deferred", "blob": b, "learned": lc})
        elif b != k or lc != k:
            record["actions"].append({"colour": colour, "kind": "skip-disagree", "blob": b, "learned": lc,
                                      "blob_wants": pis.wants(b, k), "learned_wants": pis.wants(lc, k)})
    record["repaired"] = bool(edited.any())
    return out, edited, record


def plan_remove_maps(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra, pk, fewer):
    """P1-bs's removal plan (pis.plan_late_remove) with the removed objects chosen by the one-fewer maps' cover."""
    learned = (len(pk[0]), len(pk[1]))
    red, blue = pcr.colour_pixels(p01[None], empty01)
    red, blue = red[0], blue[0]
    blob = (len(lr.objects(red)), len(lr.objects(blue)))
    record = {"preview_counts": list(blob), "preview_learned_counts": [int(v) for v in learned], "rule": "maps, removal step",
              "actions": []}
    out, edited = d_model.clone(), np.zeros((64, 64), bool)
    for ci, (colour, mask, other) in enumerate((("red", red, blue), ("blue", blue, red))):
        lc = learned[ci]
        if not (lc > k and remove_extra):
            continue
        regs = [o for o in pbs.peak_regions(mask, pk[ci]) if o.sum() >= pcr.MIN_SIZE]
        if fewer is not None:
            order, how = sorted(regs, key=lambda o: -float(fewer[ci][o].sum())), "map"
        else:
            order, how = sorted(regs, key=lambda o: o.sum()), "smallest (no one-fewer label)"
        for comp in order[:lc - k]:
            gone = ndimage.binary_dilation(comp, lr.EIGHT, iterations=lr.REMOVE_GROW) & ~other
            ys, xs = (torch.from_numpy(v) for v in np.nonzero(gone))
            out[:, ys, xs] = empty_model[:, ys, xs]
            edited |= gone
            record["actions"].append({"colour": colour, "kind": "remove", "at": [round(v, 1) for v in lr.centre_of(comp)],
                                      "pixels": int(comp.sum()), "blob": blob[ci], "learned": lc, "objects": "learned",
                                      "chosen_by": how, "map_cover": None if fewer is None else round(float(fewer[ci][comp].sum()), 4)})
        if len(regs) < lc - k:
            record["actions"].append({"colour": colour, "kind": "no-pixels", "extra": lc - k - len(regs), "blob": blob[ci],
                                      "learned": lc})
    record["repaired"] = bool(edited.any())
    return out, edited, record


class MapRule(pis.AgreeRule):
    """P1-bs's late-remove rule; with maps on, its paste and removal choices come from the maps computed at the planning step."""

    def __init__(self, counter, remove_step, maps_on):
        super().__init__(counter, "late-remove", remove_step)
        self.maps_on = maps_on
        self.maps, self.j = None, 0

    def __call__(self, p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra=True):
        if not self.maps_on:
            return super().__call__(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra)
        j = self.j
        self.j += 1
        pk = self.counter.read(np.asarray(p01)[None])[0]
        maps = None if self.maps is None else [m[j] for m in self.maps]
        if self.step == self.remove_step:
            return plan_remove_maps(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra, pk, maps)
        return plan_first_maps(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra, pk, maps)


def cmd_sample_maps(args, rest):
    base = pbs.build_parser().parse_args(["sample", "--run", args.run, "--root", args.root, "--repair-steps",
                                          f"14,{args.remove_step}"] + rest)
    if base.tries != 1 or base.counter != "blob" or base.hold != 8 or "--repair-steps" in rest:
        raise SystemExit("P1-cd is P1-bs's single try (repair steps 14 and the removal step, hold 8)")
    rule = MapRule(pbs.LearnedCounter(args.counter_checkpoint), args.remove_step, args.maps == "on")
    original_look_ahead, original_load = lr.look_ahead, pbs.load_correction
    keep = {}

    def load_correction(a, nets):
        make, loaded = original_load(a, nets)
        keep["nets"] = nets
        return make, loaded

    def look_ahead(denoise, x, d_r, t, r, n_steps):
        rule.step, rule.j, rule.maps = r, 0, None
        if rule.maps_on:
            k = keep["k"]
            sv = t[r].expand(len(x))
            k2 = k + 1 if r != args.remove_step else k - 1
            if 1 <= k2 <= 3:
                rule.maps = [count_map(keep["nets"], c, x, sv, k, k2)[0].cpu().numpy() for c in range(2)]
        return original_look_ahead(denoise, x, d_r, t, r, n_steps)

    original_make_holder = {}

    def make_wrapper(a, nets):                     # records the asked count of the batch being sampled, for the maps
        make, loaded = load_correction(a, nets)
        original_make_holder["make"] = make

        def make_k(k, n):
            keep["k"] = k
            return make(k, n)
        return make_k, loaded
    lr.plan_repair, lr.look_ahead, pbs.load_correction = rule, look_ahead, make_wrapper
    STATE["extra_expert_calls"] = 0
    begin = time.time()
    try:
        pbs.cmd_sample(base)
    finally:
        lr.plan_repair, lr.look_ahead, pbs.load_correction = pis.ORIGINAL_PLAN, original_look_ahead, original_load
    folder = Path(args.root) / args.run
    rows = [json.loads(line) for line in (folder / "repairs.jsonl").read_text().splitlines()]
    how = {}
    for r in rows:
        for rep in r.get("repairs", []):
            for a in rep.get("actions", []):
                key = a["kind"] + ("" if "placed_by" not in a and "chosen_by" not in a else f" ({a.get('placed_by') or a.get('chosen_by')})")
                how[key] = how.get(key, 0) + 1
    finish(folder, args, {"variant": f"P1-cd, maps {args.maps}", "maps": args.maps, "remove_step": args.remove_step,
                          "actions_by_how": how, "seconds_wall": round(time.time() - begin, 1),
                          "maps_rule": "paste: valid placement nearest the strongest point of the colour expert's one-more map outside "
                                       "the drawn pixels grown by GAP, B442's rule if none; remove: the learned objects the one-fewer "
                                       "map covers most (smallest at count 1); decisions as P1-bs",
                          "rule_checked_against_b442_plan": None if args.maps == "on" else {"cases": rule.checked,
                                                                                            "mismatched": rule.mismatched}},
           len(rows))


# ---------------------------------------------------------------------------------------------------------------------------------------
# P1-cg: P1-bs with removal only when both counters read the colour as over


def plan_remove_agree(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra, pk, heat):
    """pis.plan_late_remove (P1-bs's step-18 removal) with one change: a colour's l-k smallest learned objects are removed only
    when the blob counter, reading the same step-18 preview (paper1_layout_repair.objects on paper1_count_read.colour_pixels of
    it, B442's own blob read), also counts more than k of that colour; otherwise the colour is logged skip-disagree-remove.
    Each removal records the counter's centre-map value at the removed object's peak and the object's pixel count."""
    learned = (len(pk[0]), len(pk[1]))
    red, blue = pcr.colour_pixels(p01[None], empty01)
    red, blue = red[0], blue[0]
    blob = (len(lr.objects(red)), len(lr.objects(blue)))
    record = {"preview_counts": list(blob), "preview_learned_counts": [int(v) for v in learned],
              "rule": "late-remove with both counters agreeing on over, removal step", "actions": []}
    out, edited = d_model.clone(), np.zeros((64, 64), bool)
    for ci, (colour, mask, other) in enumerate((("red", red, blue), ("blue", blue, red))):
        lc = learned[ci]
        if not (lc > k and remove_extra):
            continue
        if blob[ci] <= k:
            record["actions"].append({"colour": colour, "kind": "skip-disagree-remove", "blob": blob[ci], "learned": lc})
            continue
        pairs = [(o, p) for o, p in zip(pbs.peak_regions(mask, pk[ci]), pk[ci]) if o.sum() >= pcr.MIN_SIZE]
        for comp, (py, px) in sorted(pairs, key=lambda op: op[0].sum())[:lc - k]:
            gone = ndimage.binary_dilation(comp, lr.EIGHT, iterations=lr.REMOVE_GROW) & ~other
            ys, xs = (torch.from_numpy(v) for v in np.nonzero(gone))
            out[:, ys, xs] = empty_model[:, ys, xs]
            edited |= gone
            record["actions"].append({"colour": colour, "kind": "remove", "at": [round(v, 1) for v in lr.centre_of(comp)],
                                      "pixels": int(comp.sum()), "blob": blob[ci], "learned": lc, "objects": "learned",
                                      "learned_peak_value": round(float(heat[ci, py, px]), 4)})
        if len(pairs) < lc - k:
            record["actions"].append({"colour": colour, "kind": "no-pixels", "extra": lc - k - len(pairs), "blob": blob[ci],
                                      "learned": lc})
    record["repaired"] = bool(edited.any())
    return out, edited, record


class AgreeRemoveRule(pis.AgreeRule):
    """P1-bs's late-remove rule; with agreement on, the step-18 removal goes through plan_remove_agree."""

    def __init__(self, counter, remove_step, agree_on):
        super().__init__(counter, "late-remove", remove_step)
        self.agree_on = agree_on

    def __call__(self, p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra=True):
        if not self.agree_on or self.step != self.remove_step:
            return super().__call__(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra)
        x = torch.as_tensor(np.asarray(p01), dtype=torch.float32)[None].permute(0, 3, 1, 2).to(pbs.DEV)
        with torch.no_grad():
            heat = torch.sigmoid(self.counter.net(x))[0].cpu()
        pk = pbs.peaks(heat[None], self.counter.thr)[0]
        return plan_remove_agree(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra, pk, heat)


def cmd_sample_agree(args, rest):
    base = pbs.build_parser().parse_args(["sample", "--run", args.run, "--root", args.root, "--repair-steps",
                                          f"14,{args.remove_step}"] + rest)
    if base.tries != 1 or base.counter != "blob" or base.hold != 8 or "--repair-steps" in rest:
        raise SystemExit("P1-cg is P1-bs's single try (repair steps 14 and the removal step, hold 8)")
    rule = AgreeRemoveRule(pbs.LearnedCounter(args.counter_checkpoint), args.remove_step, args.agree == "on")
    original_look_ahead = lr.look_ahead

    def look_ahead(denoise, x, d_r, t, r, n_steps):
        rule.step = r
        return original_look_ahead(denoise, x, d_r, t, r, n_steps)
    lr.plan_repair, lr.look_ahead = rule, look_ahead
    STATE["extra_expert_calls"] = 0
    try:
        pbs.cmd_sample(base)
    finally:
        lr.plan_repair, lr.look_ahead = pis.ORIGINAL_PLAN, original_look_ahead
    folder = Path(args.root) / args.run
    rows = [json.loads(line) for line in (folder / "repairs.jsonl").read_text().splitlines()]
    kinds, peak_values = {}, []
    for r in rows:
        for rep in r.get("repairs", []):
            for a in rep.get("actions", []):
                key = a["kind"] + (" (step 18)" if rep["step"] == args.remove_step else " (step 14)")
                kinds[key] = kinds.get(key, 0) + 1
                if a["kind"] == "remove" and "learned_peak_value" in a:
                    peak_values.append(a["learned_peak_value"])
    finish(folder, args, {"variant": f"P1-cg, agreement {args.agree}", "agree": args.agree, "remove_step": args.remove_step,
                          "actions_by_step": kinds,
                          "removed_peak_value": {"n": len(peak_values), "mean": round(float(np.mean(peak_values)), 4) if peak_values
                                                 else None, "min": min(peak_values) if peak_values else None},
                          "agree_rule": "at the removal step, a colour's learned objects are removed only when the blob counter, on "
                                        "the same preview (B442's blob read: colour pixels against the mean empty scene, 8-neighbour "
                                        "components of at least 4 pixels), also counts more than k",
                          "rule_checked_against_b442_plan": {"cases": rule.checked, "mismatched": rule.mismatched}}, len(rows))


# ---------------------------------------------------------------------------------------------------------------------------------------
# P1-ch: the label swap decided once at step 14 from the look-ahead preview, applied at steps 14 to 20, no repair


def largest_region(mask):
    """The largest 8-neighbour connected region of each boolean mask (m, 64, 64), on the CPU."""
    out = torch.zeros_like(mask)
    for m in range(len(mask)):
        lab, n = ndimage.label(mask[m].cpu().numpy(), lr.EIGHT)
        if n:
            sizes = np.bincount(lab.ravel())[1:]
            out[m] = torch.from_numpy(lab == (int(np.argmax(sizes)) + 1)).to(mask.device)
    return out


def apply_fixed_swap(nets, empty01, x, sv, d, k, decision):
    """P1-cc's swap with a fixed per-case decision ([red action, blue action]), at any evaluation. Returns D_new and per case
    the mask pixels per colour. One-more mask: the largest connected region of the half-maximum count-difference map, grown 2
    pixels; one-fewer mask: as P1-cc (half maximum, grown 2, within that colour's pixels of D_new grown 2)."""
    n = len(x)
    acted = [j for j in range(n) if any(a in ("fewer", "more") for a in decision[j])]
    pixels = [[0, 0] for _ in range(n)]
    if not acted:
        return d, pixels
    d_r, d_b, d_e = pi.expert_guesses(nets, x, sv, ps.one_hot(k, n))
    STATE["extra_expert_calls"] += 3 * n
    corr = d - pi.combined(d_r, d_b, d_e)
    guesses = [d_r.clone(), d_b.clone()]
    red, blue = pcr.colour_pixels(to01(d).cpu(), torch.as_tensor(empty01))
    colour_px = [torch.from_numpy(red).to(x.device), torch.from_numpy(blue).to(x.device)]
    for c in range(2):
        for direction, k2 in (("fewer", k - 1), ("more", k + 1)):
            idx = [j for j in acted if decision[j][c] == direction]
            if not idx:
                continue
            alt = expert(nets, c, x[idx], sv[idx], k2)
            cur = guesses[c][idx]
            diff = (alt - cur).abs().sum(1)
            half = diff >= 0.5 * diff.amax((1, 2), keepdim=True)
            mask = grow(largest_region(half), 2) if direction == "more" else grow(half, 2) & grow(colour_px[c][idx], 2)
            guesses[c][idx] = cur + mask[:, None].float() * (alt - cur)
            for m, j in enumerate(idx):
                pixels[j][c] = int(mask[m].sum())
    d = d.clone()
    d[acted] = pi.combined(guesses[0][acted], guesses[1][acted], d_e[acted]) + corr[acted]
    return d, pixels


def cmd_sample_once(args, rest):
    base = pbs.build_parser().parse_args(["sample", "--run", args.run, "--root", args.root, "--repair-steps", "-1"] + rest)
    if base.tries != 1 or base.counter != "blob" or "--repair-steps" in rest:
        raise SystemExit("P1-ch is B442's single try with the repair off")
    decide_step, last = (int(v) for v in args.swap_steps.split("-"))
    batch = {}
    pcg.GUIDE.clear()
    pcg.GUIDE.update({"eta": 0.0, "steps": set(range(decide_step, last + 1)), "chunk": 0})
    original, original_load = pbs.best_heun, pbs.load_correction
    on = args.swap == "on"
    counter = pbs.LearnedCounter(args.counter_checkpoint) if on else None
    empty01 = ps.load_mean_empty(pcr.MEAN_EMPTY)
    t_all = ps.sigmas()

    def load_correction(a, nets):
        make, loaded = original_load(a, nets)
        batch["nets"] = nets

        def make_k(k, n):
            raw = make(k, n)
            batch.update({"k": k, "decision": None, "masks": {}, "raw": raw})

            def denoise(x, s, step, second=False):
                d = raw(x, s, step, second)
                if batch["decision"] is not None and decide_step <= int(step) <= last:
                    d, pix = apply_fixed_swap(nets, empty01, x, s.expand(len(x)), d, k, batch["decision"])
                    if not second:
                        batch["masks"][int(step)] = pix
                return d
            return denoise
        return make_k, loaded

    def hook(denoise, x, d, t_cur, i, k, records):
        n = len(x)
        if i == decide_step:
            preview, extra = lr.look_ahead(batch["raw"], x, d, t_all, i, base.preview_steps)
            pk = counter.read(to01(preview).cpu().numpy())
            decision = [[wants(len(pk[j][c]), k) for c in range(2)] for j in range(n)]
            batch["decision"] = decision
            d, pix = apply_fixed_swap(batch["nets"], empty01, x, t_cur.expand(n), d, k, decision)
            batch["masks"][i] = pix
            for j in range(n):
                records[j]["evaluations"] += extra
                records[j]["swap_decision"] = {"step": i, "preview_learned_counts": [len(pk[j][0]), len(pk[j][1])],
                                               "actions": decision[j]}
        for j in range(n):
            records[j].setdefault("swap_mask_pixels", {})[str(i)] = batch["masks"].get(i, [[0, 0]] * n)[j]
        return x, d
    if on:
        pcg.GUIDE["hook"] = hook
    pbs.best_heun, pbs.load_correction = pcg.guided_heun, load_correction
    STATE["extra_expert_calls"] = 0
    try:
        pbs.cmd_sample(base)
    finally:
        pbs.best_heun, pbs.load_correction = original, original_load
    folder = Path(args.root) / args.run
    rows = [json.loads(line) for line in (folder / "repairs.jsonl").read_text().splitlines()]
    tally = {}
    for r in rows:
        for a in (r.get("swap_decision") or {}).get("actions", []):
            tally[a] = tally.get(a, 0) + 1
    finish(folder, args, {"variant": f"P1-ch, swap {args.swap}, decided once at step {decide_step}, no repair", "swap": args.swap,
                          "swap_steps": [decide_step, last], "decisions_per_colour": tally,
                          "swap_rule": "decision once per case at the first step from the accurate counter's read of the 4-step "
                                       "look-ahead preview (the read the repair uses); applied at every evaluation of the steps "
                                       "(both Heun evaluations); one-more mask = largest connected region of the half-maximum "
                                       "count-difference map grown 2 px; one-fewer mask as P1-cc; no layout repair"}, len(rows))


# ---------------------------------------------------------------------------------------------------------------------------------------
# P1-cl: P1-bs with each step-18 removal gated by the accurate counter's peak value at the object


def plan_remove_confident(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra, pk, heat, t):
    """pis.plan_late_remove (P1-bs's step-18 removal) with one change. The objects considered are P1-bs's: for a colour the
    learned counter reads as having an extra (l > k), the l - k smallest of its learned objects (peak regions of at least
    MIN_SIZE pixels, smallest first, as pis.remove_learned_objects). Each of those is removed only if the counter's sigmoid
    centre-map value at that object's peak (the peak the counter used to count it) is at least t; otherwise it is kept and logged
    skip-low-confidence with its peak value. No other object is removed in its place. At t = 0 every considered object is removed
    (the peaks are above the counter's own threshold, so above 0), which is P1-bs."""
    learned = (len(pk[0]), len(pk[1]))
    red, blue = pcr.colour_pixels(p01[None], empty01)
    red, blue = red[0], blue[0]
    blob = (len(lr.objects(red)), len(lr.objects(blue)))
    record = {"preview_counts": list(blob), "preview_learned_counts": [int(v) for v in learned],
              "rule": f"late-remove with each removal gated by the counter's peak value >= {t}, removal step", "actions": []}
    out, edited = d_model.clone(), np.zeros((64, 64), bool)
    for ci, (colour, mask, other) in enumerate((("red", red, blue), ("blue", blue, red))):
        lc = learned[ci]
        if not (lc > k and remove_extra):
            continue
        pairs = [(o, p) for o, p in zip(pbs.peak_regions(mask, pk[ci]), pk[ci]) if o.sum() >= pcr.MIN_SIZE]
        for comp, (py, px) in sorted(pairs, key=lambda op: op[0].sum())[:lc - k]:
            value = float(heat[ci, py, px])
            entry = {"colour": colour, "at": [round(v, 1) for v in lr.centre_of(comp)], "pixels": int(comp.sum()),
                     "blob": blob[ci], "learned": lc, "objects": "learned", "learned_peak_value": round(value, 4), "threshold": t}
            if value < t:
                record["actions"].append({"kind": "skip-low-confidence", **entry})
                continue
            gone = ndimage.binary_dilation(comp, lr.EIGHT, iterations=lr.REMOVE_GROW) & ~other
            ys, xs = (torch.from_numpy(v) for v in np.nonzero(gone))
            out[:, ys, xs] = empty_model[:, ys, xs]
            edited |= gone
            record["actions"].append({"kind": "remove", **entry})
        if len(pairs) < lc - k:
            record["actions"].append({"colour": colour, "kind": "no-pixels", "extra": lc - k - len(pairs), "blob": blob[ci],
                                      "learned": lc})
    record["repaired"] = bool(edited.any())
    return out, edited, record


class ConfidentRemoveRule(pis.AgreeRule):
    """P1-bs's late-remove rule; the step-18 removal goes through plan_remove_confident with threshold t."""

    def __init__(self, counter, remove_step, t):
        super().__init__(counter, "late-remove", remove_step)
        self.t = t

    def __call__(self, p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra=True):
        if self.step != self.remove_step:
            return super().__call__(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra)
        x = torch.as_tensor(np.asarray(p01), dtype=torch.float32)[None].permute(0, 3, 1, 2).to(pbs.DEV)
        with torch.no_grad():
            heat = torch.sigmoid(self.counter.net(x))[0].cpu()
        pk = pbs.peaks(heat[None], self.counter.thr)[0]
        return plan_remove_confident(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra, pk, heat, self.t)


def cmd_sample_confident(args, rest):
    base = pbs.build_parser().parse_args(["sample", "--run", args.run, "--root", args.root, "--repair-steps",
                                          f"14,{args.remove_step}"] + rest)
    if base.tries != 1 or base.counter != "blob" or base.hold != 8 or "--repair-steps" in rest:
        raise SystemExit("P1-cl is P1-bs's single try (repair steps 14 and the removal step, hold 8)")
    if (args.threshold is None) == (args.threshold_from is None):
        raise SystemExit("give exactly one of --threshold and --threshold-from")
    t = args.threshold if args.threshold is not None else float(json.loads(Path(args.threshold_from).read_text())["chosen_t"])
    rule = ConfidentRemoveRule(pbs.LearnedCounter(args.counter_checkpoint), args.remove_step, t)
    original_look_ahead = lr.look_ahead

    def look_ahead(denoise, x, d_r, t_all, r, n_steps):
        rule.step = r
        return original_look_ahead(denoise, x, d_r, t_all, r, n_steps)
    lr.plan_repair, lr.look_ahead = rule, look_ahead
    STATE["extra_expert_calls"] = 0
    try:
        pbs.cmd_sample(base)
    finally:
        lr.plan_repair, lr.look_ahead = pis.ORIGINAL_PLAN, original_look_ahead
    folder = Path(args.root) / args.run
    rows = [json.loads(line) for line in (folder / "repairs.jsonl").read_text().splitlines()]
    kinds, made, skipped, log = {}, [], [], []
    for r in rows:
        for rep in r.get("repairs", []):
            for a in rep.get("actions", []):
                key = a["kind"] + (" (step 18)" if rep["step"] == args.remove_step else " (step 14)")
                kinds[key] = kinds.get(key, 0) + 1
                if rep["step"] == args.remove_step and a["kind"] in ("remove", "skip-low-confidence"):
                    (made if a["kind"] == "remove" else skipped).append(a["learned_peak_value"])
                    log.append({"count": r["count"], "seed": r["seed"], "colour": a["colour"], "kind": a["kind"],
                                "learned_peak_value": a["learned_peak_value"], "pixels": a["pixels"], "blob": a["blob"],
                                "learned": a["learned"]})

    def stats(v):
        return {"n": len(v), "mean": round(float(np.mean(v)), 4) if v else None, "min": min(v) if v else None,
                "max": max(v) if v else None}
    removal = {"threshold": t, "removals_made": len(made), "skipped_low_confidence": len(skipped),
               "cases_with_a_removal": len({(e["count"], e["seed"]) for e in log if e["kind"] == "remove"}),
               "cases_with_a_skip": len({(e["count"], e["seed"]) for e in log if e["kind"] == "skip-low-confidence"}),
               "peak_value_removed": stats(made), "peak_value_skipped": stats(skipped), "entries": log}
    (folder / "removal-log.json").write_text(json.dumps(removal, indent=1) + "\n")
    finish(folder, args, {"variant": f"P1-cl, removal gated by peak value >= {t}", "threshold": t,
                          "threshold_from": args.threshold_from, "remove_step": args.remove_step, "actions_by_step": kinds,
                          "removal_log": {key: v for key, v in removal.items() if key != "entries"},
                          "confident_rule": "at the removal step, P1-bs's l-k smallest learned objects of a colour read as over; each "
                                            "is removed only if the counter's sigmoid centre-map value at its peak is >= t, otherwise "
                                            "kept (skip-low-confidence); no substitute object is removed",
                          "rule_checked_against_b442_plan": {"cases": rule.checked, "mismatched": rule.mismatched}}, len(rows))


def cmd_choose_confident(args):
    """t by counts right on the learned read of the check cases among the grid values whose too-few failures (learned read; red +
    blue under 2k) are not above B442's on the same cases; ties to the higher t. If no grid value meets the too-few condition,
    choice.json records condition_met false and chosen_t null and the command exits non-zero, so the screen does not run."""
    read = json.loads(Path(args.learned_read).read_text())

    def tally(key):
        if key not in read:
            raise SystemExit(f"{key} is not in {args.learned_read}")
        cases = pis.rows_by_case(read[key])
        fails = {"too few": 0, "too many": 0, "wrong split": 0}
        for (k, _), r in cases.items():
            f = pis.failure(r, k)
            if f != "right":
                fails[f] += 1
        pooled = read[key]["pooled"]
        return {"folder": key, "cases": len(cases), "counts_right": pooled["counts_right"], "contact": pooled["contact"],
                "too_few": fails["too few"], "too_many": fails["too many"], "wrong_split": fails["wrong split"]}
    b442 = tally(args.b442)
    grid = []
    for v in args.grid.split(","):
        g = {"t": float(v), **tally(f"{args.grid_root}/t-{v}")}
        log = Path(g["folder"]) / "removal-log.json"
        if log.exists():
            rl = json.loads(log.read_text())
            g.update({"removals_made": rl["removals_made"], "skipped_low_confidence": rl["skipped_low_confidence"]})
        grid.append(g)
    allowed = [g for g in grid if g["too_few"] <= b442["too_few"]]
    chosen = sorted(allowed, key=lambda g: (-g["counts_right"], -g["t"]))[0]["t"] if allowed else None
    out = {"rule": "highest counts right (learned read) among t values whose too few (learned read) is not above B442's on the same "
                   "cases; ties to the higher t; if none qualifies nothing is chosen and the screen does not run",
           "cases": "check set, touching, first 11 per asked count (33)", "b442": b442, "grid": grid,
           "condition_met": bool(allowed), "chosen_t": chosen}
    folder = Path(args.root) / args.run
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "choice.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1), flush=True)
    if chosen is None:
        raise SystemExit("no t keeps too few at or below B442's on the check cases; nothing chosen, the screen does not run")


# ---------------------------------------------------------------------------------------------------------------------------------------


def run_patched(args, base, swap):
    """pbs.cmd_sample through paper1_counter_guide.guided_heun, with cc_hook at steps 10 to 20 when swap is on."""
    pcg.GUIDE.clear()
    pcg.GUIDE.update({"eta": 0.0, "steps": pcg.parse_range(args.swap_steps), "chunk": 0})
    if swap:
        pcg.GUIDE.update({"hook": cc_hook, "counter": pbs.LearnedCounter(args.counter_checkpoint),
                          "empty01": ps.load_mean_empty(pcr.MEAN_EMPTY)})
    original, original_load = pbs.best_heun, pbs.load_correction

    def load_correction(a, nets):
        make, loaded = original_load(a, nets)
        pcg.GUIDE["make"], pcg.GUIDE["nets"] = make, nets
        return make, loaded
    pbs.best_heun, pbs.load_correction = pcg.guided_heun, load_correction
    STATE["extra_expert_calls"] = 0
    try:
        pbs.cmd_sample(base)
    finally:
        pbs.best_heun, pbs.load_correction = original, original_load


def finish(folder, args, extra, cases):
    s = json.loads((folder / "summary.json").read_text())
    s.update({"wrapper": f"paper1_expert_maps.py {args.stage}", **extra,
              "extra_expert_calls_per_picture": round(STATE["extra_expert_calls"] / max(1, cases), 3),
              "cost_note": "evaluations_per_picture counts composed evaluations (3 expert calls and 2 correction calls each); "
                           "extra_expert_calls_per_picture are single expert calls added by this rule; seconds_per_picture is the "
                           "wall clock"})
    (folder / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps({k: s.get(k) for k in ("variant", "actions", "evaluations_per_picture", "extra_expert_calls_per_picture",
                                            "seconds_per_picture", "device")}), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("sample-swap", help="P1-cc; other flags go to paper1_best_sampler.py sample")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--swap", choices=["on", "off"], required=True)
    p.add_argument("--repair", choices=["on", "off"], required=True)
    p.add_argument("--swap-steps", default="10-20")
    p.add_argument("--counter-checkpoint", default=str(COUNTER))
    p = sub.add_parser("sample-maps", help="P1-cd; other flags go to paper1_best_sampler.py sample")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--maps", choices=["on", "off"], required=True)
    p.add_argument("--remove-step", type=int, default=18)
    p.add_argument("--counter-checkpoint", default=str(COUNTER))
    p = sub.add_parser("sample-agree", help="P1-cg; other flags go to paper1_best_sampler.py sample")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--agree", choices=["on", "off"], required=True)
    p.add_argument("--remove-step", type=int, default=18)
    p.add_argument("--counter-checkpoint", default=str(COUNTER))
    p = sub.add_parser("sample-once", help="P1-ch; other flags go to paper1_best_sampler.py sample")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--swap", choices=["on", "off"], required=True)
    p.add_argument("--swap-steps", default="14-20", help="first-last; the decision is taken at the first")
    p.add_argument("--counter-checkpoint", default=str(COUNTER))
    p = sub.add_parser("sample-confident", help="P1-cl; other flags go to paper1_best_sampler.py sample")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--threshold", type=float, help="t: a removal needs the counter's peak value >= t (0 is P1-bs)")
    p.add_argument("--threshold-from", help="choice.json from choose-confident; its chosen_t is t")
    p.add_argument("--remove-step", type=int, default=18)
    p.add_argument("--counter-checkpoint", default=str(COUNTER))
    p = sub.add_parser("choose-confident", help="P1-cl's t from the check-case grid")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--learned-read", required=True, help="read-learned count-read.json holding the grid folders and B442's")
    p.add_argument("--grid", required=True, help="the t values sampled, comma-separated, as in the folder names t-<value>")
    p.add_argument("--grid-root", required=True, help="the folder holding t-<value>/ for each grid value")
    p.add_argument("--b442", required=True, help="B442's folder on the same check cases (a key of the read)")
    args, rest = ap.parse_known_args(argv)
    if args.stage == "choose-confident":
        if rest:
            ap.error(f"unrecognised arguments: {' '.join(rest)}")
        cmd_choose_confident(args)
        return
    {"sample-swap": cmd_sample_swap, "sample-maps": cmd_sample_maps, "sample-agree": cmd_sample_agree,
     "sample-once": cmd_sample_once, "sample-confident": cmd_sample_confident}[args.stage](args, rest)


if __name__ == "__main__":
    main()
