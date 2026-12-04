#!/usr/bin/env python3
"""Paper 1, P1-cn (CT6d): remove, look ahead, undo (supervisor page, 2026-12-04 06:52 UTC, "three new angles on the closed count
ideas"; the rule and its bar are there and were fixed before this code was written).

  sample --mode look-undo   P1-bs's path (paper1_improved_sampler.py sample --rule late-remove --remove-step 18: B442 single try,
      at step 14 a copy pasted only when both counters read a colour short, at step 18 the l - k smallest of the learned counter's
      objects of each colour it reads over are removed), with one change at step 18. P1-bs's planned removals are taken one at a
      time in P1-bs's own order (red before blue, smallest object first within a colour). For each one:
        1. the removed state is built exactly as P1-bs applies its removal: the step's edited prediction is the prediction with
           the removals kept so far and this one blanked to the mean empty scene; x moves by strength * (edited - D) from the
           step's x; D is evaluated again at that x; the hold P1-bs would then set (this step's edited pixels, joined with a hold
           still running from step 14) is applied to it;
        2. the repair's own 4-step look-ahead preview (paper1_layout_repair.look_ahead) is run from that state and saved as an
           8-bit picture, and the learned counter (P1-ai, threshold 0.5) reads it;
        3. the removal is kept if the preview's count of that colour is at least the asked count k; otherwise the state before
           this removal is restored exactly (nothing of it is applied) and the removal is logged undone.
      After the last planned removal the kept ones are applied through P1-bs's own lines (paper1_best_sampler.best_heun: one move
      of x, one evaluation over the whole batch, the hold). A case whose removals are all undone is left as it was before step 18.
      Each tried removal costs 4 evaluations (the evaluation at the removed state and the look-ahead's 3), counted per picture.
  sample --mode look-undo-both   P1-cs (CT6d revision 1; supervisor page, 2026-12-04 07:17 UTC): P1-cn with one change in step 3: a
      removal is kept only if the look-ahead reads both colours at least at k; otherwise it is undone. Each undone removal is
      logged with its reason (removed colour short, other colour short, both colours short). --mode look-undo on this code is
      the identity check against P1-cn's rows (paper1-p1cn-screen/rows).
  sample --mode b442-look-undo-both   P1-ct (CT6d revision 2; supervisor page, 2026-12-04 07:46 UTC). Step 14 is B442's repair
      exactly: lr.plan_repair is swapped for B442Then18, which calls B442's own planner (paper1_improved_sampler.ORIGINAL_PLAN)
      at step 14, so B442's adds and removals are made as B442 makes them, with no counter-disagreement skip and nothing put off.
      How the step-18 plan is formed after B442's step 14 has acted:
        - the step-18 prediction D is evaluated at the x the sampler reached, which carries step 14's move; D is then held as
          B442 holds it (pixels B442 edited at step 14 pulled onto B442's step-14 edited prediction while 14 <= step < 22);
        - the repair's 4-step look-ahead preview is run from that held prediction and read by the learned counter (P1-ai,
          threshold 0.5), giving l per colour;
        - for red then blue, when l > k, the l - k smallest of that colour's learned objects in the step-18 preview are planned
          for removal (paper1_improved_sampler.plan_late_remove: the colour's preview pixels nearest each learned peak, at least
          MIN_SIZE pixels, smallest first, grown by REMOVE_GROW and kept off the other colour). The plan reads only the step-18
          preview: a copy B442 pasted at step 14 can be one of the objects removed, and a colour B442 already removed from at
          step 14 is removed from again if it still reads over. A colour at or under k gets nothing; there is no paste at 18;
        - each planned removal is tried in that order as P1-cs tries it (look_undo below: blanked onto the held prediction with
          the removals kept so far, x moved, D evaluated again, the hold joined with any step-14 hold still running) and kept
          only if the 4-step look-ahead from the removed state reads both colours at least at k; otherwise it is undone.
  sample --mode b442-undo-all   P1-ct's identity: the same path with every step-18 removal planned and tried, then undone
      whatever the look-ahead reads (logged with reason 'disabled'), so step 18 changes nothing; the pictures must equal B442's
      rows (paper1-p1ah-screen-b442/rows) byte for byte.
  sample --mode b442-look-undo-both-add   P1-db (CT6f; supervisor page, 2026-12-04 14:05 UTC, "the owner asked whether we can
      beat P1-ct"). P1-ct unchanged, then at step 18, after P1-ct's removals have been tried and kept or undone:
        - the preview read is the one the kept removals leave: the look-ahead of the last kept removal, or the step-18 preview when
          none was kept; l per colour is the learned counter's read of it (already made, not read again);
        - for each colour with l < k (red, then blue), k - l copies, chosen as the step-14 add chooses (planned_adds below): the
          copied object is that colour's median-size blob object in that preview (grown by 1 pixel, kept on foreground and off the
          other colour), and each copy goes to the allowed centre (the lone experts' centre prior) whose copy misses everything
          already drawn (foreground grown by 2 pixels, and the copies placed before it) nearest the mean centre of all the
          preview's blob objects; the copied pixels are the preview's own;
        - the copies are tried one at a time in that order, each pasted on top of everything kept so far and tried as a removal is
          tried (x moved, D evaluated again, the edited pixels held, the 4-step look-ahead read by the learned counter); an add is
          kept only if that read is exactly k for both colours (neither short nor over), otherwise it is undone and logged with
          the colours that read off;
        - when the blob and learned reads of that preview agree and neither is over k, the add plan is checked equal to the
          step-14 planner's own (paper1_improved_sampler.ORIGINAL_PLAN) on the same preview, or the run stops.
      Each tried add costs 4 evaluations. Writes add-log.json (adds tried, kept, undone by reason; every entry).
  sample --mode b442-look-undo-both-add-undo-all   P1-db's identity: every add planned and tried, then undone whatever the
      look-ahead reads (reason 'disabled'); the pictures must equal P1-ct's rows (paper1-p1ct-screen/rows) byte for byte.
  sample --mode force-keep  the same path with every removal kept whatever the preview reads: the identity check against P1-bs's
      rows (paper1-p1bs-screen/rows); the extra evaluations are still made and counted, so only the pictures must match.
  sample --mode off         removal disabled: B442's planner at step 14 only, through this file's copy of the sampler loop; the
      identity check against B442's rows (paper1-p1ah-screen-b442/rows).
  same-bytes                every count-<k>/*.png of --a against the same file in --b by sha256 and by decoded pixels; writes
      same-bytes.json and exits non-zero on any missing or differing picture.

Outputs beside paper1_best_sampler.py sample's (count-<k>/, repairs.jsonl, summary.json): removal-log.json (removals tried,
kept, undone; every entry with the preview's learned counts) and lookahead/count-<k>/<seed>-r<n>.png, the preview each decision
read.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_count_read as pcr  # noqa: E402
import paper1_layout_repair as lr  # noqa: E402
import paper1_best_sampler as pbs  # noqa: E402
import paper1_improved_sampler as pis  # noqa: E402

ROOT = ps.PAPER1_ROOT
COUNTER = ROOT / "paper1-p1ai-counter" / "counter.pt"
CN = {}            # set by cmd_sample: mode, remove_step, make, counter, look_ahead, log, add_log
ADD_MODES = ("b442-look-undo-both-add", "b442-look-undo-both-add-undo-all")   # P1-db and its identity: P1-ct, then the step-18 add
B442_FIRST = ("b442-look-undo-both", "b442-undo-all") + ADD_MODES   # P1-ct's modes: B442's step 14, then the step-18 removal
ADD_REASONS = ("added colour short", "added colour over", "other colour short", "other colour over")


class B442Then18:
    """P1-ct's swap for paper1_layout_repair.plan_repair: B442's own planner (paper1_improved_sampler.ORIGINAL_PLAN) at every step
    but the removal step; at the removal step P1-bs's removal plan (paper1_improved_sampler.plan_late_remove) from the learned
    counter's read of that step's preview. The step being planned is set by the look-ahead wrapper in cmd_sample."""

    def __init__(self, counter, remove_step):
        self.counter, self.remove_step = counter, remove_step
        self.step = None
        self.checked = self.mismatched = 0      # read by the shared summary line; P1-ct reports None there

    def __call__(self, p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra=True):
        if self.step is None:
            raise SystemExit("P1-ct: the planned step was not recorded")
        if self.step != self.remove_step:
            return pis.ORIGINAL_PLAN(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra)
        pk = self.counter.read(np.asarray(p01)[None])[0]
        return pis.plan_late_remove(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra, pk)


def planned_removals(p01, k, empty01, pk, remove_extra=True):
    """P1-bs's step-18 removals (pis.plan_late_remove through pis.remove_learned_objects) as an ordered list, nothing applied:
    for red then blue, if the learned counter reads l > k, the l - k smallest of that colour's learned objects (peak regions of
    at least MIN_SIZE pixels, sorted by size, stable), each grown by REMOVE_GROW and kept off the other colour."""
    red, blue = pcr.colour_pixels(p01[None], empty01)
    red, blue = red[0], blue[0]
    blob = (len(lr.objects(red)), len(lr.objects(blue)))
    learned = (len(pk[0]), len(pk[1]))
    plan = []
    for ci, (colour, mask, other) in enumerate((("red", red, blue), ("blue", blue, red))):
        lc = learned[ci]
        if not (lc > k and remove_extra):
            continue
        regs = [o for o in pbs.peak_regions(mask, pk[ci]) if o.sum() >= pcr.MIN_SIZE]
        for comp in sorted(regs, key=lambda o: o.sum())[:lc - k]:
            gone = ndimage.binary_dilation(comp, lr.EIGHT, iterations=lr.REMOVE_GROW) & ~other
            plan.append({"ci": ci, "colour": colour, "gone": gone, "at": [round(v, 1) for v in lr.centre_of(comp)],
                         "pixels": int(comp.sum())})
    return plan


def planned_adds(p01, k, empty01, prior, learned):
    """P1-db's step-18 adds, nothing applied: the step-14 repair's add (paper1_layout_repair.plan_repair, its add branch) line for
    line, with how many copies a colour gets set by the learned counter's read (k - l when l < k) instead of the blob count. On the
    preview p01: objects are the blob counter's components (lr.objects of pcr.colour_pixels); the copied object is the colour's
    median-size component (sorted by size, index len // 2), grown by TEMPLATE_GROW, kept on foreground and off the other colour;
    each copy goes to lr.place: the allowed centre (the lone experts' centre prior) whose copy misses everything drawn (foreground
    grown by GAP, and copies placed before it) nearest the mean centre of all blob objects. Copies are placed in order, red before
    blue, each one's footprint added to the occupied pixels before the next is placed, exactly as at step 14. Returns (adds, notes):
    adds in trial order, notes for a colour short with no object to copy (late-no-template) or a copy with no free place
    (late-no-room, the colour's later copies dropped, as at step 14)."""
    red, blue = pcr.colour_pixels(p01[None], empty01)
    red, blue = red[0], blue[0]
    front = (torch.as_tensor(p01) - torch.as_tensor(empty01)).abs().amax(-1).numpy() > pcr.FG
    objs = {"red": lr.objects(red), "blue": lr.objects(blue)}
    occupied = ndimage.binary_dilation(front, lr.EIGHT, iterations=lr.GAP)
    every = objs["red"] + objs["blue"]
    target = tuple(np.mean([lr.centre_of(o) for o in every], 0)) if every else (32.0, 32.0)
    adds, notes = [], []
    for ci, (colour, other) in enumerate((("red", blue), ("blue", red))):
        short = k - learned[ci]
        if short <= 0:
            continue
        have = objs[colour]
        if not have:
            notes.append({"colour": colour, "kind": "late-no-template", "missing": short})
            continue
        src = sorted(have, key=lambda o: o.sum())[len(have) // 2]
        template = ndimage.binary_dilation(src, lr.EIGHT, iterations=lr.TEMPLATE_GROW) & front & ~other
        for _ in range(short):
            shift = lr.place(template, occupied, prior, target)
            if shift is None:
                notes.append({"colour": colour, "kind": "late-no-room"})
                break
            dy, dx = shift
            ys, xs = np.nonzero(template)
            new = np.zeros((64, 64), bool)
            new[ys + dy, xs + dx] = True
            occupied |= ndimage.binary_dilation(new, lr.EIGHT, iterations=lr.GAP)
            cy, cx = lr.centre_of(new)
            adds.append({"ci": ci, "colour": colour, "ys": ys, "xs": xs, "dy": dy, "dx": dx, "new": new,
                         "from": [round(v, 1) for v in lr.centre_of(src)], "to": [round(cy, 1), round(cx, 1)],
                         "pixels": int(new.sum()), "source_pixels": int(src.sum()), "blob_objects_of_colour": len(have),
                         "learned_before": list(learned)})
    return adds, notes


def paste(edit, a, p_model):
    """edit (3, 64, 64) with the add's copy written in: the preview's pixels (sampler scale) under the template, moved by (dy, dx),
    as plan_repair writes a copy into D."""
    ys, xs = torch.from_numpy(a["ys"]), torch.from_numpy(a["xs"])
    out = edit.clone()
    out[:, ys + a["dy"], xs + a["dx"]] = p_model.to(edit.device)[:, ys, xs]
    return out


def blank(edit, gone, empty_model):
    """edit (3, 64, 64) with the pixels of gone set to the mean empty scene, as pis.remove_learned_objects blanks them."""
    ys, xs = (torch.from_numpy(v) for v in np.nonzero(gone))
    out = edit.clone()
    out[:, ys, xs] = empty_model.to(edit.device)[:, ys, xs]
    return out


@torch.no_grad()
def look_undo(x, d, d0, t, i, k, seeds, encoder, empty01, empty_model, prior, args, folder, records, hold, entries_out):
    """Step i = the removal step. Returns (edits, masks, chosen, recs) for best_heun's commit lines. d is the step's evaluation,
    d0 = held(d, i). hold = (hold_t, hold_m, hold_from, hold_to) as they stand before this step's repair."""
    n = len(x)
    hold_t, hold_m, hold_from, hold_to = hold
    preview, extra = CN["look_ahead"](CN["denoise"], x, d0, t, i, args.preview_steps)
    p01 = lr.to01(encoder, preview)
    edits, masks, chosen, plans, recs, p1bs = d0.clone(), [None] * n, [], [], [], []
    kept_edit, kept_mask = [None] * n, [None] * n
    cur_pm, cur_p01, cur_read = [None] * n, [None] * n, [None] * n   # P1-db: the preview the kept removals leave, and its read
    for j in range(n):
        records[j]["evaluations"] += extra
        out, edited, rec = lr.plan_repair(p01[j], preview[j].cpu(), d0[j].cpu(), k, empty01, empty_model, prior,
                                          not args.keep_extra)          # P1-bs's own plan and record (pis.AgreeRule)
        pk = CN["counter"].read(np.asarray(p01[j])[None])[0]           # the same read the rule made, same input and batch size
        plan = planned_removals(p01[j], k, empty01, pk, not args.keep_extra)
        all_edit, all_mask = d0[j].cpu().clone(), np.zeros((64, 64), bool)
        for r in plan:
            all_edit, all_mask = blank(all_edit, r["gone"], empty_model), all_mask | r["gone"]
        if not (torch.equal(all_edit, out) and np.array_equal(all_mask, edited)):
            raise SystemExit(f"the removal list does not rebuild P1-bs's plan (count {k}, seed {seeds[j]})")
        removes = [a for a in rec["actions"] if a["kind"] == "remove"]
        if len(removes) != len(plan) or any(a["colour"] != r["colour"] or a["pixels"] != r["pixels"] for a, r in zip(removes, plan)):
            raise SystemExit(f"the removal list does not match P1-bs's record (count {k}, seed {seeds[j]})")
        for a, r in zip(removes, plan):
            r["action"] = a
        plans.append(plan)
        recs.append(rec)
        p1bs.append((out, edited))
        kept_edit[j], kept_mask[j] = d0[j].clone(), np.zeros((64, 64), bool)
        cur_pm[j], cur_p01[j], cur_read[j] = preview[j], p01[j], [len(pk[0]), len(pk[1])]
    t_cur = t[i]
    rounds = max([len(p) for p in plans] + [0])
    for m in range(rounds):
        sub = [j for j in range(n) if len(plans[j]) > m]
        cand_edit, cand_mask = [], []
        for j in sub:
            r = plans[j][m]
            cand_edit.append(blank(kept_edit[j], r["gone"], empty_model))
            cand_mask.append(kept_mask[j] | r["gone"])
        ce = torch.stack(cand_edit)
        xs = x[sub] + args.strength * (ce - d[sub])
        dn = CN["make"](k, len(sub))
        dc = dn(xs, t_cur, i, False)
        hm = torch.stack([torch.from_numpy(cm)[None].float().to(d.device) for cm in cand_mask])
        for s, j in enumerate(sub):
            if hold_t is not None and hold_from[j] <= i < hold_to[j]:
                hm[s] = torch.maximum(hold_m[j], hm[s])
        start = dc + hm * (ce - dc)
        pv, ex = CN["look_ahead"](dn, xs, start, t, i, args.preview_steps)
        pv01 = lr.to01(encoder, pv)
        for s, j in enumerate(sub):
            r = plans[j][m]
            records[j]["evaluations"] += 1 + ex
            pk = CN["counter"].read(np.asarray(pv01[s])[None])[0]
            seen = [len(pk[0]), len(pk[1])]
            removed_short, other_short = seen[r["ci"]] < k, seen[1 - r["ci"]] < k
            if CN["mode"] == "force-keep":
                keep = True
            elif CN["mode"] == "b442-undo-all":           # P1-ct's identity: every removal undone
                keep = False
            elif CN["mode"] in ("look-undo-both", "b442-look-undo-both") + ADD_MODES:   # P1-cs, P1-ct (P1-db's removals too)
                keep = not removed_short and not other_short
            else:                                         # P1-cn: the removed colour at least at the target
                keep = not removed_short
            reason = None if keep else ("disabled" if CN["mode"] == "b442-undo-all" else
                                        "both colours short" if removed_short and other_short else
                                        "removed colour short" if removed_short else "other colour short")
            lr.save_one(encoder, pv[s], folder / "lookahead" / f"count-{k}" / f"{seeds[j]:06d}-r{m}.png")
            r["action"].update({"kind": "remove" if keep else "undone", "order": m, "lookahead_learned_counts": seen,
                                "target": k, "undo_reason": reason})
            if keep:
                kept_edit[j], kept_mask[j] = cand_edit[s], cand_mask[s]
                cur_pm[j], cur_p01[j], cur_read[j] = pv[s], pv01[s], seen
            entries_out.append({"count": k, "seed": int(seeds[j]), "order": m, "colour": r["colour"],
                                "kind": "remove" if keep else "undone", "pixels": r["pixels"], "at": r["at"],
                                "lookahead_learned_counts": seen, "target": k, "learned_before": r["action"]["learned"],
                                "undo_reason": reason})
    if CN["mode"] in ADD_MODES:
        late_add(x, d, t, i, k, seeds, encoder, empty01, empty_model, prior, args, folder, records, hold, d0, recs,
                 kept_edit, kept_mask, cur_pm, cur_p01, cur_read)
    for j in range(n):
        if CN["mode"] == "force-keep" and not (torch.equal(kept_edit[j].cpu(), p1bs[j][0])
                                                 and np.array_equal(kept_mask[j], p1bs[j][1])):
            raise SystemExit(f"force-keep's kept edit differs from P1-bs's plan (count {k}, seed {seeds[j]})")
        if kept_mask[j].any():
            edits[j] = kept_edit[j]
            masks[j] = torch.from_numpy(kept_mask[j]).to(d.device)
            chosen.append(j)
        recs[j]["repaired"] = bool(kept_mask[j].any())
        recs[j]["p1cn"] = {"mode": CN["mode"], "tried": len(plans[j]),
                            "kept": sum(r["action"]["kind"] == "remove" for r in plans[j]),
                            "undone": sum(r["action"]["kind"] == "undone" for r in plans[j])}
    return preview, edits, masks, chosen, recs


@torch.no_grad()
def late_add(x, d, t, i, k, seeds, encoder, empty01, empty_model, prior, args, folder, records, hold, d0, recs,
             kept_edit, kept_mask, cur_pm, cur_p01, cur_read):
    """P1-db (CT6f; supervisor page, 2026-12-04 14:05 UTC): after P1-ct's step-18 removals, per case, the preview the kept removals
    leave (the look-ahead of the last kept removal; the step-18 preview when none was kept) and its learned read l. For each colour
    with l < k, planned_adds lists k - l copies chosen as the step-14 add chooses them. Each is tried in turn on top of everything
    kept so far, exactly as a removal is tried (pasted into the kept edit, x moved by strength * (edit - D), D evaluated again
    there, the edited pixels and any step-14 hold still running held, the 4-step look-ahead run and read by the learned counter):
    kept only if the read is exactly k for both colours, otherwise undone (reason: which colours read short or over). In
    b442-look-undo-both-add-undo-all every add is tried and undone (reason 'disabled'): the identity against P1-ct's pictures.
    Edits kept_edit, kept_mask (and the current preview) in place; 4 evaluations per tried add."""
    n = len(x)
    hold_t, hold_m, hold_from, hold_to = hold
    plans = []
    for j in range(n):
        adds, notes = planned_adds(np.asarray(cur_p01[j]), k, empty01, prior, cur_read[j])
        red, blue = pcr.colour_pixels(np.asarray(cur_p01[j])[None], empty01)
        blob = [len(lr.objects(red[0])), len(lr.objects(blue[0]))]
        if blob == cur_read[j] and max(blob) <= k:        # the blob and learned reads agree: the step-14 planner must agree too
            _, _, ref = pis.ORIGINAL_PLAN(cur_p01[j], cur_pm[j].cpu(), d0[j].cpu(), k, empty01, empty_model, prior, False)
            mine = [(a["colour"], a["from"], a["to"], a["pixels"]) for a in adds]
            theirs = [(a["colour"], a["from"], a["to"], a["pixels"]) for a in ref["actions"] if a["kind"] == "add"]
            if mine != theirs or sum(nt["kind"] == "late-no-room" for nt in notes) != sum(a["kind"] == "no-room"
                                                                                          for a in ref["actions"]):
                raise SystemExit(f"P1-db: the add plan differs from the step-14 planner's (count {k}, seed {seeds[j]})")
            CN["add_checked"] += 1
        recs[j]["actions"].extend(notes)
        for nt in notes:
            CN["add_notes"].append({"count": k, "seed": int(seeds[j]), **nt, "learned_before": list(cur_read[j])})
        CN["add_cases_short"] += int(min(cur_read[j]) < k)
        CN["add_cases_more_than_one"] += int(sum(max(0, k - v) for v in cur_read[j]) > 1)
        for a in adds:
            a["source_preview"] = cur_pm[j]               # copies come from the preview they were planned on
        plans.append(adds)
    t_cur = t[i]
    rounds = max([len(p) for p in plans] + [0])
    for m in range(rounds):
        sub = [j for j in range(n) if len(plans[j]) > m]
        cand_edit = [paste(kept_edit[j], plans[j][m], plans[j][m]["source_preview"]) for j in sub]
        cand_mask = [kept_mask[j] | plans[j][m]["new"] for j in sub]
        ce = torch.stack(cand_edit)
        xs = x[sub] + args.strength * (ce - d[sub])
        dn = CN["make"](k, len(sub))
        dc = dn(xs, t_cur, i, False)
        hm = torch.stack([torch.from_numpy(cm)[None].float().to(d.device) for cm in cand_mask])
        for s, j in enumerate(sub):
            if hold_t is not None and hold_from[j] <= i < hold_to[j]:
                hm[s] = torch.maximum(hold_m[j], hm[s])
        start = dc + hm * (ce - dc)
        pv, ex = CN["look_ahead"](dn, xs, start, t, i, args.preview_steps)
        pv01 = lr.to01(encoder, pv)
        for s, j in enumerate(sub):
            a = plans[j][m]
            records[j]["evaluations"] += 1 + ex
            pk = CN["counter"].read(np.asarray(pv01[s])[None])[0]
            seen = [len(pk[0]), len(pk[1])]
            off = [why for why, hit in zip(ADD_REASONS, (seen[a["ci"]] < k, seen[a["ci"]] > k,
                                                         seen[1 - a["ci"]] < k, seen[1 - a["ci"]] > k)) if hit]
            if CN["mode"] == "b442-look-undo-both-add-undo-all":
                keep, reason = False, "disabled"
            else:
                keep, reason = not off, (" and ".join(off) if off else None)
            lr.save_one(encoder, pv[s], folder / "lookahead" / f"count-{k}" / f"{seeds[j]:06d}-a{m}.png")
            entry = {"colour": a["colour"], "kind": "late-add" if keep else "late-add-undone", "order": m, "from": a["from"],
                     "to": a["to"], "pixels": a["pixels"], "source_pixels": a["source_pixels"],
                     "blob_objects_of_colour": a["blob_objects_of_colour"], "learned_before": a["learned_before"],
                     "lookahead_learned_counts": seen, "target": k, "undo_reason": reason}
            recs[j]["actions"].append(entry)
            CN["add_log"].append({"count": k, "seed": int(seeds[j]), **entry})
            if keep:
                kept_edit[j], kept_mask[j] = cand_edit[s], cand_mask[s]
                cur_pm[j], cur_p01[j], cur_read[j] = pv[s], pv01[s], seen
    for j in range(n):
        recs[j]["p1db"] = {"mode": CN["mode"], "adds_tried": len(plans[j]),
                           "adds_kept": sum(a["kind"] == "late-add" for a in recs[j]["actions"]),
                           "adds_undone": sum(a["kind"] == "late-add-undone" for a in recs[j]["actions"])}


@torch.no_grad()
def cn_heun(denoise, x, t, k, seeds, encoder, empty01, empty_model, prior, args, folder, counter=None, read_at=None, tag=""):
    """paper1_best_sampler.best_heun line for line (single try, blob base counter), with the removal step's repair replaced by
    look_undo when the mode is look-undo or force-keep. In off mode no step is the removal step."""
    if args.counter != "blob" or args.dry_run or read_at is not None:
        raise SystemExit("P1-cn: single try, blob base counter, no dry run")
    CN["denoise"] = denoise
    n = len(x)
    steps = pbs.parse_steps(args.repair_steps)
    many = len(steps) > 1
    records = [{"seed": int(s), "count": k, "repaired": False, "evaluations": lr.EVALS_BASE, "repairs": []} for s in seeds]
    hold_t = hold_m = None
    hold_from, hold_to = [-1] * n, [-1] * n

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
        if i in steps:
            d0 = held(d, i)
            if CN["mode"] != "off" and i == CN["remove_step"]:
                preview, edits, mask_list, chosen, recs = look_undo(x, d, d0, t, i, k, seeds, encoder, empty01, empty_model, prior,
                                                                    args, folder, records, (hold_t, hold_m, hold_from, hold_to),
                                                                    CN["log"])
                masks = [mask_list[j] for j in chosen]
                for j in range(n):
                    rec = {"step": i, **recs[j]}
                    records[j]["repairs"].append(rec)
                    if len(records[j]["repairs"]) == 1:
                        records[j].update({kk: v for kk, v in rec.items() if kk not in ("step", "repaired")})
            else:
                preview, extra = lr.look_ahead(denoise, x, d0, t, i, args.preview_steps)
                p01 = lr.to01(encoder, preview)
                edits, masks, chosen = d0.clone(), [], []
                for j in range(n):
                    out, edited, rec = lr.plan_repair(p01[j], preview[j].cpu(), d0[j].cpu(), k, empty01, empty_model, prior,
                                                      not args.keep_extra)
                    records[j]["evaluations"] += extra
                    rec = {"step": i, **rec}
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
    return x, records, None


def cmd_sample(args, rest):
    off = args.mode == "off"
    steps = "14" if off else f"14,{args.remove_step}"
    base = pbs.build_parser().parse_args(["sample", "--run", args.run, "--root", args.root, "--repair-steps", steps] + rest)
    if base.tries != 1 or base.counter != "blob" or base.hold != 8 or "--repair-steps" in rest or base.save_previews:
        raise SystemExit("P1-cn is P1-bs's single try (repair steps 14 and the removal step, hold 8); off is B442's (step 14)")
    if not 14 < args.remove_step < ps.STEPS:
        raise SystemExit("--remove-step is a sampler step after 14")
    CN.clear()
    CN.update({"mode": args.mode, "remove_step": args.remove_step, "log": [], "add_log": [], "add_notes": [], "add_checked": 0,
               "add_cases_short": 0, "add_cases_more_than_one": 0})
    rule = None
    original_look_ahead, original_load, original_heun = lr.look_ahead, pbs.load_correction, pbs.best_heun
    first = args.mode in B442_FIRST
    if args.b442_rows and not first:
        raise SystemExit("--b442-rows is for P1-ct's modes only")
    if not off:
        if first:
            rule = B442Then18(pbs.LearnedCounter(args.counter_checkpoint), args.remove_step)
        else:
            rule = pis.AgreeRule(pbs.LearnedCounter(args.counter_checkpoint), "late-remove", args.remove_step)
        CN["counter"] = rule.counter
        lr.plan_repair = rule

        def look_ahead(denoise, x, d_r, t, r, n_steps):
            rule.step = r
            return original_look_ahead(denoise, x, d_r, t, r, n_steps)
        lr.look_ahead = look_ahead
    CN["look_ahead"] = lr.look_ahead           # the wrapper sets rule.step, which the rule reads at the removal step

    def load_correction(a, nets):
        make, loaded = original_load(a, nets)
        CN["make"] = make
        return make, loaded
    pbs.load_correction, pbs.best_heun = load_correction, cn_heun
    begin = time.time()
    try:
        pbs.cmd_sample(base)
    finally:
        lr.plan_repair, lr.look_ahead = pis.ORIGINAL_PLAN, original_look_ahead
        pbs.load_correction, pbs.best_heun = original_load, original_heun
    folder = Path(args.root) / args.run
    rows = [json.loads(line) for line in (folder / "repairs.jsonl").read_text().splitlines()]
    log = CN["log"]
    kept = [e for e in log if e["kind"] == "remove"]
    undone = [e for e in log if e["kind"] == "undone"]
    per_count = {str(k): {"tried": sum(e["count"] == k for e in log), "kept": sum(e["count"] == k for e in kept),
                          "undone": sum(e["count"] == k for e in undone)} for k in sorted({r["count"] for r in rows})}
    removal = {"mode": args.mode, "remove_step": None if off else args.remove_step, "removals_tried": len(log),
               "removals_made": len(kept), "removals_undone": len(undone),
               "undone_by_reason": {why: sum(e["undo_reason"] == why for e in undone)
                                    for why in ("removed colour short", "other colour short", "both colours short")
                                    + (("disabled",) if first else ())},
               "cases_with_a_tried_removal": len({(e["count"], e["seed"]) for e in log}),
               "cases_with_a_removal_made": len({(e["count"], e["seed"]) for e in kept}),
               "cases_with_an_undo": len({(e["count"], e["seed"]) for e in undone}),
               "cases_all_undone": len({(e["count"], e["seed"]) for e in undone} - {(e["count"], e["seed"]) for e in kept}),
               "per_count": per_count, "entries": log}
    (folder / "removal-log.json").write_text(json.dumps(removal, indent=1) + "\n")
    s = json.loads((folder / "summary.json").read_text())
    s.update({"wrapper": "paper1_look_undo.py sample", "variant": f"P1-cn, {args.mode}", "mode": args.mode,
              "keep_check": {"look-undo": "the removed colour at least k (P1-cn)",
                             "look-undo-both": "both colours at least k (P1-cs)"}.get(args.mode),
              "remove_step": None if off else args.remove_step,
              "rule_counter_checkpoint": None if off else args.counter_checkpoint,
              "rule_counter_threshold": None if off else rule.counter.thr,
              "removal_log": {key: v for key, v in removal.items() if key != "entries"},
              "look_undo_rule": "at the removal step, P1-bs's removals in P1-bs's order; after each, the repair's look-ahead preview "
                                "from the removed state (x moved onto the edited prediction, D evaluated again there, the hold "
                                "applied) is read by the learned counter; kept if that colour reads at least k, otherwise the state "
                                "before the removal is restored; 4 evaluations per tried removal",
              "rule_checked_against_b442_plan": None if rule is None else {"cases": rule.checked, "mismatched": rule.mismatched},
              "seconds_wall": round(time.time() - begin, 1)})
    if first:
        per_step = {}
        for r in rows:
            for rep in r["repairs"]:
                st = per_step.setdefault(str(rep["step"]), {"cases_repaired": 0})
                st["cases_repaired"] += int(bool(rep.get("repaired")))
                for a in rep.get("actions", []):
                    st[a["kind"]] = st.get(a["kind"], 0) + 1
        s.update({"variant": f"P1-ct, {args.mode}",
                  "keep_check": {"b442-look-undo-both": "both colours at least k (P1-cs's check)",
                                 "b442-undo-all": "none: every removal undone (identity against B442)",
                                 "b442-look-undo-both-add": "removals: both colours at least k; adds: both colours exactly k",
                                 "b442-look-undo-both-add-undo-all": "removals: both colours at least k; adds: every add undone "
                                                                     "(identity against P1-ct)"}[args.mode],
                  "step14_rule": "B442's own planner (paper1_improved_sampler.ORIGINAL_PLAN): its adds and removals, no "
                                 "counter-disagreement skip, nothing put off",
                  "step18_plan": "from the step-18 preview only (D at the x after step 14's move, held as B442 holds it): for each "
                                 "colour the learned counter reads over k, P1-bs's l - k smallest learned objects "
                                 "(paper1_improved_sampler.plan_late_remove), tried one at a time with P1-cs's look-ahead undo",
                  "rule_checked_against_b442_plan": None,
                  "actions_per_step": per_step})
        if args.mode in ADD_MODES:
            alog, kept_a = CN["add_log"], [e for e in CN["add_log"] if e["kind"] == "late-add"]
            undone_a = [e for e in alog if e["kind"] == "late-add-undone"]
            reasons = {}
            for e in undone_a:
                reasons[e["undo_reason"]] = reasons.get(e["undo_reason"], 0) + 1
            notes = CN["add_notes"]
            add = {"mode": args.mode, "step": args.remove_step,
                   "rule": "after P1-ct's step-18 removals, on the preview they leave: for each colour the learned counter reads "
                           "below k, k - l copies chosen as the step-14 add chooses (median-size blob object of that colour, "
                           "pasted at the free allowed centre nearest the mean object centre), tried one at a time; kept only "
                           "if the 4-step look-ahead's learned counts are exactly k for both colours, otherwise undone",
                   "cases": len(rows), "cases_read_short_after_removals": CN["add_cases_short"],
                   "cases_short_by_more_than_one_object_in_all": CN["add_cases_more_than_one"],
                   "adds_tried": len(alog), "adds_kept": len(kept_a), "adds_undone": len(undone_a),
                   "undone_by_reason": dict(sorted(reasons.items())),
                   "no_template": sum(nt["kind"] == "late-no-template" for nt in notes),
                   "no_room": sum(nt["kind"] == "late-no-room" for nt in notes),
                   "cases_with_a_tried_add": len({(e["count"], e["seed"]) for e in alog}),
                   "cases_with_an_add_kept": len({(e["count"], e["seed"]) for e in kept_a}),
                   "cases_checked_against_step14_planner": CN["add_checked"],
                   "per_count": {str(k): {"tried": sum(e["count"] == k for e in alog),
                                          "kept": sum(e["count"] == k for e in kept_a),
                                          "undone": sum(e["count"] == k for e in undone_a)}
                                 for k in sorted({r["count"] for r in rows})},
                   "per_colour": {c: {"tried": sum(e["colour"] == c for e in alog),
                                      "kept": sum(e["colour"] == c for e in kept_a)} for c in ("red", "blue")},
                   "entries": alog, "notes": notes}
            (folder / "add-log.json").write_text(json.dumps(add, indent=1) + "\n")
            s.update({"variant": f"P1-db, {args.mode}", "add_log": {key: v for key, v in add.items()
                                                                     if key not in ("entries", "notes")}})
        if args.b442_rows:
            b442 = {(r["count"], r["seed"]): r for r in map(json.loads, (Path(args.b442_rows) / "repairs.jsonl").read_text()
                                                            .splitlines())}
            same = sum(r["repairs"][0] == b442[(r["count"], r["seed"])]["repairs"][0] for r in rows)
            s["step14_records_equal_b442"] = {"b442_rows": args.b442_rows, "cases": len(rows), "equal": same}
            if same != len(rows):
                (folder / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
                raise SystemExit(f"P1-ct: {len(rows) - same} step-14 records differ from B442's")
    (folder / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps({key: s.get(key) for key in ("variant", "actions", "removal_log", "evaluations_per_picture",
                                                  "seconds_per_picture", "device", "actions_per_step",
                                                  "step14_records_equal_b442", "add_log") if key in s}), flush=True)


def cmd_same_bytes(args):
    a, b = Path(args.a), Path(args.b)
    res = {"a": str(a), "b": str(b), "per_count": {}, "pictures": 0, "bytes_identical": 0, "pixels_identical": 0, "missing": 0}
    for k in ps.parse_counts(args.counts):
        names = sorted(p.name for p in (a / f"count-{k}").glob("*.png"))
        c = {"pictures": len(names), "bytes_identical": 0, "pixels_identical": 0, "missing": 0, "differing": []}
        for nm in names:
            pa, pb = a / f"count-{k}" / nm, b / f"count-{k}" / nm
            if not pb.exists():
                c["missing"] += 1
                c["differing"].append(nm)
                continue
            same_bytes = hashlib.sha256(pa.read_bytes()).digest() == hashlib.sha256(pb.read_bytes()).digest()
            same_px = np.array_equal(np.asarray(Image.open(pa)), np.asarray(Image.open(pb)))
            c["bytes_identical"] += int(same_bytes)
            c["pixels_identical"] += int(same_px)
            if not (same_bytes and same_px):
                c["differing"].append(nm)
        res["per_count"][f"count-{k}"] = c
        for key in ("pictures", "bytes_identical", "pixels_identical", "missing"):
            res[key] += c[key]
    res["identical"] = res["pictures"] > 0 and res["bytes_identical"] == res["pixels_identical"] == res["pictures"]
    folder = Path(args.root) / args.run
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "same-bytes.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({key: res[key] for key in ("a", "b", "pictures", "bytes_identical", "pixels_identical", "missing",
                                                "identical")}), flush=True)
    if not res["identical"]:
        raise SystemExit(f"{a} differs from {b}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("sample", help="P1-cn; other flags go to paper1_best_sampler.py sample")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--mode", choices=["look-undo", "look-undo-both", "force-keep", "off", "b442-look-undo-both", "b442-undo-all"]
                   + list(ADD_MODES), required=True)
    p.add_argument("--remove-step", type=int, default=18)
    p.add_argument("--counter-checkpoint", default=str(COUNTER))
    p.add_argument("--b442-rows", help="P1-ct's modes: B442's rows folder; every step-14 record must equal B442's")
    p = sub.add_parser("same-bytes", help="pictures of --a against --b by file bytes and pixels; non-zero exit on a difference")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--counts", default="1,2,3")
    args, rest = ap.parse_known_args(argv)
    if args.stage == "same-bytes":
        if rest:
            ap.error(f"unrecognised arguments: {' '.join(rest)}")
        cmd_same_bytes(args)
        return
    cmd_sample(args, rest)


if __name__ == "__main__":
    main()
