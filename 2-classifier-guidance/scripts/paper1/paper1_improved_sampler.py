#!/usr/bin/env python3
"""Paper 1, P1-bm and P1-bn: two sampling-only changes to the best version (B442), aimed at its too-many-objects failures.

Bars and designs: supervisor page, 2026-12-03 11:08 UTC. Why: the adversarial review's objection 8 (layout repair reads its preview
with the colour-blob counter, which joins two touching same-colour objects into one, answers "too few" with a pasted copy, and half
of B442's 101 too-many blind failures follow such a copy). This file wraps paper1_best_sampler.py and paper1_layout_repair.py and
changes neither.

  pick-finished (P1-bm)  best of 4 picked by the learned counter on the FINISHED picture. Reuses P1-aj's four tries
                  (paper1-p1aj-screen-n4/rows/tries/try-<j>/), every one a full B442 run (paper1_best_sampler sample --tries 4 runs
                  each try to the end and saves it), after checking every (seed, try) has its record in repairs.jsonl and its
                  picture on disk. The chosen picture is the first try whose learned (red, blue) count on its finished picture is
                  (k, k); try 0 when none (the tie and fallback rule of the bar). Copies the chosen pictures to <run>/count-<k>/,
                  writes picks.json (every try's learned and blob read) and summary.json (compute: all four tries are finished,
                  so 4 times one try's evaluations, plus four learned-counter reads per case, which are not model evaluations).

  sample --rule agree (P1-bn)  B442's sampler (paper1_best_sampler.best_heun, repair at step 14, hold 8, the blob counter's
                  plan) with the repair's decision replaced, per colour, by this rule. On the 4-step look-ahead preview B442
                  already reads, b is the blob counter's count of the colour and l the learned counter's (P1-ai), asked count k:
                    both read too few (b < k and l < k):   paste min(k - b, k - l) copies, B442's paste (median-size blob
                                                           object, B442's placement), the number both counters agree is missing;
                    both read too many (b > k and l > k):  remove the min(b - k, l - k) smallest blob objects of that colour,
                                                           B442's removal, the number both agree is extra;
                    both read k:                           nothing;
                    anything else (the counters disagree): nothing, logged as "skip-disagree" with b, l and what each counter
                                                           alone would have done (add, remove or none).
                  So no copy is pasted unless both counters read the colour as short, and an extra is removed only when the learned
                  counter reads an extra and the blob counter agrees. When b = l for both colours the rule's edit must equal
                  B442's plan_repair exactly; every such case is checked in the run and a mismatch stops it.
                  The rule is put in by swapping paper1_layout_repair.plan_repair for the duration of the run (best_heun calls it
                  through the module), so every other line of B442's sampler runs unchanged.
                  This first rule is the labelled variant P1-bn-agree (output paper1-p1bn-screen/).
  sample --rule intended (P1-bn, the supervisor's intended rule, decided before any result)  paste exactly as above (min(k - b,
                  k - l) copies only when both read too few); remove the l - k smallest of the learned counter's objects whenever
                  the learned counter reads too many (l > k), whatever the blob counter reads (an object is that colour's pixels
                  nearest its learned peak, paper1_best_sampler.peak_regions, grown and blanked as B442); otherwise nothing, logged
                  as skip-disagree. Output paper1-p1bn-intended-screen/. Checked against B442's plan wherever both counters read
                  the same counts and no colour reads too many.
  sample --rule late-remove [--remove-step 18] (P1-bs, supervisor page 2026-12-03 12:21 UTC)  the repair at steps 14 and 18. At
                  step 14 P1-bn's paste only (min(k - b, k - l) copies when both counters read too few; a colour the learned
                  counter reads as having an extra is logged remove-deferred, not removed). At step 18 a new look-ahead preview is
                  read and the l - k smallest of the learned counter's objects are removed whenever it reads an extra, whatever the
                  blob counter reads; no paste there. Hold: B442's, each repair's edited pixels held for 8 steps from that repair
                  (a case repaired at both steps holds its newest edited picture over the union of still-held and new pixels,
                  paper1_best_sampler.best_heun's rule). The step being planned is taken from a thin wrapper on
                  paper1_layout_repair.look_ahead, which best_heun calls right before planning each repair step.
  pick-saved --tries-dir '<...>/try-{j}' (P1-bv)  the P1-bt rule over another sampler's saved tries (EXP-F-04's joint model
                  with repair, tries 0 to 4 on the 626) for every N from 1 to --max-tries, into <run>/best-of-<N>/.
  pick-finished --tries-run '<...>/c{k}' (P1-bt)  the P1-bm pick over a tries run drawn one asked count per folder (the 626).
  sample --rule off   the same wrapper with nothing swapped: B442 (the identity check, against paper1-p1ah-screen-b442/rows with
                  paper1_best_sampler.py same).

  read-learned    the learned counter's read of finished pictures, written in paper1_count_read's count-read.json shape (counts
                  right from the learned counts; contact and mostly purple are pixel reads that do not depend on the counter, as
                  in paper1_count_read.right_read), so paper1_wandb_read.py logs it unchanged.
  paired          one-sided exact McNemar on a per-case field (pixel contact by default) of a read, each folder against one (P1-bw).
  table           per method, on both reads: counts right (pooled and per asked count), contact, mostly purple, and the failure
                  types of the count misses (too few: red + blue under 2k; too many: over 2k; wrong split: total 2k but not
                  (k, k)); repair actions per method that repairs; the learned read's outcome against each case's repair action
                  (objection 8's table); compute per picture. Writes table.json and table.md.

Outputs under /datasets/mmolefe/poe_repair_min/paper1/paper1-p1bm-*/ and paper1-p1bn-*/.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_count_read as pcr  # noqa: E402
import paper1_layout_repair as lr  # noqa: E402
import paper1_best_sampler as pbs  # noqa: E402
from scipy import ndimage  # noqa: E402

ROOT = ps.PAPER1_ROOT
COUNTER = ROOT / "paper1-p1ai-counter" / "counter.pt"
TRIES_RUN = ROOT / "paper1-p1aj-screen-n4" / "rows"
ORIGINAL_PLAN = lr.plan_repair            # B442's planner, kept before any swap


def split_args(p):
    p.add_argument("--counts", default="1,2,3")
    p.add_argument("--seeds")
    p.add_argument("--split")
    p.add_argument("--set", choices=ps.SEED_SETS)
    p.add_argument("--side", choices=["touching", "apart"], default="touching")
    p.add_argument("--limit", type=int)


# ---------------------------------------------------------------------------------------------------------------------------------------
# P1-bn: the repair decision rule


def wants(n, k):
    return "add" if n < k else "remove" if n > k else "none"


def plan_repair_agree(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra=True, learned=(0, 0)):
    """paper1_layout_repair.plan_repair with each colour's action gated on the learned counter agreeing (module docstring).
    learned: the learned counter's (red, blue) count of the same preview. Same placement, growth and blanking as B442."""
    red, blue = pcr.colour_pixels(p01[None], empty01)
    red, blue = red[0], blue[0]
    front = (torch.as_tensor(p01) - torch.as_tensor(empty01)).abs().amax(-1).numpy() > pcr.FG
    objs = {"red": lr.objects(red), "blue": lr.objects(blue)}
    record = {"preview_counts": [len(objs["red"]), len(objs["blue"])], "preview_learned_counts": [int(v) for v in learned],
              "rule": "agree", "preview_sizes": {c: sorted(int(o.sum()) for o in v) for c, v in objs.items()}, "actions": []}
    out, edited = d_model.clone(), np.zeros((64, 64), bool)
    occupied = ndimage.binary_dilation(front, lr.EIGHT, iterations=lr.GAP)
    every = objs["red"] + objs["blue"]
    target = tuple(np.mean([lr.centre_of(o) for o in every], 0)) if every else (32.0, 32.0)
    for ci, (colour, other) in enumerate((("red", blue), ("blue", red))):
        have = objs[colour]
        b, lc = len(have), int(learned[ci])
        if b < k and lc < k:
            if not have:
                record["actions"].append({"colour": colour, "kind": "no-template", "missing": k, "learned": lc})
                continue
            src = sorted(have, key=lambda o: o.sum())[len(have) // 2]
            template = ndimage.binary_dilation(src, lr.EIGHT, iterations=lr.TEMPLATE_GROW) & front & ~other
            for _ in range(min(k - b, k - lc)):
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
                                          "to": [round(cy, 1), round(cx, 1)], "pixels": int(new.sum()), "blob": b,
                                          "learned": lc})
        elif b > k and lc > k and remove_extra:
            for comp in sorted(have, key=lambda o: o.sum())[:min(b - k, lc - k)]:
                gone = ndimage.binary_dilation(comp, lr.EIGHT, iterations=lr.REMOVE_GROW) & ~other
                ys, xs = (torch.from_numpy(v) for v in np.nonzero(gone))
                out[:, ys, xs] = empty_model[:, ys, xs]
                edited |= gone
                record["actions"].append({"colour": colour, "kind": "remove", "at": [round(v, 1) for v in lr.centre_of(comp)],
                                          "pixels": int(comp.sum()), "blob": b, "learned": lc})
        elif b != k or lc != k:
            record["actions"].append({"colour": colour, "kind": "skip-disagree", "blob": b, "learned": lc,
                                      "blob_wants": wants(b, k), "learned_wants": wants(lc, k)})
    record["repaired"] = bool(edited.any())
    return out, edited, record


def plan_repair_intended(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra=True, pk=([], [])):
    """The supervisor's intended P1-bn rule (module docstring): paste min(k-b, k-l) copies only when both counters read too few;
    remove the l-k smallest of the learned counter's objects whenever it reads too many (l > k), whatever the blob counter reads;
    otherwise nothing. pk: the learned counter's peaks [red peaks, blue peaks] on the same preview. A removed object's pixels are
    that colour's pixels nearest its peak (paper1_best_sampler.peak_regions, as P1-ai's repair), grown and blanked as B442."""
    learned = (len(pk[0]), len(pk[1]))
    out, edited, record = plan_repair_agree(p01, p_model, d_model, k, empty01, empty_model, prior, False, (min(learned[0], k),
                                                                                                       min(learned[1], k)))
    record["preview_learned_counts"], record["rule"] = [int(v) for v in learned], "intended"
    record["actions"] = [a for a in record["actions"] if a["kind"] != "skip-disagree"]
    red, blue = pcr.colour_pixels(p01[None], empty01)
    red, blue = red[0], blue[0]
    for ci, (colour, mask, other) in enumerate((("red", red, blue), ("blue", blue, red))):
        b, lc = record["preview_counts"][ci], learned[ci]
        for a in record["actions"]:
            if a["colour"] == colour and "learned" in a:
                a["learned"] = lc
        if lc > k and remove_extra:
            regs = [o for o in pbs.peak_regions(mask, pk[ci]) if o.sum() >= pcr.MIN_SIZE]
            for comp in sorted(regs, key=lambda o: o.sum())[:lc - k]:
                gone = ndimage.binary_dilation(comp, lr.EIGHT, iterations=lr.REMOVE_GROW) & ~other
                ys, xs = (torch.from_numpy(v) for v in np.nonzero(gone))
                out[:, ys, xs] = empty_model[:, ys, xs]
                edited |= gone
                record["actions"].append({"colour": colour, "kind": "remove", "at": [round(v, 1) for v in lr.centre_of(comp)],
                                          "pixels": int(comp.sum()), "blob": b, "learned": lc, "objects": "learned"})
            if len(regs) < lc - k:
                record["actions"].append({"colour": colour, "kind": "no-pixels", "extra": lc - k - len(regs), "blob": b,
                                          "learned": lc})
        elif not (b < k and lc < k) and (b != k or lc != k):
            record["actions"].append({"colour": colour, "kind": "skip-disagree", "blob": b, "learned": lc,
                                      "blob_wants": wants(b, k), "learned_wants": wants(lc, k)})
    record["repaired"] = bool(edited.any())
    return out, edited, record


def remove_learned_objects(out, edited, record, colour, mask, other, peaks_c, b, lc, k, empty_model):
    """Blank the lc - k smallest of the learned counter's objects of one colour (P1-ai's peak regions), grown and kept off the
    other colour as B442 removes; records each removal, and no-pixels when too few regions have pixels."""
    regs = [o for o in pbs.peak_regions(mask, peaks_c) if o.sum() >= pcr.MIN_SIZE]
    for comp in sorted(regs, key=lambda o: o.sum())[:lc - k]:
        gone = ndimage.binary_dilation(comp, lr.EIGHT, iterations=lr.REMOVE_GROW) & ~other
        ys, xs = (torch.from_numpy(v) for v in np.nonzero(gone))
        out[:, ys, xs] = empty_model[:, ys, xs]
        edited |= gone
        record["actions"].append({"colour": colour, "kind": "remove", "at": [round(v, 1) for v in lr.centre_of(comp)],
                                  "pixels": int(comp.sum()), "blob": b, "learned": lc, "objects": "learned"})
    if len(regs) < lc - k:
        record["actions"].append({"colour": colour, "kind": "no-pixels", "extra": lc - k - len(regs), "blob": b, "learned": lc})


def plan_late_first(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra=True, pk=([], [])):
    """P1-bs at step 14: the paste of P1-bn (min(k-b, k-l) copies only when both counters read too few) and no removal; a colour
    the learned counter reads as having an extra is logged as remove-deferred (its removal is decided again at the later step)."""
    learned = (len(pk[0]), len(pk[1]))
    out, edited, record = plan_repair_agree(p01, p_model, d_model, k, empty01, empty_model, prior, False,
                                            (min(learned[0], k), min(learned[1], k)))
    record["preview_learned_counts"], record["rule"] = [int(v) for v in learned], "late-remove, paste step"
    record["actions"] = [a for a in record["actions"] if a["kind"] != "skip-disagree"]
    for ci, colour in enumerate(("red", "blue")):
        b, lc = record["preview_counts"][ci], learned[ci]
        for a in record["actions"]:
            if a["colour"] == colour and "learned" in a:
                a["learned"] = lc
        if lc > k:
            record["actions"].append({"colour": colour, "kind": "remove-deferred", "blob": b, "learned": lc})
        elif not (b < k and lc < k) and (b != k or lc != k):
            record["actions"].append({"colour": colour, "kind": "skip-disagree", "blob": b, "learned": lc,
                                      "blob_wants": wants(b, k), "learned_wants": wants(lc, k)})
    record["repaired"] = bool(edited.any())
    return out, edited, record


def plan_late_remove(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra=True, pk=([], [])):
    """P1-bs at the removal step: no paste; for each colour the learned counter reads as having an extra (l > k), remove its
    l - k smallest learned objects, whatever the blob counter reads."""
    learned = (len(pk[0]), len(pk[1]))
    red, blue = pcr.colour_pixels(p01[None], empty01)
    red, blue = red[0], blue[0]
    blob = (len(lr.objects(red)), len(lr.objects(blue)))
    record = {"preview_counts": list(blob), "preview_learned_counts": [int(v) for v in learned], "rule": "late-remove, removal step",
              "actions": []}
    out, edited = d_model.clone(), np.zeros((64, 64), bool)
    for ci, (colour, mask, other) in enumerate((("red", red, blue), ("blue", blue, red))):
        if learned[ci] > k and remove_extra:
            remove_learned_objects(out, edited, record, colour, mask, other, pk[ci], blob[ci], learned[ci], k, empty_model)
    record["repaired"] = bool(edited.any())
    return out, edited, record


class AgreeRule:
    """The swap for paper1_layout_repair.plan_repair: reads the preview with the learned counter, applies the chosen rule
    (agree: plan_repair_agree, the labelled variant P1-bn-agree; intended: plan_repair_intended, P1-bn), and checks it against
    B442's plan wherever the two counters read the same counts for both colours (for intended, only where no colour reads too
    many, since its removals take the learned counter's objects rather than the blob counter's)."""

    def __init__(self, counter, rule="agree", remove_step=None):
        self.counter, self.rule, self.remove_step = counter, rule, remove_step
        self.checked = self.mismatched = 0
        self.step = None            # late-remove: the sampler step being planned, set by the look-ahead wrapper in cmd_sample

    def __call__(self, p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra=True):
        if self.rule == "late-remove":
            pk = self.counter.read(np.asarray(p01)[None])[0]
            learned = (len(pk[0]), len(pk[1]))
            if self.step is None:
                raise SystemExit("late-remove: the planned step was not recorded")
            plan = plan_late_remove if self.step == self.remove_step else plan_late_first
            out, edited, rec = plan(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra, pk)
            comparable = self.step != self.remove_step and tuple(rec["preview_counts"]) == learned and max(learned) <= k
        elif self.rule == "intended":
            pk = self.counter.read(np.asarray(p01)[None])[0]
            learned = (len(pk[0]), len(pk[1]))
            out, edited, rec = plan_repair_intended(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra, pk)
            comparable = tuple(rec["preview_counts"]) == learned and max(learned) <= k
        else:
            rc, bc = self.counter.counts(np.asarray(p01)[None])
            learned = (rc[0], bc[0])
            out, edited, rec = plan_repair_agree(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra, learned)
            comparable = tuple(rec["preview_counts"]) == learned
        if comparable:
            o2, e2, r2 = ORIGINAL_PLAN(p01, p_model, d_model, k, empty01, empty_model, prior, remove_extra)
            self.checked += 1
            if not (torch.equal(out, o2) and np.array_equal(edited, e2)):
                self.mismatched += 1
                raise SystemExit(f"{self.rule} rule differs from B442's plan where both counters read {learned} (k={k})")
        return out, edited, rec


RULE_TEXT = {"agree": "P1-bn-agree, per colour: paste min(k-b, k-l) copies only when both counters read too few; remove the "
                      "min(b-k, l-k) smallest blob objects only when both read too many; otherwise nothing (skip-disagree)",
             "intended": "P1-bn, per colour: paste min(k-b, k-l) copies only when both counters read too few; remove the l-k smallest "
                         "of the learned counter's objects whenever it reads too many (l > k), whatever the blob counter reads; "
                         "otherwise nothing (skip-disagree)",
             "late-remove": "P1-bs, per colour: at step 14 paste min(k-b, k-l) copies only when both counters read too few, and no "
                            "removal; at the removal step (18) read a new look-ahead preview and remove the l-k smallest of the learned "
                            "counter's objects whenever it reads too many (l > k), whatever the blob counter reads; no paste there"}


def cmd_sample(args, rest):
    base = pbs.build_parser().parse_args(["sample", "--run", args.run, "--root", args.root] + rest)
    late = args.rule == "late-remove"
    if late:
        if not 14 < args.remove_step < ps.STEPS or "--repair-steps" in rest:
            raise SystemExit("late-remove: --remove-step is a sampler step after 14; leave --repair-steps alone (set here)")
        base.repair_steps = f"14,{args.remove_step}"
    want = [14, args.remove_step] if late else [14]
    if base.tries != 1 or base.counter != "blob" or pbs.parse_steps(base.repair_steps) != want or base.hold != 8:
        raise SystemExit("P1-bn and P1-bs are single try, blob counter as the base, repair at step 14 held 8 (B442); leave those at "
                         "their defaults")
    rule = None
    original_look_ahead = lr.look_ahead
    if args.rule in ("agree", "intended", "late-remove"):
        rule = AgreeRule(pbs.LearnedCounter(args.counter_checkpoint), args.rule, args.remove_step if late else None)
        lr.plan_repair = rule
    if late:
        def look_ahead(denoise, x, d_r, t, r, n_steps):
            rule.step = r
            return original_look_ahead(denoise, x, d_r, t, r, n_steps)
        lr.look_ahead = look_ahead
    try:
        pbs.cmd_sample(base)
    finally:
        lr.plan_repair = ORIGINAL_PLAN
        lr.look_ahead = original_look_ahead
    folder = Path(args.root) / args.run
    s = json.loads((folder / "summary.json").read_text())
    s.update({"wrapper": "paper1_improved_sampler.py sample", "rule": args.rule,
              "rule_text": RULE_TEXT.get(args.rule),
              "remove_step": args.remove_step if late else None,
              "hold_rule": "B442's hold: each repaired case's edited pixels are pulled onto its edited picture for 8 steps from the "
                           "repair; a case repaired again at the later step holds its newest edited picture over the union of its "
                           "still-held pixels and the new edits, for 8 steps from that step (paper1_best_sampler.best_heun)",
              "rule_counter_checkpoint": None if rule is None else args.counter_checkpoint,
              "rule_counter_threshold": None if rule is None else rule.counter.thr,
              "rule_checked_against_b442_plan": None if rule is None else {"cases": rule.checked, "mismatched": rule.mismatched}})
    (folder / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps({k: s[k] for k in ("rule", "actions", "repaired_tries", "evaluations_per_picture", "seconds_per_picture",
                                        "rule_checked_against_b442_plan")}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# P1-bm: best of 4 picked by the learned counter on the finished picture


def cmd_pick_finished(args):
    begin = time.time()
    folder = ps.run_dir(args)
    counts = ps.parse_counts(args.counts)
    srcs = {k: Path(args.tries_run.format(k=k)) for k in counts}     # one tries run for all counts, or one per count ({k} in the path)
    tsums = {k: json.loads((srcs[k] / "summary.json").read_text()) for k in counts}
    tries = args.tries
    for k, t in tsums.items():
        if t["tries"] != tries:
            raise SystemExit(f"{srcs[k]} drew {t['tries']} tries, not {tries}")
    recs = {}
    for src in sorted(set(srcs.values())):
        for line in (src / "repairs.jsonl").read_text().splitlines():
            r = json.loads(line)
            recs[(r["count"], r["base_seed"], r["try"])] = r
    counter = pbs.LearnedCounter(args.counter_checkpoint)
    empty01 = ps.load_mean_empty(args.mean_empty)
    picks, hist, evals, cases, finished = [], {str(j): 0 for j in range(tries)}, 0.0, 0, {}
    for k in counts:
        src = srcs[k]
        seeds = ps.seeds_for(args, k)
        missing = [(s, j) for s in seeds for j in range(tries)
                   if (k, s, j) not in recs or not (src / "tries" / f"try-{j}" / f"count-{k}" / f"{s + pbs.TRY_OFFSET * j:06d}.png").exists()]
        if missing:
            raise SystemExit(f"count {k}: {len(missing)} tries without a record or a finished picture, first {missing[:3]}")
        finished[f"count-{k}"] = {"cases": len(seeds), "tries_finished": len(seeds) * tries}
        reads = []
        for j in range(tries):
            pics = ps.load_pictures(src / "tries" / f"try-{j}" / f"count-{k}", [s + pbs.TRY_OFFSET * j for s in seeds])
            lrc, lbc = counter.counts(pics.numpy())
            brc, bbc = pcr.count_objects(pics, empty01)
            reads.append({"learned": list(zip(lrc, lbc)), "blob": list(zip(brc, bbc))})
        out = folder / f"count-{k}"
        out.mkdir(parents=True, exist_ok=True)
        for m, s in enumerate(seeds):
            j = next((j for j in range(tries) if tuple(reads[j]["learned"][m]) == (k, k)), 0)
            shutil.copyfile(src / "tries" / f"try-{j}" / f"count-{k}" / f"{s + pbs.TRY_OFFSET * j:06d}.png", out / f"{s:06d}.png")
            hist[str(j)] += 1
            picks.append({"seed": int(s), "count": k, "counter": "learned-finished", "try": j,
                          "learned": [list(map(int, reads[t]["learned"][m])) for t in range(tries)],
                          "blob": [list(map(int, reads[t]["blob"][m])) for t in range(tries)]})
            evals += sum(recs[(k, s, t)]["evaluations"] for t in range(tries))
            cases += 1
    (folder / "picks.json").write_text(json.dumps(picks) + "\n")
    seconds = time.time() - begin
    per = evals / max(1, cases)
    summary = {"stage": "p1bm-pick-finished", "tries_run": args.tries_run, "tries": tries, "try_offset": pbs.TRY_OFFSET,
               "pick_rule": "first try whose learned-counter (red, blue) count on the finished picture is (k, k); try 0 when none",
               "counter_checkpoint": counter.path, "counter_threshold": counter.thr, "every_try_finished": finished,
               "pick_try_histogram": hist, "cases": cases,
               "evaluations_per_picture": round(per, 3), "evaluations_per_try_mean": {k: t["evaluations_per_try_mean"] for k, t in tsums.items()},
               "expert_calls_per_picture": round(per * lr.EXPERT_CALLS_PER_EVAL, 2),
               "delta_calls_per_picture": round(per * lr.DELTA_CALLS_PER_EVAL, 2),
               "counter_reads_per_picture": tries,
               "sampling_seconds_per_picture_of_tries_run": round(sum(t["seconds_per_picture"] * t["cases"] for t in tsums.values()) /
                                                                 max(1, sum(t["cases"] for t in tsums.values())), 4),
               "tries_run_device": sorted({t["device"] for t in tsums.values()}),
               "pick_seconds_per_picture": round(seconds / max(1, cases), 4), "pick_device": ps.device_name(),
               "seed_choice": {"split": args.split, "set": args.set, "side": args.side, "limit": args.limit}}
    (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)


def cmd_pick_saved(args):
    """P1-bv: the P1-bt rule over tries saved as <tries-dir with {j}>/count-<k>/<seed + 1,000,000 j>.png (EXP-F-04's joint-model
    tries), for every N from 1 to --max-tries: the first of tries 0 to N-1 whose learned count on the finished picture is (k, k),
    else try 0. Writes <run>/best-of-<N>/count-<k>/<seed>.png, picks.json and summary.json."""
    begin = time.time()
    folder = ps.run_dir(args)
    counter = pbs.LearnedCounter(args.counter_checkpoint)
    empty01 = ps.load_mean_empty(args.mean_empty)
    tries = args.max_tries
    picks, hist = [], {n: {str(j): 0 for j in range(n)} for n in range(1, tries + 1)}
    cases = 0
    for k in ps.parse_counts(args.counts):
        seeds = ps.seeds_for(args, k)
        paths = {j: [Path(args.tries_dir.format(j=j)) / f"count-{k}" / f"{s + pbs.TRY_OFFSET * j:06d}.png" for s in seeds]
                 for j in range(tries)}
        missing = [str(p) for j in paths for p in paths[j] if not p.exists()]
        if missing:
            raise SystemExit(f"count {k}: {len(missing)} saved tries missing, first {missing[:2]}")
        reads = []
        for j in range(tries):
            pics = pcr.load_paths(paths[j])
            lrc, lbc = counter.counts(pics.numpy())
            brc, bbc = pcr.count_objects(pics, empty01)
            reads.append({"learned": list(zip(lrc, lbc)), "blob": list(zip(brc, bbc))})
        for m, s in enumerate(seeds):
            chosen = {}
            for n in range(1, tries + 1):
                j = next((j for j in range(n) if tuple(reads[j]["learned"][m]) == (k, k)), 0)
                out = folder / f"best-of-{n}" / f"count-{k}"
                out.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(paths[j][m], out / f"{s:06d}.png")
                hist[n][str(j)] += 1
                chosen[str(n)] = j
            picks.append({"seed": int(s), "count": k, "counter": "learned-finished", "try_by_n": chosen,
                          "learned": [list(map(int, reads[t]["learned"][m])) for t in range(tries)],
                          "blob": [list(map(int, reads[t]["blob"][m])) for t in range(tries)]})
            cases += 1
    (folder / "picks.json").write_text(json.dumps(picks) + "\n")
    summary = {"stage": "p1bv-pick-saved", "tries_dir": args.tries_dir, "max_tries": tries, "try_offset": pbs.TRY_OFFSET,
               "pick_rule": "for each N, the first of tries 0 to N-1 whose learned-counter (red, blue) count on the finished picture "
                            "is (k, k); try 0 when none",
               "counter_checkpoint": counter.path, "counter_threshold": counter.thr, "cases": cases,
               "pick_try_histogram_by_n": {str(n): h for n, h in hist.items()},
               "pick_seconds_per_picture": round((time.time() - begin) / max(1, cases), 4), "pick_device": ps.device_name(),
               "seed_choice": {"split": args.split, "set": args.set, "side": args.side, "limit": args.limit}}
    (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# The learned counter's read of finished pictures


def cmd_read_learned(args):
    folder = ps.run_dir(args)
    counter = pbs.LearnedCounter(args.counter_checkpoint)
    empty = ps.load_mean_empty(args.mean_empty)
    path = folder / "count-read.json"
    result = json.loads(path.read_text()) if path.exists() else {}
    counts = ps.parse_counts(args.counts)
    overlaps = {k: pcr.lone_overlap(k, ps.seeds_for(args, k), empty) for k in counts}
    for name in args.folders.split(","):
        src = Path(name)
        per, pooled = {}, []
        for k in counts:
            seeds = ps.seeds_for(args, k)
            images = ps.load_pictures(src / f"count-{k}", seeds)
            rc, bc = counter.counts(images.numpy())
            rows = [{"seed": s, **r} for s, r in zip(seeds, pcr.right_read(images, empty, k, rc, bc, overlaps[k]))]
            per[f"count-{k}"] = pcr.summary(rows) | {"per_seed": rows}
            pooled += rows
        result[name] = {"pictures": str(src), "settings": {"counter": "learned", "checkpoint": counter.path, "threshold": counter.thr},
                        "seed_choice": {"split": args.split, "set": args.set, "side": args.side, "limit": args.limit},
                        "pooled": pcr.summary(pooled), "per_count": per}
        print(json.dumps({name: result[name]["pooled"]}), flush=True)
    path.write_text(json.dumps(result, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------------------------
# The comparison table


def failure(r, k):
    if r["counts_right"]:
        return "right"
    total = r["red_count"] + r["blue_count"]
    return "too few" if total < 2 * k else "too many" if total > 2 * k else "wrong split"


def rows_by_case(entry):
    return {(int(c.split("-")[1]), r["seed"]): r for c, b in entry["per_count"].items() for r in b["per_seed"]}


def action_of(rec):
    kinds = {a["kind"] for rep in rec.get("repairs", [rec]) for a in rep.get("actions", [])}
    if "add" in kinds and rec.get("repaired"):
        return "added a copy"
    if "remove" in kinds and rec.get("repaired"):
        return "removed an object"
    if "skip-disagree" in kinds:
        return "skipped for disagreement"
    return "no repair"


def cmd_table(args):
    folder = ps.run_dir(args)
    reads = {"blob": json.loads(Path(args.blob_read).read_text()), "learned": json.loads(Path(args.learned_read).read_text())}
    methods = [m.split("=", 1) for m in args.methods.split(";")]
    out = {"reads": {"blob": args.blob_read, "learned": args.learned_read}, "methods": {}}
    for name, pics in methods:
        m = {"pictures": pics}
        for which, rd in reads.items():
            cases = rows_by_case(rd[pics])
            fails = {"too few": 0, "too many": 0, "wrong split": 0}
            per = {}
            for (k, s), r in cases.items():
                f = failure(r, k)
                if f != "right":
                    fails[f] += 1
                per.setdefault(k, {"cases": 0, "counts_right": 0})
                per[k]["cases"] += 1
                per[k]["counts_right"] += int(r["counts_right"])
            m[which] = {**rd[pics]["pooled"], "failures": fails, "per_count": {str(k): v for k, v in sorted(per.items())}}
        sp = Path(pics) / "summary.json"
        if sp.exists():
            s = json.loads(sp.read_text())
            m["compute"] = {key: s.get(key) for key in ("evaluations_per_picture", "expert_calls_per_picture", "delta_calls_per_picture",
                                                         "seconds_per_picture", "sampling_seconds_per_picture_of_tries_run",
                                                         "pick_seconds_per_picture", "device", "tries_run_device", "tries")}
        rp = Path(pics) / "repairs.jsonl"
        if rp.exists() and sp.exists() and json.loads(sp.read_text()).get("tries", 1) == 1:
            recs = {(r["count"], r["seed"]): r for r in map(json.loads, rp.read_text().splitlines())}
            kinds, joint, colour_skips = {}, {}, {}
            learned_rows = rows_by_case(reads["learned"][pics])
            for key, r in recs.items():
                for rep in r.get("repairs", []):
                    for a in rep.get("actions", []):
                        kinds[a["kind"]] = kinds.get(a["kind"], 0) + 1
                        if a["kind"] == "skip-disagree":
                            pair = f"blob {a['blob_wants']}, learned {a['learned_wants']}"
                            colour_skips[pair] = colour_skips.get(pair, 0) + 1
                act = action_of(r)
                lr_row = learned_rows.get(key)
                outcome = failure(lr_row, key[0]) if lr_row else "unread"
                joint.setdefault(act, {}).setdefault(outcome, 0)
                joint[act][outcome] += 1
            m["repairs"] = {"cases": len(recs), "cases_repaired": sum(bool(r["repaired"]) for r in recs.values()),
                            "action_counts_per_colour": kinds, "skips_by_what_each_counter_wanted": colour_skips,
                            "case_action_against_learned_outcome": joint}
        out["methods"][name] = m
    (folder / "table.json").write_text(json.dumps(out, indent=1) + "\n")
    lines = ["| method | counts right, blob | counts right, learned | contact | mostly purple | per count 1/2/3, learned | "
             "too many / too few / wrong split, learned | too many / too few / wrong split, blob | evaluations per picture |", "|---|" + "---:|" * 8]
    for name, m in out["methods"].items():
        b, lrn = m["blob"], m["learned"]
        pc = "/".join(str(v["counts_right"]) for v in lrn["per_count"].values())
        fl, fb = lrn["failures"], b["failures"]
        ev = (m.get("compute") or {}).get("evaluations_per_picture")
        lines.append(f"| {name} | {b['counts_right']} | {lrn['counts_right']} | {b['contact']} | {b['mostly_purple']} | {pc} | "
                     f"{fl['too many']} / {fl['too few']} / {fl['wrong split']} | {fb['too many']} / {fb['too few']} / "
                     f"{fb['wrong split']} | {ev} |")
    for name, m in out["methods"].items():
        if "repairs" in m:
            rp = m["repairs"]
            lines += ["", f"**{name}: repair actions** (cases {rp['cases']}, repaired {rp['cases_repaired']}); per colour: "
                      + ", ".join(f"{k} {v}" for k, v in sorted(rp["action_counts_per_colour"].items())), "",
                      "| case action | right | too many | too few | wrong split |", "|---|---:|---:|---:|---:|"]
            for act, o in sorted(rp["case_action_against_learned_outcome"].items()):
                lines.append(f"| {act} | {o.get('right', 0)} | {o.get('too many', 0)} | {o.get('too few', 0)} | {o.get('wrong split', 0)} |")
            if rp["skips_by_what_each_counter_wanted"]:
                lines += ["", "Skipped colours by what each counter alone wanted: " + ", ".join(
                    f"{k}: {v}" for k, v in sorted(rp["skips_by_what_each_counter_wanted"].items()))]
    (folder / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def cmd_paired(args):
    """One-sided exact McNemar on one per-case field (contact by default) of a count-read.json: each --a folder against --b on
    the cases both hold. b = cases where A holds and B does not, c = the reverse; p = P(X >= b) for X ~ Binomial(b + c, 1/2),
    the test that A is better. Writes <run>/paired.json and prints it."""
    from scipy.stats import binomtest
    folder = ps.run_dir(args)
    read = json.loads(Path(args.read).read_text())
    ref = rows_by_case(read[args.b])
    out = {"read": args.read, "field": args.field, "b": args.b, "test": "one-sided exact McNemar, A better than B", "rows": {}}
    for a in args.a.split(","):
        mine = rows_by_case(read[a])
        shared = sorted(set(mine) & set(ref))
        b = sum(1 for key in shared if mine[key][args.field] and not ref[key][args.field])
        c = sum(1 for key in shared if ref[key][args.field] and not mine[key][args.field])
        p = binomtest(b, b + c, 0.5, alternative="greater").pvalue if b + c else 1.0
        out["rows"][a] = {"cases": len(shared), "a_total": sum(bool(mine[key][args.field]) for key in shared),
                          "b_total": sum(bool(ref[key][args.field]) for key in shared), "a_only": b, "b_only": c,
                          "p_one_sided": float(p)}
    (folder / "paired.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("sample", help="B442's sampler with --rule off (identity) or agree (P1-bn); other flags go to "
                                      "paper1_best_sampler.py sample")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--rule", choices=["off", "agree", "intended", "late-remove"], required=True)
    p.add_argument("--remove-step", type=int, default=18, help="late-remove (P1-bs): the sampler step of the removal")
    p.add_argument("--counter-checkpoint", default=str(COUNTER))
    p = sub.add_parser("pick-finished")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--tries-run", default=str(TRIES_RUN), help="the tries run; {k} in the path for one run per asked count")
    p.add_argument("--tries", type=int, default=4)
    p.add_argument("--counter-checkpoint", default=str(COUNTER))
    p.add_argument("--mean-empty", default=str(pcr.MEAN_EMPTY))
    split_args(p)
    p = sub.add_parser("pick-saved")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--tries-dir", required=True, help="a saved try's folder with {j} for the try number, holding count-<k>/")
    p.add_argument("--max-tries", type=int, default=5)
    p.add_argument("--counter-checkpoint", default=str(COUNTER))
    p.add_argument("--mean-empty", default=str(pcr.MEAN_EMPTY))
    split_args(p)
    p = sub.add_parser("read-learned")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--folders", required=True, help="comma-separated absolute picture folders holding count-<k>/<seed:06d>.png")
    p.add_argument("--counter-checkpoint", default=str(COUNTER))
    p.add_argument("--mean-empty", default=str(pcr.MEAN_EMPTY))
    split_args(p)
    p = sub.add_parser("table")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--blob-read", required=True)
    p.add_argument("--learned-read", required=True)
    p.add_argument("--methods", required=True, help="'name=absolute folder;name=folder;...', folders as keyed in both reads")
    p = sub.add_parser("paired")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--read", required=True, help="a count-read.json")
    p.add_argument("--a", required=True, help="comma-separated folders (keys of the read) to test")
    p.add_argument("--b", required=True, help="the folder each is tested against")
    p.add_argument("--field", default="contact")
    args, rest = ap.parse_known_args(argv)
    if args.stage == "sample":
        cmd_sample(args, rest)
        return
    if rest:
        ap.error(f"unrecognised arguments: {' '.join(rest)}")
    {"pick-finished": cmd_pick_finished, "pick-saved": cmd_pick_saved, "read-learned": cmd_read_learned, "table": cmd_table, "paired": cmd_paired}[args.stage](args)


if __name__ == "__main__":
    main()
