#!/usr/bin/env python3
"""Paper 1, D34: tries pruned at step 14 (artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D34: tries
pruned at step 14 (after Compositional Diffusion with Guided Search)', design commit 95e9124e). Nothing here changes the design; this
file writes down how D34's pictures are drawn, checked, counted and read, committed before any D34 picture is drawn, before any
sheet exists and before any reviewer exists.

The two sets (the same 626 evaluation touching cases):
  pruned_at_step_14   D34. D15's sampler unchanged (paper1_d15_tries.py sample --source rule: D13's arm d13 with paper1_d15_rule's
                      rule layouts, D12's pipeline, so P1-ct's repair at step 14, the step-18 removal with look-ahead, late weight 0,
                      autoguidance placement a, w 1.5, steps 23 to 31), with one change: per batch of cases, the four tries (try j
                      from case seed + 1,000,000 j, as D15's) are each run to step 14, up to and including the step-14 repair's own
                      4-step look-ahead preview; each try's preview is read by the learned counter (P1-ai, threshold 0.5); the kept
                      try is the first whose read is (k, k), or try 0 when none is; only the kept try is repaired at step 14 and
                      finished. Its picture is the case's picture; there is no pick after.
  four_tries_picked   the paper's recipe: D15's four finished tries and D9's pick, paper1-d15-pick/both/best-of-4 (on record).
  Only the pruning differs.

Which read decides at step 14. The design names "the learned counter (the read the step-14 repair already makes)". In this pipeline
the step-14 repair is B442's planner (paper1_look_undo.B442Then18 calls paper1_improved_sampler.ORIGINAL_PLAN at step 14), which reads
the step-14 look-ahead preview with the colour-blob counter (paper1_count_read's rules), not the learned counter; the learned counter
is read at step 18. So the read here is the learned counter on the preview the step-14 repair already computes: no new network call
and no new preview, one counter read per try, made as the step-18 rule makes its read (one picture at a time,
paper1_look_undo.CN['counter'], the same P1-ai counter object). The blob counter's read of the same preview is recorded beside it and
decides nothing. The design's "clean prediction" is taken to be that preview: the repair reads the preview because D itself is too
blurry to count at step 14 (paper1_layout_repair's docstring, dial probe D3).

How the pruned run is drawn (sample --prune on). The sampler chain is built exactly as paper1_d15_tries.py sample builds it
(paper1_d13_layout_best.main's set-up, then paper1_autoguide_look_undo.cmd_sample around paper1_halved_look_undo around
paper1_look_undo.cmd_sample), with two swaps, both in this file:
  - paper1_best_sampler.cmd_sample (called once by paper1_look_undo.cmd_sample) is replaced by `driver` below: the same set-up lines
    (nets, correction, counter, empty scene, centre prior, sigmas, batches of --batch 128 cases per count in seed order), and per
    batch the four tries to step 14 then the kept tries finished together as one batch of the same size.
  - D13's layout wrapper around paper1_late_band.late_masked_denoiser (it finds its pictures' seeds in the calling frame of
    paper1_best_sampler.cmd_sample) is replaced by `layout_maker` below: the same arithmetic (each denoiser holds the rule layouts of
    the pictures it is called on, pdl.conditioned around every call, inside P1-dk's step wrapper), with the rows set by the driver.
    Its checks: a try's batch denoiser's first call is at step 0 on paper1_sample.starting_noise of that try's seeds, bit for bit;
    a subset denoiser made by paper1_look_undo.look_undo at step 18 holds the batch rows at its `sub` (matched by the largest share
    of bit-equal values against the batch's x at that step, as D13); the kept batch's rows are set from the kept try seeds and its
    maps are checked equal to paper1_d15_rule.rule_layouts of those seeds. Any mismatch stops the run after its summary is written.
  The sampler loop is paper1_look_undo.cn_heun line for line, cut in two at step 14 (`to_step14`, `from_step14`): steps 0 to 13,
  step 14's first evaluation and the look-ahead preview; then the step-14 repair's plan and commit, step 14's second evaluation and
  steps 15 to 31 (the step-18 removal through paper1_look_undo.look_undo unchanged). No hold can be active before the first repair
  step (14), so held() is the identity there and is not called. The kept batch is the four tries' step-14 states, row m taken from
  try kept[m]: x, D, the held D (equal to D), the preview, its 8-bit read and the try's per-case record. Every call in the kept batch
  is on a batch of the same size as the unpruned try's, so a kept picture equals the unpruned try's picture wherever the network's
  arithmetic per row does not depend on the other rows (the kept-try check below tests it).

Network calls, counted two ways, both written into each run's summary.json and pruned.jsonl:
  record   the recipe's own convention: the sampler's per-case record of evaluations (paper1_best_sampler's, which counts a
           batch-wide re-evaluation only for the repaired cases) times paper1_autoguide_look_undo's network calls per evaluation
           (5 + 3 x the run's counted share of evaluations in the guide window 23 to 31). A pruned case's evaluations are the kept
           try's whole record plus, for each other try, its evaluations to step 14: 2 x 14 + 1 + the preview's 3 = 32. The recipe's
           figure on record is D15's best of 4, 1,696.752 per picture (paper1-d15-quality/d15-quality.json compute), the sum of the
           four tries' figures counted the same way.
  counted  every row the network was actually called on, per case: 5 calls per row-evaluation (3 experts, 2 correction
           applications) and 3 more (the guides) at steps 23 to 31; this includes the batch-wide re-evaluations. Reported beside it,
           with D15's same count from its summaries (evaluations_counted_per_picture and its in-window part).

Identity (registered: "with pruning off, the pictures equal the paper's recipe's at seeds 0 to 7 exactly"). launch_d34.sh identity,
one batch job, per count k at case seeds 0 to 7 (one batch of 8), stopping at its first failure:
  recipe-try<j>-c<k>  paper1_d15_tries.py sample --source rule, unchanged, try j from seeds s + 1,000,000 j (the recipe's own code);
  pick-recipe-c<k>    paper1_d9_pick.py pick over those four tries (D9's pick, unchanged);
  off-c<k>            this file, sample --prune off: the four tries each run to step 14 and then finished, in the same batches;
  pick-off-c<k>       paper1_d9_pick.py pick over off-c<k>/tries/try-<j>;
  on-c<k>             this file, sample --prune on (the pruned path at the same seeds, the same batch size);
  identity-c<k>       `identity`: every try picture of off equal to the recipe's by file bytes; the picked pictures equal; on's
                      step-14 previews equal off's for all four tries; on's kept picture equal to off's picture of that try, and its
                      record (repairs, evaluations) equal. Any difference exits 1.
Kept-try check (the supervisor's brief): on the 626 run, `kept-check --count k` compares each pruned picture with D15's own picture of
the kept try (paper1-d15-tries-626/rule-try<j>-c<k>, drawn in the same batches of 128). The first KEPT_CHECK_CASES (32) cases per
count must be byte-identical (exit 1 otherwise, so the next count does not run); all cases are compared and reported, with the kept
record against D15's repairs.jsonl row and this run's step-14 previews against D15's saved step-14 previews (repaired cases only,
deciding nothing).

The sheet (items, build, lists, recheck): D15's sheet with these two sets: P1-da's brief word for word, 8x nearest neighbour to 512 x
512, P1-dd's 60 renderer-known controls, fresh letter-only names (SHUFFLE_SEED 1510, assignment by random.Random(1511)) checked against
every earlier sheet's key.json, lists dealt as D15's from LIST_SEED 1514 into ceil(pictures / 94) lists, overlap lists o1 and o2 (10
percent of the non-control pictures and of the controls, OVERLAP_SEED 1512); 1513 draws nothing. A case whose two pictures are
byte-identical shows once (row same_picture_two_or_more_sets, its call counting for both). Seeds 1510 to 1514 are used by no earlier
sheet key.json or lists.json (checked 2026-12-06 over paper1/*/ and paper1/*/*/; the latest used were D25's 1470 and D15's 1420) and
by no earlier script. The leak check searches sheet/ and calls/ for row and set names, source paths, file names (each picture and the
try it came from), case, try and scene numbers, and source folder names (D15's list plus D34's folders; not "d34", since the brief
names the sheet folder paper1-d34-blind-626); any hit exits 1.

auto --run paper1-d34-auto (deciding nothing; the brief's automatic numbers): counts right by the learned counter and pixel contact
(paper1_sample.contact) on both sets' 626 pictures, as D9's pick reads them; network calls per picture both ways; the pruning's own
numbers (kept-try histogram, cases with no try right at step 14, how often the kept try's finished picture has the counts right, cases
the blob counter's read would have kept differently). Writes auto.json.

read (the bar, review-experiment-designs.md D34, fixed here before any call; new = pruned_at_step_14, ref = four_tries_picked, both
called on this one sheet):
  calls ratio   new's network calls per picture (record convention, auto.json, weighted by cases over the three counts) over the
                recipe's 1,696.752 (D15's best of 4 on record, read from d15-quality.json and checked equal).
  pass          calls ratio at most CALLS_RATIO_MAX (0.6), and counts right (new) and contact (new) each at most WITHIN (5) below ref's
  fail          counts right (new) or contact (new) more than FAIL_BELOW (10) below ref's
  inconclusive  anything else, reported with every number
  "Within 5" is read as not more than 5 below: a set ahead of the recipe keeps its counts and contact. Order pass, fail,
  inconclusive (the two cannot both hold). Deciding nothing: paired counts and contact (exact McNemar both ways), per count, too
  many / too few / wrong split, calls both ways, the automatic reads, calibration controls overall and per list (a list below 0.85
  flagged), overlap agreement, the pixel contact rule against the calls, the prediction. Writes blind-read.json; refuses to
  overwrite.

  bash launch_d34.sh identity | pruned | auto | sheet | on-node <auto|sheet>
  python paper1_d34_pruned.py read --run paper1-d34-blind-626
"""
import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "investigation"))
import paper1_cx_blind as cx  # noqa: E402
import paper1_cy_blind as cy  # noqa: E402
import paper1_da_blind as da  # noqa: E402
import paper1_sheets as sh  # noqa: E402
import paper1_d15_tries as d15  # noqa: E402

ROOT = sh.PAPER1_ROOT
N_TRIES = 4
TRY_OFFSET = 1_000_000
PRUNE_STEP = 14
TO_STEP14_BASE = 2 * PRUNE_STEP + 1        # steps 0 to 13 twice, step 14's first evaluation; the preview's own are added
FORBIDDEN = range(90_000, 92_000)          # never sampled (held for other work)
IDENTITY_SEEDS = "0-7"
KEPT_CHECK_CASES = 32
COUNTS = cx.COUNTS
D15_TRY_RUN = d15.TRY_RUN                  # paper1-d15-tries-626
D15_PICK = d15.PICK_RUN                    # paper1-d15-pick
D15_QUALITY = d15.QUALITY_FILE             # paper1-d15-quality/d15-quality.json
D11_CHECKPOINT = d15.D11_CHECKPOINT
D12_SETTINGS = d15.D12_SETTINGS
IDENTITY_RUN = ROOT / "paper1-d34-identity"
PRUNED_RUN = ROOT / "paper1-d34-pruned-626"
AUTO_RUN = ROOT / "paper1-d34-auto"
AUTO_FILE = AUTO_RUN / "auto.json"
NEW_SET, REF_SET = "pruned_at_step_14", "four_tries_picked"
SHARED_ROW, CTL = d15.SHARED_ROW, d15.CTL
SETS = (NEW_SET, REF_SET)
ROWS = SETS + (SHARED_ROW,)
SOURCE_DIR = {NEW_SET: PRUNED_RUN / "pruned-c{k}" / "count-{k}", REF_SET: D15_PICK / "both" / "best-of-4" / "count-{k}"}
SCALE = da.SCALE
SHUFFLE_SEED, OVERLAP_SEED, LIST_SEED = 1510, 1512, 1514   # 1511 = SHUFFLE_SEED + 1 assigns names; 1513 draws nothing
PER_LIST = 94                              # lists of at most 94 pictures, as D15's 93 or 94
OVERLAP_PERCENT = da.OVERLAP_PERCENT
NUMBERS, YESNO = da.NUMBERS, da.YESNO
FIELDS = NUMBERS + YESNO
CONTROL_FLAG = da.CONTROL_FLAG
# the bar (review-experiment-designs.md, D34), fixed before any call
RECIPE_CALLS = 1696.752         # D15's best of 4, network calls per picture (record convention), d15-quality.json compute
CALLS_RATIO_MAX = 0.6           # pass: calls per picture at most 0.6 of the recipe's ...
WITHIN = 5                      # ... and counts right and contact each at most 5 below the recipe's on the same sheet
FAIL_BELOW = 10                 # fail: counts right or contact more than 10 below the recipe's
PREDICTION = ("Calls fall to about 0.45 of the recipe's, counts within 5, contact 5 to 15 below, because contact is decided after "
              "step 14 and four finished tries give the pick four chances at it: inconclusive or fail on contact. A surprise would be "
              "contact within 5, which would make the four full tries unnecessary")
SOURCE_NAMES = tuple(dict.fromkeys(
    d15.SOURCE_NAMES
    + ("d15", "paper1-d15-blind-626", "paper1-d34-identity", "paper1-d34-pruned-626", "paper1-d34-auto", "pruned", "prune",
       "pruned_at_step_14", "four_tries_picked", "kept-check", "step14-previews")
    # not "d34": the brief names the sheet folder paper1-d34-blind-626, as D15's names paper1-d15-blind-626 (D15 left "d15" out)
    + tuple(f"pruned-c{k}" for k in COUNTS) + tuple(f"kept-check-c{k}" for k in COUNTS)))
BRIEF = da.BRIEF
resolve = cy.resolve


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def case_key(k, s):
    return f"count-{k}/{int(s):06d}"


# ---------------------------------------------------------------------------------------------------------------------------------------
# sample: the layout wrapper, the sampler loop cut at step 14, and the driver

DRV = {"k": None, "seeds": None, "maps": None, "cases": None, "phase": None, "kind": None, "x_at_step": {}, "calls": {},
       "made": 0, "mismatches": 0, "log": None, "checks": {}}


def _caller_subset():
    """('subset', locals) when paper1_look_undo.look_undo (or late_add) is making this denoiser, else None (the driver's batch)."""
    f = sys._getframe(2)
    while f is not None:
        if Path(f.f_code.co_filename).name == "paper1_look_undo.py" and f.f_code.co_name in ("look_undo", "late_add"):
            return f.f_locals
        f = f.f_back
    return None


def _log(rec):
    DRV["mismatches"] += rec.get("mismatches", 0)
    by = DRV["checks"].setdefault(rec["checked_by"], {"calls": 0, "mismatches": 0})
    by["calls"] += 1
    by["mismatches"] += rec.get("mismatches", 0)
    if rec.get("mismatches") or rec["checked_by"] != "held rows, same length":
        with open(DRV["log"], "a") as f:
            f.write(json.dumps(rec) + "\n")


def set_rows(k, seeds, cases, phase, kind):
    """The driver's batch: row r holds try seed seeds[r] of case cases[r]; its layout is the rule's for that try seed."""
    import torch
    import paper1_interaction as pi
    import paper1_d15_rule as rule
    maps, names = rule.rule_layouts(k, seeds)
    for r, s in enumerate(seeds):                     # each row's layout depends on its own seed only (the kept batch relies on it)
        if not torch.equal(rule.rule_layouts(k, [s])[0][0], maps[r]):
            raise SystemExit(f"D34: the rule layout of seed {s} depends on the other seeds of its batch")
    DRV.update({"k": k, "seeds": [int(s) for s in seeds], "maps": maps.to(pi.DEV), "cases": list(cases), "phase": phase,
                "kind": kind, "x_at_step": {}})
    return names


def layout_maker(original, window):
    """paper1_late_band.late_masked_denoiser with each denoiser holding the rule layouts of the pictures it is called on (module
    docstring), its rows checked, and every call counted per case."""
    import torch
    import paper1_sample as ps
    import paper1_d11_layout as pdl

    def make(nets_, model, k, n, mode, empty, log):
        inner = original(nets_, model, k, n, mode, empty, log)
        loc = _caller_subset()
        if loc is None:
            kind = DRV["kind"]
            if DRV["k"] != k or len(DRV["seeds"]) != n:
                raise SystemExit(f"D34: a batch denoiser of {n} pictures at count {k} for a driver batch of {len(DRV['seeds'])}")
            rows = list(range(n))
        else:
            kind = "subset"
            if DRV["k"] != k or [int(s) for s in loc["seeds"]] != DRV["seeds"]:
                raise SystemExit("D34: a subset denoiser was made for pictures outside the current batch")
            rows = [int(j) for j in loc["sub"]]
            if len(rows) != n:
                raise SystemExit(f"D34: subset of {len(rows)} rows for a denoiser of {n} pictures")
        layout = DRV["maps"][rows]
        cases = [DRV["cases"][r] for r in rows]
        seeds = [DRV["seeds"][r] for r in rows]
        batch_ref = DRV["x_at_step"]
        ident = DRV["made"]
        DRV["made"] += 1
        state = {"first": True}

        def denoise(x, s, step, second=False):
            i = int(step)
            rec = {"denoiser": ident, "kind": kind, "count": k, "step": i, "second": bool(second), "pictures": len(x),
                   "phase": DRV["phase"]}
            if len(x) != len(layout):
                rec.update({"checked_by": "length", "mismatches": len(x)})
            elif state["first"]:
                state["first"] = False
                if kind == "try batch":
                    if i != 0:
                        rec.update({"checked_by": "starting noise, bit-equal rows", "mismatches": len(x),
                                    "note": f"first call at step {i}"})
                    else:
                        x0, _ = ps.starting_noise(seeds)
                        x0 = x0.to(x.device, x.dtype)
                        found = []
                        for r in range(len(x)):
                            eq = (x[r][None] == x0).flatten(1).all(1).nonzero().flatten().tolist()
                            found.append(eq[0] if len(eq) == 1 else -1)
                        rec.update({"checked_by": "starting noise, bit-equal rows", "matched": sum(f >= 0 for f in found),
                                    "mismatches": sum(f != r for r, f in enumerate(found))})
                elif kind == "kept batch":
                    rec.update({"checked_by": "kept batch rows set by the driver (maps checked against the rule there)",
                                "mismatches": 0})
                else:
                    ref = batch_ref.get(i)
                    if ref is None:
                        rec.update({"checked_by": "batch state", "mismatches": len(x), "note": f"no batch x at step {i}"})
                    else:
                        best, second_share, bad = [], [], 0
                        xc = x.detach().cpu()
                        for r in range(len(x)):
                            share = (xc[r][None] == ref).flatten(1).float().mean(1)
                            top = torch.topk(share, min(2, len(share)))
                            best.append(float(top.values[0]))
                            second_share.append(float(top.values[1]) if len(top.values) > 1 else 0.0)
                            bad += int(int(top.indices[0]) != rows[r])
                        rec.update({"checked_by": f"batch x at step {i}, largest share of bit-equal values",
                                    "best_share_min": round(min(best), 5), "second_share_max": round(max(second_share), 5),
                                    "mismatches": bad})
            else:
                rec.update({"checked_by": "held rows, same length", "mismatches": 0})
            if kind != "subset" and not second:
                batch_ref[i] = x.detach().cpu().clone()
            _log(rec)
            inw = int(i in window)
            for c in cases:
                t = DRV["calls"].setdefault(c, {}).setdefault(DRV["phase"], [0, 0])
                t[0] += 1
                t[1] += inw
            with pdl.conditioned(model, layout):
                return inner(x, s, step, second)
        return denoise
    return make


def to_step14(denoise, x, t, k, seeds, encoder, args):
    """paper1_look_undo.cn_heun's lines from step 0 to step 14's look-ahead preview (module docstring). Returns the state."""
    import paper1_sample as ps
    import paper1_layout_repair as lr
    import paper1_best_sampler as pbs
    import paper1_look_undo as plu
    if args.counter != "blob" or args.dry_run:
        raise SystemExit("D34: P1-cn's single try, blob base counter, no dry run")
    steps = pbs.parse_steps(args.repair_steps)
    if steps != [PRUNE_STEP, plu.CN["remove_step"]] or plu.CN["mode"] != "b442-look-undo-both":
        raise SystemExit(f"D34: repair steps {steps}, mode {plu.CN['mode']}; D15's sampler repairs at 14 and 18 in P1-ct's mode")
    plu.CN["denoise"] = denoise
    n = len(x)
    records = [{"seed": int(s), "count": k, "repaired": False, "evaluations": lr.EVALS_BASE, "repairs": []} for s in seeds]
    for i in range(PRUNE_STEP + 1):
        t_cur, t_next = t[i], t[i + 1]
        d = denoise(x, t_cur, i, False)
        if i == PRUNE_STEP:
            d0 = d                     # held(d, 14): no hold is active before the first repair step
            preview, extra = lr.look_ahead(denoise, x, d0, t, i, args.preview_steps)
            p01 = lr.to01(encoder, preview)
            if getattr(lr.plan_repair, "step", None) != PRUNE_STEP:
                raise SystemExit("D34: the step-14 rule did not record step 14")
            return {"x": x, "d": d, "d0": d0, "preview": preview, "p01": p01, "extra": extra, "records": records, "n": n}
        d_cur = (x - d) / t_cur
        x_next = x + (t_next - t_cur) * d_cur
        if i < ps.STEPS - 1:
            d_eval = denoise(x_next, t_next, i, True)
            x_next = x + (t_next - t_cur) * 0.5 * (d_cur + (x_next - d_eval) / t_next)
        x = x_next


def from_step14(denoise, st, t, k, seeds, encoder, empty01, empty_model, prior, args, folder, tag=""):
    """paper1_look_undo.cn_heun's lines from step 14's repair plan to the end, on a state from to_step14 (or rows of several)."""
    import torch
    from pathlib import Path as _P
    import paper1_sample as ps
    import paper1_layout_repair as lr
    import paper1_best_sampler as pbs
    import paper1_look_undo as plu
    CN = plu.CN
    CN["denoise"] = denoise
    x, d, d0, preview, p01, extra, records = (st[key] for key in ("x", "d", "d0", "preview", "p01", "extra", "records"))
    n = len(x)
    steps = pbs.parse_steps(args.repair_steps)
    many = len(steps) > 1
    hold_t = hold_m = None
    hold_from, hold_to = [-1] * n, [-1] * n
    if getattr(lr.plan_repair, "step", None) != PRUNE_STEP:
        raise SystemExit("D34: the step-14 rule is not set to step 14 before the step-14 plan")

    def held(d, i):
        active = [j for j in range(n) if hold_from[j] <= i < hold_to[j]]
        if not active:
            return d
        d = d.clone()
        d[active] = d[active] + hold_m[active] * (hold_t[active] - d[active])
        return d

    for i in range(PRUNE_STEP, ps.STEPS):
        t_cur, t_next = t[i], t[i + 1]
        if i != PRUNE_STEP:
            d = denoise(x, t_cur, i, False)
        if i in steps:
            if i != PRUNE_STEP:
                d0 = held(d, i)
            if CN["mode"] != "off" and i == CN["remove_step"]:
                preview, edits, mask_list, chosen, recs = plu.look_undo(x, d, d0, t, i, k, seeds, encoder, empty01, empty_model,
                                                                        prior, args, folder, records,
                                                                        (hold_t, hold_m, hold_from, hold_to), CN["log"])
                masks = [mask_list[j] for j in chosen]
                for j in range(n):
                    rec = {"step": i, **recs[j]}
                    records[j]["repairs"].append(rec)
                    if len(records[j]["repairs"]) == 1:
                        records[j].update({kk: v for kk, v in rec.items() if kk not in ("step", "repaired")})
            else:
                if i != PRUNE_STEP:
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
                        stem = _P(f"{stem}-s{i:02d}")
                    for part, img in (("before", d0[j]), ("preview", preview[j]), ("edited", edits[j]), ("after", d_again[j])):
                        lr.save_one(encoder, img, _P(f"{stem}-{part}.png"))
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
    return x, records


PRUNE = {"on": None}


def driver(args):
    """Replaces paper1_best_sampler.cmd_sample for this process (module docstring)."""
    import torch
    import paper1_sample as ps
    import paper1_layout_repair as lr
    import paper1_best_sampler as pbs
    import paper1_look_undo as plu
    import paper1_d15_rule as rule
    prune = PRUNE["on"]
    if args.tries != 1 or args.correction != "centre" or args.hold < 0 or args.strength <= 0:
        raise SystemExit("D34: one try per sampler call, the centre correction (D13's layout network loaded in its place)")
    folder = ps.run_dir(args)
    if (folder / "repairs.jsonl").exists() or (folder / "pruned.jsonl").exists():
        raise SystemExit(f"{folder} already holds a run; never overwrite")
    nets, encoder = ps.load_three(args)
    make, loaded = pbs.load_correction(args, nets)
    counter = plu.CN["counter"]                       # P1-ai, the same counter object the step-18 rule reads with
    empty01 = ps.load_mean_empty(args.mean_empty)
    empty_model = ((empty01 * 255.0 - 128.0) / 127.5).permute(2, 0, 1).contiguous()
    prior, prior_centres = lr.centre_prior(args.prior_split, empty01)
    t = ps.sigmas()
    counts = ps.parse_counts(args.counts)
    rows, per_case, centres, begin = [], [], {}, time.time()
    for k in counts:
        seeds_k = ps.seeds_for(args, k)
        if any(s + TRY_OFFSET * j in FORBIDDEN for s in seeds_k for j in range(N_TRIES)):
            raise SystemExit("D34: a seed in 90,000 to 91,999 would be sampled")
        for batch in ps.batches(seeds_k, args.batch):
            n = len(batch)
            cases = [case_key(k, s) for s in batch]
            states, learned, blob, extras = [], [], [], []
            for j in range(N_TRIES):
                seeds_j = [s + TRY_OFFSET * j for s in batch]
                centres.update(rule.rule_record(k, seeds_j))
                x, _ = ps.starting_noise(seeds_j)
                set_rows(k, seeds_j, cases, f"try{j}-to-step14", "try batch")
                denoise = make(k, n)
                st = to_step14(denoise, x, t, k, seeds_j, encoder, args)
                learned.append([[len(p[0]), len(p[1])] for p in (counter.read(np.asarray(st["p01"][m])[None])[0] for m in range(n))])
                blob.append([[int(a), int(b)] for a, b in pbs.blob_counts(st["p01"], empty01)])
                extras.append(int(st["extra"]))
                for m in range(n):
                    lr.save_one(encoder, st["preview"][m],
                                folder / "step14-previews" / f"try-{j}" / f"count-{k}" / f"{seeds_j[m]:06d}.png")
                if not prune:                              # pruning off: this try finished in its own batch, as the recipe
                    DRV["phase"] = f"try{j}-after-step14"
                    x, recs = from_step14(denoise, st, t, k, seeds_j, encoder, empty01, empty_model, prior, args, folder)
                    ps.save(ps.to_uint8(encoder, x), folder / "tries" / f"try-{j}" / f"count-{k}", seeds_j)
                    for r, s in zip(recs, batch):
                        r.update({"try": j, "base_seed": int(s)})
                    with open(folder / "repairs.jsonl", "a") as f:
                        for r in recs:
                            f.write(json.dumps(r) + "\n")
                    rows += recs
                    st = {"records": recs}
                states.append(st)
            if len(set(extras)) != 1:
                raise SystemExit(f"D34: the tries' step-14 previews took different numbers of evaluations: {extras}")
            to14 = TO_STEP14_BASE + extras[0]
            kept = [next((j for j in range(N_TRIES) if tuple(learned[j][m]) == (k, k)), 0) for m in range(n)]
            kept_blob = [next((j for j in range(N_TRIES) if tuple(blob[j][m]) == (k, k)), 0) for m in range(n)]
            if prune:
                merged = {key: torch.stack([states[kept[m]][key][m] for m in range(n)]) for key in ("x", "d", "d0", "preview")}
                merged["p01"] = np.stack([states[kept[m]]["p01"][m] for m in range(n)])
                merged["extra"] = extras[0]
                merged["records"] = [states[kept[m]]["records"][m] for m in range(n)]
                seeds_kept = [s + TRY_OFFSET * kept[m] for m, s in enumerate(batch)]
                states = None
                set_rows(k, seeds_kept, cases, "kept-after-step14", "kept batch")
                denoise = make(k, n)
                x, recs = from_step14(denoise, merged, t, k, seeds_kept, encoder, empty01, empty_model, prior, args, folder)
                merged = None
                ps.save(ps.to_uint8(encoder, x), folder / f"count-{k}", batch)
                for m, (r, s) in enumerate(zip(recs, batch)):
                    r.update({"try": kept[m], "base_seed": int(s)})
                with open(folder / "repairs.jsonl", "a") as f:
                    for r in recs:
                        f.write(json.dumps(r) + "\n")
                rows += recs
            for m, s in enumerate(batch):
                key = case_key(k, s)
                if prune:
                    ev = recs[m]["evaluations"] + to14 * (N_TRIES - 1)
                    finished = {"kept_try_record_evaluations": recs[m]["evaluations"]}
                else:
                    ev = sum(states[j]["records"][m]["evaluations"] for j in range(N_TRIES))
                    finished = {"tries_record_evaluations": [states[j]["records"][m]["evaluations"] for j in range(N_TRIES)]}
                calls = DRV["calls"].get(key, {})
                row = {"count": k, "seed": int(s), "step14_learned": [learned[j][m] for j in range(N_TRIES)],
                       "step14_blob_deciding_nothing": [blob[j][m] for j in range(N_TRIES)],
                       "kept_try": kept[m], "kept_try_seed": int(s) + TRY_OFFSET * kept[m],
                       "none_right_at_step14": all(tuple(learned[j][m]) != (k, k) for j in range(N_TRIES)),
                       "kept_try_by_blob_read_deciding_nothing": kept_blob[m],
                       "evaluations_to_step14_per_try": to14, **finished, "evaluations_record": ev,
                       "calls_counted_by_phase": {ph: 5 * v[0] + 3 * v[1] for ph, v in sorted(calls.items())},
                       "evaluations_counted": sum(v[0] for v in calls.values()),
                       "evaluations_counted_in_window": sum(v[1] for v in calls.values()),
                       "calls_counted": sum(5 * v[0] + 3 * v[1] for v in calls.values())}
                per_case.append(row)
                with open(folder / "pruned.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
            states = None
    seconds = time.time() - begin
    kinds = {}
    for r in rows:
        for rep in r.get("repairs", []):
            for a in rep.get("actions", []):
                kinds[a["kind"]] = kinds.get(a["kind"], 0) + 1
    cases_n = len(per_case)
    evals = float(np.mean([c["evaluations_record"] for c in per_case]))
    summary = {"stage": "p1-best-sampler", **loaded, "delta_applications": lr.APPLICATIONS,
               "repair_steps": pbs.parse_steps(args.repair_steps),
               "sigma_repair_steps": [round(float(t[s]), 4) for s in pbs.parse_steps(args.repair_steps)], "hold": args.hold,
               "strength": args.strength, "counter": args.counter, "counter_checkpoint": None, "counter_threshold": None,
               "dry_run": args.dry_run, "preview_steps": args.preview_steps, "remove_extra": not args.keep_extra,
               "tries": 1, "try_offset": TRY_OFFSET, "prior_centres": prior_centres, "counts": counts, "cases": cases_n,
               "repaired_tries": sum(r["repaired"] for r in rows), "actions": kinds,
               "evaluations_per_picture": round(evals, 3),
               "evaluations_rule": ("pruning on: per case the kept try's record plus, for each other try, its evaluations to step 14 "
                                    f"({TO_STEP14_BASE} + the preview's own); pruning off: the four tries' records summed")
                                   if prune else "pruning off: per case the four tries' records summed (best of 4's cost)",
               "evaluations_per_try_mean": round(float(np.mean([r["evaluations"] for r in rows])), 3),
               "evaluations_base": lr.EVALS_BASE,
               "expert_calls_per_picture": round(evals * lr.EXPERT_CALLS_PER_EVAL, 2),
               "delta_calls_per_picture": round(evals * lr.DELTA_CALLS_PER_EVAL, 2),
               "seed_choice": {"seeds": args.seeds, "split": args.split, "set": args.set, "side": args.side, "limit": args.limit},
               "seconds": round(seconds, 1), "seconds_per_picture": round(seconds / max(1, cases_n), 4), "device": ps.device_name(),
               "d34_driver": {
                   "prune": "on" if prune else "off", "prune_step": PRUNE_STEP, "tries": N_TRIES,
                   "keep_rule": "the first try whose learned count of its step-14 look-ahead preview is (k, k); try 0 when none",
                   "read": "paper1_look_undo.CN['counter'] (P1-ai) on each try's step-14 preview, one picture at a time",
                   "kept_try_histogram": {str(j): sum(c["kept_try"] == j for c in per_case) for j in range(N_TRIES)},
                   "cases_none_right_at_step14": sum(c["none_right_at_step14"] for c in per_case),
                   "cases_kept_differently_by_blob_read_deciding_nothing": sum(c["kept_try"] != c["kept_try_by_blob_read_deciding_nothing"]
                                                                              for c in per_case),
                   "calls_counted_per_picture": round(float(np.mean([c["calls_counted"] for c in per_case])), 3),
                   "evaluations_counted_per_picture": round(float(np.mean([c["evaluations_counted"] for c in per_case])), 3),
                   "evaluations_counted_in_window_per_picture": round(float(np.mean([c["evaluations_counted_in_window"]
                                                                                    for c in per_case])), 3),
                   "calls_counted_rule": "per case, every row the network was called on: 5 per row-evaluation, 3 more at steps 23-31",
                   "layout_rows": {"denoisers_made": DRV["made"], "mismatches": DRV["mismatches"], "by_check": DRV["checks"],
                                   "log": str(DRV["log"])},
                   "rule_centres": centres}}
    (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    ps.log_json(folder, "timing", {k: v for k, v in summary.items() if k != "d34_driver"})


def cmd_sample(argv):
    """sample --prune {on,off} <paper1_d13_layout_best.py sample flags>: the chain as paper1_d15_tries.py sample --source rule builds
    it (module docstring), with the driver and the layout wrapper of this file."""
    if len(argv) < 3 or argv[0] != "--prune" or argv[1] not in ("on", "off"):
        raise SystemExit("usage: paper1_d34_pruned.py sample --prune {on,off} --run <run> --mode b442-look-undo-both <seed flags>")
    prune, rest = argv[1] == "on", argv[2:]
    if "--checkpoint" in rest or "--correction" in rest or "--correction-checkpoint" in rest or "--tries" in rest:
        raise SystemExit("D34: the arm sets the correction and one try per sampler call; give no --checkpoint, --correction or --tries")
    if "--mode" not in rest or rest[rest.index("--mode") + 1] != "b442-look-undo-both":
        raise SystemExit("D34 runs D12's mode only: --mode b442-look-undo-both")
    import paper1_interaction as pi
    import paper1_late_band as plb
    import paper1_halved_look_undo as phl
    import paper1_autoguide_look_undo as pal
    import paper1_best_sampler as pbs
    import paper1_d11_layout as pdl
    import paper1_d13_layout_best as pdlb
    import paper1_d15_rule as rule
    checkpoint = pdlb.CHECKPOINTS["d13"]
    if str(checkpoint) != D11_CHECKPOINT or not checkpoint.is_file():
        raise SystemExit(f"D34: D11's checkpoint {checkpoint}")
    run = rest[rest.index("--run") + 1]
    root = Path(rest[rest.index("--root") + 1]) if "--root" in rest else ROOT
    folder = root / run
    folder.mkdir(parents=True, exist_ok=True)
    DRV["log"] = folder / "layout-calls.jsonl"
    if DRV["log"].exists() or (folder / "summary.json").exists():
        raise SystemExit(f"{folder} already holds a run; never overwrite")
    PRUNE["on"] = prune
    record, loads = {}, []
    original_load = pi.load_interaction

    def load_interaction(path):                       # paper1_d13_layout_best.main's swap, for D11's checkpoint only
        if Path(path).resolve() != checkpoint.resolve():
            return original_load(path)
        loads.append(str(path))
        net, rec = pdl.load_layout(path)
        record["layout_in_trained"] = rec["layout_in_trained"]
        return net, {k: v for k, v in rec.items() if k != "layout_in_trained"}
    pi.load_interaction = load_interaction
    window = pal.GUIDE_STEP_WINDOWS[pdlb.GUIDE_STEPS]
    plb.late_masked_denoiser = layout_maker(plb.late_masked_denoiser, window)   # inside P1-dk's step wrapper, as D13's
    pbs.cmd_sample = driver
    phl.WEIGHTS = pdlb.D2_WEIGHTS
    pal.cmd_sample(pdlb.PLACEMENT, pdlb.GUIDE_WEIGHT, ["--late-weight", pdlb.LATE_WEIGHT, "sample", *rest,
                                                      "--checkpoint", str(checkpoint)], pdlb.GUIDE_STEPS)
    path = folder / "summary.json"
    s = json.loads(path.read_text())
    if s.get("late_weight") != 0.0 or s.get("checkpoint") != str(checkpoint):
        raise SystemExit(f"{path}: late_weight {s.get('late_weight')}, checkpoint {s.get('checkpoint')}")
    if len(loads) != 1 or record.get("layout_in_trained") is not True:
        raise SystemExit(f"D34: the layout network was loaded {len(loads)} times, layout_in trained {record.get('layout_in_trained')}")
    rec_calls = s.get("network_calls_per_picture")
    s["d34"] = {"design": "review-experiment-designs.md, D34 (commit 95e9124e)", "prune": "on" if prune else "off",
                "arm": "d13", "layout": "given", "layout_source": "rule", "checkpoint": str(checkpoint),
                "checkpoint_sha256": d15.sha_file(checkpoint), "layout_in_trained": record["layout_in_trained"],
                "layout_rule": d15.RULE_TEXT, "rule_constants": rule.constants_record(), "rule_file_sha256": d15.sha_file(rule.__file__),
                "late_weight": 0.0, "placement": pdlb.PLACEMENT, "guide_weight": pdlb.GUIDE_WEIGHT, "guide_steps": pdlb.GUIDE_STEPS,
                "halved_weights_widened_to": list(pdlb.D2_WEIGHTS),
                "network_calls_per_picture_record_convention": rec_calls,
                "network_calls_per_picture_counted": s["d34_driver"]["calls_counted_per_picture"],
                "layout_row_mismatches": DRV["mismatches"], "argv": argv}
    path.write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps({"prune": s["d34"]["prune"], "cases": s.get("cases"), "evaluations_per_picture": s.get("evaluations_per_picture"),
                      "network_calls_per_picture": rec_calls, "counted": s["d34_driver"]["calls_counted_per_picture"],
                      "kept": s["d34_driver"]["kept_try_histogram"], "layout_row_mismatches": DRV["mismatches"]}), flush=True)
    if DRV["mismatches"]:
        raise SystemExit(f"D34: {DRV['mismatches']} layout row mismatches; see {DRV['log']}")


# ---------------------------------------------------------------------------------------------------------------------------------------
# identity (seeds 0 to 7) and the kept-try check (the 626)


def _rows(folder):
    return {(r["count"], r["seed"]): r for r in map(json.loads, (folder / "repairs.jsonl").read_text().splitlines())}


def _pruned(folder):
    return {(r["count"], r["seed"]): r for r in map(json.loads, (folder / "pruned.jsonl").read_text().splitlines())}


def _same(a, b):
    return a.is_file() and b.is_file() and a.read_bytes() == b.read_bytes()


def _pixels(a, b):
    if not (a.is_file() and b.is_file()):
        return {"missing": [str(p) for p in (a, b) if not p.is_file()]}
    xa = np.asarray(Image.open(a).convert("RGB")).astype(int)
    xb = np.asarray(Image.open(b).convert("RGB")).astype(int)
    return {"max_abs": int(np.abs(xa - xb).max()), "pixels_differ": int((xa != xb).any(2).sum())}


def cmd_identity(args):
    k = args.count
    out_dir = resolve(args.run)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "identity.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    import paper1_sample as ps
    seeds = ps.parse_seeds(IDENTITY_SEEDS)
    R = IDENTITY_RUN
    off, on = R / f"off-c{k}", R / f"on-c{k}"
    tries = {"compared": 0, "identical": 0, "differing": []}
    for j in range(N_TRIES):
        for s in seeds:
            name = f"{s + TRY_OFFSET * j:06d}.png"
            a, b = R / f"recipe-try{j}-c{k}" / f"count-{k}" / name, off / "tries" / f"try-{j}" / f"count-{k}" / name
            tries["compared"] += 1
            if _same(a, b):
                tries["identical"] += 1
            else:
                tries["differing"].append({"try": j, "seed": s, **_pixels(a, b)})
    picks = {"compared": 0, "identical": 0, "differing": []}
    for s in seeds:
        name = f"{s:06d}.png"
        a = R / f"pick-recipe-c{k}" / "both" / "best-of-4" / f"count-{k}" / name
        b = R / f"pick-off-c{k}" / "both" / "best-of-4" / f"count-{k}" / name
        picks["compared"] += 1
        if _same(a, b):
            picks["identical"] += 1
        else:
            picks["differing"].append({"seed": s, **_pixels(a, b)})
    previews = {"compared": 0, "identical": 0, "differing": []}
    for j in range(N_TRIES):
        for s in seeds:
            name = f"{s + TRY_OFFSET * j:06d}.png"
            a = on / "step14-previews" / f"try-{j}" / f"count-{k}" / name
            b = off / "step14-previews" / f"try-{j}" / f"count-{k}" / name
            previews["compared"] += 1
            if _same(a, b):
                previews["identical"] += 1
            else:
                previews["differing"].append({"try": j, "seed": s, **_pixels(a, b)})
    pr, off_rows, on_rows = _pruned(on), _rows(off), _rows(on)
    kept = {"compared": 0, "identical": 0, "records_equal": 0, "differing": [], "kept_try_histogram": {}}
    for s in seeds:
        j = pr[(k, s)]["kept_try"]
        kept["kept_try_histogram"][str(j)] = kept["kept_try_histogram"].get(str(j), 0) + 1
        ts = s + TRY_OFFSET * j
        a, b = on / f"count-{k}" / f"{s:06d}.png", off / "tries" / f"try-{j}" / f"count-{k}" / f"{ts:06d}.png"
        kept["compared"] += 1
        same = _same(a, b)
        ra, rb = on_rows.get((k, ts), {}), off_rows.get((k, ts), {})
        req = ra.get("repairs") == rb.get("repairs") and ra.get("evaluations") == rb.get("evaluations")
        kept["identical"] += same
        kept["records_equal"] += req
        if not (same and req):
            kept["differing"].append({"seed": s, "kept_try": j, "picture_identical": same, "record_equal": req, **_pixels(a, b)})
    sums = {}
    for name, folder in [(f"recipe-try{j}-c{k}", R / f"recipe-try{j}-c{k}") for j in range(N_TRIES)] + [("off", off), ("on", on)]:
        sm = json.loads((folder / "summary.json").read_text())
        rows = (sm.get("d13") or {}).get("layout_rows") or {}
        sums[name] = {"layout_row_mismatches": rows.get("mismatches") if name.startswith("recipe") else sm["d34"]["layout_row_mismatches"],
                      "d15_source": (sm.get("d15") or {}).get("source") if name.startswith("recipe") else None,
                      "prune": None if name.startswith("recipe") else sm["d34"]["prune"]}
    checks = {"tries_off_equal_recipe": tries["identical"] == tries["compared"] == N_TRIES * len(seeds),
              "picks_off_equal_recipe": picks["identical"] == picks["compared"] == len(seeds),
              "on_step14_previews_equal_off": previews["identical"] == previews["compared"] == N_TRIES * len(seeds),
              "on_kept_equal_off_try": kept["identical"] == kept["records_equal"] == kept["compared"] == len(seeds),
              "recipe_tries_source_rule": all(sums[f"recipe-try{j}-c{k}"]["d15_source"] == "rule" for j in range(N_TRIES)),
              "layout_rows_zero_mismatches": all(v["layout_row_mismatches"] == 0 for v in sums.values()),
              "off_and_on": sums["off"]["prune"] == "off" and sums["on"]["prune"] == "on"}
    out = {"rule": ("registered identity: with pruning off, the pictures equal the paper's recipe's at seeds 0 to 7 by file bytes (each "
                    "of the four tries and D9's pick); also the pruned path at the same seeds and batch: its step-14 previews equal "
                    "pruning off's, and its kept picture and record equal pruning off's picture and record of that try"),
           "count": k, "seeds": IDENTITY_SEEDS, "tries": tries, "picks": picks, "step14_previews": previews, "kept": kept,
           "runs": sums, "checks": checks, "pass": all(checks.values())}
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"count": k, "checks": checks, "pass": out["pass"]}), flush=True)
    if not out["pass"]:
        raise SystemExit(f"IDENTITY FAILED (count {k}): " + ", ".join(n for n, v in checks.items() if not v))


def cmd_kept_check(args):
    k = args.count
    out_dir = resolve(args.run)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "kept-check.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    run = PRUNED_RUN / f"pruned-c{k}"
    split = sorted(json.loads(cx.SPLIT.read_text())["evaluation"][f"count-{k}"]["touching"])
    pr, mine = _pruned(run), _rows(run)
    theirs = {}
    for j in range(N_TRIES):
        theirs.update(_rows(D15_TRY_RUN / f"rule-try{j}-c{k}"))
    same, rec_same, differing, prev = [], [], [], {"compared": 0, "identical": 0, "differing": []}
    for s in split:
        j = pr[(k, s)]["kept_try"]
        ts = s + TRY_OFFSET * j
        a = run / f"count-{k}" / f"{s:06d}.png"
        b = D15_TRY_RUN / f"rule-try{j}-c{k}" / f"count-{k}" / f"{ts:06d}.png"
        ok = _same(a, b)
        ra, rb = mine.get((k, ts), {}), theirs.get((k, ts), {})
        req = ra.get("repairs") == rb.get("repairs") and ra.get("evaluations") == rb.get("evaluations")
        same.append(ok)
        rec_same.append(req)
        if not (ok and req):
            had18 = [bool(((r.get("repairs") or [{}, {}])[-1].get("p1cn") or {}).get("tried")) for r in (ra, rb)]
            differing.append({"seed": s, "kept_try": j, "picture_identical": ok, "record_equal": req,
                              "step18_removal_tried_pruned_d15": had18, **_pixels(a, b)})
        for jj in range(N_TRIES):
            tj = s + TRY_OFFSET * jj
            d15p = D15_TRY_RUN / f"rule-try{jj}-c{k}" / "repairs" / f"count-{k}" / f"{tj:06d}-s14-preview.png"
            if d15p.is_file():
                prev["compared"] += 1
                mp = run / "step14-previews" / f"try-{jj}" / f"count-{k}" / f"{tj:06d}.png"
                if _same(mp, d15p):
                    prev["identical"] += 1
                else:
                    prev["differing"].append({"seed": s, "try": jj, **_pixels(mp, d15p)})
    first = KEPT_CHECK_CASES
    out = {"rule": (f"each pruned picture against D15's own picture of the kept try (paper1-d15-tries-626/rule-try<j>-c{k}, the same "
                    f"batches of 128), by file bytes; registered: the first {first} cases identical. The kept record (repairs, "
                    "evaluations) against D15's repairs.jsonl row, and this run's step-14 previews against D15's saved step-14 "
                    "previews (cases D15 repaired at step 14), are reported"),
           "count": k, "cases": len(split), "identical_first_32": sum(same[:first]), "identical_all": sum(same),
           "records_equal_first_32": sum(rec_same[:first]), "records_equal_all": sum(rec_same),
           "differing": differing, "step14_previews_against_d15_saved": prev,
           "kept_try_histogram": {str(j): sum(pr[(k, s)]["kept_try"] == j for s in split) for j in range(N_TRIES)},
           "pass": len(split) >= first and all(same[:first])}
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({kk: out[kk] for kk in ("count", "cases", "identical_first_32", "identical_all", "records_equal_all",
                                             "kept_try_histogram", "pass")}), flush=True)
    if not out["pass"]:
        raise SystemExit(f"KEPT-TRY CHECK FAILED (count {k}): {first - sum(same[:first])} of the first {first} pictures differ")


# ---------------------------------------------------------------------------------------------------------------------------------------
# auto: the automatic counts, contact and calls (deciding nothing)


def source_path(s, k, seed):
    return Path(str(SOURCE_DIR[s]).format(k=k)) / f"{seed:06d}.png"


def calls_both_ways():
    """Network calls per picture, both sets, both conventions (module docstring)."""
    new_sum = [json.loads((PRUNED_RUN / f"pruned-c{k}" / "summary.json").read_text()) for k in COUNTS]
    n = sum(x["cases"] for x in new_sum)
    new_record = sum(x["cases"] * x["network_calls_per_picture"] for x in new_sum) / n
    new_counted = sum(x["cases"] * x["d34_driver"]["calls_counted_per_picture"] for x in new_sum) / n
    quality = json.loads(D15_QUALITY.read_text())
    recipe_record = quality["compute"][d15.NEW_SET]["best_of_n_network_calls_per_picture"][str(N_TRIES)]
    if abs(recipe_record - RECIPE_CALLS) > 1e-6:
        raise SystemExit(f"{D15_QUALITY}: the recipe's calls per picture are {recipe_record}, not {RECIPE_CALLS} as fixed here")
    recipe_counted, per_try = 0.0, {}
    for j in range(N_TRIES):
        ss = [json.loads((D15_TRY_RUN / f"rule-try{j}-c{k}" / "summary.json").read_text()) for k in COUNTS]
        m = sum(x["cases"] for x in ss)
        c = sum(x["cases"] * (5 * x["evaluations_counted_per_picture"] + 3 * x["evaluations_in_window_counted_per_picture"])
                for x in ss) / m
        per_try[str(j)] = round(c, 3)
        recipe_counted += c
    return {"rule": "record: the sampler's per-case evaluations x (5 + 3 x the run's counted share in steps 23-31), the recipe's own "
                    "convention; counted: every row the network was called on, 5 calls per row-evaluation and 3 more at steps 23-31",
            "new_record": round(new_record, 3), "recipe_record": recipe_record, "ratio_record": round(new_record / recipe_record, 4),
            "new_counted": round(new_counted, 3), "recipe_counted": round(recipe_counted, 3),
            "recipe_counted_per_try": per_try, "ratio_counted": round(new_counted / recipe_counted, 4),
            "new_sources": [str(PRUNED_RUN / f"pruned-c{k}" / "summary.json") for k in COUNTS], "recipe_source": str(D15_QUALITY),
            "new_evaluations_per_picture": round(sum(x["cases"] * x["evaluations_per_picture"] for x in new_sum) / n, 3)}


def cmd_auto(args):
    import paper1_sample as ps
    import paper1_count_read as pcr
    import paper1_best_sampler as pbs
    folder = resolve(args.run)
    target = folder / "auto.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    cs = cx.cases()
    if len(cs) != 626:
        raise SystemExit(f"the split holds {len(cs)} evaluation touching cases, not 626")
    counter = pbs.LearnedCounter(ROOT / "paper1-p1ai-counter" / "counter.pt")
    empty01 = ps.load_mean_empty(pcr.MEAN_EMPTY)
    out = {"cases": len(cs), "reads": "counts right by the learned counter (P1-ai) on the finished picture; contact by "
                                      "paper1_sample.contact (the pixel rule), as D9's pick reads them", "sets": {}}
    right = {}
    for s in SETS:
        v = {"counts_right": 0, "contact": 0, "both": 0, "too_few": 0, "too_many": 0, "wrong_split": 0, "per_count": {}}
        for k in COUNTS:
            seeds = [x for kk, x in cs if kk == k]
            pics = pcr.load_paths([source_path(s, k, x) for x in seeds])
            rc, bc = counter.counts(pics.numpy())
            touch = [bool(t) for t in ps.contact(pics, empty01).tolist()]
            ok = [(r, b) == (k, k) for r, b in zip(rc, bc)]
            right[(s, k)] = dict(zip(seeds, ok))
            under = [(r < k or b < k) and not (r > k or b > k) for r, b in zip(rc, bc)]
            over = [(r > k or b > k) and not (r < k or b < k) for r, b in zip(rc, bc)]
            pc = {"counts_right": sum(ok), "contact": sum(touch), "both": sum(a and b for a, b in zip(ok, touch)),
                  "too_few": sum(under), "too_many": sum(over), "wrong_split": len(ok) - sum(ok) - sum(under) - sum(over)}
            v["per_count"][str(k)] = pc
            for key in ("counts_right", "contact", "both", "too_few", "too_many", "wrong_split"):
                v[key] += pc[key]
        out["sets"][s] = v
    pr = {}
    for k in COUNTS:
        pr.update(_pruned(PRUNED_RUN / f"pruned-c{k}"))
    out["pruning"] = {"kept_try_histogram": {str(j): sum(p["kept_try"] == j for p in pr.values()) for j in range(N_TRIES)},
                      "cases_none_right_at_step14": sum(p["none_right_at_step14"] for p in pr.values()),
                      "kept_right_at_step14_and_finished_right": sum(not p["none_right_at_step14"] and right[(NEW_SET, p["count"])][p["seed"]]
                                                                     for p in pr.values()),
                      "kept_right_at_step14_finished_wrong": sum(not p["none_right_at_step14"] and not right[(NEW_SET, p["count"])][p["seed"]]
                                                                 for p in pr.values()),
                      "cases_kept_differently_by_blob_read_deciding_nothing": sum(
                          p["kept_try"] != p["kept_try_by_blob_read_deciding_nothing"] for p in pr.values()),
                      "kept_check": {str(k): {kk: v for kk, v in json.loads((PRUNED_RUN / f"kept-check-c{k}" / "kept-check.json")
                                                                              .read_text()).items() if kk not in ("differing",)}
                                     for k in COUNTS}}
    out["d15_pick_on_record"] = json.loads((D15_PICK / "summary.json").read_text())["by_tries"][str(N_TRIES)]["both"]
    out["calls"] = calls_both_ways()
    out["identity"] = {str(k): json.loads((IDENTITY_RUN / f"identity-c{k}" / "identity.json").read_text())["pass"] for k in COUNTS}
    folder.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"sets": {s: {kk: v for kk, v in out["sets"][s].items() if kk != "per_count"} for s in SETS},
                      "calls": {kk: v for kk, v in out["calls"].items() if "source" not in kk}, "pruning": {
                          kk: v for kk, v in out["pruning"].items() if kk != "kept_check"}}, indent=1), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# items, build, lists, recheck: D15's sheet with this design's sets, seeds and leak words


def checks_before_sheet(cs):
    problems = []
    for k in COUNTS:
        run = PRUNED_RUN / f"pruned-c{k}"
        sm = json.loads((run / "summary.json").read_text())
        b = sm.get("d34") or {}
        got = {"late_weight": sm.get("late_weight"), "placement": b.get("placement"), "guide_weight": b.get("guide_weight"),
               "guide_steps": b.get("guide_steps")}
        if got != D12_SETTINGS:
            problems.append(f"pruned-c{k}: {got}")
        have = {"prune": b.get("prune"), "arm": b.get("arm"), "checkpoint": sm.get("checkpoint"), "layout_source": b.get("layout_source"),
                "layout_in_trained": b.get("layout_in_trained"), "mismatches": b.get("layout_row_mismatches"),
                "cases": sm.get("cases")}
        want = {"prune": "on", "arm": "d13", "checkpoint": D11_CHECKPOINT, "layout_source": "rule", "layout_in_trained": True,
                "mismatches": 0, "cases": sum(kk == k for kk, _ in cs)}
        if have != want:
            problems.append(f"pruned-c{k}: {have}")
        kc = json.loads((PRUNED_RUN / f"kept-check-c{k}" / "kept-check.json").read_text())
        if not kc.get("pass") or kc.get("identical_first_32") != KEPT_CHECK_CASES:
            problems.append(f"kept-check-c{k}: pass {kc.get('pass')}, first 32 identical {kc.get('identical_first_32')}")
        idn = json.loads((IDENTITY_RUN / f"identity-c{k}" / "identity.json").read_text())
        if not idn.get("pass"):
            problems.append(f"identity-c{k}: pass {idn.get('pass')}")
    summary = json.loads((D15_PICK / "summary.json").read_text())
    if summary.get("cases") != 626 or summary.get("max_tries") != N_TRIES or summary.get("tries_dir") != str(d15.TRIES):
        problems.append(f"D15 pick summary: cases {summary.get('cases')}, max_tries {summary.get('max_tries')}, "
                        f"tries_dir {summary.get('tries_dir')}")
    if problems:
        raise SystemExit("; ".join(problems))
    picks = d15.picks_of(d15.NEW_SET)
    pr = {}
    for k in COUNTS:
        pr.update(_pruned(PRUNED_RUN / f"pruned-c{k}"))
    if sorted(picks) != sorted(cs) or sorted(pr) != sorted(cs):
        raise SystemExit(f"cover: D15 picks {len(picks)}, pruned {len(pr)}, split {len(cs)}")
    out, bad = {}, []
    for k, s in cs:
        p = picks[(k, s)]
        j = p["try_by_n_both"][str(N_TRIES)]
        ok = [tuple(p["learned"][i]) == (k, k) for i in range(N_TRIES)]
        first_ok = next((i for i in range(N_TRIES) if ok[i]), 0)
        rl = next((i for i in range(N_TRIES) if ok[i] and p["pixel_contact"][i]), first_ok)
        if rl != j:
            bad.append(f"D15 count {k} seed {s}: picked try {j}, rule {rl}")
        rpath = source_path(REF_SET, k, s)
        rtp = d15.try_path(d15.TRIES, k, s, j)
        if rpath.read_bytes() != rtp.read_bytes():
            bad.append(f"D15 count {k} seed {s}: the picked picture differs from try {j}")
        q = pr[(k, s)]
        jq = q["kept_try"]
        rule_kept = next((i for i in range(N_TRIES) if tuple(q["step14_learned"][i]) == (k, k)), 0)
        if rule_kept != jq:
            bad.append(f"pruned count {k} seed {s}: kept try {jq}, rule {rule_kept}")
        npath = source_path(NEW_SET, k, s)
        entry = {NEW_SET: {"try": jq, "path": str(npath), "try_path": str(npath), "try_seed": s + TRY_OFFSET * jq},
                 REF_SET: {"try": j, "path": str(rpath), "try_path": str(rtp), "try_seed": s + TRY_OFFSET * j}}
        groups = {}
        for x in SETS:
            groups.setdefault(Path(entry[x]["path"]).read_bytes(), []).append(x)
        entry["groups"] = list(groups.values())
        out[(k, s)] = entry
    if bad:
        raise SystemExit(f"{len(bad)} checks fail, first: " + "; ".join(bad[:3]))
    return out


def cmd_items(args):
    folder = resolve(args.run)
    if (folder / "items.json").exists():
        raise SystemExit(f"{folder / 'items.json'} exists; refusing to overwrite")
    cs = cx.cases()
    if len(cs) != 626:
        raise SystemExit(f"the split holds {len(cs)} evaluation touching cases, not 626")
    for k in COUNTS:
        want = sorted(f"{s:06d}.png" for kk, s in cs if kk == k)
        got = {x: sorted(p.name for p in Path(str(SOURCE_DIR[x]).format(k=k)).glob("*.png")) for x in SETS}
        if any(v != want for v in got.values()):
            raise SystemExit(f"count {k}: " + ", ".join(f"{x} {len(v)}" for x, v in got.items()) + f", split {len(want)}; names differ")
    picks = checks_before_sheet(cs)
    folder.mkdir(parents=True, exist_ok=True)
    items = []
    for k, s in cs:
        p = picks[(k, s)]
        base = {"seed": s, "count": k, "side": "touching"}
        for group in p["groups"]:
            first = group[0]
            item = {"row": first if len(group) == 1 else SHARED_ROW, "sets": list(group), **base, "path": p[first]["path"],
                    "try": p[first]["try"], "try_seed": p[first]["try_seed"], "try_path": p[first]["try_path"]}
            if len(group) > 1:
                item["also"] = [{"set": x, "path": p[x]["path"], "try_path": p[x]["try_path"], "try_seed": p[x]["try_seed"]}
                                for x in group[1:]]
            items.append(item)
    ctl = cy.controls()
    dd_ctl = sorted(it["path"] for it in json.loads((d15.P1DD / "items.json").read_text())["items"] if it["row"] == CTL)
    if sorted(c["path"] for c in ctl) != dd_ctl:
        raise SystemExit("the 60 controls differ from P1-dd's")
    items += ctl
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), **{r: sum(it["row"] == r for it in items) for r in ROWS}, CTL: len(ctl), "cases": len(cs),
               "cases_with_a_shared_picture": sum(len(p["groups"]) < len(SETS) for p in picks.values()),
               "try_histogram": {x: {str(j): sum(p[x]["try"] == j for p in picks.values()) for j in range(N_TRIES)} for x in SETS},
               "rule_for_shared_pictures": "a case where both sets' pictures are byte-identical shows one picture; its call counts for "
                                           "each set it stands for",
               "missing_files": len(missing),
               "control": {"source": str(cy.F08_TRUTH), "pictures": str(cy.F08 / "renders-64" / cy.F08_SET),
                           "touching": sum(c["truth_touching"] for c in ctl), "apart": sum(not c["truth_touching"] for c in ctl),
                           "per_count": {k: sum(c["count"] == k for c in ctl) for k in COUNTS}, "seed": cy.CONTROL_SEED,
                           "drawn_by": "paper1_cy_blind.controls()", "same_as_p1dd": True},
               "sources": {x: str(SOURCE_DIR[x]) for x in SETS},
               "checks": {"pruned_runs_prune_on_d12_settings_d11_layout_rule_zero_mismatches": True,
                          "identity_seeds_0_to_7_each_count": True, "kept_check_first_32_each_count": True,
                          "d15_pick_follows_d9_rule_and_equals_its_try": True, "pruned_kept_try_follows_the_step14_rule": True}}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        print("missing, first:", missing[:1])
        raise SystemExit(1)


def cmd_build(args):
    folder = resolve(args.run)
    sheet, key_path = folder / sh.SHEET_DIR, folder / "key.json"
    if key_path.exists() or (sheet.exists() and any(sheet.iterdir())):
        raise SystemExit(f"{folder} already holds a sheet; never overwrite")
    for kp in list(ROOT.glob("*/key.json")) + list(ROOT.glob("*/*/key.json")):
        if kp.parent == folder:
            continue
        try:
            d = json.loads(kp.read_text())
        except ValueError:
            continue
        if isinstance(d, dict) and d.get("shuffle_seed") in range(SHUFFLE_SEED, LIST_SEED + 1):
            raise SystemExit(f"{kp} used shuffle seed {d.get('shuffle_seed')}, inside D34's 1510 to 1514")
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
        Image.fromarray(pixels.repeat(SCALE, 0).repeat(SCALE, 1), "RGB").save(sheet / name)
        key.append({"picture": name, **item})
    key_path.write_text(json.dumps({"rule": "D34: P1-da's brief (P1-cy contact rule and P1-cx count rules); two sets; a shared "
                                            "picture's call counts for each set it stands for", "scale": SCALE,
                                    "shuffle_seed": SHUFFLE_SEED, "key": key}, indent=1) + "\n")
    print(json.dumps({"pictures": len(key), "sheet": str(sheet), "key": str(key_path), "size": 64 * SCALE,
                      "names_checked_against_earlier_sheets": True}), flush=True)


def leak_patterns(key):
    pats = da.leak_patterns(key)
    for e in key:
        for a in e.get("also", []):
            pats[f"path {a['path']}"] = re.compile(re.escape(a["path"]))
            pats[f"path {a['try_path']}"] = re.compile(re.escape(a["try_path"]))
            pats[f"file {Path(a['try_path']).name}"] = re.compile(re.escape(Path(a["try_path"]).name))
            pats[f"seed {a['try_seed']}"] = re.compile(rf"(?<!\d){a['try_seed']}(?!\d)")
    for s in SOURCE_NAMES + SETS + ROWS:
        pats[f"source {s}"] = re.compile(rf"(?<![A-Za-z0-9]){re.escape(s)}(?![A-Za-z0-9])", re.I)
    return pats


def n_lists(n_pictures):
    return math.ceil(n_pictures / PER_LIST)


def cmd_lists(args):
    folder = resolve(args.run)
    sheet, calls = folder / sh.SHEET_DIR, folder / "calls"
    if calls.exists() and any(calls.iterdir()):
        raise SystemExit(f"{calls} is not empty; never overwrite")
    calls.mkdir(exist_ok=True)
    key = json.loads((folder / "key.json").read_text())["key"]
    rng = random.Random(LIST_SEED)
    ctl = sorted(e["picture"] for e in key if e["row"] == CTL)
    main = sorted(e["picture"] for e in key if e["row"] != CTL)
    rng.shuffle(ctl)
    rng.shuffle(main)
    lists = [[] for _ in range(n_lists(len(ctl) + len(main)))]
    for j, name in enumerate(ctl + main):
        lists[j % len(lists)].append(name)
    written = {}
    for n, names in enumerate(lists, 1):
        (calls / f"list-{n:02d}.txt").write_text("\n".join(sorted(names)) + "\n")
        written[f"list-{n:02d}"] = sorted(names)
    orng = random.Random(OVERLAP_SEED)
    om = sorted(orng.sample(sorted(e["picture"] for e in key if e["row"] != CTL), math.ceil(len(main) * OVERLAP_PERCENT / 100)))
    oc = sorted(orng.sample(sorted(ctl), math.ceil(len(ctl) * OVERLAP_PERCENT / 100)))
    hm, hc = -(-len(om) // 2), -(-len(oc) // 2)
    for tag, part in (("o1", om[:hm] + oc[:hc]), ("o2", om[hm:] + oc[hc:])):
        (calls / f"list-{tag}.txt").write_text("\n".join(sorted(part)) + "\n")
        written[f"list-{tag}"] = sorted(part)
    (calls / "reviewer-brief.md").write_text(BRIEF.format(folder=folder, root=ROOT))
    sets = {}
    for e in key:
        sets.setdefault(e["row"], []).append({"picture": e["picture"], "seed": e["seed"], "count": e["count"], "sets": e["sets"],
                                              **({"truth_touching": e["truth_touching"]} if e["row"] == CTL else {})})
    for v in sets.values():
        v.sort(key=lambda r: (r["count"], r["seed"]))
    (folder / "sets.json").write_text(json.dumps(sets, indent=1) + "\n")
    pats = leak_patterns(key)
    sheet_hits, calls_hits = cy.leak_hits(folder, sh.SHEET_DIR, pats), cy.leak_hits(folder, "calls", pats)
    on_sheet = sorted(p.name for p in sheet.iterdir())
    listed = sorted(x for n, v in written.items() if not n.startswith("list-o") for x in v)
    row_of = {e["picture"]: e["row"] for e in key}
    csv_in_calls = sorted(p.name for p in calls.rglob("*.csv"))
    out = {"lists": {n: {"pictures": len(v), "controls": sum(row_of[x] == CTL for x in v),
                         **{r: sum(row_of[x] == r for x in v) for r in ROWS}} for n, v in written.items()},
           "assignment": written, "pictures_on_sheet": len(on_sheet), "pictures_listed": len(listed),
           "every_picture_once": listed == on_sheet, "sheet_holds_only_png": all(n.endswith(".png") for n in on_sheet),
           "overlap": len(om) + len(oc), "overlap_controls": len(oc), "rows": {k: len(v) for k, v in sets.items()},
           "list_rule": f"ceil(pictures / {PER_LIST}) lists dealt in turn, controls first, as D15's",
           "seeds": {"shuffle": SHUFFLE_SEED, "name_assignment": SHUFFLE_SEED + 1, "overlap": OVERLAP_SEED,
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
    out = {"leak_patterns": len(pats), "source_names": list(SOURCE_NAMES), "sheet_leak_hit_count": len(sheet_hits),
           "calls_leak_hit_count": len(calls_hits), "sheet_leak_hits": sheet_hits[:20], "calls_leak_hits": calls_hits[:20],
           "csv_in_calls": csv_in_calls, "pictures_on_sheet": len(on_sheet), "every_picture_once": listed == on_sheet,
           "list_files_match_lists_json": all(on_disk[n] == sorted(v) for n, v in assignment.items()),
           "brief_is_p1da_brief": (folder / "calls" / "reviewer-brief.md").read_text() == BRIEF.format(folder=folder, root=ROOT)}
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "source_names"}), flush=True)
    bad = (sheet_hits or calls_hits or csv_in_calls or not out["every_picture_once"] or not out["list_files_match_lists_json"]
           or not out["brief_is_p1da_brief"])
    raise SystemExit(1 if bad else 0)


# ---------------------------------------------------------------------------------------------------------------------------------------
# read


def outcome(new, ref, calls_ratio):
    """The design's outcome lines in the registered order (pass, fail, inconclusive). new, ref: {'counts_right', 'contact'} blind
    numbers on this sheet; calls_ratio: new's network calls per picture over the recipe's (record convention)."""
    counts_fall = ref["counts_right"] - new["counts_right"]
    contact_fall = ref["contact"] - new["contact"]
    checks = {"counts_fall": counts_fall, "contact_fall": contact_fall, "calls_ratio": calls_ratio,
              "pass_calls": calls_ratio <= CALLS_RATIO_MAX, "pass_counts": counts_fall <= WITHIN, "pass_contact": contact_fall <= WITHIN,
              "fail_counts": counts_fall > FAIL_BELOW, "fail_contact": contact_fall > FAIL_BELOW}
    passed = checks["pass_calls"] and checks["pass_counts"] and checks["pass_contact"]
    failed = checks["fail_counts"] or checks["fail_contact"]
    checks["both_pass_and_fail_lines_hold"] = passed and failed
    if passed:
        return "pass", (f"calls {calls_ratio} of the recipe's (at most {CALLS_RATIO_MAX}); counts right {new['counts_right']}, "
                        f"{counts_fall} below the recipe's {ref['counts_right']} (at most {WITHIN}); contact {new['contact']}, "
                        f"{contact_fall} below the recipe's {ref['contact']} (at most {WITHIN})"), checks
    if failed:
        why = [f"counts right {new['counts_right']}, {counts_fall} below the recipe's (more than {FAIL_BELOW})"] \
            if checks["fail_counts"] else []
        why += [f"contact {new['contact']}, {contact_fall} below the recipe's (more than {FAIL_BELOW})"] if checks["fail_contact"] else []
        return "fail", "; ".join(why), checks
    return "inconclusive", (f"calls {calls_ratio} of the recipe's, counts right {new['counts_right']} ({counts_fall} below the "
                            f"recipe's), contact {new['contact']} ({contact_fall} below)"), checks


def cmd_read(args):
    import exp_f_blind as eb
    import exp_f_common as fc
    import paper1_count_read as pcr
    import paper1_sample as ps
    folder = resolve(args.run)
    out_path = folder / "blind-read.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    auto = json.loads(AUTO_FILE.read_text())
    calls_now = calls_both_ways()
    if any(calls_now[k] != auto["calls"][k] for k in ("new_record", "recipe_record")):
        raise SystemExit(f"{AUTO_FILE}'s calls differ from the run summaries' now")
    key = json.loads((folder / "key.json").read_text())["key"]
    assignment = json.loads((folder / "lists.json").read_text())["assignment"]
    by_list, problems = {}, []
    for name, pictures in assignment.items():
        path = folder / "calls" / f"calls-{name}.csv"
        if not path.is_file():
            problems.append(f"{path.name} missing")
            continue
        rows = d15.read_csv(path)
        got = [r["picture"] for r in rows]
        if sorted(got) != sorted(pictures) or len(set(got)) != len(got):
            problems.append(f"{path.name}: pictures differ from {name}.txt ({len(got)} rows, {len(pictures)} listed)")
        bad = [r["picture"] for r in rows if not d15.well_formed(r)]
        if bad:
            problems.append(f"{path.name}: {len(bad)} calls not yes/no or not a whole number, first {bad[:3]}")
        by_list[name] = {r["picture"]: r for r in rows if r["picture"] in set(pictures)}
    if problems:
        raise SystemExit("cannot read: " + "; ".join(problems))
    calls = {p: c for n, v in by_list.items() if not n.startswith("list-o") for p, c in v.items()}
    second = {p: c for n, v in by_list.items() if n.startswith("list-o") for p, c in v.items()}
    missing = [e["picture"] for e in key if e["picture"] not in calls]
    if missing:
        raise SystemExit(f"{len(missing)} pictures without a call, first {missing[:3]}")
    cs = cx.cases()
    ent = {s: {(e["count"], e["seed"]): e for e in key if s in e["sets"]} for s in SETS}
    if any(sorted(v) != sorted(cs) for v in ent.values()) or len(cs) != 626:
        raise SystemExit("a set does not cover the 626 cases")
    yes = lambda c, f: c[f] == "yes"  # noqa: E731
    out = {"sheet": str(folder), "cases": len(cs),
           "call_rule": "list reviewer's call; contact = touching yes; counts right = (red_count, blue_count) == (k, k); a picture shared "
                        "by both sets counts for each; overlap calls for agreement and their lists' control accuracy only",
           "sets": {}}
    vec = {}
    for s in SETS:
        c = [calls[ent[s][k]["picture"]] for k in cs]
        kinds = [cx.kind(x, k[0], eb.to_int) for x, k in zip(c, cs)]
        vec[s] = {"contact": [yes(x, "touching") for x in c], "counts": [x == "right" for x in kinds]}
        out["sets"][s] = {"contact": sum(vec[s]["contact"]),
                          "contact_by_count": [sum(t for t, k in zip(vec[s]["contact"], cs) if k[0] == n) for n in COUNTS],
                          "blended": sum(yes(x, "blended") for x in c),
                          "blended_yes_touching_no": sum(yes(x, "blended") and not yes(x, "touching") for x in c),
                          "counts_right": kinds.count("right"),
                          "counts_right_by_count": [sum(x == "right" for x, k in zip(kinds, cs) if k[0] == n) for n in COUNTS],
                          "too_many": kinds.count("too many"), "too_few": kinds.count("too few"),
                          "wrong_split": kinds.count("wrong split"),
                          "counts_right_and_contact": sum(a and b for a, b in zip(vec[s]["counts"], vec[s]["contact"]))}
    n, r = out["sets"][NEW_SET], out["sets"][REF_SET]
    ratio = auto["calls"]["ratio_record"]
    word, why, checks = outcome(n, r, ratio)
    out["outcome"] = {"word": word, "why": why, "checks": checks,
                      "counts_right": {"new": n["counts_right"], "reference": r["counts_right"], "fall": r["counts_right"] - n["counts_right"]},
                      "contact": {"new": n["contact"], "reference": r["contact"], "fall": r["contact"] - n["contact"]},
                      "calls_per_picture": {"new": auto["calls"]["new_record"], "recipe": auto["calls"]["recipe_record"], "ratio": ratio,
                                            "max_ratio": CALLS_RATIO_MAX, "convention": "record (the recipe's own)",
                                            "counted_deciding_nothing": {k: auto["calls"][k] for k in ("new_counted", "recipe_counted",
                                                                                                        "ratio_counted")}},
                      "bar": {"pass": f"calls per picture <= {CALLS_RATIO_MAX} x the recipe's, counts right (new) >= recipe - {WITHIN} "
                                      f"and contact (new) >= recipe - {WITHIN}",
                              "fail": f"counts right (new) < recipe - {FAIL_BELOW}, or contact (new) < recipe - {FAIL_BELOW}",
                              "inconclusive": "anything else, reported with every number",
                              "order": "pass, fail, inconclusive (the design's order)",
                              "comparison": "D34 (four tries pruned at step 14) against D15's four tries and D9's pick on one sheet: "
                                            "only the pruning differs",
                              "source": "artifacts/notes/paper-1-investigation/review-experiment-designs.md, D34 (commit 95e9124e)"},
                      "prediction_deciding_nothing": PREDICTION}
    mc, mn = fc.mcnemar(vec[NEW_SET]["contact"], vec[REF_SET]["contact"]), fc.mcnemar(vec[NEW_SET]["counts"], vec[REF_SET]["counts"])
    out["paired_deciding_nothing"] = {"pruned_against_recipe": {
        "a": NEW_SET, "b": REF_SET,
        "contact": {"only_a": mc["only_a"], "only_b": mc["only_b"], "p_a_better": mc["p_a_better"], "p_b_better": mc["p_b_better"]},
        "counts_right": {"only_a": mn["only_a"], "only_b": mn["only_b"], "p_a_better": mn["p_a_better"], "p_b_better": mn["p_b_better"]}}}
    ctl = [e for e in key if e["row"] == CTL]
    right = lambda e, c: yes(c, "touching") == e["truth_touching"]  # noqa: E731
    count_right = lambda e, c: cx.kind(c, e["count"], eb.to_int) == "right"  # noqa: E731
    hits = sum(right(e, calls[e["picture"]]) for e in ctl)
    chits = sum(count_right(e, calls[e["picture"]]) for e in ctl)
    tt = [e for e in ctl if e["truth_touching"]]
    ta = [e for e in ctl if not e["truth_touching"]]
    per_list = {}
    ctl_by_pic = {e["picture"]: e for e in ctl}
    for name, pictures in assignment.items():
        here = [ctl_by_pic[p] for p in pictures if p in ctl_by_pic]
        h = sum(right(e, by_list[name][e["picture"]]) for e in here)
        hc = sum(count_right(e, by_list[name][e["picture"]]) for e in here)
        acc = h / len(here) if here else None
        per_list[name] = {"controls": len(here), "right": h, "accuracy": None if acc is None else round(acc, 4),
                          "flagged_below_0_85": acc is not None and acc < CONTROL_FLAG, "counts_right": hc}
    out["control"] = {"source": str(cy.F08_TRUTH), "truth": "truth.json 'touching': paper1_pack.near on the renderer's object masks; "
                      "counts (k, k) by construction", "pictures": len(ctl), "right": hits, "accuracy": round(hits / len(ctl), 4),
                      "interval_exact": cy.interval(hits, len(ctl)),
                      "touching_truth": {"n": len(tt), "called_touching": sum(right(e, calls[e["picture"]]) for e in tt)},
                      "apart_truth": {"n": len(ta), "called_apart": sum(right(e, calls[e["picture"]]) for e in ta)},
                      "wrong_cases": [{"picture": e["picture"], "count": e["count"], "truth_touching": e["truth_touching"],
                                       "mask_gap_px": e["mask_gap_px"], "masks_share_edge": e["masks_share_edge"]}
                                      for e in ctl if not right(e, calls[e["picture"]])],
                      "blended_yes": sum(yes(calls[e["picture"]], "blended") for e in ctl),
                      "counts_right_deciding_nothing": {"right": chits, "accuracy": round(chits / len(ctl), 4),
                                                        "interval_exact": cy.interval(chits, len(ctl))},
                      "per_list": per_list, "flagged_lists": [n for n, v in per_list.items() if v["flagged_below_0_85"]],
                      "flag_rule": f"list control contact accuracy below {CONTROL_FLAG}; reported, does not change the outcome"}
    row_of = {e["picture"]: e["row"] for e in key}
    count_of = {e["picture"]: e["count"] for e in key}
    both = sorted(p for p in second if p in calls)
    same = {"touching": lambda p: calls[p]["touching"] == second[p]["touching"],
            "blended": lambda p: calls[p]["blended"] == second[p]["blended"],
            "counts_right": lambda p: (cx.kind(calls[p], count_of[p], eb.to_int) == "right")
            == (cx.kind(second[p], count_of[p], eb.to_int) == "right"),
            "red_blue_pair": lambda p: all(eb.to_int(calls[p][f]) == eb.to_int(second[p][f]) for f in NUMBERS)}
    out["overlap_agreement"] = {"pictures": len(both), **{f"same_{n}": sum(f(p) for p in both) for n, f in same.items()},
                                "per_row": {r: {"pictures": sum(row_of[p] == r for p in both),
                                                **{f"same_{n}": sum(row_of[p] == r and f(p) for p in both) for n, f in same.items()}}
                                            for r in ROWS + (CTL,)}}
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    pix = {}
    for s in SETS:
        p = ps.contact(pcr.load_paths([ent[s][k]["path"] for k in cs]), empty).numpy().astype(bool)
        b = np.asarray(vec[s]["contact"], bool)
        pix[s] = {"pixel_contact": int(p.sum()), "pixel_yes_blind_yes": int((p & b).sum()), "pixel_yes_blind_no": int((p & ~b).sum()),
                  "pixel_no_blind_yes": int((~p & b).sum()), "pixel_no_blind_no": int((~p & ~b).sum())}
    out["pixel_rule_for_reference_deciding_nothing"] = pix
    out["automatic_reads_deciding_nothing"] = {"source": str(AUTO_FILE), "sets": auto["sets"], "pruning": auto["pruning"]}
    fc.write_json(out_path, out)
    print(json.dumps({k: out[k] for k in ("sets", "outcome", "paired_deciding_nothing", "overlap_agreement")}, indent=1), flush=True)
    print(json.dumps({k: out["control"][k] for k in ("right", "accuracy", "interval_exact", "flagged_lists")}), flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "sample":
        return cmd_sample(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for stage in ("identity", "kept-check"):
        p = sub.add_parser(stage)
        p.add_argument("--run", required=True)
        p.add_argument("--count", type=int, required=True, choices=COUNTS)
    for stage in ("auto", "items", "build", "lists", "recheck", "read"):
        sub.add_parser(stage).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"identity": cmd_identity, "kept-check": cmd_kept_check, "auto": cmd_auto, "items": cmd_items, "build": cmd_build,
     "lists": cmd_lists, "recheck": cmd_recheck, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
