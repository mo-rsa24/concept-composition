#!/usr/bin/env python3
"""Paper 1, D10's second part: retry steps 16 to 21 when the half-finished picture fails the check (artifacts/notes/paper-1-investigation/
review-experiment-designs.md, section 'D10, second part: retry steps 16 to 21 when the half-finished picture fails the check',
registered 2026-12-05 12:50 UTC, commit a51c4eff). Nothing here changes the design; this file writes down how it is run and read,
committed before any picture of it is drawn.

The sampler. D2's late-weight-0 sampler (P1-cz's path, paper1_look_undo.py sample --mode b442-look-undo-both, with the second
application of the centre-head correction multiplied by 0 on steps 16 to 31), run through paper1_sampler_options.py (commit cb80aba6)
with --second-weights 16-31:0 and every one of its options off, so its multiplier table is D2's (1 on steps 0 to 15, 0 on 16 to 31)
and its denoiser is paper1_late_band.late_masked_denoiser's halved-mode arithmetic at HALF 0. paper1_sampler_options.options_heun is
replaced by retry_heun below: options_heun's lines with every option off (so paper1_look_undo.cn_heun's operations in its order), split
into one step body that both the main path and a retry run, with the check and the retries added at step 21. Batches of 128 as D2.

  The check (step CHECK_STEP = 21). The sampler's clean-picture estimate at step 21 is its first evaluation there, held as the
  sampler holds it (the step-18 hold runs to 26), the same tensor the step's Heun update uses. It is decoded to an 8-bit picture
  (paper1_sample.to_uint8), saved as <run>/step21/count-<k>/<seed>.png (retries: <run>/step21-retries/count-<k>/<seed>-a<n>.png),
  loaded back from that file (paper1_count_read.load_paths) and read by D9's two reads on CPU: the learned counter (P1-ai,
  paper1-p1ai-counter/counter.pt, its threshold; paper1_best_sampler.LearnedCounter's read with the network on CPU) and the pixel
  contact rule (paper1_sample.contact against the mean empty scene). The check passes when the learned count is (k, k) and contact
  holds.

  The retry (--retries N, at most MAX_RETRIES = 8). A case whose check passes finishes steps 21 to 31. For the cases that fail, fresh
  noise e brings the step-21 picture back to step 16's noise level, x <- x_21 + sqrt(sigma_16^2 - sigma_21^2) e, where x_21 is the
  latest attempt's state at the start of step 21, and steps 16 to 20 are run again on those cases only (one sub-batch, the denoiser
  built for its size as the step-18 removal builds its own), the step-18 removal with its look-ahead included; then step 21's first
  evaluation is made and checked again. The repair's hold is restored as it stood at the start of step 16 (the step-14 hold, which
  runs to step 22) before each retry, so the step-18 removal is planned afresh. e is unit Gaussian from one CPU generator per (case
  seed, attempt), seeded RETRY_SEED_BASE + 100 seed + attempt, one (3, 64, 64) draw. A case stops retrying when an attempt passes.
  The chosen attempt: the first that passes; when none passes, the first whose learned count is (k, k) at step 21; else attempt 0.
  The whole batch then runs step 21 (from each case's chosen state, its step-21 evaluation and its hold) to step 31 together. The
  repair at step 14 is unchanged.
  Network evaluations per picture: attempt 0's, as every try counts them (2 x 32 - 1 plus the repairs' extras), plus per retry
  2 x 5 for steps 16 to 20, the step-18 removal's extras, and 1 for step 21's evaluation. Network calls per picture are evaluations
  x 5 (3 expert calls and 2 correction calls), as summary.json's expert_calls_per_picture + delta_calls_per_picture.
  Logged per case in <run>/retry-log.jsonl and in repairs.jsonl ("d10b"): every attempt's step-21 learned count, contact, pass,
  evaluations, the chosen attempt and why. The retries' removal entries go to <run>/retry-removal-log.json and their look-ahead and
  repair pictures under <run>/retries/attempt-<n>/, so attempt 0's files are never overwritten. Summary: <run>/d10b-retry.json.

Identity (the design's): with retries set to 0 the pictures equal D10's try 0 (D2's 626, paper1-d2-late-weight-626/rows-c<k>) byte
for byte. Run in D2's layout (each count in its own run, batches of 128): stage 1's try is this sampler at --retries 0 on the 626, so
it is the identity run too; paper1_look_undo.py same-bytes compares all of it against D2's rows, which includes the first 32 cases of
each count the design names (reported apart by `stage1`).

Stage 1 (`stage1`, CPU; decided on automatic reads before any retry). One try on the 626 at --retries 0 with the step-21 estimate
saved (paper1-d10b-stage1/rows-c<k>). Both pictures of every case, the saved step-21 estimate and the finished picture, are read by
D9's reads exactly as paper1_d9_pick.py reads them (CPU, per count in one call). A picture passes when its learned count is (k, k)
and pixel contact holds.
  agreement   cases where the estimate's pass equals the finished picture's pass.
  flagged     of the finished pictures that fail, the share whose estimate fails too.
  go          agreement at least GO_AGREE_MIN (564 of 626, 90 percent) and flagged at least GO_FLAG_MIN (0.70).
  stop        anything less: a check at step 21 does not predict the finished picture, and no retry is run.
Also written, deciding nothing: the two-by-two table, the same agreement for counts alone and contact alone, per count, the
in-sampler check against this read (cases that differ), and the identity's same-bytes result (all cases, and the first 32 per count).
Refuses to run when the identity did not hold on every case. Writes stage1.json; refuses to overwrite.

The single-retry read (`one-retry`, CPU, deciding nothing; only after stage 1 goes). The sampler at --retries 1 on the first 32 cases
of each count (96 cases; --limit 32, one batch of 32 per count, paper1-d10b-one-retry/rows). Of the cases whose attempt-0 check fails,
the share whose one retry passes the check; beside it, D9's reads on the finished pictures of those cases. Writes one-retry.json.

The full run (only after stage 1 goes): the sampler at --retries 8 on the 626, each count in its own run (paper1-d10b-retry-626/
rows-c<k>). Its quality reads, blind sheet and bar are written into this file and committed before any reviewer exists.

Usage (co3 python; the launcher is launch_d10b.sh):
  python paper1_d10b_retry.py sample --retries 0 sample --run paper1-d10b-stage1/rows-c1 --mode b442-look-undo-both \
      --split <split.json> --set evaluation --side touching --counts 1
  CUDA_VISIBLE_DEVICES="" python paper1_d10b_retry.py stage1 --run paper1-d10b-stage1/read
  CUDA_VISIBLE_DEVICES="" python paper1_d10b_retry.py one-retry --run paper1-d10b-one-retry/read
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_count_read as pcr  # noqa: E402
import paper1_layout_repair as lr  # noqa: E402
import paper1_best_sampler as pbs  # noqa: E402
import paper1_look_undo as plu  # noqa: E402
import paper1_sampler_options as pso  # noqa: E402

ROOT = ps.PAPER1_ROOT
SPLIT = ROOT / "paper1-first-lone-red" / "split.json"
COUNTER = ROOT / "paper1-p1ai-counter" / "counter.pt"
D2_RUN = ROOT / "paper1-d2-late-weight-626"           # D10's try 0: D2's 626 at late weight 0, rows-c<k>
STAGE1_RUN = ROOT / "paper1-d10b-stage1"              # rows-c<k> (the try), identity-c<k>-same (same-bytes against D2), read
ONE_RETRY_RUN = ROOT / "paper1-d10b-one-retry"        # rows (96 cases, --retries 1), read
# Supervisor's decision (supervisor.md, before any stage-1 number was read): count 3's try is the diagnostic rerun at --retries 0
# (paper1-d10b-identity-diagnostic/retry0-c3-again, 256 of 256 byte-identical to D2's rows-c3), because stage 1's first count-3 run
# on mscluster142 differed from D2's on 2 of 256 cases by 1 grey level while the same code rerun on mscluster143 matched on all 256.
DIAG_RUN = ROOT / "paper1-d10b-identity-diagnostic"
STAGE1_ROWS = {1: STAGE1_RUN / "rows-c1", 2: STAGE1_RUN / "rows-c2", 3: DIAG_RUN / "retry0-c3-again"}
STAGE1_IDENTITY = {1: STAGE1_RUN / "identity-c1-same", 2: STAGE1_RUN / "identity-c2-same", 3: DIAG_RUN / "same-again-vs-d2"}
LATE_WEIGHT_0 = "16-31:0"                             # paper1_sampler_options --second-weights: D2's late weight 0
CHECK_STEP, BACK_TO = 21, 16
MAX_RETRIES = 8
RETRY_SEED_BASE = 6 * 10 ** 9
CALLS_PER_EVALUATION = lr.EXPERT_CALLS_PER_EVAL + lr.DELTA_CALLS_PER_EVAL     # 3 + 2
# stage 1 (review-experiment-designs.md, D10 second part, stage 1), fixed before any number
STAGE1_CASES = 626
GO_AGREE_MIN = 564              # go: the step-21 check agrees with the finished picture's reads on at least 564 of 626 (90 percent)
GO_FLAG_MIN = 0.70              # go: and it flags at least 70 percent of the finished pictures that fail
FIRST_CASES = 32                # the identity cases the design names: the first 32 of each count
ONE_RETRY_LIMIT = 32            # the single-retry read: the first 32 cases of each count, 96 cases

R = {"retries": 0, "counter": None, "log": [], "removal_log": []}


# ---------------------------------------------------------------------------------------------------------------------------------------
# D9's two reads, on CPU


class CpuCounter:
    """paper1_best_sampler.LearnedCounter with its network on CPU (as paper1_d9_pick.py runs it under CUDA_VISIBLE_DEVICES="")."""

    def __init__(self, path=COUNTER):
        ck = torch.load(path, map_location="cpu")
        self.net = pbs.CentreCounter(ck["width"])
        self.net.load_state_dict(ck["net"])
        self.net = self.net.eval().requires_grad_(False)
        self.thr = ck["threshold"]
        self.path = str(path)

    @torch.no_grad()
    def counts(self, p01, batch=256):
        x = torch.as_tensor(np.asarray(p01), dtype=torch.float32).permute(0, 3, 1, 2)
        out = []
        for i in range(0, len(x), batch):
            out += pbs.peaks(torch.sigmoid(self.net(x[i:i + batch])), self.thr)
        return [len(p[0]) for p in out], [len(p[1]) for p in out]


def reads(paths, k, counter, empty01):
    """D9's reads of saved pictures: per picture (learned (red, blue), pixel contact, pass)."""
    pics = pcr.load_paths(paths)
    rc, bc = counter.counts(pics.numpy())
    touch = [bool(t) for t in ps.contact(pics, empty01).tolist()]
    return [((int(r), int(b)), t, (int(r), int(b)) == (k, k) and t) for r, b, t in zip(rc, bc, touch)]


# ---------------------------------------------------------------------------------------------------------------------------------------
# The sampler


def held(d, i, st):
    n = len(d)
    active = [j for j in range(n) if st["hold_from"][j] <= i < st["hold_to"][j]]
    if not active:
        return d
    d = d.clone()
    d[active] = d[active] + st["hold_m"][active] * (st["hold_t"][active] - d[active])
    return d


def one_step(dn, x, t, i, k, seeds, st, records, encoder, empty01, empty_model, prior, args, folder, steps, many, entries, tag="",
             d=None):
    """paper1_sampler_options.options_heun's loop body for step i with every option off (cn_heun's operations in its order). d, when
    given, is the step's first evaluation already made (step 21's, made for the check)."""
    CN = plu.CN
    n = len(x)
    tt = t
    t_cur, t_next = t[i], t[i + 1]
    if d is None:
        d = dn(x, t_cur, i, False)
    if i in steps:
        d0 = held(d, i, st)
        if CN["mode"] != "off" and i == CN["remove_step"]:
            preview, edits, mask_list, chosen, recs = plu.look_undo(x, d, d0, tt, i, k, seeds, encoder, empty01, empty_model,
                                                                    prior, args, folder, records,
                                                                    (st["hold_t"], st["hold_m"], st["hold_from"], st["hold_to"]),
                                                                    entries)
            masks = [mask_list[j] for j in chosen]
            for j in range(n):
                rec = {"step": i, **recs[j]}
                records[j]["repairs"].append(rec)
                if len(records[j]["repairs"]) == 1:
                    records[j].update({kk: v for kk, v in rec.items() if kk not in ("step", "repaired")})
        else:
            preview, extra = lr.look_ahead(dn, x, d0, tt, i, args.preview_steps)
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
            d_again = dn(x, t_cur, i, False)
            if st["hold_t"] is None:
                st["hold_t"], st["hold_m"] = torch.zeros_like(d), torch.zeros((n, 1, 64, 64), device=d.device)
            for j, m in zip(idx, masks):
                records[j]["repaired"] = True
                records[j]["evaluations"] += 1
                records[j]["edited_pixels"] = records[j].get("edited_pixels", 0) + int(m.sum())
                stem = folder / "repairs" / f"count-{k}" / f"{tag}{seeds[j]:06d}"
                if many:
                    stem = Path(f"{stem}-s{i:02d}")
                for part, img in (("before", d0[j]), ("preview", preview[j]), ("edited", edits[j]), ("after", d_again[j])):
                    lr.save_one(encoder, img, Path(f"{stem}-{part}.png"))
                still = st["hold_from"][j] <= i < st["hold_to"][j]
                new_m = m[None].float()
                st["hold_m"][j] = torch.maximum(st["hold_m"][j], new_m) if still else new_m
                st["hold_t"][j] = edits[j]
                st["hold_from"][j], st["hold_to"][j] = i, i + args.hold
            d = d.clone()
            d[idx] = d_again[idx]
    d = held(d, i, st)
    d_cur = (x - d) / t_cur
    x_next = x + (t_next - t_cur) * d_cur
    if i < ps.STEPS - 1:
        d_eval = held(dn(x_next, t_next, i, True), i, st)
        x_next = x + (t_next - t_cur) * 0.5 * (d_cur + (x_next - d_eval) / t_next)
    return x_next


def copy_state(st, idx=None):
    """The hold (hold_t, hold_m, hold_from, hold_to), copied; idx picks cases."""
    sel = (lambda v: v.clone()) if idx is None else (lambda v: v[idx].clone())
    pick = (lambda v: list(v)) if idx is None else (lambda v: [v[j] for j in idx])
    return {"hold_t": None if st["hold_t"] is None else sel(st["hold_t"]),
            "hold_m": None if st["hold_m"] is None else sel(st["hold_m"]),
            "hold_from": pick(st["hold_from"]), "hold_to": pick(st["hold_to"])}


def retry_noise(seeds, attempt):
    return torch.stack([torch.randn(3, 64, 64, generator=torch.Generator().manual_seed(RETRY_SEED_BASE + 100 * int(s) + attempt))
                        for s in seeds])


def check(encoder, est, k, seeds, folder, names, empty01):
    """Save the step-21 estimates and read them back by D9's reads: per case (learned, contact, pass)."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for img, nm in zip(ps.to_uint8(encoder, est), names):
        p = folder / nm
        Image.fromarray(img, "RGB").save(p)
        paths.append(p)
    return reads(paths, k, R["counter"], empty01)


@torch.no_grad()
def retry_heun(denoise, x, t, k, seeds, encoder, empty01, empty_model, prior, args, folder, counter=None, read_at=None, tag=""):
    """options_heun with every option off, plus the step-21 check and the retries (the docstring)."""
    if args.counter != "blob" or args.dry_run or read_at is not None:
        raise SystemExit("D10b: single try, blob base counter, no dry run")
    O = pso.OPT
    if (O.get("churn") or O.get("churn_exercise") or O.get("restarts") or O.get("corrector_steps") or O.get("snapshot_steps")
            or O.get("fork_from") is not None or O.get("fork_step") is not None):
        raise SystemExit("D10b runs paper1_sampler_options with every option off")
    CN = plu.CN
    CN["denoise"] = denoise
    n = len(x)
    steps = pbs.parse_steps(args.repair_steps)
    many = len(steps) > 1
    records = [{"seed": int(s), "count": k, "repaired": False, "evaluations": lr.EVALS_BASE, "repairs": []} for s in seeds]
    st = {"hold_t": None, "hold_m": None, "hold_from": [-1] * n, "hold_to": [-1] * n}
    s16 = None
    for i in range(CHECK_STEP):
        if i == BACK_TO:
            s16 = copy_state(st)
        x = one_step(denoise, x, t, i, k, seeds, st, records, encoder, empty01, empty_model, prior, args, folder, steps, many,
                     CN["log"], tag)
    d21 = denoise(x, t[CHECK_STEP], CHECK_STEP, False)
    first = check(encoder, held(d21, CHECK_STEP, st), k, seeds, folder / "step21" / f"count-{k}", [f"{tag}{s:06d}.png" for s in seeds],
                  empty01)
    attempts = [[{"attempt": 0, "learned": list(lc), "contact": tc, "pass": ok}] for lc, tc, ok in first]
    chosen = [0] * n
    passed = [ok for _, _, ok in first]
    counts_right_at = [0 if tuple(lc) == (k, k) else None for lc, _, _ in first]
    states = {}                                      # (j, attempt) -> x_21, d_21 and the hold, for attempts after 0
    latest = {j: x[j] for j in range(n)}
    for a in range(1, R["retries"] + 1):
        F = [j for j in range(n) if not passed[j]]
        if not F:
            break
        sF = [seeds[j] for j in F]
        xs = torch.stack([latest[j] for j in F])
        xs = xs + (t[BACK_TO] ** 2 - t[CHECK_STEP] ** 2).sqrt() * retry_noise(sF, a).to(xs.device)
        stF = copy_state(s16, F)
        dn = CN["make"](k, len(F))
        CN["denoise"] = dn
        recF = [{"seed": int(s), "count": k, "repaired": False, "evaluations": 0, "repairs": []} for s in sF]
        sub = folder / "retries" / f"attempt-{a}"
        for i in range(BACK_TO, CHECK_STEP):
            xs = one_step(dn, xs, t, i, k, sF, stF, recF, encoder, empty01, empty_model, prior, args, sub, steps, many,
                          R["removal_log"], tag)
        dF = dn(xs, t[CHECK_STEP], CHECK_STEP, False)
        CN["denoise"] = denoise
        got = check(encoder, held(dF, CHECK_STEP, stF), k, sF, folder / "step21-retries" / f"count-{k}",
                    [f"{tag}{s:06d}-a{a}.png" for s in sF], empty01)
        for q, j in enumerate(F):
            lc, tc, ok = got[q]
            ev = 2 * (CHECK_STEP - BACK_TO) + recF[q]["evaluations"] + 1
            records[j]["evaluations"] += ev
            attempts[j].append({"attempt": a, "learned": list(lc), "contact": tc, "pass": ok, "evaluations": ev,
                                "step18": recF[q]["repairs"]})
            latest[j] = xs[q]
            states[(j, a)] = {"x": xs[q], "d": dF[q], "hold_t": None if stF["hold_t"] is None else stF["hold_t"][q],
                              "hold_m": None if stF["hold_m"] is None else stF["hold_m"][q],
                              "hold_from": stF["hold_from"][q], "hold_to": stF["hold_to"][q]}
            if counts_right_at[j] is None and tuple(lc) == (k, k):
                counts_right_at[j] = a
            if ok:
                passed[j] = True
                chosen[j] = a
    why = []
    for j in range(n):
        if first[j][2]:
            why.append("passed at attempt 0")
        elif passed[j]:
            why.append("passed on a retry")
        elif counts_right_at[j] is not None:
            chosen[j] = counts_right_at[j]
            why.append("none passed: first attempt with the count right")
        else:
            chosen[j] = 0
            why.append("none passed, none with the count right: attempt 0")
    swap = [j for j in range(n) if chosen[j] != 0]
    if swap:
        x, d21 = x.clone(), d21.clone()
        if st["hold_t"] is None:
            st["hold_t"], st["hold_m"] = torch.zeros_like(d21), torch.zeros((n, 1, 64, 64), device=d21.device)
        for j in swap:
            s = states[(j, chosen[j])]
            x[j], d21[j] = s["x"], s["d"]
            st["hold_t"][j] = s["hold_t"] if s["hold_t"] is not None else torch.zeros_like(d21[j])
            st["hold_m"][j] = s["hold_m"] if s["hold_m"] is not None else torch.zeros((1, 64, 64), device=d21.device)
            st["hold_from"][j], st["hold_to"][j] = s["hold_from"], s["hold_to"]
    for i in range(CHECK_STEP, ps.STEPS):
        x = one_step(denoise, x, t, i, k, seeds, st, records, encoder, empty01, empty_model, prior, args, folder, steps, many,
                     CN["log"], tag, d=d21 if i == CHECK_STEP else None)
    for j in range(n):
        entry = {"count": k, "seed": int(seeds[j]), "retries_allowed": R["retries"], "attempts": attempts[j],
                 "retries_run": len(attempts[j]) - 1, "chosen_attempt": chosen[j], "chosen_why": why[j],
                 "evaluations": records[j]["evaluations"]}
        records[j]["d10b"] = entry
        R["log"].append(entry)
    with open(folder / "retry-log.jsonl", "a") as f:
        for j in range(n):
            f.write(json.dumps(records[j]["d10b"]) + "\n")
    return x, records, None


def cmd_sample(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--retries", type=int, required=True)
    if "sample" not in argv:
        raise SystemExit("usage: paper1_d10b_retry.py sample --retries N sample <paper1_look_undo.py sample flags>")
    cut = argv.index("sample")
    a = ap.parse_args(argv[:cut])
    rest = argv[cut:]
    if not 0 <= a.retries <= MAX_RETRIES:
        raise SystemExit(f"--retries 0 to {MAX_RETRIES}")
    run = rest[rest.index("--run") + 1]
    folder = ROOT / run
    if folder.exists() and any(folder.iterdir()):
        raise SystemExit(f"{folder} is not empty; never overwrite")
    R.update({"retries": a.retries, "counter": CpuCounter(), "log": [], "removal_log": []})
    begin = time.time()
    pso.options_heun = retry_heun
    pso.main(["--second-weights", LATE_WEIGHT_0] + rest)
    log = R["log"]
    ev = [e["evaluations"] for e in log]
    by_attempt = {}
    for e in log:
        if e["chosen_why"] == "passed on a retry":
            by_attempt[str(e["chosen_attempt"])] = by_attempt.get(str(e["chosen_attempt"]), 0) + 1
    res = {"design": "review-experiment-designs.md, D10 second part (registered 2026-12-05 12:50 UTC, commit a51c4eff)",
           "sampler": "paper1_sampler_options.py --second-weights 16-31:0, every option off, loop = paper1_d10b_retry.retry_heun",
           "retries_allowed": a.retries, "check_step": CHECK_STEP, "back_to": BACK_TO, "retry_seed": "6e9 + 100 seed + attempt",
           "check": "learned count (k, k) and pixel contact on the held step-21 estimate, saved as 8-bit and read on CPU (D9's reads)",
           "counter_checkpoint": R["counter"].path, "counter_threshold": R["counter"].thr, "cases": len(log),
           "passed_at_attempt_0": sum(e["chosen_why"] == "passed at attempt 0" for e in log),
           "passed_on_a_retry": sum(e["chosen_why"] == "passed on a retry" for e in log),
           "passed_on_retry_by_attempt": dict(sorted(by_attempt.items(), key=lambda kv: int(kv[0]))),
           "none_passed_count_right_chosen": sum(e["chosen_why"].startswith("none passed: first") for e in log),
           "none_passed_attempt_0": sum(e["chosen_why"].startswith("none passed, none") for e in log),
           "retries_run_total": sum(e["retries_run"] for e in log),
           "evaluations_per_picture": round(float(np.mean(ev)), 3) if ev else None,
           "network_calls_per_picture": round(float(np.mean(ev)) * CALLS_PER_EVALUATION, 3) if ev else None,
           "retry_removal_entries": len(R["removal_log"]), "seconds": round(time.time() - begin, 1), "device": ps.device_name()}
    (folder / "retry-removal-log.json").write_text(json.dumps(R["removal_log"]) + "\n")
    (folder / "d10b-retry.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# Stage 1 and the single-retry read


def eval_seeds(k, limit=None):
    s = sorted(json.loads(SPLIT.read_text())["evaluation"][f"count-{k}"]["touching"])
    return s[:limit] if limit else s


def table(a, b):
    """a, b: lists of booleans (estimate pass, finished pass)."""
    return {"both_pass": sum(x and y for x, y in zip(a, b)), "estimate_pass_finished_fail": sum(x and not y for x, y in zip(a, b)),
            "estimate_fail_finished_pass": sum(not x and y for x, y in zip(a, b)),
            "both_fail": sum(not x and not y for x, y in zip(a, b)), "agree": sum(x == y for x, y in zip(a, b))}


def cmd_stage1(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    out = ROOT / a.run
    target = out / "stage1.json"
    if target.exists():
        raise SystemExit(f"{target} exists; never overwrite")
    identity = {}
    for k in ps.COUNTS:
        sb = json.loads((STAGE1_IDENTITY[k] / "same-bytes.json").read_text())
        c = sb["per_count"][f"count-{k}"]
        first = [f"{s:06d}.png" for s in eval_seeds(k, FIRST_CASES)]
        identity[str(k)] = {"pictures": sb["pictures"], "bytes_identical": sb["bytes_identical"], "identical": sb["identical"],
                            "first_32_identical": sum(nm not in c["differing"] for nm in first), "against": sb["b"]}
    if not all(v["identical"] for v in identity.values()):
        raise SystemExit(f"the identity did not hold: {identity}")
    counter = CpuCounter()
    empty01 = ps.load_mean_empty(pcr.MEAN_EMPTY)
    sampler_check = {}
    for k in ps.COUNTS:
        for line in (STAGE1_ROWS[k] / "retry-log.jsonl").read_text().splitlines():
            e = json.loads(line)
            sampler_check[(k, e["seed"])] = e["attempts"][0]
    est, fin, rows, per_count = [], [], [], {}
    for k in ps.COUNTS:
        seeds = eval_seeds(k)
        rk = STAGE1_ROWS[k]
        e = reads([rk / "step21" / f"count-{k}" / f"{s:06d}.png" for s in seeds], k, counter, empty01)
        f = reads([rk / f"count-{k}" / f"{s:06d}.png" for s in seeds], k, counter, empty01)
        for s, (el, et, eo), (fl, ft, fo) in zip(seeds, e, f):
            sc = sampler_check[(k, s)]
            rows.append({"count": k, "seed": s, "estimate": {"learned": list(el), "contact": et, "pass": eo},
                         "finished": {"learned": list(fl), "contact": ft, "pass": fo},
                         "sampler_check_equal": [tuple(sc["learned"]), sc["contact"], sc["pass"]] == [tuple(el), et, eo]})
        est += [r[2] for r in e]
        fin += [r[2] for r in f]
        per_count[str(k)] = {"cases": len(seeds), **table([r[2] for r in e], [r[2] for r in f]),
                             "estimate_pass": sum(r[2] for r in e), "finished_pass": sum(r[2] for r in f)}
    cases = len(rows)
    if cases != STAGE1_CASES:
        raise SystemExit(f"{cases} cases, expected {STAGE1_CASES}")
    t = table(est, fin)
    fails = cases - sum(fin)
    flagged = t["both_fail"]
    flag_rate = flagged / fails if fails else None
    go = t["agree"] >= GO_AGREE_MIN and flag_rate is not None and flag_rate >= GO_FLAG_MIN
    counts_t = table([tuple(r["estimate"]["learned"]) == (r["count"],) * 2 for r in rows],
                     [tuple(r["finished"]["learned"]) == (r["count"],) * 2 for r in rows])
    contact_t = table([r["estimate"]["contact"] for r in rows], [r["finished"]["contact"] for r in rows])
    res = {"design": "review-experiment-designs.md, D10 second part, stage 1 (commit a51c4eff)",
           "try": {str(k): str(v) for k, v in STAGE1_ROWS.items()}, "cases": cases,
           "reads": "D9's: learned counter on CPU (P1-ai) and paper1_sample.contact, on the saved 8-bit step-21 estimate and the "
                    "finished picture; a picture passes when its learned count is (k, k) and contact holds",
           "rule": {"go": f"agreement >= {GO_AGREE_MIN} of {STAGE1_CASES} and flagged >= {GO_FLAG_MIN} of the finished pictures "
                          "that fail", "stop": "anything less; no retry is run"},
           "agreement": t["agree"], "finished_fail": fails, "flagged": flagged,
           "flagged_share": round(flag_rate, 4) if flag_rate is not None else None,
           "go": go, "outcome": "go" if go else "stop: a check at step 21 does not predict the finished picture; no retry is run",
           "table": t, "estimate_pass": sum(est), "finished_pass": sum(fin),
           "also_counts_alone": counts_t, "also_contact_alone": contact_t, "per_count": per_count,
           "sampler_check_differs_from_this_read": sum(not r["sampler_check_equal"] for r in rows),
           "identity": identity, "counter_checkpoint": counter.path, "counter_threshold": counter.thr}
    out.mkdir(parents=True, exist_ok=True)
    (out / "stage1-cases.json").write_text(json.dumps(rows) + "\n")
    target.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({key: res[key] for key in ("cases", "agreement", "finished_fail", "flagged", "flagged_share", "go",
                                                "estimate_pass", "finished_pass", "sampler_check_differs_from_this_read")}),
          flush=True)


def cmd_one_retry(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    out = ROOT / a.run
    target = out / "one-retry.json"
    if target.exists():
        raise SystemExit(f"{target} exists; never overwrite")
    s1 = json.loads((STAGE1_RUN / "read" / "stage1.json").read_text())
    if not s1["go"]:
        raise SystemExit("stage 1 stopped; no retry is run")
    rows = ONE_RETRY_RUN / "rows"
    log = [json.loads(line) for line in (rows / "retry-log.jsonl").read_text().splitlines()]
    counter = CpuCounter()
    empty01 = ps.load_mean_empty(pcr.MEAN_EMPTY)
    fin = {}
    for k in ps.COUNTS:
        seeds = eval_seeds(k, ONE_RETRY_LIMIT)
        for s, r in zip(seeds, reads([rows / f"count-{k}" / f"{s:06d}.png" for s in seeds], k, counter, empty01)):
            fin[(k, s)] = r
    failing = [e for e in log if not e["attempts"][0]["pass"]]
    turned = [e for e in failing if len(e["attempts"]) > 1 and e["attempts"][1]["pass"]]
    res = {"design": "review-experiment-designs.md, D10 second part, stage 1's single-retry read (deciding nothing)",
           "rows": str(rows), "cases": len(log), "failing_at_attempt_0": len(failing), "passing_after_one_retry": len(turned),
           "share": round(len(turned) / len(failing), 4) if failing else None,
           "failing_cases_finished_pass": sum(fin[(e["count"], e["seed"])][2] for e in failing),
           "all_cases_finished_pass": sum(v[2] for v in fin.values()),
           "per_count": {str(k): {"cases": sum(e["count"] == k for e in log), "failing": sum(e["count"] == k for e in failing),
                                  "turned": sum(e["count"] == k for e in turned)} for k in ps.COUNTS},
           "retry_evaluations_mean": round(float(np.mean([e["attempts"][1]["evaluations"] for e in failing])), 3) if failing else None}
    out.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res), flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit(__doc__)
    {"sample": cmd_sample, "stage1": cmd_stage1, "one-retry": cmd_one_retry}[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
