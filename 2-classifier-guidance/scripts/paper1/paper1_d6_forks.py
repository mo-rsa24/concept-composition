#!/usr/bin/env python3
"""Paper 1, D6: when each property of the picture is fixed. Design, rule and prediction:
artifacts/notes/paper-1-investigation/review-experiment-designs.md, section "D6: when each property of the picture is fixed", kept
by the owner in that file's 2026-12-05 05:33 UTC entry (commit 80ba6539). Nothing here changes the design; this file writes down how
it is run and read, before any number exists.

Cases. The 96 screen cases D4 uses: the 384 tuning touching cases' first 32 seeds per count.

Rows. Row 1, P1-cz (P1-ct's sampler with the second application at 0.5 on steps 16 to 31), through paper1_sampler_options.py with
no --second-weights (P1-cz's table). Row 2, the default joint model as EXP-F-04 and EXP-F-05 use it (paper1_sampler_options.py
joint: EXP-F-05's DEFAULT, the layout repair at step 14, hold 8). Both at 32 pictures per batch, one batch per count, so a
reference, its identity forks and its continuations are computed with the same batch.

Per row:
  ref                 the reference pictures, with the loop state saved at the start of fork steps 5, 10, 14, 18, 21 and 25
                      (--snapshot-steps; x and the repair's hold).
  identity-k<K>       for each fork step K: the saved state at step K with no added noise, sampled from step K to the end
                      (--fork-noise 0). Must equal ref byte for byte (paper1_look_undo.py same-bytes, identity-k<K>-same); the job
                      stops at the first difference.
  fork-k<K>-d<D>      for each fork step K and draw D = 0 to 3: the state at step K with fresh Gaussian noise that returns it to the
                      noise level of step K - 2, finished from step K - 2 (repairs re-run where they fall after K - 2).
  fork-k0-d<D>        the floor: four fully fresh samples per case (x = sigma_0 e, the whole sampler).
Noise e: one CPU generator per (seed, fork step, draw) (paper1_sampler_options.FORK_SEED_BASE + 1000 seed + 10 K + D).

Reads (`reads`), per continuation against the row's reference picture of the same case (four draws x 96 cases = 384 per fork step):
  red count, blue count   the learned counter's (paper1-p1ai-counter, threshold 0.5) number of red objects, and of blue objects,
                          equal to the reference's;
  contact                 the pixel rule (paper1_sample.contact) equal to the reference's;
  positions               every object centre within 3 pixels: per colour, the learned counter's peaks (its object centres) are
                          matched one to one to the reference's by least total distance (scipy linear_sum_assignment); agreement
                          needs equal numbers of peaks in both colours and every matched pair within 3 pixels (Euclidean). A
                          picture with no objects of a colour agrees on that colour with a reference that has none;
  brightness              median body brightness within 0.02: the per-picture median HSV value over both colours' body pixels
                          (paper1_d4_single_steps.body_colour, D4's definition) within 0.02 of the reference's; two pictures without
                          body pixels agree, one without and one with does not.
Agreement for a property at a fork step: the share of the 384 continuations that agree. Reported per fork step (the floor, fork
step 0, beside), per count, and per draw.

Rule (the design's, fixed): a property counts as fixed at the first fork step among 5, 10, 14, 18, 21 and 25 where its agreement is
at least 0.9 and stays at least 0.9 at every later fork step. A property with no such step is reported "not fixed by step 25".

Repair edits, logged per continuation: each continuation's repairs.jsonl. The read counts, per fork step, the continuations whose
repair actions (step, action kind, colour) differ from the reference's on the repair steps that continuation ran (step 14 for
K - 2 <= 14; step 18 for P1-cz when K - 2 <= 18).

Extra, reported and not judged: row 1's ref against P1-cz's 384 screen rows on these 96 pictures, and row 2's ref against
EXP-F-05's default screen rows (paper1-exp-f05-rival-tuning/screen/ema0.100-0001003-gnone-r14), by paper1_look_undo.py same-bytes:
whether 32 pictures per batch instead of 128 changes any picture.

Outputs in /datasets/mmolefe/poe_repair_min/paper1/<--run>/: d6-reads.json, d6-reads.md. Refuses to overwrite.

Usage (co3 python):
  python paper1_d6_forks.py reads --run paper1-d6-forks/reads --rows paper1-d6-forks
  python paper1_d6_forks.py extra-same --run paper1-d6-forks/p1cz/ref-vs-p1cz-same --a <folder> --b <folder>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_d4_single_steps as d4  # noqa: E402

ROOT = d4.ROOT
FORKS = (5, 10, 14, 18, 21, 25)
FLOOR = 0
DRAWS = 4
ROWS = ("p1cz", "joint")
AGREE = 0.9
CENTRE_PIXELS = 3.0
BRIGHT_TOL = 0.02
PROPS = ("red_count", "blue_count", "contact", "positions", "brightness")


def positions_agree(pa, pb):
    from scipy.optimize import linear_sum_assignment
    for ca, cb in zip(pa, pb):
        if len(ca) != len(cb):
            return False
        if not ca:
            continue
        A, B = np.array(ca, float), np.array(cb, float)
        dist = np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1))
        r, c = linear_sum_assignment(dist)
        if (dist[r, c] > CENTRE_PIXELS).any():
            return False
    return True


def reads_with_peaks(folder, cs):
    """d4.picture_reads plus the learned counter's peaks per picture (object centres)."""
    import paper1_count_read as pcr
    sys.path.insert(0, str(HERE / "investigation"))
    import exp_f_common as fc
    rows = d4.picture_reads(folder, cs)
    imgs = pcr.load_paths([Path(folder) / f"count-{k}" / f"{s:06d}.png" for k, s in cs])
    for r, p in zip(rows, fc.counter().read(imgs.numpy())):
        r["peaks"] = p
    return rows


def agree(ref, cont):
    bri_r, bri_c = ref["colour"]["pooled"][1], cont["colour"]["pooled"][1]
    if np.isnan(bri_r) or np.isnan(bri_c):
        bright = bool(np.isnan(bri_r) and np.isnan(bri_c))
    else:
        bright = abs(bri_c - bri_r) <= BRIGHT_TOL
    return {"red_count": cont["read"][0] == ref["read"][0], "blue_count": cont["read"][1] == ref["read"][1],
            "contact": cont["contact"] == ref["contact"], "positions": positions_agree(ref["peaks"], cont["peaks"]),
            "brightness": bright}


def fixed_at(curve):
    for j, K in enumerate(FORKS):
        if all(curve[str(L)] >= AGREE for L in FORKS[j:]):
            return K
    return None


def cmd_reads(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--rows", required=True, help="the D6 run folder under the root (holding p1cz/ and joint/)")
    a = ap.parse_args(argv)
    out = ROOT / a.run
    if (out / "d6-reads.json").exists():
        raise SystemExit(f"{out / 'd6-reads.json'} exists; refusing to overwrite")
    cs = d4.cases()
    res = {"design": "review-experiment-designs.md, D6 (kept 2026-12-05 05:33 UTC, commit 80ba6539)", "rows_folder": a.rows,
           "cases": len(cs), "draws": DRAWS, "rule": f"first fork step among {list(FORKS)} with agreement >= {AGREE} that stays "
                                                    f">= {AGREE} at every later fork step", "rows": {}}
    for row in ROWS:
        base = ROOT / a.rows / row
        ref = reads_with_peaks(base / "ref", cs)
        curves = {p: {} for p in PROPS}
        detail = {}
        for K in (FLOOR,) + FORKS:
            agrees, per_draw, repairs_differ = [], {}, 0
            start = 0 if K == FLOOR else K - 2
            for D in range(DRAWS):
                cont = reads_with_peaks(base / f"fork-k{K}-d{D}", cs)
                ag = [agree(r, c) for r, c in zip(ref, cont)]
                agrees += [(r["case"][0], g) for r, g in zip(ref, ag)]
                per_draw[str(D)] = {p: round(float(np.mean([g[p] for g in ag])), 4) for p in PROPS}
                for r, c in zip(ref, cont):
                    ra = [x for x in (r["repair_actions"] or []) if x[0] >= start]
                    repairs_differ += int(ra != (c["repair_actions"] or []))
            n = len(agrees)
            detail[str(K)] = {"continuations": n, "start_step": start,
                              "agreement": {p: round(float(np.mean([g[p] for _, g in agrees])), 4) for p in PROPS},
                              "agreement_per_count": {str(k): {p: round(float(np.mean([g[p] for kk, g in agrees if kk == k])), 4)
                                                               for p in PROPS} for k in (1, 2, 3)},
                              "agreement_per_draw": per_draw, "repair_actions_differ": repairs_differ}
            for p in PROPS:
                curves[p][str(K)] = detail[str(K)]["agreement"][p]
        res["rows"][row] = {"reference_totals": d4.totals(ref), "per_fork_step": detail, "curves": curves,
                            "fixed_at": {p: fixed_at(curves[p]) for p in PROPS}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "d6-reads.json").write_text(json.dumps(res, indent=1) + "\n")
    lines = [f"# D6 reads, {len(cs)} cases x {DRAWS} draws per fork step", ""]
    for row, v in res["rows"].items():
        lines += [f"## {row}", "", f"Reference totals: {json.dumps(v['reference_totals'])}", "",
                  "| fork step (start step) | " + " | ".join(PROPS) + " | repair actions differ |",
                  "|---|" + "---|" * (len(PROPS) + 1)]
        for K, dd in v["per_fork_step"].items():
            lines.append(f"| {K} ({dd['start_step']}) | " + " | ".join(str(dd["agreement"][p]) for p in PROPS)
                         + f" | {dd['repair_actions_differ']} |")
        lines += ["", "Fixed at (rule): " + ", ".join(f"{p} {v['fixed_at'][p]}" for p in PROPS), ""]
    (out / "d6-reads.md").write_text("\n".join(lines) + "\n")
    print((out / "d6-reads.md").read_text(), flush=True)


def cmd_extra_same(argv):
    """paper1_look_undo.py same-bytes, reported: a difference is written to same-bytes.json and does not fail the job."""
    import paper1_look_undo as plu
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    a = ap.parse_args(argv)
    try:
        plu.main(["same-bytes", "--run", a.run, "--a", a.a, "--b", a.b])
    except SystemExit as e:
        print(f"reported, not judged: {e}", flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit(__doc__)
    {"reads": cmd_reads, "extra-same": cmd_extra_same}[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
