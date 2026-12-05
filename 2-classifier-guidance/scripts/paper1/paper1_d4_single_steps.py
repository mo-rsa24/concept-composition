#!/usr/bin/env python3
"""Paper 1, D4: which single steps make contact and which make the colour damage. Design, prediction and decision use:
artifacts/notes/paper-1-investigation/review-experiment-designs.md, section "D4: which single steps make contact and which make the
colour damage", kept with its third family by the owner in that file's 2026-12-05 05:33 UTC entry (commit 80ba6539). Nothing here
changes the design; this file writes down how it is run and read, before any number exists.

Cases. 96 screen cases: the 384 tuning touching cases' first 32 seeds per count (split.json tuning, touching, sorted, --limit 32),
so every D4 case is also one of the 384 that P1-ct, P1-cz and D8 sample. Same starting noise in every arm (EDM2's per-seed noise).

Arms. P1-ct's sampler (paper1_look_undo.py mode b442-look-undo-both: B442's repair at step 14, the step-18 removal with the
look-ahead undo, hold 8), "repair on, as in the method", through paper1_sampler_options.py --second-weights, which sets the weight of
the second application per step (1 = P1-ct's two applications, 0 = one application). The weight acts at every evaluation labelled
with that step, previews and repair re-evaluations included.
  base-a            0-31:0           one application at every step
  a-plus-s          0-31:0,s:1       base A with the second application at step s only, s in STEPS below
  base-b            0-31:1           P1-ct's two applications at every step
  b-minus-s         0-31:1,s:0       base B with the second application removed at step s only
  a-late-16-k       0-31:0,16-k:1    the third family: base A with the second application on steps 16 to k, k in FAMILY3
26 arms and 2 bases, 28 runs of 96 pictures.

Repair edits. Every run keeps repairs.jsonl and removal-log.json (paper1_look_undo.py's own logs). The read counts, per arm, the
pictures whose repair actions differ from the base's (the list of (step, action kind, colour) over steps 14 and 18), so a changed
edit is reported beside a changed picture and is not mistaken for a changed correction.

Reads (`reads`), per picture, then per arm against its base (base A for a-plus-s and a-late-16-k, base B for b-minus-s):
  contact      pixel rule (paper1_sample.contact: some red pixel within 1 pixel of some blue pixel); pictures whose contact differs
               from the base's, split into gained (base no, arm yes) and lost.
  counts       learned counter (paper1-p1ai-counter, threshold 0.5): pictures whose (red, blue) read differs from the base's; and
               pictures whose counts right ((red, blue) = (k, k)) differs, split into gained and lost.
  ghost        QI2's faint-patch flag (investigation/qi_measure.faint_patches non-empty): pictures whose flag differs, gained and lost.
  body colour  body pixels: each colour's pixels (paper1_sample.colour_masks against the mean empty scene) at least 3 pixels
               (Chebyshev) from every pixel of the other colour, as D1's trajectory read defines them (the other colour's mask grown
               by 2 pixels is removed). Per picture, over both colours' body pixels pooled: median HSV saturation ((max - min) / max
               over the three channels) and median HSV value (the max channel, "brightness"), on 0 to 1. Per arm: the mean change
               against the base over pictures that have body pixels in both, and the number of pictures whose change is more than
               0.02 in either direction (D6's tolerance for brightness, used here so "differs" has one meaning across the two
               designs); red and blue separately beside the pooled value.
  repairs      pictures whose repair actions differ from the base's (above).
Third family, beside each a-late-16-k arm: the mean body brightness change against base A, and the step from the previous k
(16-18 against base A, 16-21 against 16-18, 16-25 against 16-21, 16-31 against 16-25), as mean changes over the 96 pictures.
Extra, reported and not judged: base B against P1-ct's 384 screen rows on these 96 pictures (paper1_look_undo.py same-bytes), which
says whether sampling 32 pictures per batch instead of 128 changes any picture.

Outputs in /datasets/mmolefe/poe_repair_min/paper1/<--run>/: d4-reads.json, d4-reads.md. Refuses to overwrite.

Usage (co3 python):
  python paper1_d4_single_steps.py arms              prints the arm name and --second-weights spec, one per line
  python paper1_d4_single_steps.py reads --run paper1-d4-single-steps/reads --rows paper1-d4-single-steps
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = Path("/datasets/mmolefe/poe_repair_min/paper1")
SPLIT = ROOT / "paper1-first-lone-red" / "split.json"
PER_COUNT = 32
STEPS = (0, 5, 10, 14, 16, 18, 19, 21, 25, 29, 31)
FAMILY3 = (18, 21, 25, 31)
BODY_GAP = 2
COLOUR_TOL = 0.02


def arms():
    out = [("base-a", "0-31:0"), ("base-b", "0-31:1")]
    out += [(f"a-plus-{s}", f"0-31:0,{s}:1") for s in STEPS]
    out += [(f"b-minus-{s}", f"0-31:1,{s}:0") for s in STEPS]
    out += [(f"a-late-16-{k}", f"0-31:0,16-{k}:1") for k in FAMILY3]
    return out


def cases(limit=PER_COUNT):
    split = json.loads(SPLIT.read_text())["tuning"]
    return [(k, s) for k in (1, 2, 3) for s in sorted(split[f"count-{k}"]["touching"])[:limit]]


def body_colour(imgs, emp):
    """imgs (n, 64, 64, 3) tensor on 0 to 1. Per picture: pooled, red and blue median body saturation and value (NaN without body)."""
    import paper1_sample as ps
    red, blue = ps.colour_masks(imgs, emp)
    k = 2 * BODY_GAP + 1
    grow = lambda m: F.max_pool2d(m.float()[:, None], k, 1, BODY_GAP)[:, 0] > 0  # noqa: E731
    br, bb = red & ~grow(blue), blue & ~grow(red)
    mx, mn = imgs.amax(-1), imgs.amin(-1)
    sat = torch.where(mx > 0, (mx - mn) / mx.clamp_min(1e-12), torch.zeros_like(mx))
    out = []
    for j in range(len(imgs)):
        row = {}
        for name, m in (("pooled", br[j] | bb[j]), ("red", br[j]), ("blue", bb[j])):
            row[name] = (float(sat[j][m].median()), float(mx[j][m].median())) if m.any() else (float("nan"), float("nan"))
        out.append(row)
    return out


def picture_reads(folder, cs):
    """Per case: learned (red, blue) peaks, counts right, contact, ghost flag, body colour; and repair actions from repairs.jsonl."""
    import paper1_sample as ps
    import paper1_count_read as pcr
    sys.path.insert(0, str(HERE / "investigation"))
    import exp_f_common as fc
    import qi_measure as qm
    folder = Path(folder)
    paths = [folder / f"count-{k}" / f"{s:06d}.png" for k, s in cs]
    imgs = pcr.load_paths(paths)
    emp = ps.load_mean_empty(fc.MEAN_EMPTY)
    pk = fc.counter().read(imgs.numpy())
    con = ps.contact(imgs, emp).numpy()
    ghost = [bool(qm.faint_patches(im, emp)) for im in imgs]
    col = body_colour(imgs, emp)
    acts = {}
    rp = folder / "repairs.jsonl"
    if rp.exists():
        for r in map(json.loads, rp.read_text().splitlines()):
            if "repairs" in r:                    # P1-ct's loop: one record per repair step
                acts[(r["count"], r["seed"])] = [(rep["step"], a["kind"], a.get("colour")) for rep in r["repairs"]
                                                 for a in rep.get("actions", [])]
            else:                                 # the joint model's repaired_heun: step 14's actions on the record itself
                acts[(r["count"], r["seed"])] = [(14, a["kind"], a.get("colour")) for a in r.get("actions", [])]
    rows = []
    for j, (k, s) in enumerate(cs):
        read = (len(pk[j][0]), len(pk[j][1]))
        rows.append({"case": [k, s], "read": read, "right": read == (k, k), "contact": bool(con[j]), "ghost": ghost[j],
                     "colour": col[j], "repair_actions": acts.get((k, s))})
    return rows


def flips(base, arm, key):
    gained = sum((not b[key]) and a[key] for b, a in zip(base, arm))
    lost = sum(b[key] and not a[key] for b, a in zip(base, arm))
    return {"differ": gained + lost, "gained": gained, "lost": lost}


def colour_change(base, arm, part="pooled"):
    out = {}
    for qi, q in enumerate(("saturation", "brightness")):
        d = np.array([a["colour"][part][qi] - b["colour"][part][qi] for b, a in zip(base, arm)])
        ok = np.isfinite(d)
        out[q] = {"mean_change": round(float(d[ok].mean()), 5) if ok.any() else None, "pictures_with_body": int(ok.sum()),
                  "pictures_changed_over_tol": int((np.abs(d[ok]) > COLOUR_TOL).sum()),
                  "up_over_tol": int((d[ok] > COLOUR_TOL).sum()), "down_over_tol": int((d[ok] < -COLOUR_TOL).sum())}
    return out


def compare(base, arm):
    return {"contact": flips(base, arm, "contact"), "counts_read_differ": sum(b["read"] != a["read"] for b, a in zip(base, arm)),
            "counts_right": flips(base, arm, "right"), "ghost": flips(base, arm, "ghost"),
            "body_colour": {part: colour_change(base, arm, part) for part in ("pooled", "red", "blue")},
            "repair_actions_differ": sum(b["repair_actions"] != a["repair_actions"] for b, a in zip(base, arm))}


def totals(rows):
    return {"counts_right": sum(r["right"] for r in rows), "contact": sum(r["contact"] for r in rows),
            "ghost": sum(r["ghost"] for r in rows)}


def cmd_reads(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--rows", required=True, help="the D4 run folder under the root holding one folder per arm")
    ap.add_argument("--extra", default="", help="name=folder under the root, comma-separated: read and compared with base A")
    a = ap.parse_args(argv)
    out = ROOT / a.run
    if (out / "d4-reads.json").exists():
        raise SystemExit(f"{out / 'd4-reads.json'} exists; refusing to overwrite")
    cs = cases()
    reads = {name: picture_reads(ROOT / a.rows / name, cs) for name, _ in arms()}
    extra = dict(p.split("=", 1) for p in a.extra.split(",") if p)
    for name, folder in extra.items():
        reads[name] = picture_reads(ROOT / folder, cs)
    res = {"design": "review-experiment-designs.md, D4 (kept 2026-12-05 05:33 UTC, commit 80ba6539)", "rows": a.rows,
           "cases": len(cs), "colour_tolerance": COLOUR_TOL, "bases": {n: totals(reads[n]) for n in ("base-a", "base-b")},
           "single_steps": {}, "family3": {}, "extra": {}}
    for s in STEPS:
        res["single_steps"][str(s)] = {
            "add_to_base_a": {**compare(reads["base-a"], reads[f"a-plus-{s}"]), "totals": totals(reads[f"a-plus-{s}"])},
            "remove_from_base_b": {**compare(reads["base-b"], reads[f"b-minus-{s}"]), "totals": totals(reads[f"b-minus-{s}"])}}
    prev = "base-a"
    for k in FAMILY3:
        name = f"a-late-16-{k}"
        res["family3"][str(k)] = {"steps_on": f"16-{k}", "late_steps_on": k - 15, **compare(reads["base-a"], reads[name]),
                                  "totals": totals(reads[name]),
                                  "from_previous": {"previous": prev,
                                                    "body_colour": colour_change(reads[prev], reads[name])}}
        prev = name
    for name in extra:
        res["extra"][name] = {**compare(reads["base-a"], reads[name]), "totals": totals(reads[name])}
    res["per_picture"] = {name: [{**r, "read": list(r["read"])} for r in rows] for name, rows in reads.items()}
    out.mkdir(parents=True, exist_ok=True)
    (out / "d4-reads.json").write_text(json.dumps(res, indent=1) + "\n")
    write_table(res, out / "d4-reads.md")
    print((out / "d4-reads.md").read_text(), flush=True)


def write_table(res, path):
    def row(label, c):
        bc = c["body_colour"]["pooled"]
        return (f"| {label} | {c['contact']['differ']} (+{c['contact']['gained']} / -{c['contact']['lost']}) | {c['counts_read_differ']} | "
                f"+{c['counts_right']['gained']} / -{c['counts_right']['lost']} | +{c['ghost']['gained']} / -{c['ghost']['lost']} | "
                f"{bc['saturation']['mean_change']} ({bc['saturation']['pictures_changed_over_tol']}) | "
                f"{bc['brightness']['mean_change']} ({bc['brightness']['pictures_changed_over_tol']}) | {c['repair_actions_differ']} |")
    head = ("| arm | contact differs (gained / lost) | counts read differs | counts right gained / lost | ghost gained / lost | "
            "body saturation mean change (pictures over 0.02) | body brightness mean change (pictures over 0.02) | repair actions "
            "differ |\n|---|---|---|---|---|---|---|---|")
    lines = [f"# D4 reads, {res['cases']} pictures per arm", "", f"Bases: {json.dumps(res['bases'])}", "",
             "## Base A (one application) plus the second application at one step", "", head]
    lines += [row(f"step {s}", v["add_to_base_a"]) for s, v in res["single_steps"].items()]
    lines += ["", "## Base B (two applications) minus the second application at one step", "", head]
    lines += [row(f"step {s}", v["remove_from_base_b"]) for s, v in res["single_steps"].items()]
    lines += ["", "## Third family: base A plus the second application on steps 16 to k", "", head]
    lines += [row(f"16 to {k}", v) for k, v in res["family3"].items()]
    lines += ["", "| k | brightness change from the previous k | saturation change from the previous k |", "|---|---|---|"]
    lines += [f"| {k} (from {v['from_previous']['previous']}) | {v['from_previous']['body_colour']['brightness']['mean_change']} | "
              f"{v['from_previous']['body_colour']['saturation']['mean_change']} |" for k, v in res["family3"].items()]
    if res["extra"]:
        lines += ["", "## Extra sets against base A", "", head] + [row(n, v) for n, v in res["extra"].items()]
    path.write_text("\n".join(lines) + "\n")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit(__doc__)
    if argv[0] == "arms":
        for name, spec in arms():
            print(name, spec)
        return
    {"reads": cmd_reads}[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
