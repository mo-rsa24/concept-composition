#!/usr/bin/env python3
"""Paper 1, design D5b: does D5's 100-scene result survive the joint model's best snapshot (artifacts/notes/paper-1-investigation/
review-experiment-designs.md, section "D5b: does D5's 100-scene result survive the joint model's best snapshot", registered at commit
14fdf3e3; the owner's yes at e632a953). The question, the bars, the identity and the prediction are the design's and are copied into
the constants below before any number is read; this file writes numbers and the comparisons against those bars, not a verdict.

What is sampled (launch_d5b.sh, the same commands D5 ran, through paper1_gpu.sbatch):
  the joint models at 100 and 500 scenes (paper1-d5-joint-n100, -n500), each at the 0.100 EMA snapshots of 64, 128, 256, 512, 1,024
    and 1,984 thousand images, through paper1_joint_model.py sample --net <snapshot> (EDM2's 32-step Heun at each seed's own starting
    noise), on the 626 evaluation touching cases and the 384 tuning touching cases (split.json tuning, first 128 per count)
  the corrections' final checkpoints (interaction-final.pt of paper1-d5-corr-n100 and -n500), through paper1_interaction.py sample
    --delta-applications 2, on the same 626 and 384 (beside the result, deciding nothing)
The correction compared against is D5's own: the pictures of paper1-d5-corr-n100/rows-626 and -n500/rows-626 (interaction.pt, the
protocol's kept checkpoint), read again here.

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/paper1-d5b-snapshots/; nothing is overwritten):
  identity   one size's protocol-kept snapshot sampled again (64 thousand images at 100 scenes, 128 at 500) against D5's rows-626,
             picture for picture (decoded pixels equal); writes identity-<model>.json and exits 1 unless all 626 are equal, so the
             job that samples the other snapshots stops there
  read       M, counts right and contact per snapshot (626 and 384), the best snapshot at each size against D5's correction with the
             paired exact McNemar, KID on the 384 and the nearest-training-scene distances for every model read, the corrections'
             final checkpoints beside it; checks that both identity files passed and that the correction's pictures read as D5 read
             them; writes d5b-read.json, table.md and m-against-training-length.png
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "investigation"))
import paper1_d5 as d5  # noqa: E402
import paper1_joint_model as pjm  # noqa: E402
import paper1_sample as ps  # noqa: E402

ROOT = ps.PAPER1_ROOT
OUT_NAME = "paper1-d5b-snapshots"
D5_READ = ROOT / "paper1-d5-read" / "d5-read.json"

# The design's snapshots and identity
SIZES = ("n100", "n500")
SNAPSHOTS_KIMG = (64, 128, 256, 512, 1024, 1984)
KEPT_KIMG = {"n100": 64, "n500": 128}          # the protocol's kept snapshot (validation.json), which D5 sampled

# The bars, copied from the design before any number is read:
#   "The 100-scene result holds: the correction's M (0.244) exceeds the best joint snapshot's M at 100 scenes by at least 0.05, paired
#    p below 0.05. It does not hold: the best joint snapshot is within 0.05 of 0.244, or ahead. The same two lines are reported at 500
#    scenes, where D5 was already level."
BAR_MARGIN = 0.05                               # correction's M minus the best snapshot's M, on the 626
BAR_P = 0.05                                    # paired exact McNemar, one-sided, the correction better (D5's p_a_better)
CORRECTION_M_D5 = {"n100": 0.2444, "n500": 0.155}   # D5's read of the correction on the 626 (153 and 97 of 626); checked below
BEST_RULE = ("the best snapshot at a size is the one of the six with the highest M on the 626; a tie goes to the snapshot with fewer "
             "training images")
BAR_TEXT = ("The 100-scene result holds: the correction's M (0.244) exceeds the best joint snapshot's M at 100 scenes by at least 0.05, "
            "paired p below 0.05. It does not hold: the best joint snapshot is within 0.05 of 0.244, or ahead. The same two lines are "
            "reported at 500 scenes, where D5 was already level.")


def out_dir():
    return ROOT / OUT_NAME


def joint_rows(size, kimg, case_set):
    return out_dir() / f"joint-{size}" / f"k{kimg:04d}" / f"rows-{case_set}"


def final_rows(size, case_set):
    return out_dir() / f"corr-{size}-final" / f"rows-{case_set}"


def d5_rows(model, case_set):
    return ROOT / f"paper1-d5-{model}" / f"rows-{case_set}"


def snapshot_path(size, kimg):
    p = ROOT / f"paper1-d5-joint-{size}" / "edm2" / f"network-snapshot-{kimg:07d}-{pjm.EMA_SUFFIX}.pkl"
    return p


def case_sets():
    import exp_f_common as fc
    sets = {"384": [(k, s) for k in (1, 2, 3) for s in fc.split_seeds(k, "tuning", limit=128)],
            "626": [(k, s) for k in (1, 2, 3) for s in fc.split_seeds(k, "evaluation")]}
    if len(sets["384"]) != 384 or len(sets["626"]) != 626:
        raise SystemExit("case sets are not 384 and 626")
    if any(90000 <= s <= 91999 for v in sets.values() for _, s in v):
        raise SystemExit("a case seed falls in 90,000 to 91,999")
    return sets


def pixels(path):
    return np.asarray(Image.open(path).convert("RGB"))


def compare_pictures(a_folder, b_folder, cases):
    """Picture for picture: decoded pixels equal. Returns counts and the largest absolute pixel difference."""
    equal, missing, worst, differ = 0, [], 0, []
    for k, s in cases:
        pa, pb = a_folder / f"count-{k}" / f"{s:06d}.png", b_folder / f"count-{k}" / f"{s:06d}.png"
        if not pa.exists() or not pb.exists():
            missing.append([k, s])
            continue
        xa, xb = pixels(pa).astype(int), pixels(pb).astype(int)
        d = int(np.abs(xa - xb).max())
        worst = max(worst, d)
        if d == 0:
            equal += 1
        else:
            differ.append([k, s, d])
    return {"cases": len(cases), "pixel_identical": equal, "differing": len(differ), "missing": len(missing),
            "largest_pixel_difference": worst, "differing_cases": differ[:50], "missing_cases": missing[:50]}


def cmd_identity(args):
    size = args.size
    model = f"joint-{size}"
    folder = out_dir()
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"identity-{model}.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    kept = json.loads((ROOT / f"paper1-d5-{model}" / "validation.json").read_text())
    if kept["kept_kimg"] != KEPT_KIMG[size]:
        raise SystemExit(f"{model}: validation.json keeps {kept['kept_kimg']}, this file expects {KEPT_KIMG[size]}")
    sets = case_sets()
    res = compare_pictures(joint_rows(size, KEPT_KIMG[size], "626"), d5_rows(model, "626"), sets["626"])
    rec = {"design": "D5b", "model": model, "snapshot": str(snapshot_path(size, KEPT_KIMG[size])), "kimg": KEPT_KIMG[size],
           "d5_pictures": str(d5_rows(model, "626")), "new_pictures": str(joint_rows(size, KEPT_KIMG[size], "626")),
           "rule": "identity: all 626 pictures decode to equal pixels", **res}
    rec["passed"] = bool(res["pixel_identical"] == 626 and res["missing"] == 0)
    target.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k not in ("differing_cases", "missing_cases")}), flush=True)
    if not rec["passed"]:
        raise SystemExit(1)


def summarise(rows):
    import exp_f_common as fc
    n = len(rows)
    per = {}
    for k in (1, 2, 3):
        rk = [x for x in rows if x["case"][0] == k]
        per[f"count-{k}"] = {"cases": len(rk), "counts_right": sum(x["right_learned"] for x in rk),
                             "contact": sum(x["contact"] for x in rk), "both": sum(x["both"] for x in rk)}
    cr, ct, both = (sum(x[key] for x in rows) for key in ("right_learned", "contact", "both"))
    return {"cases": n, "counts_right": cr, "contact": ct, "both": both, "M": round(both / n, 4), "counts_right_share": round(cr / n, 4),
            "contact_share": round(ct / n, 4), "M_ci95": fc.binom_ci(both, n), "per_count": per}


def paired(a, b):
    import exp_f_common as fc
    if [x["case"] for x in a] != [x["case"] for x in b]:
        raise SystemExit("case order differs")
    entry = {}
    for key, label in (("both", "M"), ("right_learned", "counts_right"), ("contact", "contact")):
        mc = fc.mcnemar([x[key] for x in a], [x[key] for x in b])
        n = len(a)
        mc.update({"difference_pictures": mc["a_right"] - mc["b_right"], "difference_share": round((mc["a_right"] - mc["b_right"]) / n, 4),
                   "p_two_sided": min(1.0, 2 * min(mc["p_a_better"], mc["p_b_better"]))})
        entry[label] = mc
    return entry


def cmd_read(args):
    import exp_f_common as fc
    import qi_measure as qm
    import paper1_disc as pdisc
    folder = out_dir()
    target = folder / "d5b-read.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    for size in SIZES:
        rec = json.loads((folder / f"identity-joint-{size}.json").read_text())
        if not rec["passed"]:
            raise SystemExit(f"identity-joint-{size}.json did not pass; no read")
    sets = case_sets()
    # every picture folder this read uses
    models = {}
    for size in SIZES:
        models[f"corr-{size}"] = {"what": f"the correction at {size[1:]} scenes, interaction.pt (D5's pictures)", "size": size,
                                  "subset": d5.RUNS[f"corr-{size}"][1], "rows": {c: d5_rows(f"corr-{size}", c) for c in ("384", "626")},
                                  "checkpoint": str(ROOT / f"paper1-d5-corr-{size}" / "interaction.pt")}
        models[f"corr-{size}-final"] = {"what": f"the correction at {size[1:]} scenes, interaction-final.pt (beside, deciding nothing)",
                                        "size": size, "subset": d5.RUNS[f"corr-{size}"][1],
                                        "rows": {c: final_rows(size, c) for c in ("384", "626")},
                                        "checkpoint": str(ROOT / f"paper1-d5-corr-{size}" / "interaction-final.pt")}
        for kimg in SNAPSHOTS_KIMG:
            models[f"joint-{size}-k{kimg:04d}"] = {"what": f"the joint model at {size[1:]} scenes, snapshot at {kimg} thousand images",
                                                   "size": size, "kimg": kimg, "subset": d5.RUNS[f"joint-{size}"][1],
                                                   "rows": {c: joint_rows(size, kimg, c) for c in ("384", "626")},
                                                   "checkpoint": str(snapshot_path(size, kimg))}
    for m, v in models.items():
        for c, f in v["rows"].items():
            missing = [x for x in sets[c] if not (f / f"count-{x[0]}" / f"{x[1]:06d}.png").exists()]
            if missing:
                raise SystemExit(f"{m} {c}: {len(missing)} pictures missing under {f}")
    out = {"design": "D5b", "question": "At 100 and at 500 scenes, is the correction still ahead when the joint model is scored at the "
                                        "snapshot that composes best, not the one with the lowest denoising loss?",
           "metric": "M = both counts right (learned counter, paper1-p1ai-counter/counter.pt) and contact (pixel rule), single try, "
                     "no repair, no layout",
           "bar": BAR_TEXT, "bar_constants": {"margin": BAR_MARGIN, "p": BAR_P, "p_rule": "exact McNemar, one-sided, correction better"},
           "best_rule": BEST_RULE, "note": "choosing the best of six on the scoring set itself favours the joint model (the design)",
           "identity": {size: json.loads((folder / f"identity-joint-{size}.json").read_text()) for size in SIZES},
           "models": {}}
    reads = {}
    for m, v in models.items():
        out["models"][m] = {k: (str(x) if isinstance(x, Path) else x) for k, x in v.items() if k != "rows"}
        out["models"][m]["pictures"] = {c: str(f) for c, f in v["rows"].items()}
        for c in ("384", "626"):
            r = fc.read_folder(v["rows"][c], sets[c])
            for x in r:
                x["both"] = bool(x["right_learned"] and x["contact"])
            reads[(m, c)] = r
            out["models"][m][c] = summarise(r)
        print(json.dumps({m: {c: {kk: vv for kk, vv in out["models"][m][c].items() if kk != "per_count"} for c in ("384", "626")}}),
              flush=True)
    # the correction's pictures read as D5 read them (the same counter and rule)
    d5r = json.loads(D5_READ.read_text())
    out["reproduces_d5_read"] = {}
    for size in SIZES:
        for c in ("384", "626"):
            mine, theirs = out["models"][f"corr-{size}"][c], d5r["models"][f"corr-{size}"][c]
            out["reproduces_d5_read"][f"corr-{size}-{c}"] = {k: [mine[k], theirs[k]] for k in ("counts_right", "contact", "both")}
        if out["models"][f"corr-{size}"]["626"]["M"] != CORRECTION_M_D5[size]:
            raise SystemExit(f"corr-{size}: M on the 626 is {out['models'][f'corr-{size}']['626']['M']}, D5 read {CORRECTION_M_D5[size]}")
        for c in ("384", "626"):
            kept = f"joint-{size}-k{KEPT_KIMG[size]:04d}"
            mine, theirs = out["models"][kept][c], d5r["models"][f"joint-{size}"][c]
            out["reproduces_d5_read"][f"{kept}-{c}"] = {k: [mine[k], theirs[k]] for k in ("counts_right", "contact", "both")}
    mism = sorted(k for k, v in out["reproduces_d5_read"].items() if any(a != b for a, b in v.values()))
    out["reproduces_d5_read_differs_on"] = mism
    if any(k.startswith("corr-") for k in mism):             # the same pictures read differently: the reading code is not D5's
        raise SystemExit(f"this read differs from D5's on the correction's pictures: {mism}")
    out["identity_384_beside"] = {size: compare_pictures(joint_rows(size, KEPT_KIMG[size], "384"), d5_rows(f"joint-{size}", "384"),
                                                         sets["384"]) for size in SIZES}
    # validation loss per snapshot (D5's validation.json), beside M
    for size in SIZES:
        curve = {c["kimg"]: c["validation_loss"] for c in json.loads((ROOT / f"paper1-d5-joint-{size}" / "validation.json").read_text())["curve"]}
        for kimg in SNAPSHOTS_KIMG:
            out["models"][f"joint-{size}-k{kimg:04d}"]["validation_loss"] = curve[kimg]
    # every snapshot against the correction, the best one, and the bar's two numbers
    out["paired"] = {}
    out["best"] = {}
    for size in SIZES:
        corr = f"corr-{size}"
        snaps = [f"joint-{size}-k{kimg:04d}" for kimg in SNAPSHOTS_KIMG]
        for s in snaps + [f"corr-{size}-final"]:
            for c in ("626", "384"):
                out["paired"][f"{corr}-vs-{s}-{c}"] = {"a": corr, "b": s, "cases": len(sets[c]), **paired(reads[(corr, c)], reads[(s, c)])}
        best = max(snaps, key=lambda s: (out["models"][s]["626"]["both"], -out["models"][s]["kimg"]))
        e = out["paired"][f"{corr}-vs-{best}-626"]["M"]
        diff = round((e["a_right"] - e["b_right"]) / 626, 4)
        out["best"][size] = {"snapshot": best, "kimg": out["models"][best]["kimg"], "M_best": out["models"][best]["626"]["M"],
                             "M_correction": out["models"][corr]["626"]["M"], "difference_correction_minus_best": diff,
                             "difference_pictures": e["difference_pictures"], "only_correction": e["only_a"], "only_joint": e["only_b"],
                             "p_correction_better": e["p_a_better"], "p_joint_better": e["p_b_better"],
                             "against_bar": {"difference_at_least_margin": diff >= BAR_MARGIN, "p_below": e["p_a_better"] < BAR_P,
                                             "best_within_margin_or_ahead": diff < BAR_MARGIN}}
        # the final correction against the same best snapshot, deciding nothing
        f = paired(reads[(f"corr-{size}-final", "626")], reads[(best, "626")])["M"]
        out["best"][size]["beside_final_correction"] = {"M_final": out["models"][f"corr-{size}-final"]["626"]["M"],
                                                        "difference_final_minus_best": round((f["a_right"] - f["b_right"]) / 626, 4),
                                                        "only_final": f["only_a"], "only_joint": f["only_b"],
                                                        "p_final_better": f["p_a_better"], "p_joint_better": f["p_b_better"]}
        print(json.dumps({"best": {size: out["best"][size]}}), flush=True)
    # KID on the 384, every model in one process (D5's rule)
    for m, v in models.items():
        qm.TUNING_SETS[f"d5b_{m}"] = str(v["rows"]["384"]) + "/count-{k}"
    qm.CASE_SET.update({"set": "tuning", "limit": 128})
    qm._cache.clear()
    if len(qm.cases()) != 384:
        raise SystemExit("qi_measure's case set is not the 384")
    out["kid_384"] = {"rule": "qi_measure.kid_pair against 'real' (the 728 held-out joint renders weighted to the 384's count mix), "
                              "DINOv2 ViT-B/14 class token, cubic polynomial kernel, 2,000-sample bootstrap (D5's rule)",
                      "models": {}}
    for m in models:
        out["kid_384"]["models"][m] = qm.kid_pair(f"d5b_{m}", "real")
        print(json.dumps({"kid_384": {m: out["kid_384"]["models"][m]}}), flush=True)
    out["kid_384"]["d5_read_for_the_same_pictures"] = {m: d5r["kid_384"]["models"][d] for m, d in
                                                       (("corr-n100", "corr-n100"), ("corr-n500", "corr-n500"))}
    # nearest training scene (D5's measure, paper1_d5.cmd_read's arithmetic)
    pics, _, names = pdisc.load_folder(d5.PACK)
    where = {n: i for i, n in enumerate(names)}
    proto = d5.check_protocol()
    vflat = (pics[[where[n] for n in d5.validation_names()]].float().flatten(1) + 1) / 2
    out["nearest_training_scene"] = {"rule": "root-mean-square pixel distance on the 0 to 1 scale over 64 x 64 x 3, each of the model's "
                                             "384 pictures to the closest of its own training scenes; reference: the 300 validation "
                                             "scenes to the same training scenes (D5's measure)", "models": {}}
    q = lambda v: {"min": round(float(v.min()), 5), "p10": round(float(np.percentile(v, 10)), 5),
                   "p25": round(float(np.percentile(v, 25)), 5), "median": round(float(np.median(v)), 5), "mean": round(float(v.mean()), 5)}
    trains = {}
    for m, v in models.items():
        subset = v["subset"]
        if subset not in trains:
            tnames = d5.subset_names(subset, proto, (pics, None, names))
            trains[subset] = (tnames, (pics[[where[n] for n in tnames]].float().flatten(1) + 1) / 2)
        tnames, train = trains[subset]
        imgs = torch.stack([torch.from_numpy(np.asarray(Image.open(v["rows"]["384"] / f"count-{k}" / f"{s:06d}.png").convert("RGB")))
                            .permute(2, 0, 1).float() / 255.0 for k, s in sets["384"]]).flatten(1)
        d = torch.cdist(imgs.double(), train.double()) / math.sqrt(train.shape[1])
        dmin, arg = d.min(1)
        dv = torch.cdist(vflat.double(), train.double()).min(1).values / math.sqrt(train.shape[1])
        dmin_np, dv_np = dmin.numpy(), dv.numpy()
        out["nearest_training_scene"]["models"][m] = {
            "training_scenes": len(tnames), "generated_384": q(dmin_np), "validation_300_reference": q(dv_np),
            "generated_below_validation_p10": int((dmin_np < np.percentile(dv_np, 10)).sum()),
            "generated_below_validation_min": int((dmin_np < dv_np.min()).sum()),
            "rows": [{"case": list(c), "nearest": tnames[int(a)], "distance": round(float(x), 5)}
                     for c, a, x in zip(sets["384"], arg.tolist(), dmin_np)]}
        print(json.dumps({m: {k: x for k, x in out["nearest_training_scene"]["models"][m].items() if k != "rows"}}), flush=True)
    out["rows"] = {f"{m}-{c}": reads[(m, c)] for m in models for c in ("384", "626")}
    target.write_text(json.dumps(out, indent=1) + "\n")
    write_table(out, folder)
    write_figure(out, folder)


def write_table(out, folder):
    L = ["# D5b: the joint model's snapshots against the correction, numbers", "",
         "M: both counts right (learned counter) and red meeting blue (pixel rule), single try, no repair, no layout. "
         "Validation loss: D5's, on the 300 validation scenes (lower was the protocol's keep rule).", "",
         f"Identity: the 64-thousand-image snapshot at 100 scenes reproduces D5's 626 pictures "
         f"{out['identity']['n100']['pixel_identical']} of 626; the 128-thousand-image snapshot at 500 scenes "
         f"{out['identity']['n500']['pixel_identical']} of 626 (decoded pixels equal).", "",
         "## M, counts right and contact per snapshot, on the 626", "",
         "| Model | Thousand images | Validation loss | Counts right | Contact | Both | M [95% interval] | M on the 384 | KID x1000 on the 384 [95%] | Nearest training scene, median | Closer than every validation scene |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m, v in out["models"].items():
        a, b = v["626"], v["384"]
        k = out["kid_384"]["models"][m]
        n = out["nearest_training_scene"]["models"][m]
        L.append(f"| {m} | {v.get('kimg', '')} | {v.get('validation_loss', '')} | {a['counts_right']} | {a['contact']} | {a['both']} | "
                 f"{a['M']} [{a['M_ci95'][0]}, {a['M_ci95'][1]}] | {b['M']} | {k['kid_x1000']} [{k['ci95_x1000'][0]}, {k['ci95_x1000'][1]}] | "
                 f"{n['generated_384']['median']} (validation {n['validation_300_reference']['median']}) | "
                 f"{n['generated_below_validation_min']} of 384 |")
    L += ["", "## The best snapshot at each size against D5's correction, on the 626", "",
          f"Best: {out['best_rule']}. Bar: {out['bar']}", "",
          "| Size | Best snapshot (thousand images) | Correction M | Best joint M | Difference | Only correction | Only joint | p (correction better) | p (joint better) | Difference at least 0.05 | p below 0.05 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for size, e in out["best"].items():
        L.append(f"| {size[1:]} scenes | {e['kimg']} | {e['M_correction']} | {e['M_best']} | {e['difference_correction_minus_best']} | "
                 f"{e['only_correction']} | {e['only_joint']} | {e['p_correction_better']:.4g} | {e['p_joint_better']:.4g} | "
                 f"{e['against_bar']['difference_at_least_margin']} | {e['against_bar']['p_below']} |")
    L += ["", "Beside, deciding nothing: the correction's final checkpoint (interaction-final.pt) against the same best snapshot.", "",
          "| Size | Final correction M | Best joint M | Difference | Only final | Only joint | p (final better) | p (joint better) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for size, e in out["best"].items():
        f = e["beside_final_correction"]
        L.append(f"| {size[1:]} scenes | {f['M_final']} | {e['M_best']} | {f['difference_final_minus_best']} | {f['only_final']} | "
                 f"{f['only_joint']} | {f['p_final_better']:.4g} | {f['p_joint_better']:.4g} |")
    L += ["", "## Every snapshot against D5's correction, M on the 626", "",
          "| Pair | Correction | Joint | Difference (pictures) | Only correction | Only joint | p (correction better) | p (joint better) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, e in out["paired"].items():
        if key.endswith("-626"):
            v = e["M"]
            L.append(f"| {e['a']} vs {e['b']} | {v['a_right']} | {v['b_right']} | {v['difference_pictures']} | {v['only_a']} | "
                     f"{v['only_b']} | {v['p_a_better']:.4g} | {v['p_b_better']:.4g} |")
    L += ["", "The figure m-against-training-length.png plots the first table's M column against thousand images."]
    (folder / "table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def write_figure(out, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"n100": "#2a6fbb", "n500": "#c2571a"}
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    for size in SIZES:
        xs, ys, lo, hi = [], [], [], []
        for kimg in SNAPSHOTS_KIMG:
            v = out["models"][f"joint-{size}-k{kimg:04d}"]["626"]
            xs.append(kimg)
            ys.append(v["M"])
            lo.append(v["M"] - v["M_ci95"][0])
            hi.append(v["M_ci95"][1] - v["M"])
        c = colours[size]
        ax.errorbar(xs, ys, yerr=[lo, hi], color=c, marker="o", ms=5, lw=1.8, capsize=3,
                    label=f"joint model, {size[1:]} scenes")
        kept = out["models"][f"joint-{size}-k{KEPT_KIMG[size]:04d}"]["626"]["M"]
        ax.plot([KEPT_KIMG[size]], [kept], marker="o", ms=12, mfc="none", mec=c, mew=1.5)
        ax.axhline(out["models"][f"corr-{size}"]["626"]["M"], color=c, ls="--", lw=1.4,
                   label=f"correction, {size[1:]} scenes (D5's kept checkpoint)")
        ax.axhline(out["models"][f"corr-{size}-final"]["626"]["M"], color=c, ls=":", lw=1.2,
                   label=f"correction, {size[1:]} scenes (final checkpoint)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(SNAPSHOTS_KIMG)
    ax.set_xticklabels([f"{k:,}" for k in SNAPSHOTS_KIMG])
    ax.set_xlabel("Joint model's training length (thousand images; ring: the snapshot the protocol kept)")
    ax.set_ylabel("M on the 626 (share of cases with both counts right and contact)")
    ax.set_title("D5b: M against training length, joint model's snapshots and the correction")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(folder / "m-against-training-length.png")


def build_parser():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("identity")
    p.add_argument("--run", required=True, help=f"{OUT_NAME} (paper1_gpu.sbatch's check)")
    p.add_argument("--size", choices=SIZES, required=True)
    p = sub.add_parser("read")
    p.add_argument("--run", required=True, help=f"{OUT_NAME}")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.run != OUT_NAME:
        raise SystemExit(f"--run must be {OUT_NAME}")
    {"identity": cmd_identity, "read": cmd_read}[args.cmd](args)


if __name__ == "__main__":
    main()
