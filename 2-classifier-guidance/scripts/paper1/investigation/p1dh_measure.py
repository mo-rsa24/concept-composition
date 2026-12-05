#!/usr/bin/env python3
"""Paper 1, P1-dh: do the bigger experts (edm2-img64-s, P1-bb) sit closer to their own training pictures than the current
edm2-img64-xs experts, by QI7's KID? A measurement with no bar; numbers only.

Prediction, written before any run: the bigger experts' KID against their training pictures is 20 to 40 percent lower than the xs
experts', per colour.

Everything below was fixed before any number was read.

Sets (626 pictures each, the evaluation's touching cases in qi_measure.cases() order: 134, 236, 256 at counts 1, 2, 3):
  lone_train_<c>   QI7's fixed draw of the experts' exact 64-pixel training pictures (qi_measure.lone_train_draw, unchanged).
                   The xs and the s experts were trained on the same lone renders (P1-bb, supervisor.md 2026-12-03 06:45 UTC), so
                   one training draw serves both.
  lone_expert_<c>  the xs experts alone: paper1-first-lone-<c>/count-<k>/<seed>.png, QI7's pictures (edm2-img64-xs, snapshot
                   2,000 kimg, EMA 0.100).
  lone_s100_<c>    the bigger experts alone: paper1-p1bb-read/lone-<c>/count-<k>/<seed>.png (edm2-img64-s, snapshot 2,000 kimg,
                   EMA 0.100), drawn by paper1_p1bb_expert_read.py draw. CHOICE: reused, not redrawn, because that draw is
                   paper1_sample.py cmd_lone's call line for line (per-seed EDM2 starting noise at sigma 80, the 32-step Heun
                   sampler, the one-hot count label, the network's EMA weights, no blue seed offset; paper1-first-lone-blue holds
                   no blue-seed-offset.json) on the same split.json touching evaluation seeds, sorted, the same count labels and
                   the same 626 pictures per colour. The only differences are the card (RTX 3060 against the RTX PRO 6000 that drew
                   the xs pictures) and the batch size; the extra job's redraw check (below) measures what the card changes.
  lone_s050_<c>    EXTRA: the bigger experts' other averaged weights at the same snapshot, EMA 0.050
                   (network-snapshot-0002000-0.050.pkl), drawn fresh with the same draw into paper1-p1dh-extra/ema050/lone-<c>.
                   The snapshots at 0 kimg are the untrained starting networks and are not read.

Reads, per colour, with QI7's code unchanged (qi_measure.kid_pair, hsv_of, classify):
  KID        kid_pair(set, lone_train_<c>): DINOv2 ViT-B/14 with registers, class token, 64 to 224 bicubic, ImageNet normalisation;
             unbiased squared MMD with the cubic polynomial kernel; 2,000-sample bootstrap, percentile 95 percent interval. For
             lone_s100 and, in the same job, lone_expert (the xs re-run, read beside QI7's stored 206.49 and 288.40).
             CHOICE (labelled extra): a paired bootstrap of the percentage change, s against xs. Both sets sit on the same 626
             seeds, so each of 2,000 replicates resamples one set of seed indices used for both and one set of training indices
             used for both, and records 100 * (KID_s - KID_xs) / KID_xs; percentile 95 percent interval. Generator seed
             qi_measure.SEED + 1.
  colour     QI7's colour read: hue, saturation, value (matplotlib rgb_to_hsv, red hue shifted by 0.5) of the colour's solid pixels
             (paper1_sample.colour_masks against the mean empty scene), the median per channel, and the Wasserstein-1 distance per
             channel against the training pictures. CHOICE: in a lone picture every object is of the one colour and none meets
             another colour, so every object is isolated and QI7's solid-pixel read is the isolated-object read.
  classifier QI6's group-norm network, training pictures class 0 against the expert's pictures class 1, per count the smaller
             side's number from each (626 per class), 5 folds, held-out balanced accuracy (classify, unchanged). For lone_s100 and,
             in the same job, the xs re-run.
  sheet      p1dh-side-by-side.png: 8 cases (fixed draw, seed qi_measure.SEED + 71); per case, for red then blue, a training render
             of the same count (not the same scene), the xs expert's picture and the s expert's picture at the case's seed.

Extra job's redraw check: paper1_p1bb_expert_read.py draw --limit 8 redraws the first 8 seeds per count (24 per colour) with the
s EMA 0.100 networks and with the xs networks (paper1_sample.RED_NET, BLUE_NET) on this job's card; reported as the maximum and
mean absolute difference in 0-255 grey levels against the stored pictures, and the number identical.

Subcommands (output folder /datasets/mmolefe/poe_repair_min/paper1/<run>):
  main   --run paper1-p1dh-measure   p1dh.json, p1dh-side-by-side.png
  extra  --run paper1-p1dh-extra     p1dh-extra.json (lone_s050 reads and the redraw check); needs the extra draws in <run>/
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qi_measure as qm  # noqa: E402

ROOT = qm.ROOT
PREDICTION = "bigger experts' KID against their training pictures 20 to 40 percent lower than the xs experts', per colour"
QI7_STORED = ROOT / "paper1-qi-measure" / "qi7.json"
FOLDERS = {"lone_expert": {c: ROOT / f"paper1-first-lone-{c}" for c in ("red", "blue")},
           "lone_s100": {c: ROOT / "paper1-p1bb-read" / f"lone-{c}" for c in ("red", "blue")}}
NETS = {"s_ema0.100": {c: ROOT / f"paper1-p1bb-expert-{c}" / "network-snapshot-0002000-0.100.pkl" for c in ("red", "blue")},
        "s_ema0.050": {c: ROOT / f"paper1-p1bb-expert-{c}" / "network-snapshot-0002000-0.050.pkl" for c in ("red", "blue")}}


def register(kind, colour, folder):
    """Load a lone set into qi_measure's cache under 'lone_<kind>_<colour>' so its QI7 reads use it unchanged."""
    name = f"{kind}_{colour}"
    paths = [Path(folder) / f"count-{k}" / f"{s:06d}.png" for k, s in qm.cases()]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"{name}: {len(missing)} of {len(paths)} pictures missing, first {missing[0]}")
    qm._cache[name] = qm.pcr.load_paths(paths)
    return name


def paired_change(a, b, train, boot=2000):
    """Paired bootstrap of 100 * (KID(b, train) - KID(a, train)) / KID(a, train); a and b on the same seeds, in the same order."""
    fa, fb, ft = (qm.features_any(n).to(qm.ps.DEV) for n in (a, b, train))
    d = ft.shape[1]
    kern = lambda u, v: (u @ v.T / d + 1) ** 3
    Ka, Kb, Kt, Kat, Kbt = kern(fa, fa), kern(fb, fb), kern(ft, ft), kern(fa, ft), kern(fb, ft)
    n, m = len(fa), len(ft)
    g = torch.Generator(device=qm.ps.DEV).manual_seed(qm.SEED + 1)
    out = []
    for _ in range(boot):
        ix = torch.randint(0, n, (n,), generator=g, device=qm.ps.DEV)
        iy = torch.randint(0, m, (m,), generator=g, device=qm.ps.DEV)
        ka, kb = qm.kid_from(Ka, Kt, Kat, ix, iy), qm.kid_from(Kb, Kt, Kbt, ix, iy)
        out.append(100 * (kb - ka) / ka)
    return {"ci95_percent_change": [round(float(np.percentile(out, q)), 2) for q in (2.5, 97.5)],
            "median_percent_change": round(float(np.median(out)), 2), "replicates": boot,
            "share_of_replicates_with_b_lower": round(float(np.mean(np.array(out) < 0)), 4)}


def colour_read(name, colour):
    h, w = qm.hsv_of(name, colour)
    ht, wt = qm.hsv_of(f"lone_train_{colour}", colour)
    return {"median_hsv": [round(float(x), 4) for x in np.median(h, 0)],
            "training_median_hsv": [round(float(x), 4) for x in np.median(ht, 0)],
            "w1_against_training": {ch: round(float(stats.wasserstein_distance(h[:, i], ht[:, i], w, wt)), 5)
                                    for i, ch in enumerate(("hue", "saturation", "value"))},
            "solid_pixels": int(len(h))}


def read_set(name, colour):
    r = {"kid_against_training": qm.kid_pair(name, f"lone_train_{colour}")}
    print("kid", name, r["kid_against_training"], flush=True)
    r["colour"] = colour_read(name, colour)
    print("colour", name, r["colour"]["median_hsv"], flush=True)
    r["classifier_training_0_vs_set_1"] = qm.classify(f"lone_train_{colour}", name)
    print("clf", name, r["classifier_training_0_vs_set_1"], flush=True)
    return r


def side_by_side(path):
    rng = np.random.default_rng(qm.SEED + 71)
    pick = sorted(rng.choice(len(qm.cases()), 8, replace=False).tolist())
    head = ["red training render", "red xs expert", "red s expert", "blue training render", "blue xs expert", "blue s expert"]
    W = 6 * (256 + 6)
    sheet = Image.new("RGB", (W, 18 + 8 * 276), "white")
    d = ImageDraw.Draw(sheet)
    for j, h in enumerate(head):
        d.text((j * 262 + 4, 3), h, fill="black")
    for r, i in enumerate(pick):
        k, s = qm.cases()[i]
        row = []
        for c in ("red", "blue"):
            ti = int(np.nonzero(qm.lone_train_draw(c)[1] == k)[0][i % 50])
            row += [qm.qi7_pictures(f"lone_train_{c}")[ti], qm._cache[f"lone_expert_{c}"][i], qm._cache[f"lone_s100_{c}"][i]]
        y = 18 + r * 276
        for j, im in enumerate(row):
            sheet.paste(Image.fromarray((im.numpy() * 255).round().astype(np.uint8)).resize((256, 256), Image.NEAREST), (j * 262, y))
        d.text((4, y + 258), f"count {k}, seed {s} (training render: same count, not the same scene)", fill="black")
    sheet.save(path)


def cmd_main(a, out_dir):
    for kind, folders in FOLDERS.items():
        for c, f in folders.items():
            register(kind, c, f)
    stored = json.loads(QI7_STORED.read_text())
    out = {"item": "P1-dh, the bigger experts against their training pictures (numbers only, no bar)", "prediction": PREDICTION,
           "rule": "see the module docstring of p1dh_measure.py", "sets": {k: {c: str(f) for c, f in v.items()} for k, v in FOLDERS.items()},
           "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "colours": {}}
    for c in ("red", "blue"):
        row = {"xs (lone_expert, re-run)": read_set(f"lone_expert_{c}", c), "s (lone_s100)": read_set(f"lone_s100_{c}", c)}
        row["xs stored in qi7.json"] = {"kid_against_training": stored["kid"][f"lone_expert_{c} vs lone_train_{c}"],
                                        "classifier_training_0_vs_set_1": stored["classifier"][f"lone_train_{c} (0) vs lone_expert_{c} (1)"],
                                        "median_hsv": stored["colour_median_hsv"][f"lone_expert_{c} {c}"]}
        kx, ks = (row[n]["kid_against_training"]["kid_x1000"] for n in ("xs (lone_expert, re-run)", "s (lone_s100)"))
        row["s against xs"] = {"percent_change_point": round(100 * (ks - kx) / kx, 2),
                               "paired_bootstrap_extra": paired_change(f"lone_expert_{c}", f"lone_s100_{c}", f"lone_train_{c}")}
        print("change", c, row["s against xs"], flush=True)
        out["colours"][c] = row
    side_by_side(out_dir / "p1dh-side-by-side.png")
    out["sheet"] = str(out_dir / "p1dh-side-by-side.png")
    (out_dir / "p1dh.json").write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", out_dir / "p1dh.json", flush=True)


def redraw_check(stored, redrawn):
    seeds = [(k, s) for k in (1, 2, 3) for s in sorted(int(p.stem) for p in (Path(redrawn) / f"count-{k}").glob("*.png"))]
    diffs = []
    for k, s in seeds:
        x = np.asarray(Image.open(Path(stored) / f"count-{k}" / f"{s:06d}.png").convert("RGB")).astype(int)
        y = np.asarray(Image.open(Path(redrawn) / f"count-{k}" / f"{s:06d}.png").convert("RGB")).astype(int)
        diffs.append(np.abs(x - y))
    return {"pictures": len(seeds), "identical": int(sum((dd == 0).all() for dd in diffs)),
            "max_abs_grey_levels": int(max(dd.max() for dd in diffs)),
            "mean_abs_grey_levels": round(float(np.mean([dd.mean() for dd in diffs])), 4),
            "pixels_differing_share": round(float(np.mean([(dd.max(-1) > 0).mean() for dd in diffs])), 5)}


def cmd_extra(a, out_dir):
    for c in ("red", "blue"):
        register("lone_expert", c, FOLDERS["lone_expert"][c])
        register("lone_s050", c, out_dir / "ema050" / f"lone-{c}")
    out = {"item": "P1-dh extra: the bigger experts' EMA 0.050 weights at 2,000 kimg, and the redraw check (numbers only)",
           "rule": "see the module docstring of p1dh_measure.py", "nets": {k: {c: str(f) for c, f in v.items()} for k, v in NETS.items()},
           "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "colours": {}, "redraw_check": {}}
    for c in ("red", "blue"):
        row = {"s EMA 0.050 (lone_s050)": read_set(f"lone_s050_{c}", c)}
        row["paired_bootstrap_against_xs_extra"] = paired_change(f"lone_expert_{c}", f"lone_s050_{c}", f"lone_train_{c}")
        out["colours"][c] = row
        out["redraw_check"][f"s EMA 0.100 {c}: P1-bb's stored pictures against this card's redraw"] = \
            redraw_check(FOLDERS["lone_s100"][c], out_dir / "check-s100" / f"lone-{c}")
        out["redraw_check"][f"xs {c}: QI7's stored pictures against this card's redraw"] = \
            redraw_check(FOLDERS["lone_expert"][c], out_dir / "check-xs" / f"lone-{c}")
    (out_dir / "p1dh-extra.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["redraw_check"], indent=1), flush=True)
    print("wrote", out_dir / "p1dh-extra.json", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["main", "extra"])
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    out_dir = ROOT / a.run
    out_dir.mkdir(parents=True, exist_ok=True)
    {"main": cmd_main, "extra": cmd_extra}[a.what](a, out_dir)


if __name__ == "__main__":
    main()
