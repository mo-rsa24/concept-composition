#!/usr/bin/env python3
"""EXP-A-04 (Paper 1 investigation, master register draft, commit 85829943): pair alignment of real lone renders against the empty
render. Do red and blue objects' departures from the empty scene align when they touch (the exact product prefers merging) or oppose
(it avoids merging)? MATH-05: the exact product weights a red-blue pair by exp((r_i - e)' K^-1 (b_j - e)). CPU only.

Data (the experts' own training pictures, 64 by 64, on the -1 to 1 scale x / 127.5 - 1):
  red    loop-6/m10/data/r-full.zip, 15,000 pictures: index i is render set r(1 + i // 5000), render index i % 5000
  blue   loop-6/m10/data/b-full.zip, the same for b1 to b3
  empty  loop-6/m7/full/data/empty.zip, 5,000 pictures; e = their mean (the mean empty render)
  masks  loop-6/m7/s2/lone-masks/<set>/masks/<set>_<index>.npz, each object's visible share at 64 pixels, from a04_lone_masks.py's
         replay of each render with the joint mode's mask pass; an object pixel is one covered at least half (paper1_pack.MASK_COVER)

Pairs. 200,000 red-blue pairs, within one count (a red picture of k red objects with a blue picture of k blue objects, the count
both experts are told when composed): 66,667, 66,667 and 66,666 at k = 1, 2, 3, drawn without replacement from the 5,000 x 5,000
pairs of each count with numpy default_rng(20261203) (the row's seed). Count is the row's controlled variable, so every number is
given per count and pooled.

Geometry (the row's independent variable, by renderer masks): R, B the union of the red picture's and the blue picture's object
masks, laid on one frame. overlap: some pixel in both; touching: no overlap and some red pixel within 1 pixel (3 by 3) of some blue
pixel (paper1_pack.near); apart: neither. Each picture keeps its own camera jitter, so the frames agree only approximately.

Alignment (the dependent variables):
  raw       (r_i - e)' (b_j - e), summed over the 12,288 values
  weighted  (r_i - e)' (K + u I)^-1 (b_j - e): K the pixel covariance of the 5,000 empty pictures (the empty expert's own spread:
            lighting and camera), u = 0.002^2, the experts' noise floor (EDM2's last sampler level). Computed exactly through K's
            eigenvectors: (1 / u) (a'b - (V'a)'(V'b)) + sum_k (V'a)_k (V'b)_k / (lambda_k + u)
Statistics: per geometry, median and interquartile range, the median's 95% bootstrap interval over pairs (1,000 resamples,
default_rng(BOOT_SEED)).

Regimes, fixed here before any CLEVR read (the row's prediction terms made exact):
  aligned       median overlap > median touching > median apart, and median overlap - median apart above 2 x the apart pairs'
                interquartile range
  opposed       median at overlap below 0
  inconclusive  |median overlap - median apart| below 1 x the apart pairs' interquartile range (the row's inconclusive criterion)
  failure       the toy controls do not reproduce their known signs (then the computation is wrong and nothing on CLEVR is read)

Toy controls (the row's positive and negative controls, MATH-17): paper1_gap_toys.squares, 8 by 8, 2 by 2 squares, s = 0.05, colour
angle 60 degrees (aligned) and 120 degrees (opposed), every one of the 49 x 49 red-blue pairs, geometry from the squares' own masks by
the same rule, alignment by the same function. Known signs (TOY_BARS): at 60 degrees the median at overlap is above 0 and the medians at
touching and apart are 0; at 120 degrees the median at overlap is below 0 and touching and apart are 0.

Mask check (before alignment, MASK_BARS): every replay's scene file equals the saved one (check-*.jsonl); on 100 scenes per set drawn
with default_rng(20261203), for each object with at least one mask pixel, the share of its mask pixels whose colour matches its own in
the training picture (red: R - B > 0.1 on 0 to 1; blue: B - R > 0.1): the median share at least 0.9 and at least 95% of objects at
0.5 or more. The share of pixels outside every mask that carry the colour is reported beside it.

Subcommands: check, toy, run. Outputs /datasets/mmolefe/poe_repair_min/paper1/paper1-exp-a04-alignment/{mask-check,toy,alignment}.json.
"""
import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "method_search"))

L6 = Path("/datasets/mmolefe/poe_repair_min/loop-6")
ZIPS = {"red": L6 / "m10" / "data" / "r-full.zip", "blue": L6 / "m10" / "data" / "b-full.zip"}
EMPTY_ZIP = L6 / "m7" / "full" / "data" / "empty.zip"
RENDERS = L6 / "m7" / "s2" / "renders"
MASKS = L6 / "m7" / "s2" / "lone-masks"
OUT = Path("/datasets/mmolefe/poe_repair_min/paper1/paper1-exp-a04-alignment")
PAIR_SEED, BOOT_SEED, BOOT = 20261203, 20261204, 1000
PAIRS = {1: 66667, 2: 66667, 3: 66666}
PER_SET = 5000
U = 0.002 ** 2
COVER = 0.5
MASK_BARS = {"median_share_min": 0.9, "objects_at_half_share_min": 0.95}
TOY_BARS = {"zero_tolerance": 1e-12}
PREFIX = {"red": "r", "blue": "b"}


def zip_pictures(path):
    with zipfile.ZipFile(path) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".png"))
        return np.stack([np.asarray(Image.open(io.BytesIO(z.read(n))).convert("RGB")) for n in names])


def masks_of(colour):
    """(15,000, 64, 64) boolean unions in zip order; and per picture the list of object masks."""
    unions, objects = [], []
    for k in (1, 2, 3):
        s = f"{PREFIX[colour]}{k}"
        for i in range(PER_SET):
            m = np.load(MASKS / s / "masks" / f"{s}_{i:06d}.npz")["masks"].astype(np.float32) / 255.0 >= COVER
            unions.append(m.any(0))
            objects.append(m)
    return np.stack(unions), objects


def near_any(R, B):
    """paper1_pack.near over rows: some pixel of R within 1 pixel (3 by 3) of some pixel of B."""
    grown = np.zeros_like(R)
    P = np.pad(R, ((0, 0), (1, 1), (1, 1)))
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            grown |= P[:, dy:dy + 64, dx:dx + 64]
    return (grown & B).reshape(len(R), -1).any(1)


def geometry(R, B):
    ov = (R & B).reshape(len(R), -1).any(1)
    touch = ~ov & near_any(R, B)
    return np.where(ov, "overlap", np.where(touch, "touching", "apart"))


def summarise(values, geo, rng):
    out = {}
    for g in ("overlap", "touching", "apart"):
        v = values[geo == g]
        if len(v) == 0:
            out[g] = {"pairs": 0}
            continue
        boot = [np.median(rng.choice(v, len(v))) for _ in range(BOOT)]
        q1, q3 = np.percentile(v, [25, 75])
        out[g] = {"pairs": int(len(v)), "median": float(np.median(v)), "iqr": float(q3 - q1), "q1": float(q1), "q3": float(q3),
                  "median_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "mean": float(v.mean())}
    o, t, a = (out[g].get("median") for g in ("overlap", "touching", "apart"))
    if None not in (o, t, a):
        iqr = out["apart"]["iqr"]
        out["regime"] = {"overlap_gt_touching_gt_apart": bool(o > t > a),
                         "gap_overlap_minus_apart": o - a, "gap_in_apart_iqrs": (o - a) / iqr if iqr > 0 else None,
                         "aligned": bool(o > t > a and (o - a) > 2 * iqr), "opposed": bool(o < 0),
                         "inconclusive": bool(abs(o - a) < iqr)}
    return out


def cmd_check(args):
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {"bars": MASK_BARS, "sets": {}}
    rng = np.random.default_rng(PAIR_SEED)
    shares, outside = [], []
    for colour in ("red", "blue"):
        pics = zip_pictures(ZIPS[colour]).astype(np.float32) / 255.0
        for k in (1, 2, 3):
            s = f"{PREFIX[colour]}{k}"
            rows = [json.loads(l) for f in sorted((MASKS / s).glob("check-*.jsonl")) for l in f.read_text().splitlines()]
            seen = {r["stem"]: r for r in rows}
            same = sum(1 for i in range(PER_SET) if seen.get(f"{s}_{i:06d}", {}).get("same_scene"))
            missing = sum(1 for i in range(PER_SET) if not (MASKS / s / "masks" / f"{s}_{i:06d}.npz").exists())
            set_shares, hidden = [], 0
            for i in sorted(rng.choice(PER_SET, 100, replace=False)):
                p = pics[(k - 1) * PER_SET + i]
                d = p[..., 0] - p[..., 2] if colour == "red" else p[..., 2] - p[..., 0]
                m = np.load(MASKS / s / "masks" / f"{s}_{i:06d}.npz")["masks"].astype(np.float32) / 255.0 >= COVER
                for mm in m:
                    if not mm.any():
                        hidden += 1
                        continue
                    set_shares.append(float((d[mm] > 0.1).mean()))
                outside.append(float((d[~m.any(0)] > 0.1).mean()))
            shares += set_shares
            rep["sets"][s] = {"replays_equal_saved_scene": same, "masks_missing": missing, "sampled_objects": len(set_shares),
                              "objects_with_empty_mask": hidden, "median_share": float(np.median(set_shares)),
                              "objects_at_half_share": float(np.mean(np.array(set_shares) >= 0.5))}
            # the zip picture is the render squashed (spot check of the index mapping)
            from clevr_data import to_64  # noqa: E402
            for i in (0, 2500, 4999):
                a = np.uint8(np.rint(to_64(RENDERS / s / "images" / f"{s}_{i:06d}.png") * 255))
                rep["sets"][s].setdefault("zip_equals_render_squash", []).append(
                    bool((a == np.uint8(np.rint(pics[(k - 1) * PER_SET + i] * 255))).all()))
    rep["median_share"] = float(np.median(shares))
    rep["objects_at_half_share"] = float(np.mean(np.array(shares) >= 0.5))
    rep["outside_mask_colour_share_median"] = float(np.median(outside))
    rep["all_replays_equal"] = all(v["replays_equal_saved_scene"] == PER_SET for v in rep["sets"].values())
    rep["passes"] = bool(rep["all_replays_equal"] and rep["median_share"] >= MASK_BARS["median_share_min"]
                         and rep["objects_at_half_share"] >= MASK_BARS["objects_at_half_share_min"])
    (OUT / "mask-check.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({x: v for x, v in rep.items() if x != "sets"}), flush=True)


def cmd_toy(args):
    import paper1_gap_toys as gt
    OUT.mkdir(parents=True, exist_ok=True)
    H, size = 8, 2
    pos = [(y, x) for y in range(H - size + 1) for x in range(H - size + 1)]
    masks = np.zeros((len(pos), H, H), bool)
    for n, (y, x) in enumerate(pos):
        masks[n, y:y + size, x:x + size] = True
    rng = np.random.default_rng(BOOT_SEED)
    out = {"bars": TOY_BARS, "toys": {}}
    for theta in (60, 120):
        toy, _ = gt.squares(theta=theta, s=0.05)
        if not np.allclose(toy.Q, np.eye(len(toy.Q))):
            raise SystemExit("the toy's eigenbasis is not the pixel basis")
        I, J = np.meshgrid(np.arange(len(pos)), np.arange(len(pos)), indexing="ij")
        I, J = I.ravel(), J.ravel()
        raw = np.einsum("nd,nd->n", toy.dR[I], toy.dB[J])
        R = np.pad(masks[I], ((0, 0), (0, 64 - H), (0, 64 - H)))
        B = np.pad(masks[J], ((0, 0), (0, 64 - H), (0, 64 - H)))
        geo = geometry(R, B)
        s = summarise(raw, geo, rng)
        med = {g: s[g].get("median") for g in ("overlap", "touching", "apart")}
        z = TOY_BARS["zero_tolerance"]
        ok = (med["overlap"] > 0 if theta == 60 else med["overlap"] < 0) and abs(med["touching"]) < z and abs(med["apart"]) < z
        out["toys"][f"{theta} degrees"] = {"summary": s, "weighted_is_raw_over": 0.05 ** 2 + U, "reproduces_known_sign": bool(ok)}
        print(theta, med, ok, flush=True)
    out["both_pass"] = all(v["reproduces_known_sign"] for v in out["toys"].values())
    (OUT / "toy.json").write_text(json.dumps(out, indent=1) + "\n")


def cmd_run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    empty = zip_pictures(EMPTY_ZIP).astype(np.float64) / 127.5 - 1
    e = empty.reshape(len(empty), -1).mean(0)
    Z = empty.reshape(len(empty), -1) - e
    G = Z @ Z.T / (len(Z) - 1)                                   # Gram matrix; K = Z'Z / (n - 1) shares its nonzero eigenvalues
    lam, W = np.linalg.eigh(G)
    keep = lam > lam.max() * 1e-12
    lam, W = lam[keep], W[:, keep]
    V = (Z.T @ W) / np.sqrt(lam * (len(Z) - 1))                  # K's eigenvectors, (12,288, r), orthonormal
    vec, cvec, unions = {}, {}, {}
    for colour in ("red", "blue"):
        x = zip_pictures(ZIPS[colour]).astype(np.float32).reshape(3 * PER_SET, -1) / 127.5 - 1 - e.astype(np.float32)
        vec[colour] = x
        cvec[colour] = (x.astype(np.float64) @ V).astype(np.float64)
        unions[colour], _ = masks_of(colour)
    rng = np.random.default_rng(PAIR_SEED)
    brng = np.random.default_rng(BOOT_SEED)
    out = {"experiment": "EXP-A-04", "pairs": sum(PAIRS.values()), "u": U, "empty_covariance_rank": int(V.shape[1]),
           "empty_pictures": len(empty), "per_count": {}, "pooled": {}}
    allraw, allw, allgeo = [], [], []
    for k, n in PAIRS.items():
        flat = rng.choice(PER_SET * PER_SET, n, replace=False)
        I, J = (k - 1) * PER_SET + flat // PER_SET, (k - 1) * PER_SET + flat % PER_SET
        raw, wtd = np.empty(n), np.empty(n)
        for a in range(0, n, 5000):
            i, j = I[a:a + 5000], J[a:a + 5000]
            ab = np.einsum("nd,nd->n", vec["red"][i].astype(np.float64), vec["blue"][j].astype(np.float64))
            cc = cvec["red"][i] * cvec["blue"][j]
            raw[a:a + 5000] = ab
            wtd[a:a + 5000] = (ab - cc.sum(1)) / U + (cc / (lam + U)).sum(1)
        geo = geometry(unions["red"][I], unions["blue"][J])
        out["per_count"][str(k)] = {"pairs": n, "raw": summarise(raw, geo, brng), "weighted": summarise(wtd, geo, brng)}
        allraw.append(raw), allw.append(wtd), allgeo.append(geo)
        print(k, {g: int((geo == g).sum()) for g in ("overlap", "touching", "apart")},
              {g: out["per_count"][str(k)]["raw"][g].get("median") for g in ("overlap", "touching", "apart")}, flush=True)
    geo = np.concatenate(allgeo)
    out["pooled"] = {"raw": summarise(np.concatenate(allraw), geo, brng), "weighted": summarise(np.concatenate(allw), geo, brng)}
    out["toy_controls"] = json.loads((OUT / "toy.json").read_text())["both_pass"] if (OUT / "toy.json").exists() else None
    out["mask_check"] = json.loads((OUT / "mask-check.json").read_text())["passes"] if (OUT / "mask-check.json").exists() else None
    out["row_thresholds"] = {"success": "sign and ordering as either regime with toy controls reproducing their known signs",
                             "failure": "toy controls do not reproduce: the computation is wrong",
                             "inconclusive": "overlap and apart medians within one interquartile range"}
    (OUT / "alignment.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"pooled_raw": out["pooled"]["raw"].get("regime"), "pooled_weighted": out["pooled"]["weighted"].get("regime")},
                     indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("stage", choices=["check", "toy", "run"])
    ap.add_argument("--run", default=OUT.name)
    a = ap.parse_args(argv)
    {"check": cmd_check, "toy": cmd_toy, "run": cmd_run}[a.stage](a)


if __name__ == "__main__":
    main()
