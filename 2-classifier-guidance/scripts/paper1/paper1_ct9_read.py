#!/usr/bin/env python3
"""Paper 1, CT9 screens (P1-ci, P1-cj; supervisor page, 2026-12-04 04:21 UTC, the QI7 entry): the quality reads on the 384 tuning
touching cases (split.json tuning set, first 128 per count in seed order, the screens' --limit 128) for any list of picture folders,
by qi_measure.py's rules (investigation/qi_measure.py, QI2, QI4, QI5, QI6; its functions are imported, not changed). The counts
and contact come from paper1_improved_sampler.py read-learned's count-read.json (the learned counter and the pixel contact rule),
copied in per set. Numbers only; no bar is judged here.

Real reference: the 728 held-out joint renders (qi_measure's "real", the centre run's validation names). The tuning cases are 128
per count; the real renders hold 76, 269 and 383 at counts 1, 2 and 3. As qi_measure does against the evaluation's mix, each real
picture is weighted by (tuning share of its count) / (real share of its count), here (1/3) / (real share), wherever a set is
compared with the real renders as a distribution (QI4, QI5).

QI2  faint patches (qi_measure.faint_patches, unchanged): rate = share of pictures with at least one; 95 percent interval
     (exp_f_common.binom_ci); the post-hoc split of the 626 read (a patch farther than 2 pixels from any solid pixel is a floating
     ghost) as floating_rate.
QI4  hue, saturation, value of each colour's solid pixels (red hue shifted by 0.5), Wasserstein-1 per channel against the real
     renders (real weighted), and each colour's median; w1_mean is the mean of the six distances, a summary beside them.
QI5  KID x 1000, DINOv2 ViT-B/14 with registers class token (qi_measure.dino and its preprocessing), cubic polynomial kernel,
     real weighted, 2,000 bootstrap replicates (seed qi_measure.SEED), percentile 95 percent interval; unweighted beside it.
QI6  qi_measure's group-norm SmallCNN and train_cnn (Adam 1e-3, 40 epochs, batch 64, flips), real (0) against the set (1), per count
     min(real at k, 128) of each class (76, 128, 128: 332 per class), the real pictures and the generated case indices drawn once
     with qi_measure.SEED and shared by every set, 5 folds stratified by class and count, seeds SEED + fold; balanced accuracy over
     the pooled held-out predictions, and per fold.

Usage (through paper1_gpu.sbatch on batch; launch_p1ci_p1cj.sh holds the real lines):
  python paper1_ct9_read.py quality --run paper1-p1ci-read/quality --learned-read <count-read.json> \
      --sets "P1-cb control=<folder>;P1-ci w 0.01=<folder>;..." --reference "P1-cb control"
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage, stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "investigation"))
import paper1_sample as ps  # noqa: E402
import paper1_count_read as pcr  # noqa: E402
import exp_f_common as fc  # noqa: E402
import qi_measure as qm  # noqa: E402

ROOT = ps.PAPER1_ROOT
PER_COUNT = 128


def tuning_cases(split):
    s = json.loads(Path(split).read_text())["tuning"]
    return [(k, v) for k in (1, 2, 3) for v in sorted(s[f"count-{k}"]["touching"])[:PER_COUNT]]


def load_set(folder, cases):
    return pcr.load_paths([Path(folder) / f"count-{k}" / f"{s:06d}.png" for k, s in cases])


def real_weights(case_counts):
    rk = qm.counts_of("real")
    return np.array([(case_counts == k).mean() / (rk == k).mean() for k in rk])


def qi2(imgs):
    emp = qm.empty()
    pats = [qm.faint_patches(im, emp) for im in imgs]
    has = np.array([len(p) > 0 for p in pats])
    floating = 0
    for im, p in zip(imgs, pats):
        if not p:
            continue
        red_s, blue_s = (m[0].numpy() for m in ps.colour_masks(im[None], emp))
        near = ndimage.binary_dilation(red_s | blue_s, qm.EIGHT, iterations=2)
        floating += any(not (comp & near).any() for _, comp in p)
    return {"pictures": len(pats), "with_patch": int(has.sum()), "rate": round(float(has.mean()), 4),
            "rate_ci": fc.binom_ci(int(has.sum()), len(pats)), "floating_pictures": int(floating),
            "floating_rate": round(floating / len(pats), 4), "patches": int(sum(len(p) for p in pats))}


def hsv(imgs, weights):
    from matplotlib.colors import rgb_to_hsv
    red, blue = (m.numpy() for m in ps.colour_masks(imgs, qm.empty()))
    out = {}
    for colour, mask in (("red", red), ("blue", blue)):
        idx = np.nonzero(mask)
        h = rgb_to_hsv(imgs.numpy()[idx])
        if colour == "red":
            h[:, 0] = (h[:, 0] + 0.5) % 1.0
        out[colour] = (h, weights[idx[0]])
    return out


def qi4(imgs, real):
    v, dists = {}, []
    for colour in ("red", "blue"):
        h, w = imgs[colour]
        rh, rw = real[colour]
        v[f"{colour}_pixels"] = len(h)
        v[f"{colour}_median_hsv"] = [round(float(x), 4) for x in np.median(h, 0)] if len(h) else None
        for ci, ch in enumerate("hsv"):
            d = float(stats.wasserstein_distance(h[:, ci], rh[:, ci], w, rw)) if len(h) else None
            v[f"w1_{colour}_{ch}"] = round(d, 5) if d is not None else None
            dists.append(d)
    v["w1_mean"] = round(float(np.mean(dists)), 5) if all(d is not None for d in dists) else None
    return v


@torch.no_grad()
def dino_features(imgs):
    m = qm.dino()
    mean = torch.tensor([0.485, 0.456, 0.406], device=ps.DEV).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=ps.DEV).view(1, 3, 1, 1)
    x = imgs.permute(0, 3, 1, 2)
    fs = []
    for i in range(0, len(x), 128):
        b = F.interpolate(x[i:i + 128].to(ps.DEV), size=224, mode="bicubic", align_corners=False).clamp(0, 1)
        fs.append(m((b - mean) / std).float().cpu())
    return torch.cat(fs).double()


def qi5(fx, fr, w, boot=2000):
    fx, fr = fx.to(ps.DEV), fr.to(ps.DEV)
    d = fr.shape[1]
    kern = lambda a, b: (a @ b.T / d + 1) ** 3
    Kxx, Kyy, Kxy = kern(fx, fx), kern(fr, fr), kern(fx, fr)
    nx, ny = len(fx), len(fr)
    ax, ay = torch.arange(nx, device=ps.DEV), torch.arange(ny, device=ps.DEV)
    kid_w, kid_u = qm.kid_from(Kxx, Kyy, Kxy, ax, ay, w), qm.kid_from(Kxx, Kyy, Kxy, ax, ay)
    g = torch.Generator(device=ps.DEV).manual_seed(qm.SEED)
    p = w / w.sum()
    bw, bu = [], []
    for _ in range(boot):
        ix = torch.randint(0, nx, (nx,), generator=g, device=ps.DEV)
        iyw = torch.multinomial(p, ny, replacement=True, generator=g)
        iyu = torch.randint(0, ny, (ny,), generator=g, device=ps.DEV)
        bw.append(qm.kid_from(Kxx, Kyy, Kxy, ix, iyw))
        bu.append(qm.kid_from(Kxx, Kyy, Kxy, ix, iyu))
    return {"kid_x1000": round(kid_w * 1000, 4), "ci95_x1000": [round(float(np.percentile(bw, q)) * 1000, 4) for q in (2.5, 97.5)],
            "kid_unweighted_x1000": round(kid_u * 1000, 4),
            "ci95_unweighted_x1000": [round(float(np.percentile(bu, q)) * 1000, 4) for q in (2.5, 97.5)]}


def qi6_design(case_counts):
    rng = np.random.default_rng(qm.SEED)
    rk = qm.counts_of("real")
    real_idx, gen_idx = [], []
    for k in (1, 2, 3):
        n = min((rk == k).sum(), (case_counts == k).sum())
        real_idx += sorted(rng.choice(np.nonzero(rk == k)[0], n, replace=False).tolist())
        gen_idx += sorted(rng.choice(np.nonzero(case_counts == k)[0], n, replace=False).tolist())
    real_idx, gen_idx = np.array(real_idx), np.array(gen_idx)
    fold_r, fold_g = np.zeros(len(real_idx), int), np.zeros(len(gen_idx), int)
    for k in (1, 2, 3):
        for idx, fold, kk in ((real_idx, fold_r, rk), (gen_idx, fold_g, case_counts)):
            sel = np.nonzero(kk[idx] == k)[0]
            fold[rng.permutation(sel)] = np.arange(len(sel)) % 5
    return real_idx, gen_idx, fold_r, fold_g


def qi6(real_x, gen_x, fold_r, fold_g):
    x = torch.cat([real_x, gen_x])
    y = torch.cat([torch.zeros(len(real_x)), torch.ones(len(gen_x))])
    fold = np.concatenate([fold_r, fold_g])
    prob = np.zeros(len(x))
    for f in range(5):
        tr, te = np.nonzero(fold != f)[0], np.nonzero(fold == f)[0]
        net = qm.train_cnn(x[tr].clone(), y[tr], qm.SEED + f)
        with torch.no_grad():
            prob[te] = torch.sigmoid(torch.cat([net(x[te][i:i + 256].to(ps.DEV)) for i in range(0, len(te), 256)])).cpu().numpy()
    pred, yy = prob > 0.5, y.numpy().astype(bool)
    tpr, tnr = pred[yy].mean(), (~pred[~yy]).mean()
    per_fold = [round(float(0.5 * (pred[(fold == f) & yy].mean() + (~pred[(fold == f) & ~yy]).mean())), 4) for f in range(5)]
    return {"balanced_accuracy": round(float(0.5 * (tpr + tnr)), 4), "per_fold": per_fold, "true_generated_rate": round(float(tpr), 4),
            "true_real_rate": round(float(tnr), 4), "per_class": int(len(real_x)),
            "mean_p_generated_on_generated": round(float(prob[yy].mean()), 4)}


def cmd_quality(args):
    folder = ps.run_dir(args)
    cases = tuning_cases(args.split)
    case_counts = np.array([k for k, _ in cases])
    sets = [s.split("=", 1) for s in args.sets.split(";")]
    learned = json.loads(Path(args.learned_read).read_text()) if args.learned_read else {}
    real = qm.pictures("real")
    rw = real_weights(case_counts)
    real_hsv = hsv(real, rw)
    fr = dino_features(real)
    w_t = torch.tensor(rw, dtype=torch.float64, device=ps.DEV)
    real_idx, gen_idx, fold_r, fold_g = qi6_design(case_counts)
    real_x6 = real.permute(0, 3, 1, 2)[real_idx]
    out = {"cases": "split tuning set, touching, first 128 per count (384)", "real": "the 728 held-out joint renders, weighted to "
           "the tuning count mix (1/3 each) for QI4 and QI5", "real_weights_by_count": {k: round(float(rw[qm.counts_of('real') == k][0]), 4)
                                                                                         for k in (1, 2, 3)},
           "qi6_per_class": int(len(real_idx)), "learned_read": args.learned_read, "sets": {}}
    for name, path in sets:
        imgs = load_set(path, cases)
        v = {"pictures": str(path)}
        if path in learned:
            v["learned_read"] = learned[path]["pooled"]
        v["qi2"] = qi2(imgs)
        v["qi4"] = qi4(hsv(imgs, np.ones(len(imgs))), real_hsv)
        v["qi5"] = qi5(dino_features(imgs), fr, w_t)
        v["qi6"] = qi6(real_x6, imgs.permute(0, 3, 1, 2)[gen_idx], fold_r, fold_g)
        out["sets"][name] = v
        print(json.dumps({name: {"learned": v.get("learned_read"), "qi2": v["qi2"]["rate"], "qi2_floating": v["qi2"]["floating_rate"],
                                 "qi4_w1_mean": v["qi4"]["w1_mean"], "kid": v["qi5"]["kid_x1000"], "kid_ci": v["qi5"]["ci95_x1000"],
                                 "qi6": v["qi6"]["balanced_accuracy"]}}), flush=True)
    ref = out["sets"].get(args.reference)
    lines = ["| set | counts right | contact | mostly purple | QI2 ghost rate | QI2 floating | QI4 W1 mean | KID x1000 [95%] | QI6 accuracy |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, v in out["sets"].items():
        lr = v.get("learned_read", {})
        q5 = v["qi5"]
        lines.append(f"| {name} | {lr.get('counts_right')} | {lr.get('contact')} | {lr.get('mostly_purple')} | {v['qi2']['rate']} | "
                     f"{v['qi2']['floating_rate']} | {v['qi4']['w1_mean']} | {q5['kid_x1000']} [{q5['ci95_x1000'][0]}, "
                     f"{q5['ci95_x1000'][1]}] | {v['qi6']['balanced_accuracy']} |")
        if ref is not None and name != args.reference:
            rl = ref.get("learned_read", {})
            v["against_reference"] = {
                "reference": args.reference,
                "counts_right_minus": (lr.get("counts_right") - rl["counts_right"]) if lr and rl else None,
                "contact_minus": (lr.get("contact") - rl["contact"]) if lr and rl else None,
                "qi2_rate_minus": round(v["qi2"]["rate"] - ref["qi2"]["rate"], 4),
                "qi4_w1_mean_minus": round(v["qi4"]["w1_mean"] - ref["qi4"]["w1_mean"], 5),
                "kid_relative_change": round(q5["kid_x1000"] / ref["qi5"]["kid_x1000"] - 1, 4) if ref["qi5"]["kid_x1000"] else None,
                "kid_intervals_overlap": not (q5["ci95_x1000"][1] < ref["qi5"]["ci95_x1000"][0]
                                              or q5["ci95_x1000"][0] > ref["qi5"]["ci95_x1000"][1]),
                "qi6_minus": round(v["qi6"]["balanced_accuracy"] - ref["qi6"]["balanced_accuracy"], 4)}
    out["table"] = lines
    (folder / "quality.json").write_text(json.dumps(out, indent=1) + "\n")
    (folder / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("quality")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--sets", required=True, help="name=folder;name=folder (folders hold count-<k>/<seed:06d>.png)")
    p.add_argument("--learned-read", help="read-learned's count-read.json holding the same folders")
    p.add_argument("--reference", help="the set the others are compared with")
    p.add_argument("--split", default=str(ROOT / "paper1-first-lone-red" / "split.json"))
    args = ap.parse_args(argv)
    cmd_quality(args)


if __name__ == "__main__":
    main()
