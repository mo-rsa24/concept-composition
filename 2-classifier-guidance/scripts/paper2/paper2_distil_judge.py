"""Paper 2 distilled judge, stage 1: frozen features, small heads, a pair-grouped learning curve.

Two subcommands.

  features  (GPU, about 10 minutes for the whole pool)
      For every page of the broadened distillation pool (key.json, 2,020 pictures) embeds the whole picture
      and each of the counter's numbered body boxes (8% padding) with CLIP ViT-L/14 and DINOv2-large
      base, and embeds each asked subject name ("a photo of a {name}", colour included when asked) with
      CLIP's text tower. Writes features.pt under --out.

  curve     (CPU)
      Reads features.pt and the reviewers' calls (stage1-calls.csv), and for each judge runs 5-fold
      cross-validation grouped by asked pair (no pair in both train and test) on random subsets of
      75, 150, 225 and 300 labelled pages (10 subsets each; the full 300 is one subset with 10 fold
      shuffles). Reports two-clear disagreement (the decision the dial training uses: page kind
      "two clear" against everything else) and seven-kind agreement, then fits a power law
      (disagreement against labels, log-log line) to extrapolate where 1 in 10 would be reached,
      with a bootstrap interval. Writes report.json under --out.

Judges:
  body      per-body logistic head (A, B, MIXED, OTHER) on crop features crossed with the two asked
            names, trained with the A/B swap; page kind derived from the predicted boxed calls by
            rules v4's numbered order. Cannot see unboxed bodies or borrowed-part flags.
  page      direct two-clear logistic head on a low-dimensional page summary: whole-picture CLIP similarity
            to each name, box count, boxes nearer A or B, and the four largest boxes (similarity to A and B, area).
  stacked   page head that also takes the body head's (inner, out-of-fold) per-body probabilities,
            sorted, as features.
The bar (fixed elsewhere, not here): at most 1 in 10 two-clear disagreement on held-out pictures.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

POOL = Path("/datasets/mmolefe/poe_repair_min/paper2/paper2-distil-pool-broad")
KEY = POOL / "blind/key/key.json"
CLIP_NAME = "openai/clip-vit-large-patch14"
DINO_NAME = "facebook/dinov2-large"
CALLS = ("A", "B", "MIXED", "OTHER")
KINDS = ("two clear", "borrowed part", "hybrid", "two of one kind", "wrong species", "extra subject", "other")
BAR = 0.10
MAX_BOXES = 4


def derive(calls: list[str]) -> str:
    """Rules v4 numbered order on body calls, with no borrowed-part flags."""
    a, b, m, o, n = (calls.count("A"), calls.count("B"), calls.count("MIXED"), calls.count("OTHER"), len(calls))
    if n >= 3 and a >= 1 and b >= 1:
        return "extra subject"
    if o > 0:
        return "wrong species"
    if n == 2 and a == 1 and b == 1:
        return "two clear"
    if m > 0 and (a == 0 or b == 0):
        return "hybrid"
    if n >= 2 and (a == n or b == n):
        return "two of one kind"
    return "other"


# ----------------------------------------------------------------------------------------------- features
def cmd_features(a) -> int:
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    key = json.load(open(KEY))["pictures"]
    names = sorted(key)
    clip = CLIPModel.from_pretrained(CLIP_NAME, torch_dtype=torch.float16).to(dev).eval()
    cproc = CLIPProcessor.from_pretrained(CLIP_NAME)
    dino = AutoModel.from_pretrained(DINO_NAME, torch_dtype=torch.float16).to(dev).eval()
    dproc = AutoImageProcessor.from_pretrained(DINO_NAME)

    @torch.no_grad()
    def embed(images):
        ci = cproc(images=images, return_tensors="pt")["pixel_values"].to(dev, torch.float16)
        ce = clip.get_image_features(pixel_values=ci).float()
        ce = ce / ce.norm(dim=-1, keepdim=True)
        di = dproc(images=images, return_tensors="pt")["pixel_values"].to(dev, torch.float16)
        de = dino(pixel_values=di).pooler_output.float()
        de = de / de.norm(dim=-1, keepdim=True)
        return ce.cpu(), de.cpu()

    text_cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def text(name: str):
        if name not in text_cache:
            art = "an" if name[0].lower() in "aeiou" else "a"
            inp = cproc(text=[f"a photo of {art} {name}", f"{art} {name}"], return_tensors="pt", padding=True).to(dev)
            e = clip.get_text_features(**inp).float()
            e = (e / e.norm(dim=-1, keepdim=True)).mean(0)
            text_cache[name] = (e / e.norm()).cpu()
        return text_cache[name]

    out = {"names": names, "clip_full": [], "dino_full": [], "ta": [], "tb": [], "boxes": [], "areas": [],
           "clip_box": [], "dino_box": [], "pair": [], "pair_kind": [], "size": []}
    t0 = time.time()
    for i, n in enumerate(names):
        info = key[n]
        img = Image.open(info["picture_path"]).convert("RGB")
        W, H = img.size
        boxes = [info["boxes"][k] for k in sorted(info["boxes"], key=int)]
        crops = []
        for x0, y0, x1, y1 in boxes:
            px, py = 0.08 * (x1 - x0), 0.08 * (y1 - y0)
            crops.append(img.crop((max(0, x0 - px), max(0, y0 - py), min(W, x1 + px), min(H, y1 + py))))
        ce, de = embed([img] + crops)
        out["clip_full"].append(ce[0]); out["dino_full"].append(de[0])
        out["clip_box"].append(ce[1:]); out["dino_box"].append(de[1:])
        out["boxes"].append(boxes); out["areas"].append([(b[2] - b[0]) * (b[3] - b[1]) / (W * H) for b in boxes])
        out["ta"].append(text(info["a"])); out["tb"].append(text(info["b"]))
        out["pair"].append(info["pair"]); out["pair_kind"].append(info["pair_kind"]); out["size"].append((W, H))
        if i % 200 == 0:
            print(f"[{time.time() - t0:6.0f}s] {i}/{len(names)} {n} {W}x{H} boxes={len(boxes)}", flush=True)
    out["clip_full"] = torch.stack(out["clip_full"]); out["dino_full"] = torch.stack(out["dino_full"])
    out["ta"] = torch.stack(out["ta"]); out["tb"] = torch.stack(out["tb"])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    torch.save(out, Path(a.out) / "features.pt")
    print(f"wrote {Path(a.out) / 'features.pt'} pages={len(names)} in {time.time() - t0:.0f}s")
    return 0


# ----------------------------------------------------------------------------------------------- curve
def load_labels(path: str) -> list[dict]:
    rows = []
    for r in csv.DictReader(open(path)):
        toks = r["bodies"].split()
        boxed = {}
        for t in toks:
            k, c = t.split(":")
            if k != "unboxed":
                boxed[int(k)] = c
        rows.append({"name": r["name"], "kind": r["kind"].strip(), "boxed": boxed,
                     "unboxed": sum(t.startswith("unboxed") for t in toks)})
    return rows


class Data:
    def __init__(self, feat_path: str, rows: list[dict]):
        import torch
        f = torch.load(feat_path)
        idx = {n: i for i, n in enumerate(f["names"])}
        self.rows = rows
        self.ix = [idx[r["name"]] for r in rows]
        self.f = f
        self.pairs = np.array([f["pair"][i] for i in self.ix])
        self.y2 = np.array([r["kind"] == "two clear" for r in rows], dtype=int)
        self.kind = [r["kind"] for r in rows]

    def body_feats(self, page: int, swap: bool = False):
        """Per-box features for one labelled page (row index). Rows: boxes."""
        i = self.ix[page]
        f = self.f
        ta, tb = (f["tb"][i], f["ta"][i]) if swap else (f["ta"][i], f["tb"][i])
        cb, db = f["clip_box"][i].numpy(), f["dino_box"][i].numpy()
        if len(cb) == 0:
            return np.zeros((0, 1))
        ta, tb = ta.numpy(), tb.numpy()
        sa, sb = cb @ ta, cb @ tb
        area = np.array(f["areas"][i])[:, None]
        n = np.full((len(cb), 1), len(cb))
        return np.hstack([cb * ta, cb * tb, db, sa[:, None], sb[:, None], (sa - sb)[:, None], area, n])

    def body_set(self, pages, swap_aug: bool):
        X, y = [], []
        for p in pages:
            calls = self.rows[p]["boxed"]
            F = self.body_feats(p)
            for j in range(len(F)):
                c = calls.get(j + 1)
                if c is None:
                    continue
                X.append(F[j]); y.append(CALLS.index(c))
            if swap_aug:
                F = self.body_feats(p, swap=True)
                sw = {"A": "B", "B": "A"}
                for j in range(len(F)):
                    c = calls.get(j + 1)
                    if c is None:
                        continue
                    X.append(F[j]); y.append(CALLS.index(sw.get(c, c)))
        return np.array(X), np.array(y)

    def page_feats(self, page: int, body_probs=None):
        i = self.ix[page]
        f = self.f
        ta, tb = f["ta"][i].numpy(), f["tb"][i].numpy()
        cf, df = f["clip_full"][i].numpy(), f["dino_full"][i].numpy()
        cb = f["clip_box"][i].numpy()
        sa, sb = (cb @ ta, cb @ tb) if len(cb) else (np.zeros(0), np.zeros(0))
        areas = np.array(f["areas"][i])
        summ = np.zeros(4 * MAX_BOXES)
        order = np.argsort(-areas)[:MAX_BOXES] if len(areas) else []
        for k, j in enumerate(order):
            summ[4 * k: 4 * k + 4] = [1.0, sa[j], sb[j], areas[j]]
        # Only the low-dimensional summary: on one pair-grouped 5-fold split of the 300 stage-1 labels, adding the
        # whole-picture CLIP or DINOv2 vectors raised two-clear disagreement from 0.32 to 0.34-0.48 (too few labels).
        parts = [[cf @ ta, cf @ tb, len(cb), (sa > sb).sum(), (sb > sa).sum()], summ]
        if body_probs is not None:
            parts.append(body_probs)
        return np.concatenate([np.atleast_1d(np.asarray(p, dtype=float)) for p in parts])


def fit_lr(X, y, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
    m.fit(X, y)
    return m


def body_probs_summary(probs_per_box: np.ndarray) -> np.ndarray:
    """Order-free summary of per-box call probabilities: per call, the top two box probabilities and the sum."""
    out = []
    P = probs_per_box if len(probs_per_box) else np.zeros((0, 4))
    full = np.zeros((P.shape[0], 4))
    full[:, :P.shape[1]] = P
    for c in range(4):
        col = np.sort(full[:, c])[::-1]
        out += [col[0] if len(col) > 0 else 0, col[1] if len(col) > 1 else 0, col.sum()]
    return np.array(out)


def run_fold(D: Data, train: np.ndarray, test: np.ndarray, C_body: float, C_page: float, rng) -> dict:
    from sklearn.model_selection import GroupKFold
    res = {}
    # body judge
    Xb, yb = D.body_set(train, swap_aug=True)
    present = sorted(set(yb))
    bm = fit_lr(Xb, yb, C_body)

    def predict_probs(model, p):
        F = D.body_feats(p)
        if len(F) == 0:
            return np.zeros((0, 4))
        P = np.zeros((len(F), 4))
        P[:, present] = model.predict_proba(F)
        return P

    pred_kind = []
    for p in test:
        P = predict_probs(bm, p)
        pred_kind.append(derive([CALLS[k] for k in P.argmax(1)]))
    truth = [D.kind[p] for p in test]
    res["body"] = (np.array([k == "two clear" for k in pred_kind], dtype=int), pred_kind)
    # body-call accuracy on test boxes
    Xt, yt = D.body_set(test, swap_aug=False)
    res["body_call_acc"] = float((bm.predict(Xt) == yt).mean()) if len(yt) else float("nan")

    # page judge
    Xp = np.array([D.page_feats(p) for p in train]); yp = D.y2[train]
    pm = fit_lr(Xp, yp, C_page)
    Xpt = np.array([D.page_feats(p) for p in test])
    res["page"] = (pm.predict(Xpt), None)

    # stacked: inner out-of-fold body probabilities for the training pages
    inner = GroupKFold(n_splits=min(4, len(set(D.pairs[train]))))
    oof = {}
    for itr, ite in inner.split(train, groups=D.pairs[train]):
        Xi, yi = D.body_set(train[itr], swap_aug=True)
        pres_i = sorted(set(yi))
        mi = fit_lr(Xi, yi, C_body)
        for p in train[ite]:
            F = D.body_feats(p)
            P = np.zeros((len(F), 4))
            if len(F):
                P[:, pres_i] = mi.predict_proba(F)
            oof[p] = body_probs_summary(P)
    Xs = np.array([D.page_feats(p, oof[p]) for p in train])
    sm = fit_lr(Xs, yp, C_page)
    Xst = np.array([D.page_feats(p, body_probs_summary(predict_probs(bm, p))) for p in test])
    res["stacked"] = (sm.predict(Xst), None)
    res["truth2"] = D.y2[test]
    res["truth_kind"] = truth
    return res


_D = None
_C = None


def _one_subset(task):
    """One random subset of labelled pages: 5 pair-grouped folds, summed over folds."""
    from sklearn.model_selection import GroupKFold
    size, sub, g = task
    D, (cb, cp) = _D, _C
    judges = ("body", "page", "stacked")
    dis = {j: 0 for j in judges}
    agree7, cacc = 0, []
    for tr, te in GroupKFold(n_splits=5).split(sub, groups=g):
        r = run_fold(D, sub[tr], sub[te], cb, cp, None)
        for j in judges:
            dis[j] += int(np.sum(r[j][0] != r["truth2"]))
        agree7 += sum(p == t for p, t in zip(r["body"][1], r["truth_kind"]))
        cacc.append(r["body_call_acc"])
    return {"dis": {j: dis[j] / size for j in judges}, "seven": agree7 / size, "cacc": cacc}


def cmd_curve(a) -> int:
    from sklearn.model_selection import GroupKFold
    rows = load_labels(a.labels)
    D = Data(a.features, rows)
    N = len(rows)
    rng = np.random.default_rng(a.seed)
    sizes = [int(s) for s in a.sizes.split(",")]
    judges = ("body", "page", "stacked")
    curve = {j: {} for j in judges}
    seven = {}
    callacc = {}
    t0 = time.time()
    tasks = []
    for size in sizes:
        for rep in range(a.repeats):
            sub = np.sort(rng.choice(N, size=size, replace=False)) if size < N else np.arange(N)
            # shuffle pair-to-fold assignment by permuting group labels
            groups = D.pairs[sub]
            uniq = np.unique(groups)
            perm = dict(zip(uniq, rng.permutation(len(uniq))))
            tasks.append((size, sub, np.array([perm[x] for x in groups])))
    global _D, _C
    _D, _C = D, (a.C_body, a.C_page)
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        done = pool.map(_one_subset, tasks, chunksize=1)
    for size in sizes:
        mine = [d for t, d in zip(tasks, done) if t[0] == size]
        per = {j: [d["dis"][j] for d in mine] for j in judges}
        sev = [d["seven"] for d in mine]
        cacc = [x for d in mine for x in d["cacc"]]
        for j in judges:
            v = np.array(per[j])
            curve[j][size] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                              "min": float(v.min()), "max": float(v.max()), "train_pages_per_fold": int(size * 0.8),
                              "repeats": per[j]}
        seven[size] = {"mean": float(np.mean(sev)), "sd": float(np.std(sev, ddof=1))}
        callacc[size] = float(np.nanmean(cacc))
        print(f"[{time.time() - t0:5.0f}s] size {size}: " + "  ".join(
            f"{j} {curve[j][size]['mean']:.3f}±{curve[j][size]['sd']:.3f}" for j in judges)
              + f"  seven-kind(body) {seven[size]['mean']:.3f}  body-call acc {callacc[size]:.3f}", flush=True)

    # extrapolation: log(disagreement) = c + s*log(labels), bootstrap over repeats
    extrap = {}
    for j in judges:
        xs = np.log(sizes)
        ys = np.log([curve[j][s]["mean"] for s in sizes])
        slope, icpt = np.polyfit(xs, ys, 1)

        def reach(sl, ic):
            if sl >= 0:
                return None
            return float(np.exp((np.log(BAR) - ic) / sl))
        boots = []
        for _ in range(2000):
            yb = np.log([max(1e-3, rng.choice(curve[j][s]["repeats"])) for s in sizes])
            sl, ic = np.polyfit(xs, yb, 1)
            boots.append(reach(sl, ic))
        finite = np.array([b for b in boots if b is not None])
        extrap[j] = {"slope_loglog": float(slope), "labels_for_bar_point": reach(slope, icpt),
                     "share_of_bootstraps_never_reaching": float(np.mean([b is None for b in boots])),
                     "bootstrap_median": float(np.median(finite)) if len(finite) else None,
                     "bootstrap_p10_p90": [float(np.percentile(finite, 10)), float(np.percentile(finite, 90))]
                     if len(finite) else None,
                     "predicted_at_2020": float(np.exp(icpt + slope * np.log(2020)))}
    # ceilings from the reviewers' own calls
    ceil_boxed = np.mean([(derive([r["boxed"][k] for k in sorted(r["boxed"])]) == "two clear") ==
                          (r["kind"] == "two clear") for r in rows])
    base = float(min(D.y2.mean(), 1 - D.y2.mean()))
    report = {
        "what": "Paper 2 distilled judge stage 1: 5-fold CV grouped by asked pair on random subsets of the "
                "reviewer-labelled pages; disagreement = share of held-out pages whose two-clear call differs from "
                "the reviewers' page kind (two clear vs any other kind).",
        "labels": a.labels, "features": a.features, "n_labelled": N, "pairs": int(len(np.unique(D.pairs))),
        "bar": BAR, "repeats_per_size": a.repeats, "C_body": a.C_body, "C_page": a.C_page,
        "backbones": [CLIP_NAME, DINO_NAME],
        "constant_call_baseline_disagreement": base,
        "ceiling_body_judge_with_reviewer_calls_on_boxed_bodies_only": float(1 - ceil_boxed),
        "curve_two_clear_disagreement": {j: {str(s): {k: v for k, v in curve[j][s].items()} for s in sizes}
                                         for j in judges},
        "seven_kind_agreement_body_judge": {str(s): seven[s] for s in sizes},
        "body_call_accuracy_heldout_boxes": {str(s): callacc[s] for s in sizes},
        "extrapolation_to_bar": extrap,
    }
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(report, open(Path(a.out) / "report.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "curve_two_clear_disagreement"}, indent=1))
    print(f"wrote {Path(a.out) / 'report.json'}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    f = s.add_parser("features"); f.add_argument("--out", required=True)
    c = s.add_parser("curve")
    c.add_argument("--features", required=True); c.add_argument("--labels", required=True)
    c.add_argument("--out", required=True); c.add_argument("--sizes", default="75,150,225,300")
    c.add_argument("--repeats", type=int, default=10); c.add_argument("--workers", type=int, default=12); c.add_argument("--seed", type=int, default=11)
    c.add_argument("--C-body", dest="C_body", type=float, default=0.02)
    c.add_argument("--C-page", dest="C_page", type=float, default=0.01)
    a = p.parse_args(argv)
    return {"features": cmd_features, "curve": cmd_curve}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
