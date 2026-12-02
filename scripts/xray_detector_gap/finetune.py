"""Step 3 of the X-ray detector check: fine-tune a nodule detector end to end, then score the official test films.

QUESTION. The frozen-feature check was INCONCLUSIVE because its detector was weak (overall nodule AUC 0.58 to 0.61), so a
gap could hide. Does a detector that actually finds nodules show the effusion gap?

THIS FILE trains one detector and writes its test-film scores. score_ft.py reads the scores and applies the unchanged
gap test. Two detectors are trained, one started from the CheXpert weights and one from the MIMIC-CXR weights (neither
saw NIH ChestX-ray14), so the verdict keeps its second-extractor requirement.

DATA. Training and validation: films of official-train patients only. Films labelled Mass but not Nodule are dropped
everywhere (same rule as the frozen check). About 8 percent of train patients (patient id modulo 12 equal to 0) are held
out as the validation set that picks the best epoch. The official test list is touched once, after the best epoch is
fixed. No patient is in two of train, validation and test.

BAR, FIXED BEFORE THE FIRST TRAINING STEP (change a constant only with the change visible in a diff):
  STRONG_ENOUGH_AUC = 0.75   overall nodule AUC on the official test films. Below it, this detector is reported and the
                             gap is NOT read (score_ft.py stops).
Nothing about the effusion cell is computed in this file.

PREDICTION (recorded before the run): overall test AUC 0.78 to 0.85 for both detectors (the published NIH nodule AUC for
fine-tuned DenseNets is about 0.75 to 0.82). Below 0.70 would surprise me and probably means 512 pixels or the
learning rate is wrong, not that nodules are undetectable.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score

NIH = "/datasets/mmolefe/data/nih"
XRV = "/home-mscluster/mmolefe/.torchxrayvision/models_data"
MODELS = {
    "chex": f"{XRV}/chex-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt",
    "mimic": f"{XRV}/mimic_ch-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt",
}
STRONG_ENOUGH_AUC = 0.75
SIZE = 512
NEG_PER_POS = 4
SEED = 0


def film_table():
    meta = pd.read_csv(f"{NIH}/Data_Entry_2017.csv", usecols=[0, 1, 3])
    meta.columns = ["name", "labels", "patient"]
    test = {l.strip() for l in open(f"{NIH}/test_list.txt") if l.strip()}
    sets = meta["labels"].str.split("|").map(set)
    meta["nodule"] = sets.map(lambda s: "Nodule" in s).astype(int)
    meta["mass"] = sets.map(lambda s: "Mass" in s)
    meta = meta[~(meta["mass"] & (meta["nodule"] == 0))].copy()
    meta["part"] = np.where(meta["name"].isin(test), "test", np.where(meta["patient"] % 12 == 0, "val", "train"))
    return meta.sort_values("name").reset_index(drop=True)


class Films(torch.utils.data.Dataset):
    def __init__(self, names, y, train):
        self.names, self.y, self.train = list(names), np.asarray(y, dtype=np.float32), train

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        im = Image.open(f"{NIH}/images/{self.names[i]}").convert("L")
        if self.train:
            rng = np.random.default_rng()
            im = im.rotate(rng.uniform(-7, 7), resample=Image.BILINEAR, fillcolor=0)
            s = rng.uniform(0.92, 1.0)
            w = int(im.width * s)
            x0, y0 = rng.integers(0, im.width - w + 1, 2)
            im = im.crop((x0, y0, x0 + w, y0 + w))
        im = im.resize((SIZE, SIZE), Image.BILINEAR)
        a = np.asarray(im, dtype=np.float32) / 255.0 * 2048.0 - 1024.0
        return torch.from_numpy(a)[None], self.y[i]


class Detector(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.features = torch.load(path, map_location="cpu", weights_only=False).features
        self.head = nn.Linear(1024, 1)

    def forward(self, x):
        f = torch.relu(self.features(x))
        return self.head(torch.nn.functional.adaptive_avg_pool2d(f, 1).flatten(1)).squeeze(1)


def loader(df, train, bs, workers):
    ds = Films(df["name"], df["nodule"], train)
    return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=train, num_workers=workers, drop_last=train,
                                       pin_memory=True, persistent_workers=False)


@torch.no_grad()
def score(net, df, bs, workers):
    net.eval()
    out = []
    for x, _ in loader(df, False, bs, workers):
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(net(x.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last)).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=int(os.environ.get("FT_BATCH", "12")))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: this many positives and 3x negatives per part")
    a = ap.parse_args()
    assert torch.cuda.is_available(), "no CUDA: this would run on the CPU for days"
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    os.makedirs(a.out, exist_ok=True)
    df = film_table()
    if a.limit:
        keep = []
        for part in ("train", "val", "test"):
            d = df[df["part"] == part]
            keep += [d[d["nodule"] == 1].head(a.limit), d[d["nodule"] == 0].head(3 * a.limit)]
        df = pd.concat(keep)
    parts = {p: df[df["part"] == p].reset_index(drop=True) for p in ("train", "val", "test")}
    pats = {p: set(parts[p]["patient"]) for p in parts}
    assert not (pats["train"] & pats["val"]) and not (pats["train"] & pats["test"]) and not (pats["val"] & pats["test"]), \
        "a patient appears in two parts"
    print({p: (len(parts[p]), int(parts[p]["nodule"].sum()), len(pats[p])) for p in parts}, "(films, nodules, patients)", flush=True)

    net = Detector(MODELS[a.model]).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW([{"params": net.features.parameters(), "lr": 1e-4},
                             {"params": net.head.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    pos = parts["train"][parts["train"]["nodule"] == 1]
    neg = parts["train"][parts["train"]["nodule"] == 0]
    per_epoch = len(pos) * (1 + NEG_PER_POS) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-4, 1e-3], total_steps=a.epochs * per_epoch, pct_start=0.15)
    scaler = torch.amp.GradScaler()
    lossf = nn.BCEWithLogitsLoss()
    best, hist = -1.0, []
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        ep_df = pd.concat([pos, neg.iloc[rng.choice(len(neg), size=min(len(neg), NEG_PER_POS * len(pos)), replace=False)]])
        ep_df = ep_df.reset_index(drop=True)
        run = 0.0
        for b, (x, y) in enumerate(loader(ep_df, True, a.batch, a.workers)):
            if b >= per_epoch:
                break
            x = x.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(net(x).float(), y.cuda())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run = 0.98 * run + 0.02 * loss.item() if b else loss.item()
            if b % 100 == 0:
                print(f"ep {ep} step {b}/{per_epoch} loss {run:.4f} peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB "
                      f"{time.time() - t0:.0f}s", flush=True)
        vs = score(net, parts["val"], 32, a.workers)
        vauc = float(roc_auc_score(parts["val"]["nodule"], vs))
        hist.append({"epoch": ep, "val_auc": vauc, "train_loss": run, "seconds": time.time() - t0})
        print(f"epoch {ep} val AUC {vauc:.4f}", flush=True)
        if vauc > best:
            best = vauc
            torch.save(net.state_dict(), f"{a.out}/best.pt")
    net.load_state_dict(torch.load(f"{a.out}/best.pt"))
    ts = score(net, parts["test"], 32, a.workers)
    tauc = float(roc_auc_score(parts["test"]["nodule"], ts))
    np.savez(f"{a.out}/test-scores.npz", names=np.array(parts["test"]["name"]), scores=ts.astype(np.float32))
    res = {"model": a.model, "val_auc_best": best, "test_auc_overall": tauc, "STRONG_ENOUGH_AUC": STRONG_ENOUGH_AUC,
           "strong_enough": tauc >= STRONG_ENOUGH_AUC, "history": hist, "epochs": a.epochs, "batch": a.batch, "smoke": bool(a.limit),
           "peak_mib": torch.cuda.max_memory_allocated() / 2**20, "test_films": int(len(ts)), "test_nodules": int(parts["test"]["nodule"].sum())}
    json.dump(res, open(f"{a.out}/train-result.json", "w"), indent=1)
    print(f"RESULT {a.model}: test AUC {tauc:.4f} (bar {STRONG_ENOUGH_AUC}) strong_enough={res['strong_enough']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
