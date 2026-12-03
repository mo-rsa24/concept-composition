#!/usr/bin/env python3
"""Paper 1 investigation, the fairness rows (EXP-F-02, F-04, F-05, F-06, F-08, F-09): helpers every row's script shares.

Registered rows: artifacts/notes/paper-1-investigation/05-master-experiment-register.DRAFT.jsonl (commit 85829943). This file holds
no thresholds; each row's script states the row's own criteria.

  read_folder   one picture folder at given seeds: the learned counter's (red, blue) counts (P1-ai, paper1-p1ai-counter/counter.pt),
                the colour-blob counter's counts (paper1_count_read.count_objects, the counter layout repair and the step-22 pick
                use), and the pixel contact rule (paper1_sample.contact: some red pixel within 1 pixel of some blue pixel)
  mcnemar       exact paired McNemar on two lists of booleans over the same cases, both one-sided p values
  sign_flip     the sign-flip test clustered by starting noise: per noise seed, the summed difference over its cases; random signs
                per cluster; p = share of flipped totals at least the observed one (one-sided, A better)
  bootstrap     percentile interval of a statistic over cases resampled with replacement
  binom_ci      exact (Clopper-Pearson) 95 percent interval of a proportion
  kappa         Cohen's kappa of two raters' labels
  gpu_clock     seconds and peak GPU memory of a block of work
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

HERE = Path(__file__).resolve().parent
PAPER1 = HERE.parent
sys.path.insert(0, str(PAPER1))
import paper1_sample as ps  # noqa: E402
import paper1_count_read as pcr  # noqa: E402

ROOT = ps.PAPER1_ROOT
SPLIT = ROOT / "paper1-first-lone-red" / "split.json"
COUNTER = ROOT / "paper1-p1ai-counter" / "counter.pt"
MEAN_EMPTY = pcr.MEAN_EMPTY
FLIPS = 100_000
FLIP_SEED = 20261203
BOOT = 10_000
BOOT_SEED = 20261204

_counter = None


def counter():
    global _counter
    if _counter is None:
        import paper1_best_sampler as pbs
        _counter = pbs.LearnedCounter(COUNTER)
    return _counter


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def split_seeds(k, set_name="evaluation", side="touching", limit=None, split=SPLIT):
    chosen = sorted(json.loads(Path(split).read_text())[set_name][f"count-{k}"][side])
    return chosen[:limit] if limit else chosen


def read_paths(paths, empty=None):
    """Learned (red, blue), blob (red, blue) and contact for a list of picture files."""
    empty = ps.load_mean_empty(MEAN_EMPTY) if empty is None else empty
    out = {"learned": [], "blob": [], "contact": []}
    for i in range(0, len(paths), 512):
        pics = pcr.load_paths(paths[i:i + 512])
        lr, lb = counter().counts(pics.numpy())
        br, bb = pcr.count_objects(pics, empty)
        out["learned"] += list(zip(lr, lb))
        out["blob"] += list(zip(br, bb))
        out["contact"] += ps.contact(pics, empty).tolist()
    return out


def read_folder(folder, cases, empty=None, name=lambda k, s: f"count-{k}/{s:06d}.png"):
    """cases: list of (k, seed) or (red k, blue k, seed). One row per case: counts by both counters, counts right by each, contact."""
    folder = resolve(folder)
    paths = [folder / name(*c[:-1], c[-1]) if len(c) == 3 else folder / name(c[0], c[1]) for c in cases]
    got = read_paths(paths, empty)
    rows = []
    for c, lc, bc, t in zip(cases, got["learned"], got["blob"], got["contact"]):
        kr, kb = (c[0], c[1]) if len(c) == 3 else (c[0], c[0])
        rows.append({"case": list(c), "learned": list(lc), "blob": list(bc), "right_learned": tuple(lc) == (kr, kb),
                     "right_blob": tuple(bc) == (kr, kb), "contact": bool(t)})
    return rows


def mcnemar(a, b):
    """a, b: booleans per case. Returns cases only a right, only b right, p (a better), p (b better), exact binomial."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    ao, bo = int((a & ~b).sum()), int((~a & b).sum())
    n = ao + bo
    pa = float(stats.binom.sf(ao - 1, n, 0.5)) if n else 1.0
    pb = float(stats.binom.sf(bo - 1, n, 0.5)) if n else 1.0
    return {"a_right": int(a.sum()), "b_right": int(b.sum()), "only_a": ao, "only_b": bo, "p_a_better": pa, "p_b_better": pb}


def sign_flip(a, b, clusters, flips=FLIPS, seed=FLIP_SEED):
    """One-sided p that A is better than B, clustering cases by starting noise. a, b booleans (or numbers) per case."""
    d = np.asarray(a, float) - np.asarray(b, float)
    ids = {}
    for c, v in zip(clusters, d):
        ids[c] = ids.get(c, 0.0) + v
    s = np.array(list(ids.values()))
    obs = s.sum()
    rng = np.random.default_rng(seed)
    hits, done = 0, 0
    while done < flips:
        m = min(10_000, flips - done)
        signs = rng.choice((-1.0, 1.0), size=(m, len(s)))
        hits += int(((signs @ s) >= obs - 1e-9).sum())
        done += m
    return {"clusters": len(s), "observed_sum": float(obs), "p_a_better": (hits + 1) / (flips + 1)}


def bootstrap(stat, n, boot=BOOT, seed=BOOT_SEED):
    """stat(idx) -> float or None; percentile 2.5 and 97.5 over case resamples (None values dropped)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(boot):
        v = stat(rng.integers(0, n, n))
        if v is not None and np.isfinite(v):
            vals.append(v)
    if not vals:
        return None
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), len(vals)]


def binom_ci(hits, n):
    if n == 0:
        return None
    lo = 0.0 if hits == 0 else float(stats.beta.ppf(0.025, hits, n - hits + 1))
    hi = 1.0 if hits == n else float(stats.beta.ppf(0.975, hits + 1, n - hits))
    return [round(lo, 4), round(hi, 4)]


def kappa(x, y):
    labels = sorted(set(x) | set(y))
    n = len(x)
    if n == 0:
        return None
    po = sum(a == b for a, b in zip(x, y)) / n
    pe = sum((x.count(l) / n) * (y.count(l) / n) for l in labels)
    return None if pe == 1 else (po - pe) / (1 - pe)


class gpu_clock:
    """with gpu_clock() as g: ...; g.seconds, g.peak_mib (peak allocated on device 0 inside the block)."""

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            self.peak_mib = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
        else:
            self.peak_mib = None
        self.seconds = time.time() - self.t0
        return False


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")
    return path
