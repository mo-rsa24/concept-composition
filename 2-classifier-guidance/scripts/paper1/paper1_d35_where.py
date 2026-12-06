#!/usr/bin/env python3
"""Paper 1, D35: where and when the correction acts (artifacts/notes/paper-1-investigation/review-experiment-designs.md, section
'D35: where and when the correction acts', registered 2026-12-06 19:30 UTC, design commit 0592079f). Nothing here changes the design;
this file is how D35 is drawn, checked and read, committed before any recording or number exists.

What is drawn (launch_d35.sh sample). D13's recipe, one try: paper1_d13_layout_best.py --arm d13 (D11's network with the layout given,
inside D12's sampler: late weight 0, P1-ct's repair at step 14 and removal with look-ahead at step 18, autoguidance placement a, w 1.5,
steps 23 to 31), exactly as D13 drew its try 0 (paper1-d13-tries-626/d13-try0-c<k>), on the first batch of each count: --limit 128, one
batch of 128 in seed order, which is D13's try 0's first batch (D13 drew try 0 in batches of 128 over count k's sorted touching seeds).
The first RECORD_ROWS (32) rows of that batch (the first 32 seeds of each count, 96 cases) are recorded. The other 96 rows of each batch
are drawn so the batch, and so every GPU kernel's batch size, is D13's; they are not recorded.

Recording only, no change to the computation (`record` below). Two forward hooks on the correction network (they return None, so the
network's outputs are untouched) and one wrapper around each denoiser that reads values and returns the denoiser's own output object:
  - which evaluation: the step's own first evaluation on the sampler's path, the call paper1_look_undo.cn_heun makes as
    `d = denoise(x, t_cur, i, False)` at x as the sampler reached step i, one per step 0 to 31. Found as the first call at step i with
    second False whose nearest sampler frame is cn_heun; calls made from paper1_layout_repair.look_ahead (the step-14 preview, the
    removal look-aheads), from paper1_look_undo.look_undo (each tried removal) and the step's re-evaluation after a repair (a second
    call at the same step from cn_heun) are not recorded. Only the batch's own denoiser is recorded (subset denoisers never).
  - plain sum's guess: (D_red + D_blue - D_empty).float() from the three expert guesses the correction network is first called with at
    that evaluation (paper1_interaction.combined's own operations). Under placement a these are the guided guesses at steps 23 to 31,
    so the plain sum and the corrected guess carry the same autoguidance and their difference is the correction network's alone.
  - corrected guess: the denoiser's output at that evaluation, paper1_late_band.late_masked_denoiser's D = d1 + c2 * m (steps 0 to
    15 two applications, steps 16 to 31 the second multiplied by D12's late weight 0), before any repair edit or hold the sampler
    then applies to it.
  - correction: corrected guess minus plain sum's guess, formed in float32 before storing.
  - hidden layer: HIDDEN_LAYER, the input of InteractionNet.conv_out, that is the output of the last decoder block dec[1]
    (paper1_interaction.InteractionNet.raw: h after `for blk in self.dec`), 192 channels at 64 x 64, at the network's first
    application in that evaluation.
Stored per case, float16, one file per case: <run>/recordings/count-<k>/<seed>.npz with plain, corrected, correction (32, 3, 64, 64),
hidden (32, 192, 64, 64), sigma (32,), step (32,). About 52.7 MB per case, 5.06 GB for 96 (launch_d35.sh prints it before the run).

  record --rows 32 --arm d13 sample --run paper1-d35-where/c<k> --mode b442-look-undo-both --split <split> --set evaluation
         --side touching --counts <k> --limit 128
      D13's sampler (paper1_d13_layout_best.main, unchanged) with the recorder installed; writes recording.json beside D13's files.
  identity --run paper1-d35-where/c<k> --count k
      The registered identity: this run's finished pictures against D13's try 0 (paper1-d13-tries-626/d13-try0-c<k>) by file bytes.
      The first IDENTITY_REGISTERED (8) cases of count k (seeds 0 to 7 of the case order) must be byte-identical; the first 32 and all
      128 are compared and reported. Also: 32 recordings, each holding steps 0 to 31. Writes identity.json; exits 1 on a failure.
  read --run paper1-d35-where   (CPU; refuses to run unless every identity.json passes; refuses to overwrite d35-read.json)
      Contact pixels of a finished picture: the pixel form of the pixel contact rule the 626 reads use (paper1_sample.contact, with
      paper1_sample.colour_masks against the mean empty scene paper1-first-lone-red/mean-empty.pt): red pixels with a blue pixel in
      their 3 x 3 neighbourhood and blue pixels with a red pixel in theirs. Distance to the nearest contact: Euclidean distance
      transform in pixels (scipy.ndimage.distance_transform_edt); 'within d' is distance <= d. A case whose finished picture has no
      contact pixel has no seam to measure against and is left out of readings 2 and 3 (the count is reported).
      1. Sheet (d35-sheet.png): SHEET_STEPS (0, 8, 14, 22, 31), for each the plain sum's guess, the corrected guess (both shown as the
         sampler's own uint8 decode) and the correction heat map (per pixel root of the squared correction summed over the 3
         channels, each panel on its own scale with its maximum printed under it, the finished picture's contact pixels outlined),
         beside the finished picture; SHEET_PER_COUNT (2) cases per count, the first ones in seed order with a contact pixel.
      2. Energy near contact (d35-energy-near-contact.png): energy = squared correction summed over pixels and channels. Per case and
         step, energy share within d = energy at pixels within d / all energy, area share within d = pixels within d / 4,096, d = 1
         to 10. Per step: mean over cases of each, ratio = mean energy share / mean area share (also the median of per-case ratios).
         The two lines (the design, D35's read, at d = READ_D = 3), each judged on its own:
           local late    steps LATE_STEPS (22 to 31): ratio at least LOCAL_LATE_MIN (3)
           global early  steps EARLY_STEPS (0 to 8):  ratio at most GLOBAL_EARLY_MAX (1.5)
         window ratio = mean over the window's steps and the cases of the energy share / mean over the cases of the area share.
      3. UMAP of the hidden layer (d35-umap-hidden.png): per case with contact and per step, up to UMAP_PER_GROUP (8) pixels within
         NEAR_PX (2) of contact and up to 8 more than FAR_PX (8) away, drawn by numpy.random.default_rng(UMAP_PIXEL_SEED + a fixed
         per-case-and-step offset); 192 values per pixel; umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=UMAP_SEED) in the base
         miniforge python (co3 has no umap), coloured by near or far and by step. Distances in the projection are not to scale.
      Writes d35-read.json and d35-read.md beside the figures. Numbers only; the design's consequences are not drawn here.

  bash launch_d35.sh sample        one batch job: record and identity for counts 1, 2, 3, then read
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path("/datasets/mmolefe/poe_repair_min/paper1")
D13_TRY0 = ROOT / "paper1-d13-tries-626" / "d13-try0-c{k}"
SPLIT = ROOT / "paper1-first-lone-red" / "split.json"
MEAN_EMPTY = ROOT / "paper1-first-lone-red" / "mean-empty.pt"
BASE_PY = "/home-mscluster/mmolefe/miniforge3/bin/python"     # has umap 0.5.12; co3 has none
COUNTS = (1, 2, 3)
STEPS = 32
RECORD_ROWS = 32                 # the first 32 seeds of each count
BATCH_LIMIT = 128                # D13's try 0's first batch
SMOKE_RUN, SMOKE_ROWS = "paper1-d35-smoke", 8   # launch_d35.sh smoke: the recorder's wiring on 8 cases of count 3, deciding nothing
IDENTITY_REGISTERED = 8          # seeds 0 to 7 of each count's case order, byte for byte
HIDDEN_LAYER = "InteractionNet.conv_out input = output of dec[1], the last decoder block (192 x 64 x 64), first application"
# readings, fixed before any number
SHEET_STEPS = (0, 8, 14, 22, 31)
SHEET_PER_COUNT = 2
D_RANGE = tuple(range(1, 11))
READ_D = 3
EARLY_STEPS = tuple(range(0, 9))
LATE_STEPS = tuple(range(22, 32))
LOCAL_LATE_MIN = 3.0
GLOBAL_EARLY_MAX = 1.5
NEAR_PX, FAR_PX = 2, 8
UMAP_PER_GROUP = 8
UMAP_PIXEL_SEED, UMAP_SEED = 3501, 3502
PREDICTION = ("global early (about 1.0 to 1.3 times the area share at steps 0 to 8) and local late (about 4 to 8 times at steps 22 "
              "to 31), with the switch between steps 12 and 18")


def resolve(run, root=ROOT):
    return Path(root) / run


# ---------------------------------------------------------------------------------------------------------------------------------------
# record


def cmd_record(argv):
    import torch
    sys.path.insert(0, str(HERE))
    import paper1_late_band as plb
    import paper1_autoguide_look_undo as pal
    import paper1_d13_layout_best as d13

    if len(argv) < 2 or argv[0] != "--rows":
        raise SystemExit("usage: record --rows 32 --arm d13 sample <paper1_d13_layout_best.py sample flags>")
    rows_n, d13_argv = int(argv[1]), argv[2:]
    if d13_argv[:2] != ["--arm", "d13"]:
        raise SystemExit("D35 records D13's arm only (--arm d13)")
    rest = d13_argv[3:]
    run = rest[rest.index("--run") + 1]
    limit = int(rest[rest.index("--limit") + 1]) if "--limit" in rest else None
    smoke = run.startswith(SMOKE_RUN + "/")        # the wiring check: 8 cases, 8 rows, deciding nothing
    if smoke:
        if rows_n != SMOKE_ROWS or limit != SMOKE_ROWS:
            raise SystemExit(f"the smoke records {SMOKE_ROWS} rows of a batch of {SMOKE_ROWS}")
    elif rows_n != RECORD_ROWS:
        raise SystemExit(f"D35 records the first {RECORD_ROWS} rows")
    elif limit != BATCH_LIMIT or "--seeds" in rest:
        raise SystemExit(f"D35 draws D13's try 0's first batch: --split ... --limit {BATCH_LIMIT}, no --seeds")
    folder = resolve(run, rest[rest.index("--root") + 1] if "--root" in rest else ROOT)
    out_dir = folder / "recordings"
    if out_dir.exists() and any(out_dir.rglob("*.npz")):
        raise SystemExit(f"{out_dir} holds recordings; never overwrite")
    R = rows_n
    st = {"arm": None, "hooked": set(), "batches": 0, "files": [], "bytes": 0, "nonfinite_hidden": 0, "hidden_absmax": 0.0,
          "trajectory_calls": 0, "skipped_calls": {}}

    def nearest_sampler_frame():
        f = sys._getframe(2)
        while f is not None:
            name, file = f.f_code.co_name, Path(f.f_code.co_filename).name
            if file == "paper1_look_undo.py" and name in ("cn_heun", "look_undo", "late_add", "look_ahead"):
                return name
            if file == "paper1_layout_repair.py" and name == "look_ahead":
                return name
            f = f.f_back
        return None

    def made_for():
        """('batch', seeds) when the denoiser is made by paper1_best_sampler.cmd_sample, ('subset', None) inside look_undo."""
        f = sys._getframe(2)
        while f is not None:
            name, file = f.f_code.co_name, Path(f.f_code.co_filename).name
            if file == "paper1_look_undo.py" and name in ("look_undo", "late_add"):
                return "subset", None
            if file == "paper1_best_sampler.py" and name == "cmd_sample":
                return "batch", [int(s) for s in f.f_locals["seeds_j"]]
            f = f.f_back
        raise SystemExit("D35: a denoiser was made outside paper1_best_sampler.cmd_sample and paper1_look_undo.look_undo")

    def hook_model(model):
        if id(model) in st["hooked"]:
            return
        st["hooked"].add(id(model))

        def on_conv_out(mod, inputs, output):          # returns None: the output is untouched
            a = st["arm"]
            if a is not None and a["hidden"] is None:
                h = inputs[0].detach()[:R].float()
                st["hidden_absmax"] = max(st["hidden_absmax"], float(h.abs().max()))
                a["hidden"] = h.to(torch.float16).cpu()

        def on_model(mod, args, output):               # returns None
            a = st["arm"]
            if a is not None and a["plain"] is None:
                if len(args) != 6:
                    raise SystemExit(f"D35: the correction network was called with {len(args)} positional inputs, not 6")
                d_r, d_b, d_e = args[3], args[4], args[5]
                a["plain"] = (d_r[:R] + d_b[:R] - d_e[:R]).float().cpu()
        model.conv_out.register_forward_hook(on_conv_out)
        model.register_forward_hook(on_model)

    def recorder(original):
        def make(nets_, model, k, n, mode, empty, log):
            kind, seeds = made_for()
            inner = original(nets_, model, k, n, mode, empty, log)
            hook_model(model)
            if kind != "batch":
                return inner
            if n < R:
                raise SystemExit(f"D35: a batch of {n} pictures, fewer than the {R} recorded rows")
            st["batches"] += 1
            if st["batches"] > 1:
                raise SystemExit("D35: more than one batch; the run draws one batch of 128 per count")
            buf = {"k": k, "seeds": seeds[:R], "steps": [], "sigma": [], "plain": [], "corrected": [], "correction": [], "hidden": []}

            def denoise(x, s, step, second=False):
                i = int(step)
                where = nearest_sampler_frame()
                take = (not second) and where == "cn_heun" and i == len(buf["steps"])
                if not take:
                    key = f"{where}{'-second' if second else ''}"
                    st["skipped_calls"][key] = st["skipped_calls"].get(key, 0) + 1
                    return inner(x, s, step, second)
                st["arm"] = {"plain": None, "hidden": None}
                try:
                    out = inner(x, s, step, second)
                finally:
                    a, st["arm"] = st["arm"], None
                if a["plain"] is None or a["hidden"] is None:
                    raise SystemExit(f"D35: step {i}: the network's first application was not captured")
                corrected = out.detach()[:R].float().cpu()
                buf["steps"].append(i)
                buf["sigma"].append(float(s))
                buf["plain"].append(a["plain"].to(torch.float16))
                buf["corrected"].append(corrected.to(torch.float16))
                buf["correction"].append((corrected - a["plain"]).to(torch.float16))
                buf["hidden"].append(a["hidden"])
                st["trajectory_calls"] += 1
                if i == STEPS - 1:
                    write(buf)
                return out
            return denoise
        return make

    def write(buf):
        if buf["steps"] != list(range(STEPS)):
            raise SystemExit(f"D35: recorded steps {buf['steps']}, not 0 to 31")
        d = out_dir / f"count-{buf['k']}"
        d.mkdir(parents=True, exist_ok=True)
        arr = {name: torch.stack(buf[name], 1).numpy() for name in ("plain", "corrected", "correction", "hidden")}
        st["nonfinite_hidden"] += int((~np.isfinite(arr["hidden"])).sum())
        for r, seed in enumerate(buf["seeds"]):
            path = d / f"{seed:06d}.npz"
            if path.exists():
                raise SystemExit(f"{path} exists; never overwrite")
            np.savez(path, plain=arr["plain"][r], corrected=arr["corrected"][r], correction=arr["correction"][r],
                     hidden=arr["hidden"][r], sigma=np.asarray(buf["sigma"], np.float32), step=np.arange(STEPS), seed=seed,
                     count=buf["k"])
            st["files"].append(str(path))
            st["bytes"] += path.stat().st_size

    real_cmd_sample = pal.cmd_sample

    def cmd_sample_recorded(placement, w, rest_, steps=None):
        plb.late_masked_denoiser = recorder(plb.late_masked_denoiser)     # around D13's layout_maker; P1-dk's step wrapper goes outside
        return real_cmd_sample(placement, w, rest_, steps)
    pal.cmd_sample = cmd_sample_recorded
    d13.main(d13_argv)
    if len(st["files"]) != R:
        raise SystemExit(f"D35: {len(st['files'])} recordings written, not {R}")
    rec = {"design": "review-experiment-designs.md, D35 (commit 0592079f)",
           "rule": "the step's own first evaluation on the sampler's path (paper1_look_undo.cn_heun, `d = denoise(x, t_cur, i, False)`), "
                   "steps 0 to 31; plain = (D_red + D_blue - D_empty).float() from the experts' guesses the correction network is "
                   "first called with; corrected = the denoiser's output there (before any repair edit or hold); correction = corrected - "
                   "plain in float32; all stored float16",
           "hidden_layer": HIDDEN_LAYER, "rows_recorded": R, "batch": BATCH_LIMIT, "cases": len(st["files"]),
           "trajectory_calls_recorded": st["trajectory_calls"], "calls_not_recorded_by_caller": st["skipped_calls"],
           "hidden_absmax_float32": st["hidden_absmax"], "nonfinite_hidden_values": st["nonfinite_hidden"],
           "bytes": st["bytes"], "files": st["files"], "argv": argv}
    (folder / "recording.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("cases", "trajectory_calls_recorded", "calls_not_recorded_by_caller", "bytes",
                                         "hidden_absmax_float32", "nonfinite_hidden_values")}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# identity


def first_seeds(k, n):
    return sorted(json.loads(SPLIT.read_text())["evaluation"][f"count-{k}"]["touching"])[:n]


def cmd_identity(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--count", type=int, required=True)
    a = ap.parse_args(argv)
    folder, k = resolve(a.run), a.count
    target = folder / "identity.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    ref = Path(str(D13_TRY0).format(k=k))
    seeds = first_seeds(k, BATCH_LIMIT)
    same = []
    for s in seeds:
        pa, pb = folder / f"count-{k}" / f"{s:06d}.png", ref / f"count-{k}" / f"{s:06d}.png"
        same.append(pa.is_file() and pb.is_file() and pa.read_bytes() == pb.read_bytes())
    rec_dir = folder / "recordings" / f"count-{k}"
    recs = sorted(p.name for p in rec_dir.glob("*.npz"))
    want = [f"{s:06d}.npz" for s in seeds[:RECORD_ROWS]]
    steps_ok = all(list(np.load(rec_dir / n)["step"]) == list(range(STEPS)) for n in recs) if recs == want else False
    s = json.loads((folder / "summary.json").read_text())
    d = s.get("d13") or {}
    checks = {"first_8_identical_to_d13_try0": all(same[:IDENTITY_REGISTERED]),
              "recordings_are_the_first_32_seeds": recs == want, "recordings_hold_steps_0_to_31": steps_ok,
              "summary_arm_d13": d.get("arm") == "d13", "summary_layout_given": d.get("layout") == "given",
              "layout_row_mismatches_zero": (d.get("layout_rows") or {}).get("mismatches") == 0}
    out = {"rule": f"paper1-d35-where/c{k}'s finished pictures against D13's try 0 ({ref}) by file bytes; registered: the first "
                   f"{IDENTITY_REGISTERED} cases (seeds 0 to 7 of the case order) identical",
           "count": k, "identical_first_8": sum(same[:IDENTITY_REGISTERED]), "identical_first_32": sum(same[:RECORD_ROWS]),
           "identical_all_128": sum(same), "differing": [s_ for s_, ok in zip(seeds, same) if not ok], "checks": checks,
           "pass": all(checks.values())}
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({kk: out[kk] for kk in ("count", "identical_first_8", "identical_first_32", "identical_all_128", "pass")}),
          flush=True)
    if not out["pass"]:
        raise SystemExit(f"IDENTITY FAILED (count {k}): " + ", ".join(n for n, v in checks.items() if not v))


# ---------------------------------------------------------------------------------------------------------------------------------------
# read


def contact_pixels(pic01, empty):
    """pic01 (64, 64, 3) on 0 to 1. The pixel form of paper1_sample.contact: red pixels with a blue pixel in their 3 x 3
    neighbourhood, and blue pixels with a red pixel in theirs."""
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(HERE))
    import paper1_sample as ps
    red, blue = ps.colour_masks(torch.from_numpy(pic01)[None], empty)
    near_red = F.max_pool2d(red.float()[:, None], 3, 1, 1)[:, 0] > 0
    near_blue = F.max_pool2d(blue.float()[:, None], 3, 1, 1)[:, 0] > 0
    return ((near_red & blue) | (near_blue & red))[0].numpy()


def to_pic(x):
    """A guess (3, 64, 64) on the model's scale to (64, 64, 3) uint8, as EDM2's StandardRGBEncoder.decode."""
    return np.clip(x.astype(np.float32) * 127.5 + 128, 0, 255).astype(np.uint8).transpose(1, 2, 0)


def cmd_read(argv):
    import torch
    from PIL import Image
    from scipy import ndimage
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    top = resolve(a.run)
    target = top / "d35-read.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite (figures beside it are replaced only while it does not exist)")
    for k in COUNTS:
        idf = top / f"c{k}" / "identity.json"
        if not idf.is_file() or not json.loads(idf.read_text())["pass"]:
            raise SystemExit(f"{idf}: missing or failed; no reading before the identity holds")
    empty = torch.load(MEAN_EMPTY, map_location="cpu")
    cases = []
    for k in COUNTS:
        for s in first_seeds(k, RECORD_ROWS):
            pic = np.asarray(Image.open(top / f"c{k}" / f"count-{k}" / f"{s:06d}.png").convert("RGB"))
            con = contact_pixels(pic.astype(np.float32) / 255.0, empty)
            dist = ndimage.distance_transform_edt(~con) if con.any() else None
            cases.append({"k": k, "seed": s, "pic": pic, "contact": con, "dist": dist,
                          "rec": top / f"c{k}" / "recordings" / f"count-{k}" / f"{s:06d}.npz"})
    used = [c for c in cases if c["dist"] is not None]

    # reading 2
    es = np.zeros((len(used), STEPS, len(D_RANGE)))
    ar = np.zeros((len(used), len(D_RANGE)))
    umap_x, umap_near, umap_step, umap_case = [], [], [], []
    for ci, c in enumerate(used):
        z = np.load(c["rec"])
        corr = z["correction"].astype(np.float32)                    # (32, 3, 64, 64)
        energy = (corr ** 2).sum(1)                                  # (32, 64, 64)
        tot = energy.reshape(STEPS, -1).sum(1)
        for di, d in enumerate(D_RANGE):
            m = c["dist"] <= d
            ar[ci, di] = m.mean()
            es[ci, :, di] = (energy * m).reshape(STEPS, -1).sum(1) / np.where(tot > 0, tot, np.nan)
        near = np.argwhere(c["dist"] <= NEAR_PX)
        far = np.argwhere(c["dist"] > FAR_PX)
        hidden = z["hidden"]                                         # (32, 192, 64, 64) float16
        for i in range(STEPS):
            rng = np.random.default_rng(UMAP_PIXEL_SEED + 100_000 * c["k"] + 100 * (c["seed"] % 1000) + i)
            for grp, pts in ((1, near), (0, far)):
                if not len(pts):
                    continue
                pick = pts[rng.choice(len(pts), min(UMAP_PER_GROUP, len(pts)), replace=False)]
                umap_x.append(hidden[i][:, pick[:, 0], pick[:, 1]].T.astype(np.float32))
                umap_near += [grp] * len(pick)
                umap_step += [i] * len(pick)
                umap_case += [f"count-{c['k']}/{c['seed']:06d}"] * len(pick)
    mean_es = np.nanmean(es, 0)                                      # (32, 10)
    mean_ar = ar.mean(0)                                             # (10,)
    ratio = mean_es / mean_ar[None]
    med_ratio = np.nanmedian(es / ar[:, None, :], 0)
    di3 = D_RANGE.index(READ_D)

    def window(steps, sel=None):
        e_, a_ = (es, ar) if sel is None else (es[sel], ar[sel])
        e = float(np.nanmean(e_[:, list(steps), di3]))
        area = float(a_[:, di3].mean())
        out_ = {"energy_share": round(e, 5), "area_share": round(area, 5), "ratio": round(e / area, 4)}
        if sel is None:
            out_.update({"per_step_ratio_min": round(float(ratio[list(steps), di3].min()), 4),
                         "per_step_ratio_max": round(float(ratio[list(steps), di3].max()), 4)})
        return out_
    early, late = window(EARLY_STEPS), window(LATE_STEPS)
    per_count = {}
    ks = np.array([c["k"] for c in used])
    for k in COUNTS:
        sel = ks == k
        per_count[str(k)] = {"cases": int(sel.sum()), "early_0_8": window(EARLY_STEPS, sel), "late_22_31": window(LATE_STEPS, sel)}

    figs = {}
    # figure: reading 2
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    cmap = plt.get_cmap("viridis")
    for i in range(STEPS):
        ax[0].plot(D_RANGE, mean_es[i], color=cmap(i / (STEPS - 1)), lw=1)
    ax[0].plot(D_RANGE, mean_ar, "k--", lw=2, label="area share (an evenly spread correction)")
    ax[0].set_xlabel("d: distance from the nearest red-blue contact in the finished picture (pixels)")
    ax[0].set_ylabel("share within d (mean over cases)")
    ax[0].set_title("Correction energy share within d, one line per step (colour: step 0 dark to 31 yellow)", fontsize=9)
    ax[0].legend(fontsize=8)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, STEPS - 1))
    fig.colorbar(sm, ax=ax[0], label="sampler step")
    ax[1].plot(range(STEPS), ratio[:, di3], "o-", color="#1f4e79", label="mean energy share / mean area share")
    ax[1].plot(range(STEPS), med_ratio[:, di3], "s:", color="#888888", ms=3, label="median of per-case ratios")
    ax[1].axhline(LOCAL_LATE_MIN, color="#b22222", ls="--", lw=1, label=f"local-late line ({LOCAL_LATE_MIN:g}, steps 22-31)")
    ax[1].axhline(GLOBAL_EARLY_MAX, color="#2e8b57", ls="--", lw=1, label=f"global-early line ({GLOBAL_EARLY_MAX:g}, steps 0-8)")
    ax[1].axhline(1.0, color="k", lw=0.5)
    ax[1].axvspan(-0.5, 8.5, color="#2e8b57", alpha=0.08)
    ax[1].axvspan(21.5, 31.5, color="#b22222", alpha=0.08)
    ax[1].set_xlabel("sampler step (0 = noise level 80, 31 = noise level 0.002)")
    ax[1].set_ylabel(f"ratio at d = {READ_D}: energy share / area share")
    ax[1].set_title(f"How concentrated near contact the correction is, per step ({len(used)} cases)", fontsize=9)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    figs["energy"] = top / "d35-energy-near-contact.png"
    fig.savefig(figs["energy"], dpi=130)
    plt.close(fig)

    # figure: reading 1, the sheet
    sheet_cases = []
    for k in COUNTS:
        sheet_cases += [c for c in cases if c["k"] == k and c["dist"] is not None][:SHEET_PER_COUNT]
    cols = 3 * len(SHEET_STEPS) + 1
    fig, axs = plt.subplots(len(sheet_cases), cols, figsize=(cols * 1.25, len(sheet_cases) * 1.5))
    for r, c in enumerate(sheet_cases):
        z = np.load(c["rec"])
        for j, i in enumerate(SHEET_STEPS):
            heat = np.sqrt((z["correction"][i].astype(np.float32) ** 2).sum(0))
            for q, (img, lab) in enumerate(((to_pic(z["plain"][i]), "plain sum"), (to_pic(z["corrected"][i]), "corrected"),
                                            (heat, f"max {heat.max():.3f}"))):
                axx = axs[r, 3 * j + q]
                if q == 2:
                    axx.imshow(img, cmap="magma", vmin=0, vmax=max(float(img.max()), 1e-8))
                    axx.contour(c["contact"].astype(float), levels=[0.5], colors="cyan", linewidths=0.5)
                else:
                    axx.imshow(img)
                axx.set_xticks([])
                axx.set_yticks([])
                axx.set_xlabel(lab, fontsize=6, labelpad=1)
                if r == 0:
                    axx.set_title(f"step {i}" if q == 1 else "", fontsize=8)
        axx = axs[r, -1]
        axx.imshow(c["pic"])
        axx.contour(c["contact"].astype(float), levels=[0.5], colors="cyan", linewidths=0.5)
        axx.set_xticks([])
        axx.set_yticks([])
        axx.set_xlabel("finished", fontsize=6, labelpad=1)
        axs[r, 0].set_ylabel(f"count {c['k']}\nseed {c['seed']}", fontsize=7)
    fig.suptitle("Per step: plain sum's guess, corrected guess, correction size per pixel (own scale; cyan: contact pixels of the "
                 "finished picture)", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    figs["sheet"] = top / "d35-sheet.png"
    fig.savefig(figs["sheet"], dpi=150)
    plt.close(fig)

    # reading 3: points to the base python's umap
    pts = top / "d35-umap-points.npz"
    np.savez(pts, x=np.concatenate(umap_x), near=np.asarray(umap_near, np.int8), step=np.asarray(umap_step, np.int8),
             case=np.asarray(umap_case))
    figs["umap"] = top / "d35-umap-hidden.png"
    um = subprocess.run([BASE_PY, "-I", str(Path(__file__).resolve()), "umap", "--points", str(pts), "--out", str(figs["umap"])],
                        capture_output=True, text=True)
    if um.returncode:
        raise SystemExit(f"umap failed: {um.stderr[-2000:]}")
    umap_rec = json.loads(um.stdout.strip().splitlines()[-1])

    out = {"design": "review-experiment-designs.md, D35: where and when the correction acts (commit 0592079f)",
           "prediction": PREDICTION,
           "cases_recorded": len(cases), "cases_with_contact": len(used),
           "cases_without_contact": [f"count-{c['k']}/{c['seed']:06d}" for c in cases if c["dist"] is None],
           "contact_rule": "pixel form of paper1_sample.contact: red pixels with a blue pixel in their 3 x 3 neighbourhood and blue "
                           "pixels with a red pixel in theirs, on the finished picture; distance: Euclidean distance transform, "
                           "within d means distance <= d",
           "energy": "squared correction (corrected guess minus plain sum's guess) summed over the 3 channels, per pixel",
           "reading_2": {"d": list(D_RANGE), "area_share_mean": [round(float(v), 5) for v in mean_ar],
                         "energy_share_mean_by_step": [[round(float(v), 5) for v in row] for row in mean_es],
                         "ratio_by_step_at_d3": [round(float(v), 4) for v in ratio[:, di3]],
                         "median_case_ratio_by_step_at_d3": [round(float(v), 4) for v in med_ratio[:, di3]],
                         "global_early_steps_0_8": {**early, "line": f"ratio at most {GLOBAL_EARLY_MAX}",
                                                    "line_met": early["ratio"] <= GLOBAL_EARLY_MAX},
                         "local_late_steps_22_31": {**late, "line": f"ratio at least {LOCAL_LATE_MIN}",
                                                    "line_met": late["ratio"] >= LOCAL_LATE_MIN},
                         "window_rule": "mean over the window's steps and the cases of the energy share within 3 px, divided by the "
                                        "mean over the cases of the area share within 3 px",
                         "per_count": per_count},
           "reading_3": {**umap_rec, "hidden_layer": HIDDEN_LAYER, "near_px": NEAR_PX, "far_px": FAR_PX,
                         "per_group_per_case_step": UMAP_PER_GROUP, "caption": "distances in the projection are not to scale; it "
                                                                                "shows grouping only"},
           "sheet": {"steps": list(SHEET_STEPS), "cases": [f"count-{c['k']}/{c['seed']:06d}" for c in sheet_cases]},
           "figures": {k: str(v) for k, v in figs.items()}}
    target.write_text(json.dumps(out, indent=1) + "\n")
    r2 = out["reading_2"]
    md = [f"# D35: where and when the correction acts",
          "",
          f"Design: review-experiment-designs.md, D35 (commit 0592079f). Recipe: D13's first try, recording at each of the 32 steps. "
          f"{len(cases)} cases (the first 32 seeds of each count), {len(used)} with a red-blue contact pixel in the finished picture.",
          "",
          "## Reading 2: correction energy near contact, at d = 3 pixels",
          "",
          "Energy is the squared correction (corrected guess minus plain sum's guess) summed over channels. Energy share is the part "
          "of it within 3 pixels of the nearest red-blue contact in the finished picture; area share is the part of the picture "
          "within 3 pixels, which is what an evenly spread correction would give. Ratio = energy share / area share.",
          "",
          "| Window | Energy share | Area share | Ratio | Per-step ratio, min to max | Line | Met |",
          "|---|---|---|---|---|---|---|",
          f"| Steps 0 to 8 | {early['energy_share']} | {early['area_share']} | {early['ratio']} | {early['per_step_ratio_min']} to "
          f"{early['per_step_ratio_max']} | at most {GLOBAL_EARLY_MAX} | {r2['global_early_steps_0_8']['line_met']} |",
          f"| Steps 22 to 31 | {late['energy_share']} | {late['area_share']} | {late['ratio']} | {late['per_step_ratio_min']} to "
          f"{late['per_step_ratio_max']} | at least {LOCAL_LATE_MIN} | {r2['local_late_steps_22_31']['line_met']} |",
          "",
          "Per-step ratio at d = 3, steps 0 to 31: " + ", ".join(f"{v:g}" for v in r2["ratio_by_step_at_d3"]),
          "",
          "| Count | Cases | Early ratio | Late ratio |",
          "|---|---|---|---|"]
    md += [f"| {k} | {v['cases']} | {v['early_0_8']['ratio']} | {v['late_22_31']['ratio']} |" for k, v in per_count.items()]
    md += ["",
           f"Prediction (registered): {PREDICTION}.",
           "",
           "## Figures",
           "",
           f"- Sheet (reading 1): plain sum's guess, corrected guess and correction heat map at steps {', '.join(map(str, SHEET_STEPS))} "
           f"for {len(sheet_cases)} cases, beside the finished picture: `{figs['sheet']}`",
           f"- Energy near contact (reading 2): left, energy share against d (1 to 10 pixels), one line per step, area share dashed; "
           f"right, the ratio at d = 3 against step with both lines: `{figs['energy']}`",
           f"- UMAP of the last hidden layer (reading 3): {umap_rec['points']} pixels ({umap_rec['near']} within {NEAR_PX} px of contact, "
           f"{umap_rec['far']} more than {FAR_PX} px away), coloured by near or far and by step. Distances in the projection are not "
           f"to scale; it shows grouping only: `{figs['umap']}`",
           ""]
    (top / "d35-read.md").write_text("\n".join(md))
    print(json.dumps({"early": early, "late": late, "cases_with_contact": len(used), "umap": umap_rec}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# read-b: D35b, the seam against other object edges (review-experiment-designs.md, 'D35b, written before it is computed', commit
# 62070bcc). CPU, on D35's saved recordings; nothing is sampled. Fixed here before any number:
#   colour masks   paper1_sample.colour_masks of the finished picture against the mean empty scene (the masks the pixel contact
#                  rule uses): red where foreground and R - B > 0.1, blue where foreground and B - R > 0.1.
#   contact        D35's contact pixels (contact_pixels above); dc = Euclidean distance to the nearest contact pixel.
#   object edge    EDGE_RULE: a red pixel with at least one pixel of its 3 x 3 neighbourhood not red (red minus its 3 x 3 erosion,
#                  pixels outside the picture counted as not red), and the same for blue; the edge set is the union of the two.
#   far edge       edge pixels with dc > FAR_EDGE_PX (6).
#   seam band      pixels with dc <= BAND_PX (3).
#   edge band      pixels within BAND_PX (3) of a far-edge pixel (Euclidean). Every such pixel has dc > 3, so the bands are disjoint
#                  (checked per case).
#   quantity       per case and step, each band's energy per pixel as a share of the case's energy at that step (energy: squared
#                  correction summed over channels); per step, ratio = mean over cases of the seam band's per-pixel share / mean over
#                  cases of the edge band's per-pixel share (D35's aggregation); the median of per-case ratios beside it.
#   cases          D35's 61 cases with a contact pixel; a case with no far-edge pixel has no edge band and is left out (counted).
#   lines          late (steps 22 to 31), window ratio = mean over the window's steps and cases of the seam per-pixel share / the
#                  same for the edge band: 'seam-specific late' at least SEAM_LATE_MIN (3), 'edge-wide late' at most EDGE_WIDE_MAX
#                  (1.5), between: inconclusive. The same lines are reported at steps 0 to 8, deciding nothing.
FAR_EDGE_PX, BAND_PX = 6, 3
SEAM_LATE_MIN, EDGE_WIDE_MAX = 3.0, 1.5
EDGE_RULE = ("object edge: a red pixel with at least one pixel of its 3 x 3 neighbourhood not red (red minus its 3 x 3 erosion, "
             "outside the picture counted as not red), and the same for blue; union of the two")
PREDICTION_B = "about 3 to 5 late, about 1 to 2 early"


def object_edges(pic01, empty):
    import torch
    sys.path.insert(0, str(HERE))
    import paper1_sample as ps
    from scipy import ndimage
    red, blue = ps.colour_masks(torch.from_numpy(pic01)[None], empty)
    out = np.zeros((64, 64), bool)
    for m in (red[0].numpy(), blue[0].numpy()):
        out |= m & ~ndimage.binary_erosion(m, structure=np.ones((3, 3), bool), border_value=0)
    return out


def line_b(r):
    return "seam-specific late" if r >= SEAM_LATE_MIN else ("edge-wide late" if r <= EDGE_WIDE_MAX else "inconclusive")


def cmd_read_b(argv):
    import torch
    from PIL import Image
    from scipy import ndimage
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    top = resolve(a.run)
    paths = {n: top / n for n in ("d35b-read.json", "d35b-read.md", "d35b-seam-against-edges.png")}
    for p in paths.values():
        if p.exists():
            raise SystemExit(f"{p} exists; refusing to overwrite")
    d35 = json.loads((top / "d35-read.json").read_text())
    empty = torch.load(MEAN_EMPTY, map_location="cpu")
    seam, edge, kept, no_edge = [], [], [], []
    for k in COUNTS:
        for s in first_seeds(k, RECORD_ROWS):
            pic = np.asarray(Image.open(top / f"c{k}" / f"count-{k}" / f"{s:06d}.png").convert("RGB")).astype(np.float32) / 255.0
            con = contact_pixels(pic, empty)
            if not con.any():
                continue
            dc = ndimage.distance_transform_edt(~con)
            far = object_edges(pic, empty) & (dc > FAR_EDGE_PX)
            name = f"count-{k}/{s:06d}"
            if not far.any():
                no_edge.append(name)
                continue
            sb = dc <= BAND_PX
            eb = ndimage.distance_transform_edt(~far) <= BAND_PX
            if (sb & eb).any():
                raise SystemExit(f"{name}: the seam and edge bands overlap")
            corr = np.load(top / f"c{k}" / "recordings" / f"count-{k}" / f"{s:06d}.npz")["correction"].astype(np.float32)
            energy = (corr ** 2).sum(1)
            tot = energy.reshape(STEPS, -1).sum(1)
            seam.append((energy * sb).reshape(STEPS, -1).sum(1) / tot / sb.sum())
            edge.append((energy * eb).reshape(STEPS, -1).sum(1) / tot / eb.sum())
            kept.append({"case": name, "seam_band_pixels": int(sb.sum()), "edge_band_pixels": int(eb.sum()),
                         "far_edge_pixels": int(far.sum())})
    n_contact = len(kept) + len(no_edge)
    if n_contact != d35["cases_with_contact"]:
        raise SystemExit(f"{n_contact} cases with contact, D35 read {d35['cases_with_contact']}")
    seam, edge = np.array(seam), np.array(edge)                    # (cases, 32)
    ratio = seam.mean(0) / edge.mean(0)
    med = np.median(seam / edge, 0)

    def window(steps):
        r = float(seam[:, list(steps)].mean() / edge[:, list(steps)].mean())
        return {"seam_per_pixel_share": float(seam[:, list(steps)].mean()), "edge_per_pixel_share": float(edge[:, list(steps)].mean()),
                "ratio": round(r, 4), "per_step_ratio_min": round(float(ratio[list(steps)].min()), 4),
                "per_step_ratio_max": round(float(ratio[list(steps)].max()), 4), "line": line_b(r)}
    late, early = window(LATE_STEPS), window(EARLY_STEPS)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(range(STEPS), ratio, "o-", color="#1f4e79", label="mean seam per-pixel share / mean edge per-pixel share")
    ax.plot(range(STEPS), med, "s:", color="#888888", ms=3, label="median of per-case ratios")
    ax.axhline(SEAM_LATE_MIN, color="#b22222", ls="--", lw=1, label=f"seam-specific line ({SEAM_LATE_MIN:g})")
    ax.axhline(EDGE_WIDE_MAX, color="#2e8b57", ls="--", lw=1, label=f"edge-wide line ({EDGE_WIDE_MAX:g})")
    ax.axhline(1.0, color="k", lw=0.5)
    ax.axvspan(-0.5, 8.5, color="#888888", alpha=0.08)
    ax.axvspan(21.5, 31.5, color="#b22222", alpha=0.08)
    ax.set_xlabel("sampler step (0 = noise level 80, 31 = noise level 0.002); shaded: steps 0-8 and 22-31")
    ax.set_ylabel("correction energy per pixel: seam band / edge band")
    ax.set_title(f"Within {BAND_PX} px of contact against within {BAND_PX} px of object edges more than {FAR_EDGE_PX} px from "
                 f"contact ({len(kept)} cases)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(paths["d35b-seam-against-edges.png"], dpi=130)
    plt.close(fig)
    out = {"design": "review-experiment-designs.md, D35b: the seam against other object edges (commit 62070bcc)",
           "prediction": PREDICTION_B, "edge_rule": EDGE_RULE, "far_edge_px": FAR_EDGE_PX, "band_px": BAND_PX,
           "colour_masks": "paper1_sample.colour_masks of the finished picture against the mean empty scene (the pixel contact rule's)",
           "aggregation": "per case and step, band energy per pixel as a share of the case's energy at that step; ratio = mean over "
                          "cases of the seam band's / mean over cases of the edge band's",
           "cases_with_contact": n_contact, "cases_read": len(kept), "cases_without_far_edge": no_edge,
           "late_steps_22_31": late, "early_steps_0_8_deciding_nothing": early,
           "lines": {"seam-specific late": f"ratio at least {SEAM_LATE_MIN}", "edge-wide late": f"ratio at most {EDGE_WIDE_MAX}",
                     "inconclusive": "between"},
           "ratio_by_step": [round(float(v), 4) for v in ratio], "median_case_ratio_by_step": [round(float(v), 4) for v in med],
           "band_pixels_mean": {"seam": float(np.mean([c["seam_band_pixels"] for c in kept])),
                                "edge": float(np.mean([c["edge_band_pixels"] for c in kept]))},
           "cases": kept, "figure": str(paths["d35b-seam-against-edges.png"])}
    paths["d35b-read.json"].write_text(json.dumps(out, indent=1) + "\n")
    md = ["# D35b: the seam against other object edges", "",
          f"Design: review-experiment-designs.md, D35b (commit 62070bcc). D35's recordings, {len(kept)} of its {n_contact} cases with "
          f"a contact pixel ({len(no_edge)} have no object edge more than {FAR_EDGE_PX} px from contact).", "",
          f"Ratio: correction energy per pixel within {BAND_PX} px of contact, divided by correction energy per pixel within "
          f"{BAND_PX} px of object edges more than {FAR_EDGE_PX} px from any contact. {EDGE_RULE}.", "",
          "| Steps | Ratio | Per-step range | Line read |", "|---|---|---|---|",
          f"| 22 to 31 | {late['ratio']} | {late['per_step_ratio_min']} to {late['per_step_ratio_max']} | {late['line']} |",
          f"| 0 to 8 (deciding nothing) | {early['ratio']} | {early['per_step_ratio_min']} to {early['per_step_ratio_max']} | "
          f"{early['line']} |", "",
          "Per-step ratio, steps 0 to 31: " + ", ".join(f"{v:g}" for v in out["ratio_by_step"]), "",
          f"Prediction (registered): {PREDICTION_B}.", "",
          f"Figure: `{paths['d35b-seam-against-edges.png']}`", ""]
    paths["d35b-read.md"].write_text("\n".join(md))
    print(json.dumps({"late": late, "early": early, "cases_read": len(kept), "cases_without_far_edge": len(no_edge)}), flush=True)


def cmd_umap(argv):
    """Base miniforge python (umap 0.5.12): fits the projection and draws it; prints one JSON line."""
    import umap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    z = np.load(a.points)
    x, near, step = z["x"], z["near"], z["step"]
    emb = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=UMAP_SEED).fit_transform(x)
    order = np.random.default_rng(UMAP_SEED).permutation(len(x))
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    ax[0].scatter(emb[order, 0], emb[order, 1], c=np.where(near[order] == 1, "#d62728", "#7f7f7f"), s=1.5, alpha=0.5, linewidths=0)
    ax[0].scatter([], [], c="#d62728", s=10, label=f"within {NEAR_PX} px of contact ({int((near == 1).sum())})")
    ax[0].scatter([], [], c="#7f7f7f", s=10, label=f"more than {FAR_PX} px away ({int((near == 0).sum())})")
    ax[0].legend(fontsize=8, markerscale=2)
    ax[0].set_title("Coloured by near or far from a red-blue contact", fontsize=9)
    sc = ax[1].scatter(emb[order, 0], emb[order, 1], c=step[order], cmap="viridis", s=1.5, alpha=0.5, linewidths=0)
    fig.colorbar(sc, ax=ax[1], label="sampler step")
    ax[1].set_title("Coloured by sampler step", fontsize=9)
    for axx in ax:
        axx.set_xticks([])
        axx.set_yticks([])
    fig.suptitle("UMAP of the correction network's last hidden layer (192 values per pixel). Distances in the projection are not to "
                 "scale; it shows grouping only.", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(a.out, dpi=130)
    print(json.dumps({"points": int(len(x)), "near": int((near == 1).sum()), "far": int((near == 0).sum()), "umap": umap.__version__,
                      "n_neighbors": 30, "min_dist": 0.1, "random_state": UMAP_SEED, "figure": a.out}))


def main():
    argv = sys.argv[1:]
    if not argv:
        raise SystemExit("usage: paper1_d35_where.py record|identity|read|umap ...")
    cmd = {"record": cmd_record, "identity": cmd_identity, "read": cmd_read, "read-b": cmd_read_b, "umap": cmd_umap}.get(argv[0])
    if cmd is None:
        raise SystemExit(f"unknown command {argv[0]}")
    cmd(argv[1:])


if __name__ == "__main__":
    main()
