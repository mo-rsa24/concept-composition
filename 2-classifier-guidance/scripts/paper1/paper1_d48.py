#!/usr/bin/env python3
"""Paper 1, design D48: a Langevin corrector on Coloured MNIST, D44's networks, sampling only
(artifacts/notes/paper-1-investigation/review-experiment-designs.md, section "2026-12-08 01:15 UTC: D48, a Langevin corrector on
Coloured MNIST (D44's networks, sampling only)", commits 27cf0fe6 and 3eb04a5c; the owner's yes at a57122ae). The question, the arms,
the corrector setting, the identity, the bars and the prediction are the design's and are copied into the constants below before any
picture is drawn; this file writes numbers and the comparisons against the bars, not a verdict. It imports paper1_d44.py and
paper1_sample.py and changes neither (paper1_sample.push_corrector's noise takes x's own shape, a change tested in
tests/test_paper1_sample.py to leave 64 by 64 draws identical).

What is reused, unchanged: D44's five networks (the digit, colour and unconditioned experts' final snapshots, the correction's
interaction.pt, the joint model's read snapshot), its seeds (paper1-d44-splits.json), its starting noise, its 32-step Heun sampler, its
denoisers (the correction applied twice per evaluation), its scorer, FID network and real references, and D5b's copying measure.

The corrector (the design's, fixed): paper1_sample.push_corrector as Heun's after_step hook. After Heun step i lands at sigma_{i+1} above
0, K steps x <- x + eta (D(x, sigma) - x) / sigma^2 + sqrt(2 eta) z with eta = 0.05 sigma^2 (CORRECTOR_SIZE), D the system's own
denoiser at that sigma (the same function the Heun steps call), z from a CPU generator seeded 200,000 + the picture's seed, drawn at
x's shape (3, 32, 32). K is 0, 5 or 20; one step size; no sweep.

Arms: the correction at K = 20 and the plain sum at K = 20 (the control, deciding nothing). The registered design also had K = 5 and
the joint model's corrector arms; the owner's trim, before any picture, to cut cost, dropped them (relayed by the supervisor; design file
section "2026-12-08 01:40 UTC: D48 trimmed by the owner before any picture was drawn", commit f63e45c4). K = 0 is D44's own
pictures (paper1-d44-samples), not drawn again, and the joint model's K = 0 stays in the read beside.
Unseen half: D44's 50 unseen combinations x 100 seeds (5,000 per arm). Seen half: D44's 50 seen combinations x the first 20 seeds of
each (1,000 per arm). Each combination's seeds are drawn as one batch, as D44 drew them. The bar is the correction at K = 20 against
K = 0; with one K read, the interval stays at 97.5 percent as registered.

Identity, before any arm: with K = 0, this file's sampling path reproduces D44's saved pictures exactly at the 8 identity seeds
(paper1-d44-splits.json's identity_seeds) for each of the three systems; each identity combination is drawn whole (its 100 seeds, as D44
drew it) and all 100 are compared and reported, the pass resting on the 8. The identity job also draws 4 seeds of each sampled
system at K = 20 (deciding nothing): finite pictures and the evaluation count 63 + 31 K.

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/<run>/; nothing is overwritten):
  identity   the identity above; identity.json; exits 1 if any of the 24 identity pictures differs
  sample     --system plain | corr, --set unseen | seen, --k 20; refuses until the identity has passed; --resume reloads
             finished combinations and redraws a cut-off one whole, checking the pictures already written. Added for D50's
             stage B (review-experiment-designs.md, "2026-12-09 14:20 UTC: D50", commit daf97757): --k 50 is allowed beside 20,
             --size sets the corrector step as a fraction of sigma^2 (default 0.05, D48's), --per-combination N keeps the first N
             seeds of each combination (drawn as one batch of N), and --combinations N keeps the first N combinations (D50's
             identity only). With none of them given the command draws what it drew for D48.
  wait       waits until the named runs' npz files exist (so a job can run the read once the other arms finish)
  read       every number the design names, the bars' comparisons, the prediction beside
Usage: launch_d48.sh holds the real lines.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_d44 as d44  # noqa: E402

ROOT = ps.PAPER1_ROOT
SAMPLE_RUN, READ_RUN = "paper1-d48-samples", "paper1-d48-read"
D44_SAMPLES = ROOT / d44.SAMPLE_RUN                    # paper1-d44-samples: K = 0
D44_READ = ROOT / d44.READ_RUN / "d44-read.json"
CORR_PATH = ROOT / d44.TRAIN_RUN / "corr" / "interaction.pt"
SYSTEMS = ("plain", "corr", "joint")                   # the identity and the K = 0 read
ARM_SYSTEMS = ("corr", "plain")                         # sampled at K > 0 (the owner's trim)
NETS_PER_EVALUATION = {"plain": 3, "corr": 3 + d44.APPLICATIONS, "joint": 1}

# The design, copied before any picture is drawn
K_VALUES = (20,)                                       # K = 0 is D44's pictures; K = 5 dropped by the owner's trim
SAMPLE_K = (20, 50)                                    # sample also draws K = 50 for D50's stage B; the read stays at K_VALUES
CORRECTOR_SIZE = 0.05                                  # eta = 0.05 sigma^2, the squares toy's size
assert ps.CORRECTOR_SIZE == CORRECTOR_SIZE and ps.CORRECTOR_SEED_OFFSET == 200000
SEEN_PER_COMBO = 20                                    # the seen half: the first 20 seeds of each seen combination
SEALED = (90000, 91999)                                # never sampled
SMOKE_SEEDS, SMOKE_K = 4, 20                           # the identity job's corrector smoke, deciding nothing

#   "Each K against K = 0 on the unseen both-right share, bootstrap over the 50 combinations, intervals at 97.5 percent since two K
#    values are read. Supports the corrector: at some K, ahead by at least 0.05 with the interval above 0, unseen FID no more than 10
#    percent above 7.517 (at most 8.27), and seen both-right no more than 0.05 below the same 1,000 seeds at K = 0. Against: at some
#    K, behind by at least 0.05 with the interval below 0. Null: otherwise."
BAR_LEAD = 0.05
BAR_INTERVAL = 97.5                                    # percent; percentiles 1.25 and 98.75
BAR_FID_BASE = 7.517                                   # D44's correction, unseen FID
BAR_FID_RATIO = 1.10
BAR_FID_MAX = BAR_FID_RATIO * BAR_FID_BASE             # 8.2687 (the design rounds it to 8.27)
BAR_SEEN_DROP = 0.05
COPY_LIMIT = 0.10                                      # D14 and D30's rule: above this a system's result cannot carry a claim
BOOTSTRAP, BOOTSTRAP_SEED = 10000, 4801
BAR_TEXT = ("Each K against K = 0 on the unseen both-right share, bootstrap over the 50 combinations, intervals at 97.5 percent. "
            "Supports the corrector: at some K, ahead by at least 0.05 with the interval above 0, unseen FID no more than 10 percent "
            "above 7.517 (at most 8.27), and seen both-right no more than 0.05 below the same 1,000 seeds at K = 0. Against: at some K, "
            "behind by at least 0.05 with the interval below 0. Null: otherwise.")
PREDICTION = ("Null, about 0.6 chance, the correction within 0.03 of 0.596 at both K; supports about 0.25; against about 0.15. Plain "
              "sum within 0.03 of 0.380; joint model within 0.01 of 0.987. A surprise is the correction at 0.75 or more at K = 20.")
SURPRISE_AT = 0.75


def evaluations_per_picture(k):
    return 2 * ps.STEPS - 1 + (ps.STEPS - 1) * k       # 63 + 31 K


# ---------------------------------------------------------------------------------------------------------------------------------------
# seeds


def seeds_of(setname):
    """[(digit, colour, seed)] for one set: D44's unseen seeds whole, D44's seen seeds cut to the first 20 of each combination."""
    rows = [tuple(r) for r in json.loads(d44.SPLITS_JSON.read_text())["seeds"][setname]]
    if setname == "seen":
        by = {}
        for d, c, s in rows:
            by.setdefault((d, c), []).append(s)
        keep = {(d, c): set(sorted(v)[:SEEN_PER_COMBO]) for (d, c), v in by.items()}
        rows = [(d, c, s) for d, c, s in rows if s in keep[(d, c)]]
    bad = [s for _, _, s in rows if SEALED[0] <= s <= SEALED[1] or SEALED[0] <= s + ps.CORRECTOR_SEED_OFFSET <= SEALED[1]]
    if bad:
        raise SystemExit(f"seeds in the sealed range {SEALED}: {bad[:5]}")
    return rows


def combos_of(rows):
    return sorted({(d, c) for d, c, _ in rows})


def cut(rows, per_combination=0, combinations=0):
    """D50: the first per_combination seeds of each combination (sorted), then the first `combinations` combinations; 0 keeps all."""
    if per_combination:
        by = {}
        for d, c, s in rows:
            by.setdefault((d, c), []).append(s)
        keep = {(d, c): set(sorted(v)[:per_combination]) for (d, c), v in by.items()}
        rows = [(d, c, s) for d, c, s in rows if s in keep[(d, c)]]
    if combinations:
        first = set(combos_of(rows)[:combinations])
        rows = [(d, c, s) for d, c, s in rows if (d, c) in first]
    return rows


# ---------------------------------------------------------------------------------------------------------------------------------------
# sampling


class Counted:
    """The system's denoiser, counting evaluations (each is one call over the whole batch)."""

    def __init__(self, f):
        self.f, self.calls = f, 0

    def __call__(self, x, s, step, second=False):
        self.calls += 1
        return self.f(x, s, step, second)


def draw(den, seeds, k, size=CORRECTOR_SIZE):
    """D44's draw (its starting noise, 32-step Heun) with push_corrector as the after-step hook at K > 0; at K = 0 no hook."""
    hook = ps.push_corrector(den, seeds, k, size) if k > 0 else None
    return ps.heun(den, d44.starting_noise(seeds), ps.sigmas(), after_step=hook)


def load_system(system):
    """(make_denoiser(digit, colour, n), network paths) for one system, D44's networks."""
    if system in ("plain", "corr"):
        nets, paths = d44.load_experts()
        if system == "plain":
            return (lambda d, c, n: d44.plain_denoiser(nets, d, c, n)), paths
        model, _ = d44.load_delta(CORR_PATH)
        return (lambda d, c, n: d44.corr_denoiser(nets, model, d, c, n)), paths + [str(CORR_PATH)]
    ps.use_edm2(d44.EDM2_DIR)
    net_path = Path(json.loads((ROOT / d44.TRAIN_RUN / "joint" / "validation.json").read_text())["read_snapshot"])
    net, _ = ps.load_net(net_path)
    return (lambda d, c, n: d44.joint_denoiser(net, d, c, n)), [str(net_path)]


def d44_png(system, setname, d, c, s):
    return np.asarray(Image.open(D44_SAMPLES / system / setname / f"d{d}c{c}" / f"{s:06d}.png").convert("RGB"))


@torch.no_grad()
def cmd_identity(args):
    folder = d44.new_folder(args.run)
    out = folder / "identity.json"
    if out.exists():
        if json.loads(out.read_text())["identity_passes"]:
            print(json.dumps({"already_passed": str(out)}), flush=True)
            return
        raise SystemExit(f"{out} records a failed identity")
    unseen = seeds_of("unseen")
    ident = [tuple(r) for r in json.loads(d44.SPLITS_JSON.read_text())["identity_seeds"]]
    res = {"rule": "K = 0 through paper1_d48.draw: each identity combination drawn whole (its 100 unseen seeds, one batch, as D44 drew "
                   "it); the pass rests on the 8 identity seeds' pictures equal byte for byte to D44's saved PNGs, all 100 reported",
           "identity_seeds": ident, "systems": {}, "device": ps.device_name()}
    passes = True
    for system in SYSTEMS:
        make, paths = load_system(system)
        rows, n_equal, n_all = [], 0, 0
        for d, c, s0 in ident:
            ss = sorted(s for dd, cc, s in unseen if (dd, cc) == (d, c))
            den = Counted(make(d, c, len(ss)))
            imgs = d44.crop28(d44.decode(draw(den, ss, 0)))
            eq = [bool(np.array_equal(im, d44_png(system, "unseen", d, c, s))) for s, im in zip(ss, imgs)]
            same = eq[ss.index(s0)]
            passes &= same
            n_equal += sum(eq)
            n_all += len(eq)
            rows.append({"digit": d, "colour": c, "seed": s0, "identity_seed_equal": same, "batch_equal": f"{sum(eq)}/{len(eq)}",
                         "evaluations_per_picture": den.calls})
        if system not in ARM_SYSTEMS:
            res["systems"][system] = {"networks": paths, "rows": rows, "all_batch_pictures_equal": f"{n_equal}/{n_all}",
                                      "identity_seeds_equal": sum(r["identity_seed_equal"] for r in rows)}
            print(json.dumps({system: res["systems"][system]["all_batch_pictures_equal"]}), flush=True)
            continue
        smoke_seeds = sorted(s for dd, cc, s in unseen if (dd, cc) == ident[0][:2])[:SMOKE_SEEDS]
        den = Counted(make(ident[0][0], ident[0][1], len(smoke_seeds)))
        t0 = time.time()
        xk = draw(den, smoke_seeds, SMOKE_K)
        smoke_imgs = d44.crop28(d44.decode(xk))
        res["systems"][system] = {
            "networks": paths, "rows": rows, "identity_seeds_equal": sum(r["identity_seed_equal"] for r in rows),
            "all_batch_pictures_equal": f"{n_equal}/{n_all}",
            "corrector_smoke": {"k": SMOKE_K, "seeds": smoke_seeds, "finite": bool(torch.isfinite(xk).all()),
                                "evaluations_per_picture": den.calls, "expected": evaluations_per_picture(SMOKE_K),
                                "seconds": round(time.time() - t0, 2),
                                "pixels_changed_from_d44": [int((im.astype(int) != d44_png(system, "unseen", ident[0][0], ident[0][1], s)
                                                                 .astype(int)).sum()) for s, im in zip(smoke_seeds, smoke_imgs)]}}
        print(json.dumps({system: {k: v for k, v in res["systems"][system].items() if k != "rows"}}), flush=True)
    res["identity_passes"] = bool(passes)
    d44.write_json(out, res)
    print(json.dumps({"identity_passes": passes}), flush=True)
    if not passes:
        raise SystemExit("identity failed: K = 0 does not reproduce D44's pictures")


@torch.no_grad()
def cmd_sample(args):
    if args.k not in SAMPLE_K:
        raise SystemExit(f"--k must be one of {SAMPLE_K}; K = 0 is D44's own pictures")
    if not args.size > 0:
        raise SystemExit("--size must be above 0")
    ident = ROOT / SAMPLE_RUN / "identity" / "identity.json"
    if not ident.exists() or not json.loads(ident.read_text())["identity_passes"]:
        raise SystemExit("the identity has not passed")
    folder = d44.new_folder(args.run)
    setdir = folder / args.set
    if (folder / f"{args.set}.npz").exists():
        print(json.dumps({"already_sampled": str(folder / args.set)}), flush=True)
        return
    if setdir.exists() and any(setdir.iterdir()) and not args.resume:
        raise SystemExit(f"{setdir} already holds files; --resume continues it without overwriting")
    seeds = cut(seeds_of(args.set), args.per_combination, args.combinations)
    make, paths = load_system(args.system)
    resumed = {"combinations_reloaded": 0, "combinations_redrawn_with_files_present": 0, "files_present_checked": 0,
               "files_present_differing": 0, "unreadable_files_moved_aside": []}
    pics, rows, calls, begin = [], [], set(), time.time()
    for d, c in combos_of(seeds):
        ss = sorted(s for dd, cc, s in seeds if (dd, cc) == (d, c))
        sub = setdir / f"d{d}c{c}"
        present = {}
        for s in ss:
            f = sub / f"{s:06d}.png"
            if f.exists():
                try:
                    present[s] = np.asarray(Image.open(f).convert("RGB"))
                except Exception:
                    f.rename(f.with_suffix(".png.unreadable"))
                    resumed["unreadable_files_moved_aside"].append(str(f))
        if len(present) == len(ss):
            pics.append(np.stack([present[s] for s in ss]))
            rows += [(d, c, s) for s in ss]
            resumed["combinations_reloaded"] += 1
            continue
        den = Counted(make(d, c, len(ss)))
        imgs = d44.crop28(d44.decode(draw(den, ss, args.k, args.size)))
        calls.add(den.calls)
        sub.mkdir(parents=True, exist_ok=True)
        if present:
            resumed["combinations_redrawn_with_files_present"] += 1
        for s, im in zip(ss, imgs):
            if s in present:
                resumed["files_present_checked"] += 1
                resumed["files_present_differing"] += int(not np.array_equal(present[s], im))
            else:
                Image.fromarray(im, "RGB").save(sub / f"{s:06d}.png")
        if resumed["files_present_differing"]:
            raise SystemExit(f"a redrawn picture differs from the one written before in {sub}; nothing more is written")
        pics.append(imgs)
        rows += [(d, c, s) for s in ss]
        print(json.dumps({"combination": [d, c], "pictures": len(ss), "seconds": round(time.time() - begin, 1)}), flush=True)
    arr = np.concatenate(pics)
    r = np.array(rows)
    np.savez(folder / f"{args.set}.npz", pictures=arr, digit=r[:, 0], colour=r[:, 1], seed=r[:, 2])
    if calls and calls != {evaluations_per_picture(args.k)}:
        raise SystemExit(f"evaluations per picture {sorted(calls)}, expected {evaluations_per_picture(args.k)}")
    d44.write_json(folder / f"{args.set}-timing.json", {
        "system": args.system, "set": args.set, "k": args.k, "corrector_size": args.size, "pictures": int(len(arr)),
        "per_combination": args.per_combination or None, "combinations": args.combinations or None,
        "networks": paths, "evaluations_per_picture": evaluations_per_picture(args.k),
        "network_calls_per_picture": evaluations_per_picture(args.k) * NETS_PER_EVALUATION[args.system],
        "resume": resumed if args.resume else None, "seconds": round(time.time() - begin, 1), "device": ps.device_name()})
    print(json.dumps({"system": args.system, "set": args.set, "k": args.k, "size": args.size, "pictures": int(len(arr)),
                      "seconds": round(time.time() - begin, 1)}), flush=True)


def cmd_wait(args):
    need = [ROOT / p for p in args.files.split(",")]
    end = time.time() + args.hours * 3600
    while True:
        missing = [str(p) for p in need if not p.exists()]
        if not missing:
            print(json.dumps({"all_present": len(need)}), flush=True)
            return
        if time.time() > end:
            raise SystemExit(f"still missing after {args.hours} hours: {missing}")
        time.sleep(300)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the read


def arm_pictures(system, k, setname, rows):
    """(pictures, digit, colour, seed) in the order of rows; K = 0 from D44's npz, K > 0 from D48's."""
    f = (D44_SAMPLES / system if k == 0 else ROOT / SAMPLE_RUN / f"{system}-k{k}") / f"{setname}.npz"
    z = np.load(f)
    at = {int(s): i for i, s in enumerate(z["seed"])}
    idx = np.array([at[s] for _, _, s in rows])
    if not (np.array_equal(z["digit"][idx], [d for d, _, _ in rows]) and np.array_equal(z["colour"][idx], [c for _, c, _ in rows])):
        raise SystemExit(f"{f}: labels do not match the seeds")
    return z["pictures"][idx]


def cmd_read(args):
    folder = d44.new_folder(args.run)
    if (folder / "d48-read.json").exists():
        raise SystemExit("d48-read.json exists")
    torch.backends.cuda.matmul.allow_tf32 = False           # the copying distances' matrix products in full float32, as D44's read
    sc = json.loads((ROOT / d44.DATA_RUN / "scorer" / "scorer-check.json").read_text())
    fc = json.loads((ROOT / d44.DATA_RUN / "fid-check" / "fid-check.json").read_text())
    ident = json.loads((ROOT / SAMPLE_RUN / "identity" / "identity.json").read_text())
    if not (sc["scorer_check_passes"] and fc["passes"] and ident["identity_passes"]):
        raise SystemExit("the scorer check, the FID check or the identity has not passed")
    rows = {s: seeds_of(s) for s in ("unseen", "seen")}
    combos = {s: combos_of(rows[s]) for s in rows}
    lab = {s: (np.array([d for d, _, _ in rows[s]]), np.array([c for _, c, _ in rows[s]])) for s in rows}
    scorer = d44.load_scorer()
    data = d44.load_data()
    train28 = data["train_x"][data["train_idx"]]
    threshold = float(d44.nearest_rms(data["train_x"][data["val_idx"][:d44.COPY_HELD_OUT]], train28).min())
    net = d44.inception()
    ref_a = d44.features(net, data["test_unseen_x"][data["fid_half_a"]])
    floor = d44.fid(ref_a, d44.features(net, data["test_unseen_x"][data["fid_half_b"]]))
    boot = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(combos["unseen"]), size=(BOOTSTRAP, len(combos["unseen"])))
    lo_q, hi_q = (100 - BAR_INTERVAL) / 2, 100 - (100 - BAR_INTERVAL) / 2
    res = {"design": "review-experiment-designs.md, D48 (commits 27cf0fe6, 3eb04a5c; owner's yes a57122ae)", "bars": BAR_TEXT,
           "prediction": PREDICTION, "scorer_check_passes": sc["scorer_check_passes"], "fid_check": fc,
           "identity": {"passes": ident["identity_passes"],
                        "per_system": {s: v["all_batch_pictures_equal"] for s, v in ident["systems"].items()}},
           "corrector": {"function": "paper1_sample.push_corrector", "size": CORRECTOR_SIZE, "k_values": [0, *K_VALUES],
                         "noise": "one CPU generator per seed, seeded 200,000 + seed, drawn at (3, 32, 32)"},
           "copy_threshold": round(threshold, 5), "fid_floor_unseen": round(floor, 3),
           "bootstrap": f"{BOOTSTRAP} resamples of the 50 unseen combinations (seed {BOOTSTRAP_SEED}), percentile interval at "
                        f"{BAR_INTERVAL} percent ({lo_q}, {hi_q}), the same resamples for every comparison",
           "arms": {}}
    per, both_by, pics_by = {}, {}, {}
    for system in SYSTEMS:
        for k in ((0, *K_VALUES) if system in ARM_SYSTEMS else (0,)):
            arm = {}
            for setname in ("unseen", "seen"):
                x = arm_pictures(system, k, setname, rows[setname])
                dg, co = lab[setname]
                pd_, pc_ = d44.score(scorer, x)
                both = (pd_ == dg) & (pc_ == co)
                share = d44.per_combo_shares(both, dg, co, combos[setname])
                near = d44.nearest_rms(x, train28)
                arm[setname] = {"pictures": int(len(x)), "both_right": round(float(both.mean()), 5),
                                "digit_right": round(float((pd_ == dg).mean()), 5), "colour_right": round(float((pc_ == co).mean()), 5),
                                "no_stroke": int((pc_ == -1).sum()), "copying_share": round(float((near < threshold).mean()), 5)}
                both_by[(system, k, setname)] = both
                pics_by[(system, k, setname)] = x
                if setname == "unseen":
                    per[(system, k)] = share
                    arm[setname]["both_right_interval_over_combinations"] = [
                        round(float(np.percentile(share[boot].mean(1), q)), 5) for q in (lo_q, hi_q)]
                    arm[setname]["fid"] = round(d44.fid(d44.features(net, x), ref_a), 3)
            arm["evaluations_per_picture"] = evaluations_per_picture(k)
            arm["network_calls_per_picture"] = evaluations_per_picture(k) * NETS_PER_EVALUATION[system]
            if k > 0:
                arm["paired_with_d44_same_seed"] = {}
                for setname in ("unseen", "seen"):
                    b0, bk = both_by[(system, 0, setname)], both_by[(system, k, setname)]
                    x0, xk = pics_by[(system, 0, setname)], pics_by[(system, k, setname)]
                    arm["paired_with_d44_same_seed"][setname] = {
                        "wrong_at_0_right_at_k": int((~b0 & bk).sum()), "right_at_0_wrong_at_k": int((b0 & ~bk).sum()),
                        "mean_abs_pixel_change_0_255": round(float(np.abs(xk.astype(np.int16) - x0.astype(np.int16)).mean()), 3)}
            res["arms"][f"{system}-k{k}"] = arm
            print(json.dumps({f"{system}-k{k}": arm}), flush=True)

    def paired(a, b):
        diff = per[a] - per[b]
        bs = diff[boot].mean(1)
        return {"difference": round(float(diff.mean()), 5),
                "interval": [round(float(np.percentile(bs, lo_q)), 5), round(float(np.percentile(bs, hi_q)), 5)]}

    comp = {}
    for system in ARM_SYSTEMS:
        for k in K_VALUES:
            comp[f"{system}-k{k}_minus_k0_unseen_both_right"] = paired((system, k), (system, 0))
    better = max(K_VALUES, key=lambda k: res["arms"][f"corr-k{k}"]["unseen"]["both_right"])
    comp[f"corr_at_better_k{better}_minus_joint_k0"] = paired(("corr", better), ("joint", 0))
    res["comparisons"] = comp
    res["d44_corr_unseen_fid_recomputed_k0"] = {"here": res["arms"]["corr-k0"]["unseen"]["fid"],
                                                "d44_read": json.loads(D44_READ.read_text())["systems"]["corr"]["unseen"]["fid"]}
    bars = {}
    for k in K_VALUES:
        c = comp[f"corr-k{k}_minus_k0_unseen_both_right"]
        a = res["arms"][f"corr-k{k}"]
        seen_drop = res["arms"]["corr-k0"]["seen"]["both_right"] - a["seen"]["both_right"]
        row = {"difference": c["difference"], "interval": c["interval"],
               "ahead_by_at_least_0.05": c["difference"] >= BAR_LEAD, "interval_above_0": c["interval"][0] > 0,
               "unseen_fid": a["unseen"]["fid"], "unseen_fid_at_most_bar": a["unseen"]["fid"] <= BAR_FID_MAX,
               "seen_both_right_drop_from_k0": round(seen_drop, 5), "seen_drop_at_most_0.05": seen_drop <= BAR_SEEN_DROP,
               "behind_by_at_least_0.05": -c["difference"] >= BAR_LEAD, "interval_below_0": c["interval"][1] < 0}
        row["supports_conditions_all_met"] = all(row[x] for x in ("ahead_by_at_least_0.05", "interval_above_0", "unseen_fid_at_most_bar",
                                                                   "seen_drop_at_most_0.05"))
        row["against_conditions_all_met"] = row["behind_by_at_least_0.05"] and row["interval_below_0"]
        bars[f"k{k}"] = row
    res["against_the_bars"] = {"fid_bar": round(BAR_FID_MAX, 4), "per_k": bars,
                               "supports_conditions_met_at_some_k": any(b["supports_conditions_all_met"] for b in bars.values()),
                               "against_conditions_met_at_some_k": any(b["against_conditions_all_met"] for b in bars.values()),
                               "copying_share_above_0.10": {a: v["unseen"]["copying_share"] > COPY_LIMIT or v["seen"]["copying_share"] > COPY_LIMIT
                                                            for a, v in res["arms"].items()},
                               "correction_at_k20_at_0.75_or_more": res["arms"]["corr-k20"]["unseen"]["both_right"] >= SURPRISE_AT}
    d44.write_json(folder / "d48-read.json", res)
    lines = ["# D48 read", "", f"Bars (from the design): {BAR_TEXT}", "", f"Prediction (from the design): {PREDICTION}", "",
             f"| Arm | Unseen: both right [{BAR_INTERVAL}% over combinations] | digit | colour | FID unseen | Seen (1,000): both right | "
             "Copying share unseen / seen | Evaluations / network calls per picture |", "|---|---|---|---|---|---|---|---|"]
    for name, a in res["arms"].items():
        u, s = a["unseen"], a["seen"]
        lines.append(f"| {name} | {u['both_right']:.3f} [{u['both_right_interval_over_combinations'][0]:.3f}, "
                     f"{u['both_right_interval_over_combinations'][1]:.3f}] | {u['digit_right']:.3f} | {u['colour_right']:.3f} | "
                     f"{u['fid']} | {s['both_right']:.3f} | {u['copying_share']:.4f} / {s['copying_share']:.4f} | "
                     f"{a['evaluations_per_picture']} / {a['network_calls_per_picture']} |")
    lines += ["", "Differences in the unseen both-right share against K = 0 (same seeds), with the interval:"]
    lines += [f"- {k}: {v['difference']:+.4f}, [{v['interval'][0]:+.4f}, {v['interval'][1]:+.4f}]" for k, v in comp.items()]
    lines += ["", f"FID floor (real unseen half A against half B): {res['fid_floor_unseen']}; the correction's K = 0 FID here "
              f"{res['d44_corr_unseen_fid_recomputed_k0']['here']} against D44's read {res['d44_corr_unseen_fid_recomputed_k0']['d44_read']}",
              "", "Against the bars (the correction):", "```", json.dumps(res["against_the_bars"], indent=1), "```"]
    (folder / "d48-read.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"against_the_bars": res["against_the_bars"]}), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("identity").add_argument("--run", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--run", required=True)
    p.add_argument("--system", choices=ARM_SYSTEMS, required=True)
    p.add_argument("--set", choices=("unseen", "seen"), required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--size", type=float, default=CORRECTOR_SIZE, help="D50: the corrector step as a fraction of sigma^2 (default 0.05)")
    p.add_argument("--per-combination", type=int, default=0, help="D50: the first N seeds of each combination (default all)")
    p.add_argument("--combinations", type=int, default=0, help="D50's identity: the first N combinations (default all)")
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("wait")
    p.add_argument("--run", required=True)
    p.add_argument("--files", required=True, help="comma-separated paths under paper1/, such as paper1-d48-samples/plain-k5/unseen.npz")
    p.add_argument("--hours", type=float, default=6.0)
    sub.add_parser("read").add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"identity": cmd_identity, "sample": cmd_sample, "wait": cmd_wait, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
