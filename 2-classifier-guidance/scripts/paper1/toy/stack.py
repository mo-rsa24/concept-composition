#!/usr/bin/env python3
"""The best-of stack: Method A with one lever added per step, each step the step before plus one change, so each lever's share of
the gain is measured. Run on the harder toy (32 by 32, occlusion with depth order) and, as a cross-check, its last step on the
squares toy at N = 1,024.

  S0  Method A, N = 4,096 joint scenes, 5,000 updates (the harder toy's harder-N4096-u5000-parent-A; reused, not rerun)
  S1  the delta network's width doubled (Delta's w from 64 to 128)
  S1b a branch off S0, not part of the chain: the width four times Method A's (256), everything else as S1
  S2  every scene in the training pool (118,551 on the harder toy) in place of the first 4,096
  S3  three times the updates (15,000); the learning rate is constant in Method A's trainer, so its shape is kept by keeping it
  S4  an EMA of the weights (decay 0.999 per update), the held-out choice and the final state taken on the EMA weights
  S5  adversarial training at weight 0.03 (L4's full recipe: discriminator on the three experts' inner features, hinge, R1 every
      4 updates; the harder toy's R1 computed on sub-batches of 64, the same gradient in less memory, as L4 ran there)
  S6  S5's final EMA delta fine-tuned with L3's recipe (2,000 updates at learning rate 1e-4, soft contact reward minus 0.25 soft
      purple pixels, the denoising loss kept as an anchor, EMA 0.999 kept on), the reward weight chosen on tuning seeds from L3's
      grid (0.01, 0.1); its control is the same fine-tune at reward weight 0. The adversarial term is not continued during the
      fine-tune (L3's recipe has none)

Which checkpoint is judged: S0 to S3 the kept delta (lowest held-out denoising loss, Method A's rule and S0's recorded reading);
S4 on the final EMA delta. Both checkpoints are read for every step, plain and with rung 6's corrector (20 Langevin steps per
level, step 0.05 sigma^2), on the 256 shared evaluation seeds, beside each checkpoint's clean share on the 256 tuning seeds.

Results go under new keys stack-<world>-<step>-N<n> in the world's results file (the harder toy's results.json, the squares toy's
results-loss-ladder.json); checkpoints, samples and pictures under <root>/stack/. Nothing existing is overwritten: a run stops
before any compute if its key or any of its files exists. The predictions are artifacts/notes/progress/setup/supervisor.md, entry
2026-11-29 11:10 UTC, copied into PREDICTIONS below and checked by the report subcommand.

  python stack.py step --world harder --step S1 [--r1-chunk 64]
  python stack.py step --world toy --step S5 --n 1024
  python stack.py report --world harder
  CUDA_VISIBLE_DEVICES= python stack.py step --world toy --step S5 --smoke     # a minutes-long CPU check into the scratch folder
"""
import argparse
import json
import time

import torch

import loss_ladder as ll

st = ll.st
DEV = ll.DEV

ORDER = ("S1", "S2", "S3", "S4", "S5", "S6")
BASE = {"n": 4096, "width": 64, "updates": 5000, "ema": None, "adv": None}
CHANGES = {   # step -> (the one change, the config fields it sets)
    "S1": ("the delta network's width doubled, 64 to 128", {"width": 128}),
    "S2": ("every scene in the training pool", {"n": "all"}),
    "S3": ("three times the updates, 15,000, constant learning rate as before", {"updates": 15000}),
    "S4": ("an EMA of the weights, decay 0.999, judged on the EMA weights", {"ema": 0.999}),
    "S5": ("adversarial training at weight 0.03 (L4's full recipe)", {"adv": 0.03}),
    "S6": ("a reward fine-tune of S5's final EMA delta (L3's recipe, EMA kept), weight from L3's grid on tuning seeds; control "
           "at reward weight 0", {}),
}
BRANCHES = {"S1b": ("a branch off S0: the delta network's width four times Method A's, 64 to 256", {"width": 256})}
JUDGED = {"S0": "kept", "S1": "kept", "S1b": "kept", "S2": "kept", "S3": "kept", "S4": "final", "S5": "final", "S6": "final"}
S0_KEY = "harder-N4096-u5000-parent-A"

# artifacts/notes/progress/setup/supervisor.md, 2026-11-29 11:10 UTC: (plain low, plain high), (corrector low, corrector high)
PREDICTIONS = {
    "S1": ((0.60, 0.70), (0.85, 0.92)),
    "S1b": ((0.72, 0.80), None),       # the coordinator's message of 2026-11-29, recorded before the run; plain only
    "S2": ((0.62, 0.75), (0.86, 0.93)),
    "S3": ((0.68, 0.80), (0.88, 0.95)),
    "S4": "within 0.03 of S3",
    "S5": ((0.78, 0.90), (0.93, 0.98)),
    "S6": "at least the control's share; control within 0.03 of S5 or above",
}
WHOLE_STACK = "works on the plain sampler (at least 0.8) and at least 0.95 with the corrector"
R1_CHUNK = None


def config(step):
    if step in BRANCHES:
        return dict(BASE, **BRANCHES[step][1])
    cfg = dict(BASE)
    for s in ORDER[:ORDER.index(step) + 1]:
        cfg.update(CHANGES[s][1])
    return cfg


def out_dir(w):
    d = (w.ckpt.parent if ll.SMOKE else w.root) / "stack"
    d.mkdir(parents=True, exist_ok=True)
    return d


def key_of(w, step, n):
    return f"stack-{w.name}-{step}-N{n}" + ("-smoke" if ll.SMOKE else "")


def n_of(w, cfg, n_override):
    if n_override:
        return n_override
    return len(w.tr) if cfg["n"] == "all" else cfg["n"]


def delta_of(state, width):
    m = st.Delta(width).to(DEV)
    m.load_state_dict(state)
    return m.eval().requires_grad_(False)


def short(row):
    """The numbers the stack table reads, from one evaluate() row."""
    c = row["with_corrector_20_steps"]
    return {"plain": row["clean_share"], "corrector": c["clean_share"], "plain_verdict": row["verdict"],
            "corrector_verdict": c["verdict"], "empty_plain": row["share_empty"], "empty_corrector": c["share_empty"],
            "purple_plain": row["share_with_purple"], "purple_corrector": c["share_with_purple"]}


def read_both(w, states, width, idx, fs, tag):
    """Both checkpoints read plain and with the corrector on the evaluation seeds, plus plain on the tuning seeds."""
    rows = {}
    for ck in ("kept", "final"):
        den = ll.a_denoiser(w, delta_of(states["best" if ck == "kept" else "final"], width))
        row, x, xc = ll.evaluate(w, den, idx, corrector=True)
        torch.save(x.cpu(), fs[f"{ck}-samples.pt"])
        torch.save(xc.cpu(), fs[f"{ck}-samples-corrected.pt"])
        rows[ck] = {"row": row, "tuning_clean_share": ll.tuning_share(w, den), "x": x, "xc": xc}
        print(f"  {tag} {ck}: plain {row['clean_share']:.3f} corrector {row['with_corrector_20_steps']['clean_share']:.3f} "
              f"tuning {rows[ck]['tuning_clean_share']:.3f}", flush=True)
    return rows


def ckpt_names():
    return ["best.pt", "final.pt", "raw_final.pt"] + [f"{ck}-{s}" for ck in ("kept", "final")
                                                      for s in ("samples.pt", "samples-corrected.pt")]


def run_step(w, step, n_override):
    t0 = time.time()
    cfg = config(step)
    n = n_of(w, cfg, n_override)
    key = key_of(w, step, n)
    d = out_dir(w)
    fs = {nm: d / f"{key}-{nm}" for nm in ckpt_names()}
    pic = d / f"{key}.png"
    ll.require_new(w, key, list(fs.values()) + [pic])
    idx = w.tr[:n]
    updates = max(4, cfg["updates"] // 500) if ll.SMOKE else cfg["updates"]
    adv = cfg["adv"] is not None
    states, info = ll.train_delta_x(w, idx, updates, width=cfg["width"], ema_decay=cfg["ema"], adv_weight=cfg["adv"],
                                    r1_chunk=R1_CHUNK if adv else None, log=f"{step} N={n}")
    train_s = round(time.time() - t0, 1)
    for k in ("best", "final", "raw_final"):
        if k in states:
            torch.save(states[k], fs[f"{k}.pt"])
    rows = read_both(w, states, cfg["width"], idx, fs, step)
    judged = JUDGED[step]
    delta = delta_of(states["best" if judged == "kept" else "final"], cfg["width"])
    out = {"step": step, "change_from_step_before": (CHANGES.get(step) or BRANCHES[step])[0], "config": dict(cfg, n=n), "n_train_scenes": len(idx),
           "updates": updates, "judged_checkpoint": judged, "judged": short(rows[judged]["row"]),
           "rows": {ck: {"summary": short(r["row"]), "tuning_clean_share": r["tuning_clean_share"], "row": r["row"]}
                    for ck, r in rows.items()},
           "train": info, "train_seconds": train_s,
           "parameters": sum(p.numel() for p in delta.parameters()),
           "correction_error_vs_exact_by_band (judged)": ll.correction_error(w, ll.delta_correction(w, delta)),
           "prediction (supervisor.md 2026-11-29 11:10 UTC)": PREDICTIONS[step],
           "files": {k: str(v) for k, v in fs.items() if v.exists()}, "picture": str(pic)}
    ll.picture(w, [rows["kept"]["x"], rows["kept"]["xc"], rows["final"]["x"], rows["final"]["xc"]],
               [f"{step} kept", f"{step} kept +corr", f"{step} final", f"{step} final +corr"], pic)
    out["gpu_seconds"] = round(time.time() - t0, 1)
    ll.save_result(w, key, out)
    j = out["judged"]
    print(f"{key}: judged {judged}: plain {j['plain']:.3f} {j['plain_verdict']}, corrector {j['corrector']:.3f} "
          f"{j['corrector_verdict']}; empty {j['empty_plain']:.3f}/{j['empty_corrector']:.3f}, purple "
          f"{j['purple_plain']:.3f}/{j['purple_corrector']:.3f}; {out['gpu_seconds']} s", flush=True)
    return out


def run_S6(w, n_override):
    t0 = time.time()
    cfg = config("S5")
    n = n_of(w, cfg, n_override)
    key = key_of(w, "S6", n)
    s5 = ll.load_results(w).get(key_of(w, "S5", n))
    if s5 is None:
        raise SystemExit(f"run S5 first: {key_of(w, 'S5', n)} is not in {w.results}")
    d = out_dir(w)
    lams = (0.0,) + ll.L3_WEIGHTS
    fs = {f"lam{l}-{nm}": d / f"{key}-lam{l}-{nm}" for l in lams for nm in ckpt_names()}
    pic = d / f"{key}.png"
    ll.require_new(w, key, list(fs.values()) + [pic])
    init = torch.load(s5["files"]["final.pt"], map_location=DEV)
    idx = w.tr[:n]
    val_loss = ll.make_val_loss(w)
    before = val_loss(delta_of(init, cfg["width"]), by_band=True)
    upd = 20 if ll.SMOKE else ll.L3_UPDATES
    runs, xs = {}, {}
    for lam in lams:
        t1 = time.time()
        states, info = ll.train_delta_x(w, idx, upd, lr=ll.L3_LR, init=init, reward_weight=lam, width=cfg["width"],
                                        ema_decay=cfg["ema"], log=f"S6 lam={lam}")
        for k in ("best", "final", "raw_final"):
            torch.save(states[k], fs[f"lam{lam}-{k}.pt"])
        sub = {nm.split("-", 1)[1]: p for nm, p in fs.items() if nm.startswith(f"lam{lam}-")}
        rows = read_both(w, states, cfg["width"], idx, sub, f"S6 lam={lam}")
        after = val_loss(delta_of(states["final"], cfg["width"]), by_band=True)
        runs[lam] = {"train": info, "heldout_denoising_loss_after (final EMA)": after[0], "heldout_by_band_after": after[1],
                     "rows": {ck: {"summary": short(r["row"]), "tuning_clean_share": r["tuning_clean_share"], "row": r["row"]}
                              for ck, r in rows.items()}, "seconds": round(time.time() - t1, 1)}
        xs[lam] = rows["final"]
    chosen = max(ll.L3_WEIGHTS, key=lambda l: (runs[l]["rows"]["final"]["tuning_clean_share"], -l))
    delta = delta_of(torch.load(fs[f"lam{chosen}-final.pt"], map_location=DEV), cfg["width"])
    out = {"step": "S6", "change_from_step_before": CHANGES["S6"][0], "config": dict(cfg, n=n), "n_train_scenes": len(idx),
           "fine_tune_updates": upd, "fine_tune_lr": ll.L3_LR, "s5_key": key_of(w, "S5", n), "init": s5["files"]["final.pt"],
           "judged_checkpoint": "final", "lam_chosen_on_tuning_seeds": chosen,
           "tuning_clean_share_by_lam (final EMA)": {str(l): runs[l]["rows"]["final"]["tuning_clean_share"] for l in lams},
           "judged": runs[chosen]["rows"]["final"]["summary"], "control_lam0": runs[0.0]["rows"]["final"]["summary"],
           "heldout_denoising_loss_before (S5 final EMA)": before[0], "heldout_by_band_before": before[1],
           "reward_gaming_check": {"before": before[0], "after_chosen": runs[chosen]["heldout_denoising_loss_after (final EMA)"],
                                   "after_control": runs[0.0]["heldout_denoising_loss_after (final EMA)"]},
           "runs": {str(k): v for k, v in runs.items()},
           "correction_error_vs_exact_by_band (judged)": ll.correction_error(w, ll.delta_correction(w, delta)),
           "prediction (supervisor.md 2026-11-29 11:10 UTC)": PREDICTIONS["S6"],
           "files": {k: str(v) for k, v in fs.items() if v.exists()}, "picture": str(pic)}
    ll.picture(w, [xs[0.0]["x"], xs[0.0]["xc"], xs[chosen]["x"], xs[chosen]["xc"]],
               ["S6 control", "S6 control +corr", f"S6 lam={chosen}", f"S6 lam={chosen} +corr"], pic)
    out["gpu_seconds"] = round(time.time() - t0, 1)
    ll.save_result(w, key, out)
    j, c = out["judged"], out["control_lam0"]
    print(f"{key}: lam {chosen}: plain {j['plain']:.3f} corrector {j['corrector']:.3f}; control plain {c['plain']:.3f} "
          f"corrector {c['corrector']:.3f}; {out['gpu_seconds']} s", flush=True)
    return out


# -------------------------------------------------------------------------------------------------------------------------------------


def in_range(v, r):
    return r[0] <= v <= r[1]


def cmd_report(a):
    """The stack table from the results file, each judged row checked against its written prediction."""
    ll.SMOKE = a.smoke
    w = ll.make_world(a.world)
    res = ll.load_results(w)
    rows = []
    if a.world == "harder" and S0_KEY in res:
        p = res[S0_KEY]
        for ck, name in (("kept", "judged_row (kept delta, lowest held-out loss)"), ("final", "final_update_row (reported, not judged)")):
            rows.append(("S0", "Method A, N 4,096, 5,000 updates", ck, short(p[name]), "kept" == ck, "exists"))
    judged_by_step = {}
    for step in ORDER[:1] + tuple(BRANCHES) + ORDER[1:]:
        n = a.n or n_of(w, config(step if step != "S6" else "S5"), None)
        r = res.get(key_of(w, step, n))
        if r is None:
            rows.append((step, (CHANGES.get(step) or BRANCHES[step])[0], "-", None, True, "not run yet"))
            continue
        judged_by_step[step] = r["judged"]
        if step == "S6":
            items = [("final lam=" + str(r["lam_chosen_on_tuning_seeds"]), r["judged"], True),
                     ("control final", r["control_lam0"], False),
                     ("kept lam=" + str(r["lam_chosen_on_tuning_seeds"]),
                      r["runs"][str(r["lam_chosen_on_tuning_seeds"])]["rows"]["kept"]["summary"], False)]
        else:
            items = [(ck, r["rows"][ck]["summary"], ck == r["judged_checkpoint"]) for ck in ("kept", "final")]
        for ck, s, is_j in items:
            check = ""
            if is_j:
                pred = PREDICTIONS[step]
                if isinstance(pred, tuple):
                    check = f"plain {'in' if in_range(s['plain'], pred[0]) else 'outside'} {pred[0]}"
                    if pred[1] is not None:
                        check += f", corrector {'in' if in_range(s['corrector'], pred[1]) else 'outside'} {pred[1]}"
                elif step == "S4" and "S3" in judged_by_step:
                    s3 = judged_by_step["S3"]
                    check = (f"plain {s['plain'] - s3['plain']:+.3f} from S3, corrector {s['corrector'] - s3['corrector']:+.3f}: "
                             + ("held" if abs(s['plain'] - s3['plain']) <= 0.03 and abs(s['corrector'] - s3['corrector']) <= 0.03
                                else "not held"))
                elif step == "S6" and "S5" in judged_by_step:
                    c, s5 = r["control_lam0"], judged_by_step["S5"]
                    ok1 = s["plain"] >= c["plain"] and s["corrector"] >= c["corrector"]
                    ok2 = c["plain"] >= s5["plain"] - 0.03 and c["corrector"] >= s5["corrector"] - 0.03
                    check = f"reward at least control: {ok1}; control within 0.03 of S5 or above: {ok2}"
            rows.append((step, (CHANGES.get(step) or BRANCHES[step])[0], ck, s, is_j, check))
    print(f"{w.name}: neural plain sum reads {w.base:.3f}; bars: {w.bars}\n")
    print("| step | adds | checkpoint | plain | corrector | empty (plain/corr) | purple (plain/corr) | verdict plain / corr | "
          "against the prediction |")
    print("|---|---|---|---:|---:|---:|---:|---|---|")
    for step, adds, ck, s, is_j, check in rows:
        if s is None:
            print(f"| {step} | {adds} | | | | | | | {check} |")
            continue
        mark = " (judged)" if is_j else ""
        print(f"| {step} | {adds} | {ck}{mark} | {s['plain']:.3f} | {s['corrector']:.3f} | {s['empty_plain']:.3f} / "
              f"{s['empty_corrector']:.3f} | {s['purple_plain']:.3f} / {s['purple_corrector']:.3f} | {s['plain_verdict']} / "
              f"{s['corrector_verdict']} | {check} |")
    print(f"\nwhole-stack prediction: {WHOLE_STACK}")


def cmd_step(a):
    ll.SMOKE = a.smoke
    w = ll.make_world(a.world)
    t0 = time.time()
    if a.step == "S6":
        run_S6(w, a.n)
    else:
        run_step(w, a.step, a.n)
    print(f"[{a.step} took {time.time() - t0:.0f} s]", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("step")
    q.add_argument("--world", default="harder", choices=("toy", "harder"))
    q.add_argument("--step", required=True, choices=ORDER + tuple(BRANCHES))
    q.add_argument("--n", type=int, default=0, help="joint training scenes, overriding the step's own (0: the step's)")
    q.add_argument("--r1-chunk", type=int, default=0, help="S5's R1 on sub-batches of this size (0: whole batch)")
    q.add_argument("--smoke", action="store_true", help="tiny sizes into LADDER_SMOKE_DIR, for a CPU check")
    ll.add_monitor_args(q)
    q = sub.add_parser("report")
    q.add_argument("--world", default="harder", choices=("toy", "harder"))
    q.add_argument("--n", type=int, default=0)
    q.add_argument("--smoke", action="store_true", help="read the smoke results in LADDER_SMOKE_DIR")
    a = p.parse_args()
    global R1_CHUNK
    R1_CHUNK = getattr(a, "r1_chunk", 0) or None
    if a.cmd == "step":
        ll.configure_monitor(a, f"stack-{a.world}" + (f"-N{a.n}" if a.n else "") + ("-smoke" if a.smoke else ""))
    {"step": cmd_step, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
