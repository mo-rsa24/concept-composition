#!/usr/bin/env python3
"""EXP-E-04 (Paper 1 investigation, master register draft, commit 85829943): where are the counts lost that the experts get right
alone? Per-step learned-counter reads of each sampler's clean-picture prediction, and the blind mechanism sheet.

Cases: the 384 tuning touching screen cases (paper1-first-lone-red/split.json, tuning, touching, the first 128 per count). The 626 are
not read here (the row keeps them for the final table).

Samplers, each from the seed's own starting noise, 32-step Heun, single try, every step's first-evaluation clean prediction saved to
<run>/steps/step-<ii>/count-<k>/<seed>.png:
  plain       the plain sum D_red + D_blue - D_empty (paper1_interaction.py sample --zero-delta --save-step-predictions)
  methodA     Method A (paper1-methodA-joint4-w192-u48k/interaction.pt) applied twice per step (--delta-applications 2)
  centre      the centre-head correction (paper1-methodA-joint4-w192-u48k-centre/interaction.pt) twice per step, no repair: the
              composition P1-bh reads as "composed" (394 of 626)
  best        the best version, B442: the centre head twice per step with layout repair at step 14 held 8 (paper1_layout_repair.py
              sample, subcommand best below). Recorded per step: the last first-half evaluation the step makes, so at step 14 the
              prediction re-evaluated after the repair's shift (equal to the plain evaluation for an unrepaired case) and the look-
              ahead's extra calls at steps 18, 23, 28 are overwritten by the real steps; the hold's pull is applied after it
  joint       the positive control: the joint model alone (paper1-joint-rival, label (k, k)), subcommand joint below
Baseline, experts alone: the original lone experts' final pictures at the same seeds (paper1-first-lone-red, -blue), the pair P1-bh
reads as 569 of 626 both right by the learned counter.

The read (read subcommand), fixed here before any picture exists:
  counter      the learned counter (paper1-p1ai-counter/counter.pt, paper1_best_sampler.LearnedCounter) on every final picture and
               every step's prediction
  kept seeds   both experts alone right: red alone reads k red and blue alone reads k blue (the row's controlled variable)
  loss         a kept seed whose final composed picture does not read (k, k); per sampler. Negative control: kept seeds the sampler
               gets right
  direction    too few (red + blue < 2k), too many (> 2k), wrong split (= 2k otherwise), from the final read
  lost-from    the first step s whose prediction reads not (k, k) and every later step too (the count is wrong from s to the end);
               32 when only the final is wrong
  settled      the first step from which every prediction reads the final picture's (red, blue)
  extra-before-14   a too-many loss whose prediction already reads above 2k objects at some step before 14
  shares       of losses, with exact binomial 95% intervals: too few, too many, wrong split, lost-from before step 16, too many with
               the extra visible before step 14. These are counter proxies; the row's mechanism shares (merge, occlusion,
               fragmentation, competition, extra) come from the two blind agents' labels, which the supervisor launches
The row's criteria (success: one mechanism above 0.5 of losses; inconclusive: no mechanism above 0.35) are read on the blind labels.

The blind mechanism sheet (sheet subcommand): 60 of the centre head's losses (all of them if fewer), drawn with numpy
default_rng(DRAW_SEED) over the losses in (count, seed) order; per case one strip of 8 panels, 64 pixels shown at 3 times size:
red expert alone, blue expert alone, the composed prediction at steps 8, 12, 16, 20 and 24, the composed final picture. Shuffled
neutral names (paper1_sheets.neutral_names), key.json beside sheet/, one list and calls file per reviewer (a, b), the brief, and
paper1_sheets' leak check.

  python e04_loss_steps.py best --run paper1-exp-e04-loss-steps/best
  python e04_loss_steps.py joint --run paper1-exp-e04-loss-steps/joint
  python e04_loss_steps.py read
  python e04_loss_steps.py sheet
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PAPER1 = HERE.parent
sys.path.insert(0, str(PAPER1))

ROOT = Path("/datasets/mmolefe/poe_repair_min/paper1")
RUN = ROOT / "paper1-exp-e04-loss-steps"
SPLIT = ROOT / "paper1-first-lone-red" / "split.json"
LONE = {"red": ROOT / "paper1-first-lone-red", "blue": ROOT / "paper1-first-lone-blue"}
CENTRE = ROOT / "paper1-methodA-joint4-w192-u48k-centre" / "interaction.pt"
B442_TUNING = ROOT / "paper1-p1ah-screen-b442" / "rows"
SAMPLERS = ("plain", "methodA", "centre", "best", "joint")
PER_COUNT = 128
STEPS = 32
DRAW_SEED = 20261203
SHUFFLE_SEED = 1204
SHEET_STEPS = (8, 12, 16, 20, 24)
SHEET_CASES = 60
SCALE = 3
GAP = 6
ROW_NAME = "lost_case"
FIELDS = ("red_count", "blue_count", "mechanism", "second_mechanism", "first_panel_showing_it")


def tuning_seeds():
    split = json.loads(SPLIT.read_text())["tuning"]
    return {k: sorted(split[f"count-{k}"]["touching"])[:PER_COUNT] for k in (1, 2, 3)}


# ---------------------------------------------------------------------------------------------------------------------------------------
# step recorder for the two samplers paper1_interaction.py cannot save steps for


PRED, CTX = {}, {}


def recorder(denoise):
    def rec(x, s, step, second=False):
        d = denoise(x, s, step, second)
        if not second:
            PRED[step] = d.detach().clone()
        return d
    return rec


def install_save(ps, folder):
    """After a sampler saves a batch's final pictures to <folder>/count-<k>/, write that batch's recorded predictions to
    <folder>/steps/step-<ii>/count-<k>/."""
    orig = ps.save

    def save(images, where, seeds):
        orig(images, where, seeds)
        where = Path(where)
        if PRED and where.parent == folder and where.name.startswith("count-"):
            for step, d in sorted(PRED.items()):
                orig(ps.to_uint8(CTX["encoder"], d), folder / "steps" / f"step-{step:02d}" / where.name, seeds)
            PRED.clear()
    ps.save = save


def catch_encoder(ps):
    for name in ("load_three", "load_net"):
        orig = getattr(ps, name)

        def caught(*a, _orig=orig, **kw):
            out = _orig(*a, **kw)
            CTX["encoder"] = out[1]
            return out
        setattr(ps, name, caught)


def seed_args():
    return ["--split", str(SPLIT), "--set", "tuning", "--side", "touching", "--limit", str(PER_COUNT), "--counts", "1,2,3"]


def cmd_best(args):
    import paper1_sample as ps
    import paper1_interaction as pi
    import paper1_layout_repair as lr
    catch_encoder(ps)
    orig = pi.interaction_denoiser
    pi.interaction_denoiser = lambda *a, **kw: recorder(orig(*a, **kw))
    folder = ROOT / args.run
    install_save(ps, folder)
    lr.cmd_sample(lr.build_parser().parse_args(["sample", "--run", args.run, "--checkpoint", str(CENTRE), "--repair-step", "14",
                                                "--hold", "8", "--preview-steps", "4"] + seed_args()))
    same = {}
    for k, seeds in tuning_seeds().items():
        diff = [np.abs(np.asarray(Image.open(folder / f"count-{k}" / f"{s:06d}.png"), int)
                       - np.asarray(Image.open(B442_TUNING / f"count-{k}" / f"{s:06d}.png"), int)).max() for s in seeds]
        same[f"count-{k}"] = {"identical": int(sum(d == 0 for d in diff)), "within_1_grey": int(sum(d <= 1 for d in diff)),
                              "largest_grey_difference": int(max(diff)), "cases": len(seeds)}
    (folder / "same-as-b442-screen.json").write_text(json.dumps({"against": str(B442_TUNING), **same}, indent=1) + "\n")
    print(json.dumps(same))


def cmd_joint(args):
    import paper1_sample as ps
    import paper1_joint_model as pj
    catch_encoder(ps)
    orig = ps.heun
    ps.heun = lambda denoise, x, t, **kw: orig(recorder(denoise), x, t, **kw)
    install_save(ps, ROOT / args.run)
    pj.cmd_sample(pj.build_parser().parse_args(["sample", "--run", args.run, "--model", str(ROOT / "paper1-joint-rival")]
                                               + seed_args()))


# ---------------------------------------------------------------------------------------------------------------------------------------
# read


def binom_ci(x, n):
    from scipy.stats import beta
    if n == 0:
        return None
    lo = 0.0 if x == 0 else float(beta.ppf(0.025, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(0.975, x + 1, n - x))
    return [round(lo, 4), round(hi, 4)]


def learned_reads(counter, folder, seeds):
    p = np.stack([np.asarray(Image.open(Path(folder) / f"{s:06d}.png").convert("RGB")) for s in seeds]).astype(np.float32) / 255.0
    r, b = counter.counts(p)
    return list(zip(r, b))


def cmd_read(args):
    import paper1_best_sampler as pbs
    counter = pbs.LearnedCounter(pbs.COUNTER_DIR / "counter.pt")
    seeds = tuning_seeds()
    out = {"experiment": "EXP-E-04", "cases": sum(len(v) for v in seeds.values()), "counter": str(pbs.COUNTER_DIR / "counter.pt"),
           "samplers": {}}
    rows = {}
    kept = {}
    for k, ss in seeds.items():
        red = learned_reads(counter, LONE["red"] / f"count-{k}", ss)
        blue = learned_reads(counter, LONE["blue"] / f"count-{k}", ss)
        kept[k] = [s for s, rr, bb in zip(ss, red, blue) if rr[0] == k and bb[1] == k]
    out["experts_alone_both_right"] = {f"count-{k}": len(v) for k, v in kept.items()}
    out["experts_alone_both_right_total"] = sum(len(v) for v in kept.values())
    for name in args.samplers.split(","):
        folder = RUN / name
        per = []
        for k, ss in seeds.items():
            final = learned_reads(counter, folder / f"count-{k}", ss)
            steps = [learned_reads(counter, folder / "steps" / f"step-{i:02d}" / f"count-{k}", ss) for i in range(STEPS)]
            for j, s in enumerate(ss):
                tr = [steps[i][j] for i in range(STEPS)]
                f = final[j]
                wrong = [c != (k, k) for c in tr] + [f != (k, k)]
                lost_from = next((i for i in range(STEPS + 1) if all(wrong[i:])), None)
                settled = next(i for i in range(STEPS + 1) if all(c == f for c in (tr + [f])[i:]))
                total = f[0] + f[1]
                per.append({"seed": s, "count": k, "kept": s in kept[k], "final": list(f), "steps": [list(c) for c in tr],
                            "right": f == (k, k),
                            "direction": None if f == (k, k) else ("too few" if total < 2 * k else "too many" if total > 2 * k
                                                                   else "wrong split"),
                            "lost_from": lost_from if f != (k, k) else None, "settled": settled,
                            "extra_before_14": any(c[0] + c[1] > 2 * k for c in tr[:14])})
        rows[name] = per
        K = [r for r in per if r["kept"]]
        L = [r for r in K if not r["right"]]
        n = len(L)

        def share(cond):
            x = sum(1 for r in L if cond(r))
            return {"n": x, "share": round(x / n, 4) if n else None, "ci95": binom_ci(x, n)}
        lost_hist = {}
        for r in L:
            lost_hist[str(r["lost_from"])] = lost_hist.get(str(r["lost_from"]), 0) + 1
        right_settled = [r["settled"] for r in K if r["right"]]
        out["samplers"][name] = {
            "final_counts_right_all_384": sum(r["right"] for r in per), "kept_seeds": len(K), "losses": n,
            "losses_per_count": {f"count-{k}": sum(1 for r in L if r["count"] == k) for k in (1, 2, 3)},
            "too_few": share(lambda r: r["direction"] == "too few"), "too_many": share(lambda r: r["direction"] == "too many"),
            "wrong_split": share(lambda r: r["direction"] == "wrong split"),
            "lost_from_before_16": share(lambda r: r["lost_from"] is not None and r["lost_from"] < 16),
            "too_many_extra_before_14": share(lambda r: r["direction"] == "too many" and r["extra_before_14"]),
            "lost_from_median": float(np.median([r["lost_from"] for r in L])) if L else None,
            "lost_from_histogram": dict(sorted(lost_hist.items(), key=lambda kv: int(kv[0]))),
            "negative_control_settled_median": float(np.median(right_settled)) if right_settled else None,
            "per_step_right_share_kept": [round(float(np.mean([tuple(r["steps"][i]) == (r["count"], r["count"]) for r in K])), 4)
                                          for i in range(STEPS)] if K else None}
        print(name, json.dumps({x: v for x, v in out["samplers"][name].items() if x != "per_step_right_share_kept"}), flush=True)
    out["row_thresholds"] = {"success": "one mechanism above 0.5 of losses (blind labels)", "inconclusive": "no mechanism above 0.35",
                             "predictions": {"merge early": "merge share above 0.5 of losses, first divergence before step 16",
                                             "extras early": "extra share above 0.3 before step 14", "competition": "fade share above 0.3"}}
    (RUN / "table.json").write_text(json.dumps(out, indent=1) + "\n")
    (RUN / "rows.json").write_text(json.dumps(rows) + "\n")


# ---------------------------------------------------------------------------------------------------------------------------------------
# the blind mechanism sheet


BRIEF = """You are a blind reviewer looking at strips of small rendered pictures. Each strip follows one scene of simple 3D objects
(cubes, spheres, cylinders) on a grey floor, some red and some blue. The scene was asked to hold the same number of red objects as blue
objects; your list gives that number per colour for each strip. Left to right, each strip shows 8 panels (64 by 64 pictures at 192 by
192, white gaps between them):

  panel 1  a red-only picture drawn alone from the same starting noise
  panel 2  a blue-only picture drawn alone from the same starting noise
  panels 3 to 7  the combined drawing's guess of its finished picture at five moments of the drawing, early to late
  panel 8  the combined drawing's finished picture

In every strip the finished picture (panel 8) has a wrong number of red or blue objects, while the two pictures drawn alone (panels 1
and 2) each have the asked number. Your job is to say how the count went wrong.

Your list (one strip per line: file name, a tab, the asked number per colour): {lists}/<LIST>.txt
The strips are in: {sheet}/<name>
Open each strip with the Read tool and look at it carefully. Open ONLY your list and those strips: do not open, list or search anything
else under /datasets/mmolefe/poe_repair_min/paper1/ (never key.json, table.json, rows.json, other lists or other reviewers' calls),
and do not use any counting or image code. Your calls must come from looking.

For each strip record:
- red_count, blue_count: how many separate red and blue objects you see in panel 8.
- mechanism: the one that best explains the wrong count, from
    merge          two objects of one colour have fused into one blob or shape
    occlusion      an object is hidden, wholly or mostly, behind another object
    fragmentation  one object has broken into two or more separate pieces that look like separate objects
    competition    an object that is visible in earlier panels fades away without fusing into another
    extra          an object appears that matches nothing the drawing was heading for (a whole new object)
    other          none of these; say why in your final message
    looks_right    panel 8 actually shows the asked number of each colour
- second_mechanism: a second one from the same list if it also plays a part, else empty.
- first_panel_showing_it: the number (3 to 8) of the first panel where the problem is visible; empty for looks_right.

Write your calls with the Write tool, in one go at the end, to {lists}/calls-<LIST>.csv with exactly this header and one row per
strip in list order:
{header}
If the write is refused, do not try another route; say so in your final message.

Final message: the number of strips called, whether the file was written, and any genuinely ambiguous strips with a one-line reason each.
"""


def cmd_sheet(args):
    import paper1_sheets as sh
    rows = json.loads((RUN / "rows.json").read_text())["centre"]
    losses = sorted((r for r in rows if r["kept"] and not r["right"]), key=lambda r: (r["count"], r["seed"]))
    rng = np.random.default_rng(DRAW_SEED)
    chosen = sorted((losses[i] for i in rng.permutation(len(losses))[:SHEET_CASES]), key=lambda r: (r["count"], r["seed"]))
    sheet, calls_dir = RUN / "sheet", RUN / "calls"
    if sheet.exists() and any(sheet.iterdir()):
        raise SystemExit(f"{sheet} is not empty; build into a fresh run")
    sheet.mkdir(parents=True, exist_ok=True)
    calls_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for r in chosen:
        k, s = r["count"], r["seed"]
        c = RUN / "centre"
        panels = [LONE["red"] / f"count-{k}" / f"{s:06d}.png", LONE["blue"] / f"count-{k}" / f"{s:06d}.png"]
        panels += [c / "steps" / f"step-{i:02d}" / f"count-{k}" / f"{s:06d}.png" for i in SHEET_STEPS]
        panels += [c / f"count-{k}" / f"{s:06d}.png"]
        items.append({"row": ROW_NAME, "seed": s, "count": k, "side": "touching", "path": str(panels[-1]),
                      "panels": [str(p) for p in panels], "final_learned": r["final"], "direction": r["direction"]})
    names = sh.neutral_names(len(items), SHUFFLE_SEED)
    order = list(range(len(items)))
    random.Random(SHUFFLE_SEED + 1).shuffle(order)
    key = []
    for name, i in zip(names, order):
        it = items[i]
        tiles = [np.asarray(Image.open(p).convert("RGB")).repeat(SCALE, 0).repeat(SCALE, 1) for p in it["panels"]]
        h, w = tiles[0].shape[:2]
        img = np.full((h, len(tiles) * w + (len(tiles) - 1) * GAP, 3), 255, np.uint8)
        for j, t in enumerate(tiles):
            img[:, j * (w + GAP): j * (w + GAP) + w] = t
        Image.fromarray(img, "RGB").save(sheet / f"{name}.png")
        key.append({"picture": f"{name}.png", **it})
    (RUN / "key.json").write_text(json.dumps({"experiment": "EXP-E-04", "shuffle_seed": SHUFFLE_SEED, "losses_total": len(losses),
                                              "drawn": len(items), "key": key}, indent=1) + "\n")
    asked = {e["picture"]: e["count"] for e in key}
    for j, reviewer in enumerate(("a", "b")):
        mine = list(names)
        random.Random(SHUFFLE_SEED + 10 + j).shuffle(mine)
        (calls_dir / f"list-{reviewer}.txt").write_text("".join(f"{n}.png\t{asked[n + '.png']}\n" for n in mine))
        with open(calls_dir / f"calls-list-{reviewer}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(("picture",) + FIELDS)
            for n in mine:
                w.writerow((f"{n}.png",) + ("",) * len(FIELDS))
    (calls_dir / "reviewer-brief.md").write_text(BRIEF.format(lists=calls_dir, sheet=sheet, header="picture," + ",".join(FIELDS)))
    pats = sh.leak_patterns(key)
    hits = []
    for folder in (sheet, calls_dir):
        for path in sorted(folder.rglob("*")):
            texts = [("name", str(path.relative_to(RUN)))]
            if path.is_file():
                texts.append(("png text", sh.png_text(path)) if path.suffix.lower() == ".png" else ("content", path.read_text(errors="replace")))
            for where, text in texts:
                for label, pat in pats.items():
                    if pat.search(text):
                        hits.append(f"{path.relative_to(RUN)}: {where} carries {label}")
    report = {"strips": len(key), "losses_total": len(losses), "patterns": len(pats), "hit_count": len(hits), "hits": hits[:50]}
    (RUN / "check.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({x: v for x, v in report.items() if x != "hits"}))
    raise SystemExit(1 if hits else 0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for name in ("best", "joint"):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True)
    p = sub.add_parser("read")
    p.add_argument("--samplers", default=",".join(SAMPLERS))
    p.add_argument("--run", default=RUN.name, help="paper1-exp-e04-loss-steps (paper1_gpu.sbatch checks --run); outputs go to RUN")
    sub.add_parser("sheet")
    a = ap.parse_args(argv)
    {"best": cmd_best, "joint": cmd_joint, "read": cmd_read, "sheet": cmd_sheet}[a.stage](a)


if __name__ == "__main__":
    main()
