#!/usr/bin/env python3
"""Paper 1, queue item P1-bh (supervisor page, 2026-12-03 08:53 UTC): experts that count right alone, the joint model given the same
fix, and the decomposition read.

The per-expert fix (chosen from the project's count reviews: counts follow the starting noise, 2510.11117 and 2505.21488; noise
search with a verifier scales, 2501.09732; Make It Count's mid-sampling repair, 2406.10210, needs the composition's own picture to
act on, which this read forbids, and the learned counter reads mid-sampling previews at only 0.74 to 0.88):
  1. P1-r's count adapters (paper1-count-adapter-red and -blue, rank 16, 5,000 updates; alone, both right 527 of 626), applied on
     every expert call with sigma at or above the adapter's saved band low end (0.189), as P1-r trained and picked them.
  2. Best of N starting noises picked by the learned counter (P1-ai, paper1-p1ai-counter/counter.pt, 0.9988 per colour on clean
     renders) on each expert's FINISHED lone picture. Try j starts from the noise of seed s + 1,000,000 j (dial probe D3's rule; try
     0 is the seed itself). The pick for a seed is the first try whose red lone picture the learned counter reads as k red objects
     and whose blue lone picture it reads as k blue objects; when no try has both, the first try with the most of the two right.
     Red alone and blue alone are also picked on their own (first try whose own colour reads k, else try 0) and reported beside.
  The pick reads finished lone pictures, where the learned counter is at its best (0.9988), and the experts' lone pictures and the
  composition start from the same noise at a seed, so a noise the experts count right on alone is the noise the composition
  starts from. Nothing about the composition is read or picked: the composed picture is drawn once, from the picked noise.
  The bar's read is the colour-blob counter (paper1_count_read.count_objects, the read that gives 411), which is not the counter
  that picks, so picking and scoring are not the same counter.

The joint model's fix: the same N tries of the joint model alone (paper1-joint-rival, label (k, k), the rivals' sampler arithmetic,
paper1_sample.heun), picked by the learned counter on its finished picture by the same rule (first try with both colours at k,
else the first with the most colours at k). Also reported: the joint model's picture at the try the experts' pick chose.

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/<run>/):
  lone      one expert alone, --tries, adapters --adapters on (strength 1) or off (strength 0): tries/try-<j>/count-<k>/<s>.png,
            keyed by the base seed s whatever the try
  joint     the joint model alone, --tries: tries/try-<j>/count-<k>/<s>.png
  pick      the learned and blob counters over every try; per N in --ns: the experts' pick, red-alone and blue-alone picks, the
            joint model's pick; the bar's read (blob) and the learned counter's beside; picked pictures copied to
            experts-n<N>/{red,blue}/count-<k>/, joint-n<N>/count-<k>/ and joint-at-expert-pick-n<N>/count-<k>/; pick.json
  compose   the adapted experts (--adapters on) or the plain experts (off) with the centre-head correction applied twice per step,
            one try per seed from the noise of the try --picks chose at --n (or try 0 with --picks none), no repair, no pick:
            count-<k>/<s>.png
  table     the decomposition table from pick.json and a count-read.json over the composed and joint folders: table.json,
            table.md, a picture sheet (sheet-count3.png) and one W&B run in group "confounds" with the lone numbers

  python paper1_p1bh.py lone --colour red --adapters on --tries 0-7 --run paper1-p1bh-lone-red \\
      --split /datasets/mmolefe/poe_repair_min/paper1/paper1-first-lone-red/split.json --set evaluation --side touching
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_count_read as pcr  # noqa: E402
import paper1_count_lora as lora  # noqa: E402
import paper1_count_adapter as pca  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_adapted_compose as pac  # noqa: E402
import paper1_joint_model as pj  # noqa: E402

DEV = ps.DEV
P = ps.PAPER1_ROOT
SPLIT = P / "paper1-first-lone-red" / "split.json"
COUNTER = P / "paper1-p1ai-counter" / "counter.pt"
CENTRE = P / "paper1-methodA-joint4-w192-u48k-centre" / "interaction.pt"
JOINT_MODEL = P / "paper1-joint-rival"
ADAPTER = {"red": P / "paper1-count-adapter-red", "blue": P / "paper1-count-adapter-blue"}
ORIGINAL_LONE = {"red": P / "paper1-first-lone-red", "blue": P / "paper1-first-lone-blue"}
TRY_OFFSET = 1_000_000
APPLICATIONS = 2
BAR_BOTH = 560
WITHOUT_FIX = {"experts alone both right": 411, "composed counts right (centre head twice per step)": 336,
               "joint model counts right": 311}
WANDB = ("prime_lab", "poe-repair-animals-compose")


def seeds_of(args, k):
    return ps.seeds_for(args, k)


def try_seeds(batch, j):
    return [s + j * TRY_OFFSET for s in batch]


def timing(folder, rec):
    ps.log_json(folder, "timing", {**rec, "device": ps.device_name()})


# ---------------------------------------------------------------------------------------------------------------------------------------
# lone and joint draws


@torch.no_grad()
def cmd_lone(args):
    folder = ps.run_dir(args)
    ps.use_edm2(args.edm2)
    net, encoder = ps.load_net(str(pca.NET[args.colour]))
    saved = torch.load(ADAPTER[args.colour] / "adapter.pt", map_location="cpu")
    layers = lora.attach_lora(net, saved["rank"], 0)
    pca.load_adapter(layers, ADAPTER[args.colour] / "adapter.pt")
    lo = float(saved["band"][0])
    strength = 1.0 if args.adapters == "on" else 0.0
    t = ps.sigmas()
    tries = ps.parse_seeds(args.tries)
    pictures, begin = 0, time.time()
    for j in tries:
        for k in ps.COUNTS:
            for batch in ps.batches(seeds_of(args, k), args.batch):
                x, _ = ps.starting_noise(try_seeds(batch, j))
                x = ps.heun(lora.gated(net, ps.one_hot(k, len(batch)), strength, lo), x, t)
                ps.save(ps.to_uint8(encoder, x), folder / "tries" / f"try-{j}" / f"count-{k}", batch)
                pictures += len(batch)
    lora.STATE["strength"] = 0.0
    seconds = time.time() - begin
    timing(folder, {"stage": "p1bh-lone", "colour": args.colour, "adapters": args.adapters, "strength": strength,
                    "adapter": str(ADAPTER[args.colour] / "adapter.pt"), "adapter_update": saved["update"], "rank": saved["rank"],
                    "band_low": lo, "tries": tries, "try_seed_rule": f"s + j * {TRY_OFFSET}", "pictures": pictures,
                    "expert_calls_per_picture": 2 * ps.STEPS - 1, "seconds": round(seconds, 1),
                    "seconds_per_picture": round(seconds / max(1, pictures), 4),
                    "seed_choice": {"split": args.split, "set": args.set, "side": args.side, "limit": args.limit}})


@torch.no_grad()
def cmd_joint(args):
    folder = ps.run_dir(args)
    ps.use_edm2(args.edm2)
    net_path = Path(json.loads((JOINT_MODEL / "validation.json").read_text())["kept"])
    net, encoder = ps.load_net(net_path)
    t = ps.sigmas()
    tries = ps.parse_seeds(args.tries)
    pictures, begin = 0, time.time()
    for j in tries:
        for k in ps.COUNTS:
            for batch in ps.batches(seeds_of(args, k), args.batch):
                x, _ = ps.starting_noise(try_seeds(batch, j))
                kk = torch.full((len(batch),), k, device=DEV)
                labels = pj.labels6(kk, kk)
                x = ps.heun(lambda z, s, step, second, labels=labels: net(z, s.expand(len(z)), labels).float(), x, t)
                ps.save(ps.to_uint8(encoder, x), folder / "tries" / f"try-{j}" / f"count-{k}", batch)
                pictures += len(batch)
    seconds = time.time() - begin
    timing(folder, {"stage": "p1bh-joint", "net": str(net_path), "label": "(k, k)", "tries": tries,
                    "try_seed_rule": f"s + j * {TRY_OFFSET}", "pictures": pictures, "joint_calls_per_picture": 2 * ps.STEPS - 1,
                    "seconds": round(seconds, 1), "seconds_per_picture": round(seconds / max(1, pictures), 4),
                    "seed_choice": {"split": args.split, "set": args.set, "side": args.side, "limit": args.limit}})


# ---------------------------------------------------------------------------------------------------------------------------------------
# pick


def first_best(scores):
    """The first index with the highest score."""
    best = max(scores)
    return scores.index(best)


def copy_pick(src_root, picks, seeds, k, dst):
    (dst / f"count-{k}").mkdir(parents=True, exist_ok=True)
    for s, j in zip(seeds, picks):
        shutil.copy2(src_root / "tries" / f"try-{j}" / f"count-{k}" / f"{s:06d}.png", dst / f"count-{k}" / f"{s:06d}.png")


def cmd_pick(args):
    import paper1_best_sampler as pbs
    folder = ps.run_dir(args)
    empty = ps.load_mean_empty(args.mean_empty)
    counter = pbs.LearnedCounter(args.counter)
    red_root, blue_root, joint_root = Path(args.lone_red), Path(args.lone_blue), Path(args.joint)
    ns = [int(n) for n in args.ns.split(",")]
    max_n = max(ns)
    out = {"rule_experts": "first try whose red lone picture the learned counter reads as k red objects and whose blue lone picture "
                           "it reads as k blue objects; else the first try with the most of the two right",
           "rule_single": "red alone (blue alone): first try whose own colour the learned counter reads as k; else try 0",
           "rule_joint": "joint model: first try whose finished picture the learned counter reads as (k, k); else the first try "
                         "with the most colours at k",
           "read": "the bar's read: paper1_count_read.count_objects (colour-blob counter) on the picked lone pictures, own colour "
                   "only (paper1_count_adapter.own_right), as the 411 and 527; learned-counter reads beside",
           "counter": str(args.counter), "ns": ns, "per_n": {}, "per_seed": {}}
    reads = {}
    for k in ps.COUNTS:
        seeds = seeds_of(args, k)
        reads[k] = {}
        for name, root, colour in (("red", red_root, "red"), ("blue", blue_root, "blue"), ("joint", joint_root, None)):
            learned, blob = [], []
            for j in range(max_n):
                pics = ps.load_pictures(root / "tries" / f"try-{j}" / f"count-{k}", seeds)
                lr_, lb_ = counter.counts(pics.numpy())
                br, bb = pcr.count_objects(pics, empty)
                learned.append(list(zip(lr_, lb_)))
                blob.append(list(zip(br, bb)))
            reads[k][name] = {"learned": learned, "blob": blob}
        # original lone pictures (the 411), read the same way
        orig = {c: pcr.count_objects(ps.load_pictures(ORIGINAL_LONE[c] / f"count-{k}", seeds), empty) for c in ("red", "blue")}
        reads[k]["original"] = {"red": [int(r == k) for r in orig["red"][0]], "blue": [int(b == k) for b in orig["blue"][1]]}
    for n in ns:
        row = {"original_lone": {}, "experts_pick": {}, "red_pick": {}, "blue_pick": {}, "joint_pick": {}, "joint_at_expert_pick": {}}
        for k in ps.COUNTS:
            seeds = seeds_of(args, k)
            R, B, J = reads[k]["red"], reads[k]["blue"], reads[k]["joint"]
            red_ok_l = [[int(R["learned"][j][i][0] == k) for j in range(n)] for i in range(len(seeds))]
            blue_ok_l = [[int(B["learned"][j][i][1] == k) for j in range(n)] for i in range(len(seeds))]
            red_ok_b = [[int(R["blob"][j][i][0] == k) for j in range(n)] for i in range(len(seeds))]
            blue_ok_b = [[int(B["blob"][j][i][1] == k) for j in range(n)] for i in range(len(seeds))]
            j_ok_l = [[int(J["learned"][j][i][0] == k) + int(J["learned"][j][i][1] == k) for j in range(n)] for i in range(len(seeds))]
            j_ok_b = [[int(J["blob"][j][i] == (k, k)) for j in range(n)] for i in range(len(seeds))]
            pick_e = [first_best([r + b for r, b in zip(red_ok_l[i], blue_ok_l[i])]) for i in range(len(seeds))]
            pick_r = [first_best(red_ok_l[i]) for i in range(len(seeds))]
            pick_b = [first_best(blue_ok_l[i]) for i in range(len(seeds))]
            pick_j = [first_best(j_ok_l[i]) for i in range(len(seeds))]
            o = reads[k]["original"]
            row["original_lone"][f"count-{k}"] = {"seeds": len(seeds), "red_right": sum(o["red"]), "blue_right": sum(o["blue"]),
                                                  "both_right": sum(a and b for a, b in zip(o["red"], o["blue"]))}
            er = [red_ok_b[i][pick_e[i]] for i in range(len(seeds))]
            eb = [blue_ok_b[i][pick_e[i]] for i in range(len(seeds))]
            erl = [red_ok_l[i][pick_e[i]] for i in range(len(seeds))]
            ebl = [blue_ok_l[i][pick_e[i]] for i in range(len(seeds))]
            row["experts_pick"][f"count-{k}"] = {
                "seeds": len(seeds), "red_right": sum(er), "blue_right": sum(eb), "both_right": sum(a and b for a, b in zip(er, eb)),
                "learned_red_right": sum(erl), "learned_blue_right": sum(ebl),
                "learned_both_right": sum(a and b for a, b in zip(erl, ebl)),
                "picked_try_0": sum(p == 0 for p in pick_e), "mean_tries_examined": round(float(np.mean([p + 1 for p in pick_e])), 3)}
            row["red_pick"][f"count-{k}"] = {"seeds": len(seeds), "red_right": sum(red_ok_b[i][pick_r[i]] for i in range(len(seeds))),
                                             "learned_red_right": sum(red_ok_l[i][pick_r[i]] for i in range(len(seeds)))}
            row["blue_pick"][f"count-{k}"] = {"seeds": len(seeds), "blue_right": sum(blue_ok_b[i][pick_b[i]] for i in range(len(seeds))),
                                              "learned_blue_right": sum(blue_ok_l[i][pick_b[i]] for i in range(len(seeds)))}
            row["joint_pick"][f"count-{k}"] = {"seeds": len(seeds), "counts_right_blob": sum(j_ok_b[i][pick_j[i]] for i in range(len(seeds))),
                                               "counts_right_learned": sum(j_ok_l[i][pick_j[i]] == 2 for i in range(len(seeds)))}
            row["joint_at_expert_pick"][f"count-{k}"] = {"seeds": len(seeds),
                                                         "counts_right_blob": sum(j_ok_b[i][pick_e[i]] for i in range(len(seeds)))}
            out["per_seed"][f"n{n}|count-{k}"] = [{"seed": s, "experts_pick": pick_e[i], "red_pick": pick_r[i], "blue_pick": pick_b[i],
                                                   "joint_pick": pick_j[i]} for i, s in enumerate(seeds)]
            copy_pick(red_root, pick_e, seeds, k, folder / f"experts-n{n}" / "red")
            copy_pick(blue_root, pick_e, seeds, k, folder / f"experts-n{n}" / "blue")
            copy_pick(joint_root, pick_j, seeds, k, folder / f"joint-n{n}")
            copy_pick(joint_root, pick_e, seeds, k, folder / f"joint-at-expert-pick-n{n}")
        for part in row.values():
            keys = {x for v in part.values() for x in v if x not in ("mean_tries_examined",)}
            part["pooled"] = {x: sum(part[f"count-{k}"][x] for k in ps.COUNTS) for x in sorted(keys)}
        row["bar"] = {"both_right_alone": row["experts_pick"]["pooled"]["both_right"], "bar": BAR_BOTH,
                      "met": row["experts_pick"]["pooled"]["both_right"] >= BAR_BOTH}
        out["per_n"][f"n{n}"] = row
        print(json.dumps({f"n{n}": {name: part["pooled"] for name, part in row.items() if isinstance(part, dict) and "pooled" in part}}),
              flush=True)
    (folder / "pick.json").write_text(json.dumps(out, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------------------------
# compose


@torch.no_grad()
def cmd_compose(args):
    folder = ps.run_dir(args)
    record = {"item": "P1-bh", "adapters": args.adapters}
    pac.ADAPTER_DIR = dict(ADAPTER)
    loader = pac.adapted_loader(1.0 if args.adapters == "on" else 0.0, record, folder)
    nets, encoder = loader(argparse.Namespace(edm2=args.edm2, red_net=str(ps.RED_NET), blue_net=str(ps.BLUE_NET),
                                              empty_net=str(ps.EMPTY_NET)))
    model, rec = pi.load_interaction(CENTRE)
    picks = None
    if args.picks != "none":
        picks = {}
        per_seed = json.loads(Path(args.picks).read_text())["per_seed"]
        for k in ps.COUNTS:
            picks.update({r["seed"]: r["experts_pick"] for r in per_seed[f"n{args.n}|count-{k}"]})
    t = ps.sigmas()
    pictures, begin, chosen = 0, time.time(), {}
    for k in ps.COUNTS:
        for batch in ps.batches(seeds_of(args, k), args.batch):
            js = [0 if picks is None else picks[s] for s in batch]
            chosen.update({s: j for s, j in zip(batch, js)})
            x, _ = ps.starting_noise([s + j * TRY_OFFSET for s, j in zip(batch, js)])
            denoise = pi.interaction_denoiser(nets, model, k, len(batch), applications=APPLICATIONS)
            x = ps.heun(denoise, x, t)
            ps.save(ps.to_uint8(encoder, x), folder / f"count-{k}", batch)
            pictures += len(batch)
    seconds = time.time() - begin
    timing(folder, {"stage": "p1bh-compose", "adapters": args.adapters, "checkpoint": str(CENTRE), "checkpoint_update": rec.get("update"),
                    "delta_applications": APPLICATIONS, "picks": args.picks, "n": args.n, "repair": "none", "tries": 1,
                    "picked_try_counts": {str(j): sum(v == j for v in chosen.values()) for j in sorted(set(chosen.values()))},
                    "pictures": pictures, "denoiser_evaluations_per_picture": 2 * ps.STEPS - 1,
                    "network_calls_per_picture": (2 * ps.STEPS - 1) * (3 + APPLICATIONS), "seconds": round(seconds, 1),
                    "seconds_per_picture": round(seconds / max(1, pictures), 4),
                    "seed_choice": {"split": args.split, "set": args.set, "side": args.side, "limit": args.limit}})


# ---------------------------------------------------------------------------------------------------------------------------------------
# table


def pooled_of(read, folder):
    for key, v in read.items():
        if Path(key) == Path(folder) or Path(v["pictures"]) == Path(folder):
            return v["pooled"]
    raise SystemExit(f"{folder} not in the read")


def last_timing(folder):
    lines = (Path(folder) / "timing.jsonl").read_text().strip().splitlines()
    return json.loads(lines[-1])


def cmd_table(args):
    folder = ps.run_dir(args)
    pick = json.loads(Path(args.pick).read_text())
    read = json.loads(Path(args.read).read_text())
    n = f"n{args.n}"
    row = pick["per_n"][n]
    lone_red, lone_blue, joint_t = last_timing(args.lone_red), last_timing(args.lone_blue), last_timing(args.joint)
    comp_t = last_timing(args.composed)
    tries = args.n
    expert_calls = 2 * (2 * ps.STEPS - 1) * tries
    ep = row["experts_pick"]
    mean_ex = sum(ep[f"count-{k}"]["mean_tries_examined"] * ep[f"count-{k}"]["seeds"] for k in ps.COUNTS) / \
        sum(ep[f"count-{k}"]["seeds"] for k in ps.COUNTS)
    composed = pooled_of(read, args.composed)
    composed_try0 = pooled_of(read, args.composed_try0)
    centre_twice = pooled_of(read, args.centre_twice)
    joint_fix = pooled_of(read, str(Path(args.pick).parent / f"joint-{n}"))
    joint_at = pooled_of(read, str(Path(args.pick).parent / f"joint-at-expert-pick-{n}"))
    joint_plain = pooled_of(read, args.joint_plain)
    e = row["experts_pick"]["pooled"]
    e1 = pick["per_n"]["n1"]["experts_pick"]["pooled"] if "n1" in pick["per_n"] else None
    o = row["original_lone"]["pooled"]
    table = {
        "n": args.n,
        "with_fix": {"experts alone both right": e["both_right"], "experts alone red right": row["red_pick"]["pooled"]["red_right"],
                     "experts alone blue right": row["blue_pick"]["pooled"]["blue_right"],
                     "experts alone red right at the experts' pick": e["red_right"],
                     "experts alone blue right at the experts' pick": e["blue_right"],
                     "composed counts right": composed["counts_right"], "composed contact": composed["contact"],
                     "joint model counts right": joint_fix["counts_right"], "joint model contact": joint_fix["contact"],
                     "joint model at the experts' picked noise counts right": joint_at["counts_right"],
                     "joint model at the experts' picked noise contact": joint_at["contact"]},
        "adapters_only_try0": {"experts alone both right": None if e1 is None else e1["both_right"],
                               "composed counts right": composed_try0["counts_right"], "composed contact": composed_try0["contact"]},
        "without_fix_reread": {"experts alone both right": o["both_right"], "experts alone red right": o["red_right"],
                               "experts alone blue right": o["blue_right"],
                               "composed counts right": centre_twice["counts_right"], "composed contact": centre_twice["contact"],
                               "joint model counts right": joint_plain["counts_right"], "joint model contact": joint_plain["contact"]},
        "without_fix_quoted": WITHOUT_FIX,
        "bar": {"experts alone both right": e["both_right"], "at_least": BAR_BOTH, "met": e["both_right"] >= BAR_BOTH},
        "learned_counter_beside": {"experts alone both right": e["learned_both_right"]},
        "per_n_experts_alone_both_right": {k: v["experts_pick"]["pooled"]["both_right"] for k, v in pick["per_n"].items()},
        "per_n_joint_counts_right_blob": {k: v["joint_pick"]["pooled"]["counts_right_blob"] for k, v in pick["per_n"].items()},
        "compute": {
            "lone_seconds_per_picture": {"red": lone_red["seconds_per_picture"], "blue": lone_blue["seconds_per_picture"],
                                         "device": lone_red["device"]},
            "composed_seconds_per_picture": comp_t["seconds_per_picture"], "joint_seconds_per_picture": joint_t["seconds_per_picture"],
            "network_calls": {
                "experts with the fix, all tries drawn": f"{expert_calls} expert calls (2 experts x {tries} tries x 63)",
                "experts with the fix, tries drawn in order and stopped at the pick": f"{round(2 * 63 * mean_ex)} expert calls on average"
                                                                                     f" ({round(mean_ex, 2)} tries examined)",
                "composed picture after the pick": "315 calls (63 evaluations x 3 experts + 2 correction calls)",
                "composed with the fix, total": f"{expert_calls + 315} calls (all tries drawn)",
                "composed without the fix": "315 calls",
                "joint model with the fix": f"{63 * tries} calls ({tries} tries x 63)", "joint model without the fix": "63 calls"}},
        "sources": {"pick": args.pick, "read": args.read},
    }
    (folder / "table.json").write_text(json.dumps(table, indent=1) + "\n")
    W, Wo = table["with_fix"], table["without_fix_reread"]
    md = ["| On the 626 touching evaluation seeds | without the fix | with the fix (adapters + best of %d lone pick) |" % args.n,
          "|---|---:|---:|",
          f"| experts alone, both right (blob read, the bar's) | {Wo['experts alone both right']} | {W['experts alone both right']} |",
          f"| experts alone, red right | {Wo['experts alone red right']} | {W['experts alone red right']} |",
          f"| experts alone, blue right | {Wo['experts alone blue right']} | {W['experts alone blue right']} |",
          f"| composed (centre head twice per step, single try, no repair), counts right | {Wo['composed counts right']} | "
          f"{W['composed counts right']} |",
          f"| composed, contact | {Wo['composed contact']} | {W['composed contact']} |",
          f"| joint model alone, counts right | {Wo['joint model counts right']} | {W['joint model counts right']} |",
          f"| joint model alone, contact | {Wo['joint model contact']} | {W['joint model contact']} |"]
    (folder / "table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    sheet(args, folder, n)
    try:
        import wandb
        wb = wandb.init(entity=WANDB[0], project=WANDB[1], name="P1-bh: experts that count right alone, and the decomposition",
                        job_type="paper1-read", group="confounds", tags=["P1-bh", "code:" + args.run], dir=str(folder),
                        notes="Per-expert fix: P1-r count adapters plus best of %d starting noises picked by the learned counter on the "
                              "finished lone pictures; composed once from the picked noise with the centre-head correction twice per "
                              "step, no repair. Bar: experts alone both right on at least 560 of 626." % args.n)
        flat = {}
        for part in ("with_fix", "without_fix_reread", "adapters_only_try0"):
            flat.update({f"{part}/{k}": v for k, v in table[part].items() if v is not None})
        wb.summary.update(flat)
        wb.log({"sheet_count3": wandb.Image(str(folder / "sheet-count3.png"))})
        (folder / "wandb.json").write_text(json.dumps({"url": wb.url}) + "\n")
        wb.finish()
    except Exception as error:
        print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)


def sheet(args, folder, n):
    """12 count-3 seeds: rows red alone (original), blue alone (original), composed without fix, red alone picked, blue alone picked,
    composed with fix, joint model without fix, joint model with fix."""
    pick_dir = Path(args.pick).parent
    a = argparse.Namespace(seeds=None, split=args.split, set=args.set, side=args.side, limit=args.limit)
    seeds = ps.seeds_for(a, 3)[:12]
    rows = [("red alone", ORIGINAL_LONE["red"]), ("blue alone", ORIGINAL_LONE["blue"]), ("composed", Path(args.centre_twice)),
            ("red alone, fix", pick_dir / f"experts-{n}" / "red"), ("blue alone, fix", pick_dir / f"experts-{n}" / "blue"),
            ("composed, fix", Path(args.composed)), ("joint", Path(args.joint_plain)), ("joint, fix", pick_dir / f"joint-{n}")]
    tile, lab = 128, 120
    img = Image.new("RGB", (lab + len(seeds) * (tile + 2), len(rows) * (tile + 2)), "white")
    d = ImageDraw.Draw(img)
    for r, (name, src) in enumerate(rows):
        d.text((4, r * (tile + 2) + tile // 2), name, fill="black")
        for c, s in enumerate(seeds):
            im = Image.open(src / "count-3" / f"{s:06d}.png").convert("RGB").resize((tile, tile), Image.NEAREST)
            img.paste(im, (lab + c * (tile + 2), r * (tile + 2)))
    img.save(folder / "sheet-count3.png")


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for name in ("lone", "joint", "pick", "compose", "table"):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True)
        p.add_argument("--root", default=str(P))
        p.add_argument("--edm2", default=str(ps.EDM2_DIR))
        p.add_argument("--mean-empty", default=str(pcr.MEAN_EMPTY))
        p.add_argument("--seeds", default=None)
        p.add_argument("--split", default=str(SPLIT))
        p.add_argument("--set", default="evaluation", choices=ps.SEED_SETS)
        p.add_argument("--side", default="touching", choices=["touching", "apart"])
        p.add_argument("--limit", type=int, default=None)
        p.add_argument("--batch", type=int, default=ps.BATCH)
        if name == "lone":
            p.add_argument("--colour", choices=["red", "blue"], required=True)
            p.add_argument("--adapters", choices=["on", "off"], required=True)
        if name in ("lone", "joint"):
            p.add_argument("--tries", default="0-7")
        if name == "pick":
            p.add_argument("--lone-red", required=True)
            p.add_argument("--lone-blue", required=True)
            p.add_argument("--joint", required=True)
            p.add_argument("--ns", default="1,2,4,8")
            p.add_argument("--counter", default=str(COUNTER))
        if name == "compose":
            p.add_argument("--adapters", choices=["on", "off"], required=True)
            p.add_argument("--picks", required=True, help="pick.json, or none for try 0 at every seed")
            p.add_argument("--n", type=int, default=8)
        if name == "table":
            p.add_argument("--pick", required=True)
            p.add_argument("--read", required=True)
            p.add_argument("--n", type=int, default=8)
            p.add_argument("--lone-red", required=True)
            p.add_argument("--lone-blue", required=True)
            p.add_argument("--joint", required=True)
            p.add_argument("--composed", required=True)
            p.add_argument("--composed-try0", required=True)
            p.add_argument("--centre-twice", default=str(P / "paper1-methodA-joint4-w192-u48k-centre-twice" / "rows"))
            p.add_argument("--joint-plain", default=str(JOINT_MODEL / "rows"))
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    {"lone": cmd_lone, "joint": cmd_joint, "pick": cmd_pick, "compose": cmd_compose, "table": cmd_table}[a.stage](a)


if __name__ == "__main__":
    main()
