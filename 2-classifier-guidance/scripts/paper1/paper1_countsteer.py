#!/usr/bin/env python3
"""Paper 1, run P1-v: count steering on each frozen expert at sampling time, after CountSteer (arXiv 2511.11253).

What CountSteer does (read from arXiv 2511.11253v3, section 3). On Stable Diffusion 1.5 it draws pictures for prompts such as "three
apples", sorts them by hand into right count and wrong count, and for every denoising step t and U-Net block b takes the mean hidden
state of each class: s_(t,b) = mean(right) - mean(wrong) (its Eq. 1 and 3). At sampling it adds the vector back,
h' = h + alpha * s_(t,b) (Eq. 2; its Eq. 4 to 6 make alpha adaptive with a constant c = 100 tuned for SD 1.5), on the first 10 of
50 steps only, and it steers the hidden states of the cross-attention layers in every block.

What this file does, the same recipe on the CLEVR colour experts (paper1_sample.RED_NET and BLUE_NET, edm2-img64-xs, told the count k
as a one-hot):
  hidden states  the outputs of three self-attention blocks around the U-Net's bottleneck (BLOCKS): the last 8 by 8 encoder block,
                 the 8 by 8 decoder bottleneck block, and the first 16 by 16 decoder block. EDM2 has no cross-attention (the count
                 enters every block through the embedding), so the counterpart of CountSteer's cross-attention states is the place
                 where every pixel sees every other: a count is a property of the whole picture, and only the self-attention blocks
                 at 16 by 16 and 8 by 8 mix all positions. Leaving the 32 and 64 pixel levels alone also leaves texture alone, which
                 the bar's "pictures unchanged by eye" asks for.
  per step       one vector per sampler evaluation: the Heun sampler makes 63 evaluations (two per step, one at the last step), and
                 evaluation e = 2 * step + (1 for the step's second evaluation) gets its own vector, since the two evaluations sit at
                 different noise levels.
  the classes    a lone draw of expert c at count k is right when paper1_count_read.count_objects reads exactly k objects of c's
                 colour in its final picture, wrong otherwise. No hand labels; the automatic counter is trusted for comparing
                 versions, which is what this is.
  the vector     s_(c,k,e,b) = mean over right draws - mean over wrong draws of block b's output at evaluation e, a full
                 (channels, height, width) map (--spatial map, the default, as CountSteer keeps every token), or its mean over
                 positions broadcast to every position (--spatial channel). A (c, k) with fewer than MIN_CLASS draws in either class
                 gets a zero vector, recorded in vectors.json.
  adding it      h' = h + alpha * s at the three blocks, on the steps in --window only (both evaluations of each such step), with a
                 fixed alpha (CountSteer's Eq. 2; the adaptive constant c = 100 belongs to SD 1.5's scale and is not ported).
  the fit seeds  collect draws on FIT_SEEDS (50000 to 51023, 1,024 per count), outside the evaluation (20000 to 20255), tuning (10000
                 to 10255) and check (30000 to 30127) seed sets of paper1-first-lone-red/split.json, so the vectors never see the
                 384 tuning cases alpha is chosen on, nor the 626 evaluation cases.

Subcommands:
  collect   lone draws of each expert at each count on --seeds with forward hooks on BLOCKS, own-count read, class means per
            evaluation and block. Writes vectors.pt (mean right, mean wrong, counts), vectors.json (class sizes, norms), collect.json
            (per-seed counts) and the pictures under <expert>/count-<k>/.
  lone      steered lone draws of both experts on the chosen seeds (a split: --split --set tuning --side touching --limit 128) at
            each alpha in --alphas, the window and spatial setting given; own-count read per alpha. Writes a-<alpha>/<expert>/count-
            <k>/<seed>.png and lone-read.json: per alpha, per count, red right, blue right and both right (the seed's red draw shows k
            red objects and its blue draw k blue objects, the measure of the 411 of 626 ceiling), with per-seed rows. alpha 0 is drawn
            in the same job as the baseline, and compared with the saved lone pictures (paper1-first-lone-red and -blue) pixel by pixel.
  pick      the alpha (and window and spatial setting) from one or more lone-read.json, by PICK_RULE, written before any grid result
            was read. Writes pick.json.
  composed  Method A with the correction applied --delta-applications times per evaluation (paper1_interaction.interaction_denoiser,
            unchanged), with the red and blue experts each steered by their own vector at count k; the empty-scene model is not
            steered. Writes count-<k>/<seed>.png, the layout paper1_count_read.py read takes. alpha 0 is Method A exactly.
  sheet     side-by-side pictures for the eye check: for each count, 16 seeds in columns, rows red at alpha 0, red at the picked alpha,
            blue at alpha 0, blue at the picked alpha, each tile labelled with its own count. Writes sheet-count-<k>.png.

Every drawing run writes settings.json beside its outputs: every argument, the vector file and its sha256 prefix, the blocks, the
window, the device and the commit.

Usage (on a GPU through paper1_gpu.sbatch; pick and sheet run on the CPU):
  python paper1_countsteer.py collect --run paper1-p1v-countsteer-collect
  python paper1_countsteer.py lone --run paper1-p1v-countsteer-grid-w0-15-map --vectors paper1-p1v-countsteer-collect/vectors.pt \
      --alphas 0,0.5,1,2,4 --window 0-15 --spatial map --split <split.json> --set tuning --side touching --counts 1,2,3 --limit 128
  python paper1_countsteer.py pick --run paper1-p1v-countsteer-pick --reads <grid run>/lone-read.json,<grid run>/lone-read.json
  python paper1_countsteer.py composed --run paper1-p1v-countsteer-composed --vectors <vectors.pt> --alpha 1 --window 0-15 \
      --checkpoint paper1-methodA-joint4-w192-u48k/interaction.pt --delta-applications 2 --split <split.json> --set tuning --limit 128
  python paper1_countsteer.py sheet --run paper1-p1v-countsteer-grid-w0-15-map --alpha 1
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_count_read as pcr  # noqa: E402

DEV = ps.DEV
BLOCKS = ("enc.8x8_block2", "dec.8x8_in0", "dec.16x16_block0")   # see the docstring, "hidden states"
EVALS = 2 * ps.STEPS - 1                                           # 63 evaluations: e = 2 * step + second
FIT_SEEDS = "50000-51023"
MIN_CLASS = 8                 # fewer right or wrong fit draws than this at a (expert, count): a zero vector
COLLECT_BATCH = 64            # per-draw hidden states for 63 evaluations are kept until the draw's count is read
WINDOW_DEFAULT = "0-15"       # steps 0 to 15 (sigma 80 to 2.9): counts become readable at step 12 and are 92% settled by 22 (D3)
LONE_RED, LONE_BLUE = pcr.LONE_RED, pcr.LONE_BLUE
SPLIT = LONE_RED / "split.json"
COLOUR = {"red": 0, "blue": 1}  # index into count_objects' (red counts, blue counts)
PICK_RULE = ("the setting with the most seeds where both experts draw their own count right, pooled over counts 1 to 3 on the "
             "tuning touching seeds; ties go to the smaller alpha, then window 0-15 before 0-21, then map before channel. "
             "Written before any grid result was read.")
SHEET_SEEDS = 16


# ---------------------------------------------------------------------------------------------------------------------------------------
# Hooks


def block_module(net, name):
    side, block = name.split(".", 1)
    return (net.unet.enc if side == "enc" else net.unet.dec)[block]


class Steer:
    """Forward hooks on BLOCKS of one expert. mode 'record' keeps each block's output per evaluation (as float16, on the GPU);
    mode 'add' adds alpha * vector[block][evaluation] on the steps of the window; any other mode (None) leaves the network as it is,
    returning nothing from the hook, so the outputs are the network's own bytes."""

    def __init__(self, net, blocks=BLOCKS):
        self.blocks, self.mode, self.key, self.step = list(blocks), None, None, None
        self.vec, self.alpha, self.window, self.rec = None, 0.0, set(), {}
        for b in self.blocks:
            block_module(net, b).register_forward_hook(self._hook(b))

    def at(self, step, second):
        self.step, self.key = int(step), 2 * int(step) + int(bool(second))

    def _hook(self, name):
        def hook(module, inputs, output):
            if self.mode == "record":
                self.rec[name][self.key] = output.detach().half()
            elif self.mode == "add" and self.alpha != 0 and self.step in self.window:
                return output + (self.alpha * self.vec[name][self.key]).to(output.dtype)
            return None
        return hook


def parse_window(text):
    first, _, last = text.partition("-")
    return set(range(int(first), int(last or first) + 1))


def load_vectors(path, spatial):
    """vectors.pt to {expert: {k: {block: (63, C, H, W) float32 on DEV}}}: mean right minus mean wrong, zero where a class is too
    small; spatial 'channel' replaces each map by its mean over positions."""
    data = torch.load(path, map_location="cpu")
    out = {}
    for expert, per_k in data["means"].items():
        out[expert] = {}
        for k, entry in per_k.items():
            ok = entry["n_right"] >= MIN_CLASS and entry["n_wrong"] >= MIN_CLASS
            out[expert][int(k)] = {}
            for b in data["blocks"]:
                v = (entry["right"][b] - entry["wrong"][b]) if ok else torch.zeros_like(entry["right"][b])
                if spatial == "channel":
                    v = v.mean((-2, -1), keepdim=True).expand_as(v).contiguous()
                out[expert][int(k)][b] = v.float().to(DEV)
    return out, data


def sha_prefix(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def commit():
    try:
        return subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def write_settings(folder, args, extra=None):
    record = {k: v for k, v in vars(args).items()} | {"blocks": list(BLOCKS), "device": ps.device_name(), "commit": commit(),
                                                       "written": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}
    if getattr(args, "vectors", None):
        path = resolve(args.root, args.vectors)
        record["vectors_file"], record["vectors_sha256_prefix"] = str(path), sha_prefix(path)
    record |= extra or {}
    (folder / "settings.json").write_text(json.dumps(record, indent=1, default=str) + "\n")


def resolve(root, name):
    p = Path(name)
    return p if p.is_absolute() else Path(root) / p


def uint8_to_unit(images):
    return torch.from_numpy(np.asarray(images)).float() / 255.0


def load_expert(args, expert):
    path = {"red": args.red_net, "blue": args.blue_net}[expert]
    return ps.load_net(path)


def lone_denoiser(net, steer, labels):
    def denoise(z, s, step, second):
        steer.at(step, second)
        return net(z, s.expand(len(z)), labels)
    return denoise


# ---------------------------------------------------------------------------------------------------------------------------------------
# collect


@torch.no_grad()
def cmd_collect(args):
    ps.use_edm2(args.edm2)
    folder = ps.run_dir(args)
    write_settings(folder, args, {"fit_seed_rule": "outside the evaluation, tuning and check sets of split.json"})
    split = json.loads(Path(args.split).read_text())
    seeds = ps.parse_seeds(args.seeds)
    used = {s for name in split for k in split[name] for side in ("touching", "apart") for s in split[name][k][side]}
    clash = sorted(set(seeds) & used)
    if clash:
        raise SystemExit(f"fit seeds overlap the split's seed sets: {clash[:5]}...")
    empty = ps.load_mean_empty(args.mean_empty)
    t = ps.sigmas()
    counts = ps.parse_counts(args.counts)
    means, per_seed, begin = {}, {}, time.time()
    for expert in args.experts.split(","):
        net, encoder = load_expert(args, expert)
        steer = Steer(net)
        steer.mode = "record"
        means[expert], per_seed[expert] = {}, {}
        for k in counts:
            sums = {c: {b: None for b in BLOCKS} for c in ("right", "wrong")}
            n = {"right": 0, "wrong": 0}
            rows = []
            for batch in ps.batches(seeds, args.batch):
                steer.rec = {b: [None] * EVALS for b in BLOCKS}
                x, _ = ps.starting_noise(batch)
                x = ps.heun(lone_denoiser(net, steer, ps.one_hot(k, len(batch))), x, t)
                images = ps.to_uint8(encoder, x)
                ps.save(images, folder / expert / f"count-{k}", batch)
                own = pcr.count_objects(uint8_to_unit(images), empty)[COLOUR[expert]]
                right = torch.tensor([c == k for c in own], device=DEV)
                rows += [{"seed": s, "own_count": c, "right": c == k} for s, c in zip(batch, own)]
                for cls, mask in (("right", right), ("wrong", ~right)):
                    n[cls] += int(mask.sum())
                    w = mask.float()
                    for b in BLOCKS:
                        part = torch.stack([torch.einsum("n...,n->...", steer.rec[b][e].float(), w) for e in range(EVALS)])
                        sums[cls][b] = part if sums[cls][b] is None else sums[cls][b] + part   # (63, C, H, W)
            entry = {"n_right": n["right"], "n_wrong": n["wrong"]}
            for cls in ("right", "wrong"):
                entry[cls] = {b: (sums[cls][b] / max(1, n[cls])).cpu() for b in BLOCKS}
            means[expert][k] = entry
            per_seed[expert][f"count-{k}"] = rows
            print(json.dumps({"expert": expert, "count": k, "right": n["right"], "wrong": n["wrong"]}), flush=True)
        steer.mode = None
        del net
        torch.cuda.empty_cache()
    torch.save({"blocks": list(BLOCKS), "evals": EVALS, "seeds": args.seeds, "means": means, "min_class": MIN_CLASS},
               folder / "vectors.pt")
    summary = {"blocks": list(BLOCKS), "seeds": args.seeds, "min_class": MIN_CLASS, "seconds": round(time.time() - begin, 1),
               "experts": {}}
    for expert, per_k in means.items():
        summary["experts"][expert] = {}
        for k, e in per_k.items():
            ok = e["n_right"] >= MIN_CLASS and e["n_wrong"] >= MIN_CLASS
            norms = {b: {"vector_norm_by_step": [round(float((e["right"][b][i] - e["wrong"][b][i]).norm()), 4) for i in range(0, EVALS, 2)],
                         "right_mean_norm_by_step": [round(float(e["right"][b][i].norm()), 4) for i in range(0, EVALS, 2)]}
                     for b in BLOCKS}
            summary["experts"][expert][f"count-{k}"] = {"n_right": e["n_right"], "n_wrong": e["n_wrong"], "vector_used": ok,
                                                        "norms_first_evaluation_of_each_step": norms}
    (folder / "vectors.json").write_text(json.dumps(summary, indent=1) + "\n")
    (folder / "collect.json").write_text(json.dumps(per_seed, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------------------------
# lone


@torch.no_grad()
def cmd_lone(args):
    ps.use_edm2(args.edm2)
    folder = ps.run_dir(args)
    write_settings(folder, args)
    vectors, _ = load_vectors(resolve(args.root, args.vectors), args.spatial)
    empty = ps.load_mean_empty(args.mean_empty)
    t = ps.sigmas()
    counts = ps.parse_counts(args.counts)
    alphas = [float(a) for a in args.alphas.split(",")]
    window = parse_window(args.window)
    own = {}                                           # own[alpha][expert][k] = list of own counts, seed order
    saved_diff = {}
    begin = time.time()
    for expert in ("red", "blue"):
        net, encoder = load_expert(args, expert)
        steer = Steer(net)
        steer.window = window
        for alpha in alphas:
            steer.mode, steer.alpha = ("add" if alpha != 0 else None), alpha
            for k in counts:
                steer.vec = vectors[expert][k]
                seeds = ps.seeds_for(args, k)
                got = []
                for batch in ps.batches(seeds, args.batch):
                    x, _ = ps.starting_noise(batch)
                    x = ps.heun(lone_denoiser(net, steer, ps.one_hot(k, len(batch))), x, t)
                    images = ps.to_uint8(encoder, x)
                    ps.save(images, folder / f"a-{alpha:g}" / expert / f"count-{k}", batch)
                    got += pcr.count_objects(uint8_to_unit(images), empty)[COLOUR[expert]]
                    if alpha == 0:
                        saved = (LONE_RED if expert == "red" else LONE_BLUE) / f"count-{k}"
                        if all((saved / f"{s:06d}.png").exists() for s in batch):
                            old = ps.load_pictures(saved, batch)
                            diff = (uint8_to_unit(images) - old).abs().amax((1, 2, 3))
                            d = saved_diff.setdefault(f"{expert}/count-{k}", {"pictures": 0, "identical": 0, "max_grey_levels": 0})
                            d["pictures"] += len(batch)
                            d["identical"] += int((diff == 0).sum())
                            d["max_grey_levels"] = max(d["max_grey_levels"], int(round(float(diff.max()) * 255)))
                own.setdefault(alpha, {}).setdefault(expert, {})[k] = got
        steer.mode = None
        del net
        torch.cuda.empty_cache()
    result = {"settings": {"window": args.window, "spatial": args.spatial, "vectors": args.vectors, "blocks": list(BLOCKS),
                           "seed_choice": {"seeds": args.seeds, "split": args.split, "set": args.set, "side": args.side,
                                           "limit": args.limit}},
              "alpha0_against_saved_lone_pictures": saved_diff, "seconds": round(time.time() - begin, 1), "alphas": {}}
    for alpha in alphas:
        per, pooled = {}, {"seeds": 0, "red_right": 0, "blue_right": 0, "both_right": 0}
        for k in counts:
            seeds = ps.seeds_for(args, k)
            r, b = own[alpha]["red"][k], own[alpha]["blue"][k]
            rows = [{"seed": s, "red_count": rc, "blue_count": bc} for s, rc, bc in zip(seeds, r, b)]
            c = {"seeds": len(seeds), "red_right": sum(x == k for x in r), "blue_right": sum(x == k for x in b),
                 "both_right": sum(x == k and y == k for x, y in zip(r, b))}
            per[f"count-{k}"] = c | {"per_seed": rows}
            for key in pooled:
                pooled[key] += c[key]
        result["alphas"][f"{alpha:g}"] = {"pooled": pooled, "per_count": per}
        print(json.dumps({"alpha": alpha, "window": args.window, "spatial": args.spatial, "pooled": pooled,
                          **{ck: {x: v[x] for x in ("red_right", "blue_right", "both_right")} for ck, v in per.items()}}), flush=True)
    (folder / "lone-read.json").write_text(json.dumps(result, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------------------------
# pick


def cmd_pick(args):
    folder = ps.run_dir(args)
    rows = []
    for name in args.reads.split(","):
        data = json.loads(resolve(args.root, name).read_text())
        s = data["settings"]
        base = data["alphas"]["0"]["pooled"]["both_right"] if "0" in data["alphas"] else None
        for a, v in data["alphas"].items():
            rows.append({"read": name, "window": s["window"], "spatial": s["spatial"], "alpha": float(a), **v["pooled"],
                         "both_right_gain_over_alpha0": None if base is None else v["pooled"]["both_right"] - base})
    window_order = {"0-15": 0, "0-21": 1}
    rows.sort(key=lambda r: (-r["both_right"], r["alpha"], window_order.get(r["window"], 9), r["spatial"] != "map"))
    steered = [r for r in rows if r["alpha"] != 0]
    out = {"rule": PICK_RULE, "picked": steered[0] if steered else None, "rows": rows}
    (folder / "pick.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["picked"]), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# composed


@torch.no_grad()
def cmd_composed(args):
    import paper1_interaction as pint
    folder = ps.run_dir(args)
    write_settings(folder, args, {"composed_rule": "paper1_interaction.interaction_denoiser unchanged, with red and blue each "
                                                   "steered by their own vector at count k; the empty-scene model unsteered"})
    nets, encoder = ps.load_three(args)
    model, record = pint.load_interaction(resolve(args.root, args.checkpoint))
    vectors, _ = load_vectors(resolve(args.root, args.vectors), args.spatial)
    steers = {"red": Steer(nets[0]), "blue": Steer(nets[1])}
    for st in steers.values():
        st.window, st.alpha, st.mode = parse_window(args.window), args.alpha, ("add" if args.alpha != 0 else None)
    t = ps.sigmas()
    counts = ps.parse_counts(args.counts)
    pictures, begin = 0, time.time()
    for k in counts:
        for expert, st in steers.items():
            st.vec = vectors[expert][k]
        for batch in ps.batches(ps.seeds_for(args, k), args.batch):
            x, _ = ps.starting_noise(batch)
            inner = pint.interaction_denoiser(nets, model, k, len(batch), applications=args.delta_applications)

            def denoise(z, s, step, second=False, inner=inner):
                for st in steers.values():
                    st.at(step, second)
                return inner(z, s, step, second)
            x = ps.heun(denoise, x, t)
            ps.save(ps.to_uint8(encoder, x), folder / f"count-{k}", batch)
            pictures += len(batch)
    seconds = time.time() - begin
    ps.log_json(folder, "timing", {"stage": "p1v-composed", "alpha": args.alpha, "window": args.window, "spatial": args.spatial,
                                   "checkpoint": args.checkpoint, "checkpoint_update": record.get("update"),
                                   "delta_applications": args.delta_applications, "pictures": pictures,
                                   "seconds": round(seconds, 1), "device": ps.device_name()})


# ---------------------------------------------------------------------------------------------------------------------------------------
# sheet


def cmd_sheet(args):
    folder = ps.run_dir(args)
    read = json.loads((folder / "lone-read.json").read_text())
    alpha = f"{args.alpha:g}"
    for k in ps.parse_counts(args.counts):
        rows0 = read["alphas"]["0"]["per_count"][f"count-{k}"]["per_seed"][:SHEET_SEEDS]
        rows1 = {r["seed"]: r for r in read["alphas"][alpha]["per_count"][f"count-{k}"]["per_seed"]}
        seeds = [r["seed"] for r in rows0]
        paths, labels = [], []
        for expert in ("red", "blue"):
            for a, rows in (("0", {r["seed"]: r for r in rows0}), (alpha, rows1)):
                for s in seeds:
                    paths.append(folder / f"a-{a}" / expert / f"count-{k}" / f"{s:06d}.png")
                    labels.append(f"a{a} {rows[s][expert + '_count']}")
        ps.sheet(paths, SHEET_SEEDS, scale=2, labels=labels).save(folder / f"sheet-count-{k}-a{alpha}.png")
    (folder / f"sheet-a{alpha}.txt").write_text(
        f"sheet-count-<k>-a{alpha}.png: {SHEET_SEEDS} tuning touching seeds of count k in seed order, one per column. Rows: red at "
        f"alpha 0, red at alpha {alpha}, blue at alpha 0, blue at alpha {alpha}. Each label is 'a<alpha> <own count read>'.\n")


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p, nets=True, batch=ps.BATCH):
        p.add_argument("--run", required=True, help="outputs go to <root>/<run>/")
        p.add_argument("--root", default=str(ps.PAPER1_ROOT))
        p.add_argument("--counts", default="1,2,3")
        if nets:
            p.add_argument("--red-net", default=str(ps.RED_NET))
            p.add_argument("--blue-net", default=str(ps.BLUE_NET))
            p.add_argument("--empty-net", default=str(ps.EMPTY_NET))
            p.add_argument("--edm2", default=str(ps.EDM2_DIR))
            p.add_argument("--batch", type=int, default=batch)
            p.add_argument("--mean-empty", default=str(pcr.MEAN_EMPTY))
        return p

    def seeds(p):
        p.add_argument("--seeds", help="seed ranges; or choose them from a split file below")
        p.add_argument("--split", default=str(SPLIT))
        p.add_argument("--set", choices=ps.SEED_SETS)
        p.add_argument("--side", choices=["touching", "apart"], default="touching")
        p.add_argument("--limit", type=int)

    def steering(p):
        p.add_argument("--vectors", required=True, help="vectors.pt from collect (absolute, or under --root)")
        p.add_argument("--window", default=WINDOW_DEFAULT, help="sampler steps steered, first-last (default %(default)s)")
        p.add_argument("--spatial", choices=("map", "channel"), default="map")

    p = common(sub.add_parser("collect"), batch=COLLECT_BATCH)
    p.add_argument("--seeds", default=FIT_SEEDS)
    p.add_argument("--split", default=str(SPLIT), help="the split whose seed sets the fit seeds must avoid")
    p.add_argument("--experts", default="red,blue")

    p = common(sub.add_parser("lone"))
    seeds(p)
    steering(p)
    p.add_argument("--alphas", default="0,0.5,1,2,4")

    p = sub.add_parser("pick")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ps.PAPER1_ROOT))
    p.add_argument("--reads", required=True, help="comma-separated lone-read.json files")

    p = common(sub.add_parser("composed"))
    seeds(p)
    steering(p)
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--checkpoint", default="paper1-methodA-joint4-w192-u48k/interaction.pt")
    p.add_argument("--delta-applications", type=int, default=2)

    p = common(sub.add_parser("sheet"), nets=False)
    p.add_argument("--alpha", type=float, required=True)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"collect": cmd_collect, "lone": cmd_lone, "pick": cmd_pick, "composed": cmd_composed, "sheet": cmd_sheet}[args.stage](args)


if __name__ == "__main__":
    main()
