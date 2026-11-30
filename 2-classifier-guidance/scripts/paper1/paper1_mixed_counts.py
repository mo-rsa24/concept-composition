#!/usr/bin/env python3
"""Paper 1, queue item P1-q: the experts asked for different counts (red k, blue m, k not equal to m). A measurement, no bar.

Every composed run before this asked both colours for the same count. Here each method draws, at each pair (k, m) and fresh seed,
a scene that should hold k red and m blue objects:
  plainsum  D_red(told k) + D_blue(told m) - D_empty, the plain sum (paper1_sample.plainsum_denoiser with two labels)
  paste     the red lone sample drawn at k and the blue lone sample drawn at m, pasted with the lower object on top where they
            overlap (paper1_sample.paste_lower_on_top, the paste row every comparison uses)
  methoda   Method A (paper1_interaction.interaction_denoiser with blue_k: red told k, blue told m, delta told the mean of the two
            one-hots, since it was trained on equal counts only), with --delta-applications 2 for the correction applied twice per
            step, the default sampler since 2026-11-29 17:20
Pictures go to <run>/red<k>-blue<m>/<seed:06d>.png, every method from each seed's own starting noise (paper1_sample.starting_noise).

read: per method and pair, with the automatic counter's settings unchanged (paper1_count_read.count_objects):
  counts right          red count k and blue count m, over all seeds and over the touching seeds
  red right, blue right each colour alone
  touching              the pair's lone samples (red at k, blue at m) touch by the split rule (not paper1_sample.apart)
  red meets blue        paper1_sample.contact on the touching seeds, the contact read of every earlier row
Output mixed-read.json (with per-seed rows) and mixed-read.md (the table).

  python paper1_mixed_counts.py plainsum --run paper1-mixed-counts/plainsum --seeds 40000-40255
  python paper1_mixed_counts.py paste --run paper1-mixed-counts/paste --red-dir paper1-mixed-counts/lone-red \\
      --blue-dir paper1-mixed-counts/lone-blue --seeds 40000-40255
  python paper1_mixed_counts.py methoda --run paper1-mixed-counts/methodA-twice --checkpoint paper1-methodA-joint4-w192-u48k/interaction.pt \\
      --delta-applications 2 --seeds 40000-40255
  python paper1_mixed_counts.py read --run paper1-mixed-counts/read --folders paper1-mixed-counts/plainsum,paper1-mixed-counts/paste,... \\
      --red-dir paper1-mixed-counts/lone-red --blue-dir paper1-mixed-counts/lone-blue --seeds 40000-40255
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_disc as pdisc  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_count_read as pcr  # noqa: E402

MIXED_PAIRS = "1:2,1:3,2:1,2:3,3:1,3:2"
MEAN_EMPTY = ps.PAPER1_ROOT / "paper1-first-lone-red" / "mean-empty.pt"


def parse_pairs(text):
    pairs = []
    for part in text.split(","):
        k, m = (int(v) for v in part.split(":"))
        if k not in ps.COUNTS or m not in ps.COUNTS:
            raise SystemExit(f"counts must be among {ps.COUNTS}")
        pairs.append((k, m))
    return pairs


def pair_dir(folder, k, m):
    return Path(folder) / f"red{k}-blue{m}"


def resolve(args, path):
    return pdisc.resolve(args.root, path)


@torch.no_grad()
def draw(args, make_denoiser, stage, extra=None):
    folder = ps.run_dir(args)
    nets, encoder = ps.load_three(args)
    t = ps.sigmas()
    seeds, pictures, begin = ps.parse_seeds(args.seeds), 0, time.time()
    for k, m in parse_pairs(args.pairs):
        for batch in ps.batches(seeds, args.batch):
            x, _ = ps.starting_noise(batch)
            x = ps.heun(make_denoiser(nets, k, m, len(batch)), x, t)
            ps.save(ps.to_uint8(encoder, x), pair_dir(folder, k, m), batch)
            pictures += len(batch)
    seconds = time.time() - begin
    ps.log_json(folder, "timing", {"stage": stage, "pairs": args.pairs, "seeds": args.seeds, **(extra or {}), "pictures": pictures,
                                   "seconds": round(seconds, 1), "seconds_per_picture": round(seconds / max(1, pictures), 4),
                                   "device": ps.device_name()})


def cmd_plainsum(args):
    draw(args, lambda nets, k, m, n: ps.plainsum_denoiser(nets, ps.one_hot(k, n), ps.one_hot(m, n)), "mixed-plainsum")


def cmd_methoda(args):
    model, record = pi.load_interaction(resolve(args, args.checkpoint))
    draw(args, lambda nets, k, m, n: pi.interaction_denoiser(nets, model, k, n, applications=args.delta_applications, blue_k=m),
         "mixed-methodA", {"checkpoint": args.checkpoint, "checkpoint_update": record.get("update"),
                           "delta_applications": args.delta_applications,
                           "delta_count": ("red's and blue's counts, two one-hots (--two-count)" if model.two_count
                                           else "mean of red's and blue's one-hots")})


def cmd_paste(args):
    folder = ps.run_dir(args)
    empty = ps.load_mean_empty(args.mean_empty)
    seeds = ps.parse_seeds(args.seeds)
    for k, m in parse_pairs(args.pairs):
        for batch in ps.batches(seeds, 512):
            red = ps.load_pictures(resolve(args, args.red_dir) / f"count-{k}", batch)
            blue = ps.load_pictures(resolve(args, args.blue_dir) / f"count-{m}", batch)
            pasted, _ = ps.paste_lower_on_top(red, blue, empty)
            ps.save((pasted * 255).round().clamp(0, 255).byte().numpy(), pair_dir(folder, k, m), batch)
    ps.log_json(folder, "timing", {"stage": "mixed-paste", "order": "lower-on-top", "pairs": args.pairs, "seeds": args.seeds,
                                   "red_dir": args.red_dir, "blue_dir": args.blue_dir})


def summarise(rows):
    touch = [r for r in rows if r["touching"]]
    return {"seeds": len(rows), "counts_right": sum(r["counts_right"] for r in rows),
            "red_right": sum(r["red_right"] for r in rows), "blue_right": sum(r["blue_right"] for r in rows),
            "touching_seeds": len(touch), "counts_right_touching": sum(r["counts_right"] for r in touch),
            "red_meets_blue_touching": sum(r["contact"] for r in touch),
            "counts_right_and_meets_touching": sum(r["counts_right"] and r["contact"] for r in touch)}


def cmd_read(args):
    folder = ps.run_dir(args)
    empty = ps.load_mean_empty(args.mean_empty)
    seeds = ps.parse_seeds(args.seeds)
    pairs = parse_pairs(args.pairs)
    touching = {}
    for k, m in pairs:
        red = ps.load_pictures(resolve(args, args.red_dir) / f"count-{k}", seeds)
        blue = ps.load_pictures(resolve(args, args.blue_dir) / f"count-{m}", seeds)
        touching[(k, m)] = (~ps.apart(red, blue, empty)).tolist()
    result = {"settings": {"fg": pcr.FG, "margin": pcr.MARGIN, "close": pcr.CLOSE, "min_size": pcr.MIN_SIZE},
              "seeds": args.seeds, "red_dir": args.red_dir, "blue_dir": args.blue_dir, "rows": {}}
    for name in args.folders.split(","):
        src = resolve(args, name)
        per = {}
        for k, m in pairs:
            images = ps.load_pictures(pair_dir(src, k, m), seeds)
            rc, bc = pcr.count_objects(images, empty)
            meets = ps.contact(images, empty).tolist()
            rows = [{"seed": s, "red_count": r, "blue_count": b, "red_right": r == k, "blue_right": b == m,
                     "counts_right": r == k and b == m, "touching": bool(tc), "contact": bool(c)}
                    for s, r, b, tc, c in zip(seeds, rc, bc, touching[(k, m)], meets)]
            per[f"red{k}-blue{m}"] = summarise(rows) | {"per_seed": rows}
        mixed = [r for (k, m) in pairs if k != m for r in per[f"red{k}-blue{m}"]["per_seed"]]
        result["rows"][name] = {"pictures": str(src), "mixed_pooled": summarise(mixed) if mixed else None, "per_pair": per}
        print(json.dumps({name: {p: {x: v[x] for x in ("counts_right", "touching_seeds", "red_meets_blue_touching")}
                                 for p, v in per.items()}}), flush=True)
    (folder / "mixed-read.json").write_text(json.dumps(result, indent=1) + "\n")
    lines = ["| method | pair (red k, blue m) | seeds | counts right | red right | blue right | touching seeds | counts right, touching "
             "| red meets blue, touching |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in result["rows"].items():
        for p, v in row["per_pair"].items():
            lines.append(f"| {Path(name).name} | {p} | {v['seeds']} | {v['counts_right']} | {v['red_right']} | {v['blue_right']} | "
                         f"{v['touching_seeds']} | {v['counts_right_touching']} | {v['red_meets_blue_touching']} |")
        if row["mixed_pooled"]:
            v = row["mixed_pooled"]
            lines.append(f"| {Path(name).name} | six mixed pairs pooled | {v['seeds']} | {v['counts_right']} | {v['red_right']} | "
                         f"{v['blue_right']} | {v['touching_seeds']} | {v['counts_right_touching']} | {v['red_meets_blue_touching']} |")
    (folder / "mixed-read.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p, nets=False):
        p.add_argument("--run", required=True, help="outputs go to <root>/<run>/")
        p.add_argument("--root", default=str(ps.PAPER1_ROOT))
        p.add_argument("--seeds", required=True, help="seed ranges such as 40000-40255")
        p.add_argument("--pairs", default=MIXED_PAIRS, help="red:blue count pairs (default the six mixed pairs %(default)s)")
        if nets:
            p.add_argument("--red-net", default=str(ps.RED_NET))
            p.add_argument("--blue-net", default=str(ps.BLUE_NET))
            p.add_argument("--empty-net", default=str(ps.EMPTY_NET))
            p.add_argument("--edm2", default=str(ps.EDM2_DIR))
            p.add_argument("--batch", type=int, default=ps.BATCH)
        return p

    common(sub.add_parser("plainsum"), nets=True)
    p = common(sub.add_parser("methoda"), nets=True)
    p.add_argument("--checkpoint", required=True, help="Method A's interaction.pt")
    p.add_argument("--delta-applications", type=int, default=2, help="delta applied this many times per evaluation (default %(default)s)")
    for name in ("paste", "read"):
        p = common(sub.add_parser(name))
        p.add_argument("--red-dir", required=True, help="red lone samples at these seeds, count-<k>/")
        p.add_argument("--blue-dir", required=True, help="blue lone samples at these seeds, count-<m>/")
        p.add_argument("--mean-empty", default=str(MEAN_EMPTY))
        if name == "read":
            p.add_argument("--folders", required=True, help="comma-separated method folders holding red<k>-blue<m>/")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"plainsum": cmd_plainsum, "methoda": cmd_methoda, "paste": cmd_paste, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
