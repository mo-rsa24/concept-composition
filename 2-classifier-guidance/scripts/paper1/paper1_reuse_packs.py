#!/usr/bin/env python3
"""Paper 1, queue item P1-aa: is the learned interaction a reusable rule? Train two-count corrections on simple count pairings and
read them on all nine.

Three training regimes, each N touching joint scenes in all, every one a two-count correction (paper1_interaction.py train
--two-count) with the same seed, width and updates:
  A  all N scenes are (1 red, 1 blue)
  B  N split evenly over (1,1), (1,2), (2,1), (2,2)
  C  N split evenly over all nine (red, blue) pairs, counts 1 to 3
Each regime is then read on all nine pairs, so the pairs a regime never trained on show whether what it learned carries over.

Where each pair's scenes come from (its pool):
  equal pairs (k, k)    every picture in the equal pack's count-<k>/ (paper1-pack-joint4-touching/s1, the best version's
                        positives, all touching), in file-number order; that pack mixes four render sets, numbered 00xxxx,
                        10xxxx, 20xxxx and 40xxxx
  unequal pairs (r, b)  the first POOL_CAP (1,213) touching scenes of the render set paper1-render-mixed-r<r>b<b>, in render-index
                        order: the same scenes paper1_mixed_pack.py pack gives P1-s, by the same touching rule (paper1_pack.near)
Each pool is shuffled once by a fixed generator (SELECT_SEED + 10 r + b) and a regime takes the first N / (pairs in the regime)
scenes of that order, so the regimes' scenes are nested: C's (1,1) scenes are among B's, and B's among A's. Only the mix differs.

The pack folder is the training folder train --two-count reads: count-<k>/<number>.png for equal pairs (copied unchanged, keeping
the equal pack's numbers) and count-<r>-<b>/<number>.png for unequal pairs (squashed to 64 pixels as paper1_mixed_pack.py does,
numbered 600,000 + (10 r + b) * 10,000 + render index, as in P1-s's pack). The trainer itself holds out every tenth scene in
number order for its validation loss, so each regime validates on its own pairs and never sees the others even when choosing its
checkpoint.

Subcommands:
  table    how many touching scenes each pair's pool holds, and N: the largest multiple of 36 (so N splits evenly over 1, 4 and 9
           pairs) that every regime can draw. Writes <run>/table.json and prints the table.
  pack     one regime's training folder: <run>/count-*/, pack.json (every file, its source and SHA-256, the rule) and
           composition.txt. Exits 1 if a pool is short, a scene's colours do not match its pair, a file number repeats, or the
           same 64-pixel picture appears under two pairs. An unequal pool still rendering (fewer than POOL_CAP touching scenes)
           is refused, since its shuffle would change as it grows; --partial-pool allows it, for a smoke test only.
  summary  one regime's read on all nine pairs, from the equal read (paper1_count_read.py read, count-read.json, on the 626
           touching evaluation cases) and the unequal read (paper1_mixed_counts.py read, mixed-read.json, on seeds 40,000 to
           40,255): per pair the cases (touching), red meets blue, counts right and both, with the pairs this regime never saw
           marked, and pooled over the pairs regime A never saw and the pairs regime B never saw. Writes summary.json and
           summary.md and logs a per-pair table to W&B (a failure to reach W&B is printed and exits 0; --no-wandb skips it).
           No verdict: the bar lives in the supervisor's log.

  python paper1_reuse_packs.py table --run paper1-p1aa-table
  python paper1_reuse_packs.py pack --run paper1-p1aa-reuse-a/pack --regime A --n 756
  python paper1_reuse_packs.py summary --run paper1-p1aa-reuse-a/summary --regime A \\
      --equal-read paper1-p1aa-reuse-a/read/count-read.json --equal-pictures paper1-p1aa-reuse-a/rows \\
      --mixed-read paper1-p1aa-reuse-a/mixed/read/mixed-read.json --mixed-pictures paper1-p1aa-reuse-a/mixed/methodA-twice
"""
import argparse
import hashlib
import json
import shutil
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_pack as pp  # noqa: E402  near, to_64, resolve
import paper1_mixed_pack as pmp  # noqa: E402  rendered_indices, scene_masks, NUMBER_BASE, NUMBER_SPAN

PAPER1_ROOT = pp.PAPER1_ROOT
EQUAL_PACK = PAPER1_ROOT / "paper1-pack-joint4-touching" / "s1"
RENDER_SET = "paper1-render-mixed-r{r}b{b}/renders/mixed-r{r}b{b}"
POOL_CAP = 1213                 # touching scenes per unequal set, P1-s's per-combination count
SELECT_SEED = 20261201          # the shuffle of each pool: numpy default_rng(SELECT_SEED + 10 r + b)
SPLIT_LCM = 36                  # N splits evenly over 1, 4 and 9 pairs
WANDB_ENTITY, WANDB_PROJECT = "prime_lab", "poe-repair-animals-compose"
ALL_PAIRS = [(r, b) for r in (1, 2, 3) for b in (1, 2, 3)]
REGIMES = {"A": [(1, 1)], "B": [(1, 1), (1, 2), (2, 1), (2, 2)], "C": ALL_PAIRS}
REGIME_WORDS = {"A": "1 red and 1 blue only", "B": "(1,1), (1,2), (2,1) and (2,2)", "C": "all nine count pairs"}


def pair_name(r, b):
    return f"red{r}-blue{b}"


# ---------------------------------------------------------------------------------------------------------------------------------------
# Pools


def equal_pool(k, equal_dir):
    """The equal pack's count-<k>/ pictures in file-number order."""
    return sorted((Path(equal_dir) / f"count-{k}").glob("*.png"), key=lambda p: int(p.stem))


def unequal_pool(r, b, root, cap=POOL_CAP, partial=False):
    """(render folder, the first `cap` touching render indices in render order, rendered so far). Checks every scene's colours."""
    renders = pp.resolve(root, RENDER_SET.format(r=r, b=b))
    done = pmp.rendered_indices(renders) if renders.is_dir() else []
    touching = []
    for i in done:
        red, blue, colours, _ = pmp.scene_masks(renders, i)
        if (colours.count("red"), colours.count("blue")) != (r, b):
            raise SystemExit(f"{renders.name}_{i:06d}: {colours.count('red')} red and {colours.count('blue')} blue, set is {r}:{b}")
        if pp.near(red, blue):
            touching.append(i)
            if len(touching) >= cap:
                break
    if len(touching) < cap and not partial:
        raise SystemExit(f"{renders}: {len(touching)} touching scenes of {len(done)} rendered, below the pool of {cap}; the set is "
                         "still rendering or short (--partial-pool for a smoke test only)")
    return renders, touching, len(done)


def shuffled(items, r, b):
    order = np.random.default_rng(SELECT_SEED + 10 * r + b).permutation(len(items))
    return [items[i] for i in order]


def choose_n(sizes):
    """The largest multiple of SPLIT_LCM every regime can draw from pools of these sizes ({(r, b): size})."""
    limits = {name: min(sizes[p] * len(pairs) for p in pairs) for name, pairs in REGIMES.items()}
    return (min(limits.values()) // SPLIT_LCM) * SPLIT_LCM, limits


# ---------------------------------------------------------------------------------------------------------------------------------------
# table


def cmd_table(args):
    folder = pp.resolve(args.root, args.run)
    folder.mkdir(parents=True, exist_ok=True)
    sizes, rows = {}, []
    for r, b in ALL_PAIRS:
        if r == b:
            n = len(equal_pool(r, pp.resolve(args.root, args.equal)))
            rows.append({"pair": pair_name(r, b), "pool": n, "source": str(args.equal), "rendered": None})
        else:
            renders, touching, rendered = unequal_pool(r, b, args.root, partial=True)
            n = len(touching)
            rows.append({"pair": pair_name(r, b), "pool": n, "source": str(renders), "rendered": rendered,
                         "still_short_of_pool_cap": n < POOL_CAP})
        sizes[(r, b)] = n
    # An unequal set still rendering counts at the cap it will reach, since its job renders until it holds POOL_CAP.
    final = {p: (POOL_CAP if p[0] != p[1] else s) for p, s in sizes.items()}
    n, limits = choose_n(final)
    per_pair = {name: n // len(pairs) for name, pairs in REGIMES.items()}
    out = {"pools": rows, "pool_cap_unequal": POOL_CAP, "n": n, "per_pair": per_pair,
           "regime_limits": limits, "rule": f"largest multiple of {SPLIT_LCM} at most every regime's limit (the smallest pool "
                                             "in it times its number of pairs); an unequal pool counts at the cap its render reaches"}
    (folder / "table.json").write_text(json.dumps(out, indent=1) + "\n")
    print("| pair (red, blue) | touching scenes in its pool | rendered |")
    print("|---|---:|---:|")
    for row in rows:
        print(f"| {row['pair']} | {row['pool']} | {row['rendered'] if row['rendered'] is not None else 'equal pack'} |")
    print(json.dumps({k: out[k] for k in ("n", "per_pair", "regime_limits")}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# pack


def cmd_pack(args):
    pairs = REGIMES[args.regime]
    if args.n % len(pairs):
        raise SystemExit(f"--n {args.n} does not split evenly over regime {args.regime}'s {len(pairs)} pairs")
    each = args.n // len(pairs)
    folder = pp.resolve(args.root, args.run)
    if any(folder.glob("count-*/*.png")):
        raise SystemExit(f"{folder} already holds pictures; a pack is written once")
    folder.mkdir(parents=True, exist_ok=True)
    equal_dir = pp.resolve(args.root, args.equal)
    files, hashes, numbers, lines, pools = [], {}, set(), [], {}
    for r, b in pairs:
        if r == b:
            pool = equal_pool(r, equal_dir)
            pools[pair_name(r, b)] = {"size": len(pool), "source": str(equal_dir / f"count-{r}"), "order": "file number"}
            chosen = shuffled(pool, r, b)[:each]
            if len(chosen) < each:
                raise SystemExit(f"{pair_name(r, b)}: {len(pool)} scenes in its pool, {each} asked")
            sub = f"count-{r}"
            (folder / sub).mkdir(exist_ok=True)
            for src in chosen:
                rel = f"{sub}/{src.name}"
                shutil.copy2(src, folder / rel)
                pixels = np.asarray(Image.open(src).convert("RGB"))
                files.append({"file": rel, "pair": pair_name(r, b), "source": str(src)})
                hashes.setdefault(hashlib.sha256(pixels.tobytes()).hexdigest(), set()).add(pair_name(r, b))
                numbers.add(int(src.stem))
        else:
            renders, touching, rendered = unequal_pool(r, b, args.root, partial=args.partial_pool)
            pools[pair_name(r, b)] = {"size": len(touching), "rendered": rendered, "source": str(renders),
                                      "order": f"render index; the first {POOL_CAP} touching", "partial": len(touching) < POOL_CAP}
            chosen = shuffled(touching, r, b)[:each]
            if len(chosen) < each:
                raise SystemExit(f"{pair_name(r, b)}: {len(touching)} touching scenes in its pool, {each} asked")
            sub = f"count-{r}-{b}"
            (folder / sub).mkdir(exist_ok=True)
            for i in sorted(chosen):
                number = pmp.NUMBER_BASE + (10 * r + b) * pmp.NUMBER_SPAN + i
                small = np.clip(np.round(pp.to_64(renders / "images" / ("%s_%06d.png" % (renders.name, i))) * 255), 0, 255).astype(np.uint8)
                rel = f"{sub}/{number:06d}.png"
                Image.fromarray(small, "RGB").save(folder / rel)
                files.append({"file": rel, "pair": pair_name(r, b), "source": str(renders / "images" / ("%s_%06d.png" % (renders.name, i))),
                              "render_index": i})
                hashes.setdefault(hashlib.sha256(small.tobytes()).hexdigest(), set()).add(pair_name(r, b))
                numbers.add(number)
        lines.append(f"{pair_name(r, b)}: {each} taken of a pool of {pools[pair_name(r, b)]['size']}")
    if len(numbers) != len(files):
        raise SystemExit("file numbers repeat across pairs")
    across = {h: sorted(p) for h, p in hashes.items() if len(p) > 1}
    if across:
        raise SystemExit(f"{len(across)} pictures appear under more than one pair")
    record = {"regime": args.regime, "regime_pairs": [pair_name(*p) for p in pairs], "n": args.n, "per_pair": each,
              "select_seed": SELECT_SEED, "pool_cap_unequal": POOL_CAP, "pools": pools,
              "rule": "each pair's pool shuffled by numpy default_rng(select_seed + 10 r + b), the first per_pair taken; pools as in "
                      "the module docstring; the trainer holds out every tenth scene in number order",
              "duplicate_pictures_within_a_pair": len(files) - len(hashes), "files": files}
    (folder / "pack.json").write_text(json.dumps(record, indent=1) + "\n")
    text = [f"Paper 1 P1-aa pack, regime {args.regime} ({REGIME_WORDS[args.regime]}): {args.n} scenes, {each} per pair"] + lines + \
           [f"identical pictures within a pair (the trainer keeps them on one side of its split): {record['duplicate_pictures_within_a_pair']}"]
    (folder / "composition.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# summary


def pick(entries, wanted, root):
    if wanted is None:
        key = next(iter(entries))
        return key, entries[key]
    w = pp.resolve(root, wanted)
    for key in entries:
        if pp.resolve(root, key) == w:
            return key, entries[key]
    raise SystemExit(f"{wanted} is not among the read's folders: {list(entries)}")


def pooled(rows, names):
    sel = [r for r in rows if r["pair"] in names]
    cases = sum(r["cases"] for r in sel)
    contact = sum(r["contact"] for r in sel)
    counts = sum(r["counts_right"] for r in sel)
    both = sum(r["counts_right_and_contact"] for r in sel)
    return {"pairs": [r["pair"] for r in sel], "cases": cases, "contact": contact, "counts_right": counts,
            "counts_right_and_contact": both, "contact_share": round(contact / cases, 4) if cases else None,
            "counts_right_share": round(counts / cases, 4) if cases else None,
            "counts_right_and_contact_share": round(both / cases, 4) if cases else None}


def cmd_summary(args):
    folder = pp.resolve(args.root, args.run)
    folder.mkdir(parents=True, exist_ok=True)
    seen = {pair_name(*p) for p in REGIMES[args.regime]}
    unseen_a = {pair_name(*p) for p in ALL_PAIRS} - {pair_name(*p) for p in REGIMES["A"]}
    unseen_b = {pair_name(*p) for p in ALL_PAIRS} - {pair_name(*p) for p in REGIMES["B"]}
    eq_key, eq = pick(json.loads(pp.resolve(args.root, args.equal_read).read_text()), args.equal_pictures, args.root)
    mx_all = json.loads(pp.resolve(args.root, args.mixed_read).read_text())
    mx_key, mx = pick(mx_all["rows"], args.mixed_pictures, args.root)
    rows = []
    for r, b in ALL_PAIRS:
        name = pair_name(r, b)
        if r == b:
            v = eq["per_count"][f"count-{r}"]
            rows.append({"pair": name, "red": r, "blue": b, "read_on": "the 626 touching evaluation cases (this count's share)",
                         "cases": v["seeds"], "contact": v["contact"], "counts_right": v["counts_right"],
                         "counts_right_and_contact": sum(1 for s in v["per_seed"] if s["counts_right"] and s["contact"]),
                         "right": v["right"], "all_seeds": None, "counts_right_all_seeds": None})
        else:
            v = mx["per_pair"][name]
            rows.append({"pair": name, "red": r, "blue": b, "read_on": f"unequal evaluation seeds {mx_all['seeds']}, touching seeds",
                         "cases": v["touching_seeds"], "contact": v["red_meets_blue_touching"],
                         "counts_right": v["counts_right_touching"], "counts_right_and_contact": v["counts_right_and_meets_touching"],
                         "right": None, "all_seeds": v["seeds"], "counts_right_all_seeds": v["counts_right"]})
        rows[-1].update({"seen_in_training": name in seen, "never_seen_by_this_regime": name not in seen,
                         "never_seen_by_regime_A": name in unseen_a, "never_seen_by_regime_B": name in unseen_b})
        c = rows[-1]["cases"]
        rows[-1].update({"contact_share": round(rows[-1]["contact"] / c, 4) if c else None,
                         "counts_right_share": round(rows[-1]["counts_right"] / c, 4) if c else None})
    names = [r["pair"] for r in rows]
    out = {"regime": args.regime, "regime_pairs": sorted(seen), "equal_read": str(args.equal_read), "equal_pictures": eq_key,
           "mixed_read": str(args.mixed_read), "mixed_pictures": mx_key,
           "lines": {"cases": "touching cases: for equal pairs the evaluation cases of the split (all touching); for unequal pairs the "
                              "seeds whose lone red and lone blue samples touch (paper1_mixed_counts.py read)",
                     "contact": "red meets blue (paper1_sample.contact) on those cases",
                     "counts_right": "the automatic counter reads red's asked count and blue's asked count, on those cases",
                     "counts_right_and_contact": "both on the same case",
                     "right": "equal pairs only: counts right, contact and not mostly purple (paper1_count_read's right)"},
           "per_pair": rows,
           "pooled": {"pairs_regime_A_never_saw": pooled(rows, unseen_a), "pairs_regime_B_never_saw": pooled(rows, unseen_b),
                      "pairs_this_regime_never_saw": pooled(rows, set(names) - seen), "pairs_this_regime_saw": pooled(rows, seen),
                      "all_nine": pooled(rows, set(names))}}
    md = [f"P1-aa regime {args.regime} ({REGIME_WORDS[args.regime]}), read on all nine pairs; * = a pair this regime never trained on",
          "", "| pair (red, blue) | read on | cases | red meets blue | counts right | both |", "|---|---|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['red']},{r['blue']}{'' if r['seen_in_training'] else ' *'} | {'626 evaluation' if r['red'] == r['blue'] else 'seeds 40,000+'} "
                  f"| {r['cases']} | {r['contact']} | {r['counts_right']} | {r['counts_right_and_contact']} |")
    for key, v in out["pooled"].items():
        md.append(f"| pooled: {key.replace('_', ' ')} | | {v['cases']} | {v['contact']} | {v['counts_right']} | {v['counts_right_and_contact']} |")
    out["wandb"] = None
    if args.wandb:
        try:
            out["wandb"] = log_wandb(args, out)
        except Exception as error:   # the local files still hold every number
            traceback.print_exc()
            out["wandb"] = f"not logged: {error}"
    (folder / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    (folder / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    print(json.dumps({"wandb": out["wandb"]}), flush=True)


def log_wandb(args, out):
    import wandb
    tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()] + [f"code:{args.run}"]
    run = wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, job_type="paper1-read", name=args.title or args.run,
                     notes=args.notes, tags=tags, group=args.group,
                     config={"code_name": args.run, "regime": out["regime"], "regime_pairs": out["regime_pairs"],
                             "equal_read": out["equal_read"], "mixed_read": out["mixed_read"]}, reinit=True)
    cols = ["pair (red, blue)", "trained on it", "read on", "cases", "red meets blue", "counts right", "both",
            "red meets blue share", "counts right share"]
    table = wandb.Table(columns=cols)
    for r in out["per_pair"]:
        table.add_data(f"{r['red']},{r['blue']}", r["seen_in_training"], r["read_on"], r["cases"], r["contact"], r["counts_right"],
                       r["counts_right_and_contact"], r["contact_share"], r["counts_right_share"])
    pooled_t = wandb.Table(columns=["pairs", "cases", "red meets blue", "counts right", "both", "red meets blue share", "counts right share"])
    for key, v in out["pooled"].items():
        pooled_t.add_data(key.replace("_", " "), v["cases"], v["contact"], v["counts_right"], v["counts_right_and_contact"],
                          v["contact_share"], v["counts_right_share"])
    run.log({"reuse/per_pair": table, "reuse/pooled": pooled_t})
    summ = {}
    for r in out["per_pair"]:
        summ.update({f"pair/{r['pair']}/{x}": r[x] for x in ("cases", "contact", "counts_right", "contact_share", "counts_right_share")})
    for key, v in out["pooled"].items():
        summ.update({f"pooled/{key}/{x}": v[x] for x in ("cases", "contact", "counts_right", "contact_share", "counts_right_share")})
    run.summary.update(summ)
    url = run.url
    run.finish()
    return url


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for name in ("table", "pack", "summary"):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True, help="outputs go to <root>/<run>/")
        p.add_argument("--root", default=str(PAPER1_ROOT))
        if name in ("table", "pack"):
            p.add_argument("--equal", default=str(EQUAL_PACK), help="the equal pack holding count-<k>/ (default %(default)s)")
        if name in ("pack", "summary"):
            p.add_argument("--regime", required=True, choices=sorted(REGIMES))
    p = sub.choices["pack"]
    p.add_argument("--n", type=int, required=True, help="scenes in the pack, split evenly over the regime's pairs")
    p.add_argument("--partial-pool", action="store_true", help="allow an unequal pool still short of its cap (smoke tests only)")
    p = sub.choices["summary"]
    p.add_argument("--equal-read", required=True, help="count-read.json from paper1_count_read.py read on the equal pairs")
    p.add_argument("--equal-pictures", help="which folder of the equal read (default: its first)")
    p.add_argument("--mixed-read", required=True, help="mixed-read.json from paper1_mixed_counts.py read on the unequal pairs")
    p.add_argument("--mixed-pictures", help="which folder of the unequal read (default: its first)")
    p.add_argument("--title", help="the W&B display name, plain English")
    p.add_argument("--notes", help="what the run changes, why, and the bar")
    p.add_argument("--tags", help="comma-separated W&B tags; code:<run> is always added")
    p.add_argument("--group", help="the W&B group")
    p.add_argument("--no-wandb", dest="wandb", action="store_false", help="write the local files only")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"table": cmd_table, "pack": cmd_pack, "summary": cmd_summary}[args.stage](args)


if __name__ == "__main__":
    main()
