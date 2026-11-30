#!/usr/bin/env python3
"""Paper 1, queue item P1-f (supervisor page, RunPod batch two, 2026-11-30 13:35 UTC): nested subsets of the joint pack for the
scaling curve of Method A against the number of joint scenes.

The full pack (paper1-pack-joint4-touching/s1, 7,274 touching scenes: 775 at count 1, 2,590 at 2, 3,909 at 3) is the candidate's.
A subset of N scenes keeps each count's share of the pack (rounded, the remainder given to the largest counts first) and takes, per
count, the first n_k files of one fixed random order of that count's files (numpy permutation, seed --seed, default 0). The order is
shared by every N, so the 1,500 scenes sit inside the 3,000 and both inside the pack. Files are copied with their names unchanged, so
paper1_interaction.py train splits a subset exactly as it splits any pack: every tenth group of identical pictures, in render-index
order, held out for validation.

    python paper1_subset_pack.py --pack /datasets/mmolefe/poe_repair_min/paper1/paper1-pack-joint4-touching/s1 \
        --sizes 1500,3000 --out /datasets/mmolefe/poe_repair_min/paper1/paper1-pack-joint4-subsets
writes <out>/n<N>/count-<k>/<name>.png and <out>/subsets.json (the per-count sizes and every file name).
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def shares(per_count, n):
    total = sum(per_count.values())
    exact = {k: n * v / total for k, v in per_count.items()}
    out = {k: int(v) for k, v in exact.items()}
    for k in sorted(per_count, key=lambda k: (-(exact[k] - out[k]), -per_count[k]))[: n - sum(out.values())]:
        out[k] += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--sizes", default="1500,3000")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pack, out = Path(a.pack), Path(a.out)
    files = {k: sorted(p.name for p in (pack / f"count-{k}").glob("*.png")) for k in (1, 2, 3)}
    per_count = {k: len(v) for k, v in files.items()}
    rng = np.random.default_rng(a.seed)
    order = {k: [files[k][i] for i in rng.permutation(len(files[k]))] for k in (1, 2, 3)}
    record = {"pack": str(pack), "pack_per_count": per_count, "seed": a.seed,
              "rule": "per count, the first n_k files of one fixed permutation (numpy default_rng(seed)); n_k keeps the pack's count "
                      "shares; nested across sizes", "subsets": {}}
    for n in sorted(int(v) for v in a.sizes.split(",")):
        sizes = shares(per_count, n)
        names = {}
        for k in (1, 2, 3):
            dest = out / f"n{n}" / f"count-{k}"
            dest.mkdir(parents=True, exist_ok=True)
            names[f"count-{k}"] = sorted(order[k][: sizes[k]])
            for name in names[f"count-{k}"]:
                shutil.copy2(pack / f"count-{k}" / name, dest / name)
        record["subsets"][str(n)] = {"per_count": sizes, "files": names}
        print(n, sizes, flush=True)
    for small, big in zip(sorted(record["subsets"], key=int), sorted(record["subsets"], key=int)[1:]):
        for k in (1, 2, 3):
            assert set(record["subsets"][small]["files"][f"count-{k}"]) <= set(record["subsets"][big]["files"][f"count-{k}"])
    (out / "subsets.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
