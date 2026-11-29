"""The distillation pool's pairs, from paper2_distil_categories.json, in four kinds of roughly equal size.

The steering judge is distilled from reviewers' calls on this pool, so the pool covers more than the dial's animal pairs:

  animal          animal-animal pairs from the identity dial's training pairs, less any naming a held-out animal
  animal_object   one pool animal and one pool object ("a horse and a lamp"), the animal first in half of them
  object_unlike   two pool objects that look nothing alike ("a cup and a bench")
  object_alike    two pool objects that look alike, from the file's alike list ("a stool and a chair")
  colour          two coloured pool objects ("a red cup and a blue bench"), each with its swap ("a blue cup and a
                  red bench"), so the pool asks for the same two objects with the colours bound both ways

Every prompt has the dial's form, "a X and a Y", and every pair is written as its slug (a_red_cup__x__a_blue_bench),
which paper2_identity_dial.py draw-co3 turns back into that prompt. No pair names a held-out animal, object or colour
(the file's held_out lists, the held-out test set), none is a pair of the identity test's key or a held-out test pair
of the label set, and every slug passes the subject guard. The choices are drawn with random.Random(1), so the same
file gives the same pairs.

Writes, under --out (a new folder):

  pairs.csv          slug, kind, a, b, seeds (the seed range draw-co3 takes, such as 40001:40021)
  pairs-job<i>.txt   the pairs split over --jobs jobs with near-equal picture counts, one "slug seeds" per line,
                     the form paper2_distil_pool.sbatch reads
  pairs-summary.txt  pairs and pictures per kind, and the held-out test set

    python3 paper2_distil_pairs.py --out /datasets/mmolefe/poe_repair_min/paper2/paper2-distil-pool-broad
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts" / "shared"))

from disallowed_subjects import is_allowed, is_showable  # noqa: E402
from paper2_common import species_from_slug  # noqa: E402

P2 = Path("/datasets/mmolefe/poe_repair_min/paper2")
CATEGORIES = HERE / "paper2_distil_categories.json"
TRAIN_PAIRS = P2 / "paper2-first-checks/train-pairs.txt"
TEST_KEY = P2 / "paper2-first-identity-test/key.json"
LABEL_SPLIT = P2 / "paper2-label-set/split.json"
KINDS = ("animal", "animal_object", "object_unlike", "object_alike", "colour")


def part(name: str) -> str:
    return (("an_" if name[:1] in "aeiou" else "a_") + name).replace(" ", "_")


def slug(a: str, b: str) -> str:
    return f"{part(a)}__x__{part(b)}"


def seed_count(rng: str) -> int:
    lo, hi = rng.split(":")
    return int(hi) - int(lo)


def check_held_out(c: dict) -> None:
    """The held-out lists must be the draw the file states, so they cannot be picked after seeing the pool."""
    r = random.Random(0)
    objects, colours = r.sample(c["objects"], 6), r.sample(c["colours"], 2)
    if objects != c["held_out"]["objects"] or colours != c["held_out"]["colours"]:
        raise SystemExit(f"held_out does not match random.Random(0): objects {objects}, colours {colours}")


def excluded_animal_pairs() -> set[frozenset]:
    """Pairs that must stay out: every pair in the identity test's key and every held-out test pair of the label set."""
    out = {frozenset(v["pair"].split("|")) for v in json.loads(TEST_KEY.read_text())["pictures"].values()}
    out |= {frozenset(species_from_slug(s)) for s in json.loads(LABEL_SPLIT.read_text())["test_pairs"]}
    return out


def build(c: dict) -> list[dict]:
    rng = random.Random(1)
    held = c["held_out"]
    animals = [x for x in c["animals"] if x not in held["animals"]]
    objects = [x for x in c["objects"] if x not in held["objects"]]
    colours = [x for x in c["colours"] if x not in held["colours"]]
    n = c["pairs_per_kind"]
    rows: list[dict] = []

    def add(kind, a, b):
        rows.append({"slug": slug(a, b), "kind": kind, "a": a, "b": b,
                     "seeds": c["seeds"]["animal" if kind == "animal" else "other"]})

    # animal: the dial's training pairs, animal-animal only, less any naming a held-out or unlisted animal
    excluded = excluded_animal_pairs()
    for ln in TRAIN_PAIRS.read_text().splitlines():
        body, _, note = ln.partition("#")
        if not body.strip() or "object" in note:
            continue
        a, b = species_from_slug(body.split()[0])
        if a in animals and b in animals and frozenset((a, b)) not in excluded:
            add("animal", a, b)
    got = sum(r["kind"] == "animal" for r in rows)
    if got != n["animal"]:
        raise SystemExit(f"{got} animal pairs, the file asks for {n['animal']}")

    # animal_object: each animal and object used about equally, the animal first in alternate pairs
    an, ob = animals[:], objects[:]
    rng.shuffle(an)
    rng.shuffle(ob)
    for i in range(n["animal_object"]):
        a, o = an[i % len(an)], ob[i % len(ob)]
        add("animal_object", *((a, o) if i % 2 == 0 else (o, a)))

    # object_alike: the alike pairs whose objects are both in the pool, in a shuffled order and orientation
    alike = [p for p in c["alike_objects"] if p[0] in objects and p[1] in objects]
    if len(alike) < n["object_alike"]:
        raise SystemExit(f"only {len(alike)} alike pairs survive the held-out objects")
    rng.shuffle(alike)
    alike_keys = {frozenset(p) for p in c["alike_objects"]}
    for a, b in alike[: n["object_alike"]]:
        add("object_alike", *((a, b) if rng.random() < 0.5 else (b, a)))

    # object_unlike and colour: pairs of objects not on the alike list, each object used as evenly as the counts allow
    use: Counter = Counter()
    seen: set[frozenset] = set()

    def unlike_pair():
        for _ in range(10000):
            low = min(use[o] for o in objects)
            a = rng.choice([o for o in objects if use[o] == low])
            b = rng.choice([o for o in objects if o != a])
            k = frozenset((a, b))
            if k not in alike_keys and k not in seen:
                seen.add(k)
                use[a] += 1
                use[b] += 1
                return a, b
        raise SystemExit("could not find a fresh unlike pair")

    for _ in range(n["object_unlike"]):
        add("object_unlike", *unlike_pair())
    # colours: every two-colour combination in a shuffled order, so each colour is asked about equally often
    combos = [(x, y) for i, x in enumerate(colours) for y in colours[i + 1:]]
    rng.shuffle(combos)
    for i in range(n["colour"]):
        a, b = unlike_pair()
        ca, cb = combos[i % len(combos)]
        if rng.random() < 0.5:
            ca, cb = cb, ca
        add("colour", f"{ca} {a}", f"{cb} {b}")
        add("colour", f"{cb} {a}", f"{ca} {b}")

    # the checks every pair must pass
    banned = {x for k in ("animals", "objects", "colours") for x in held[k]}
    slugs = [r["slug"] for r in rows]
    if len(set(slugs)) != len(slugs):
        raise SystemExit("a pair appears twice")
    for r in rows:
        text = f"{r['a']} and {r['b']}"
        hit = [x for x in banned if re.search(rf"\b{re.escape(x)}\b", text)]
        if hit:
            raise SystemExit(f"{r['slug']} names held-out {hit}")
        if not is_allowed(r["slug"]) or not is_showable(r["slug"]):
            raise SystemExit(f"the subject guard refuses {r['slug']}")
        if frozenset((r["a"], r["b"])) in excluded:
            raise SystemExit(f"{r['slug']} is an identity test or label-set held-out pair")
        if species_from_slug(r["slug"]) != (r["a"], r["b"]):
            raise SystemExit(f"{r['slug']} does not read back as {r['a']} and {r['b']}")
    return rows


def split_jobs(rows: list[dict], jobs: int) -> list[list[dict]]:
    """Largest pair first onto the job with the fewest pictures so far."""
    out: list[list[dict]] = [[] for _ in range(jobs)]
    load = [0] * jobs
    for r in sorted(rows, key=lambda r: -seed_count(r["seeds"])):
        j = load.index(min(load))
        out[j].append(r)
        load[j] += seed_count(r["seeds"])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args(argv)
    c = json.loads(CATEGORIES.read_text())
    check_held_out(c)
    rows = build(c)
    out = a.out
    if (out / "pairs.csv").exists():
        raise SystemExit(f"{out / 'pairs.csv'} exists; write into a new folder")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["slug", "kind", "a", "b", "seeds"])
        w.writeheader()
        w.writerows(rows)
    for i, job in enumerate(split_jobs(rows, a.jobs), 1):
        (out / f"pairs-job{i}.txt").write_text("".join(f"{r['slug']} {r['seeds']}\n" for r in job))
        print(f"job {i}: {len(job)} pairs, {sum(seed_count(r['seeds']) for r in job)} pictures")
    lines = []
    for k in KINDS:
        ks = [r for r in rows if r["kind"] == k]
        lines.append(f"{k:14s} {len(ks):3d} pairs  {sum(seed_count(r['seeds']) for r in ks):5d} pictures")
    lines.append(f"{'all':14s} {len(rows):3d} pairs  {sum(seed_count(r['seeds']) for r in rows):5d} pictures")
    held = c["held_out"]
    lines += ["", "held-out test set (never in the pool):",
              f"  animals: {', '.join(held['animals'])}", f"  objects: {', '.join(held['objects'])}",
              f"  colours: {', '.join(held['colours'])}"]
    (out / "pairs-summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
