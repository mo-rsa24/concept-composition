#!/usr/bin/env python3
"""P2-m's training sets from the varied pairs' blind kind calls (supervisor page, 2026-12-01 17:49 UTC).

The varied pairs (queue item P2-j, /datasets/mmolefe/poe_repair_min/paper2/paper2-varied-pairs/) are 57 animal pairs (41 for
training, 16 held out, design.json) at seeds 16001 to 16004, each drawn by CO3 to step 6 and then finished twice from there with
fresh noise (two branches), every branch's finished latent saved beside its picture as step-06-branch-B.pt. Each branch picture is
called blind under rules version 4 (kind-sheet/, paper2_sheets.py). From those calls and the sheet's key this script writes:

    positives.jsonl   (a) every training-pair picture called two clear, with its saved latent: the DreamSync set
    train.jsonl       (b) style-matched pairs from training pairs: the two branches of one pair, seed and branch step, one called
                      two clear and the other a failure kind, in the shape paper2_identity_dial.py --objective dpo and
                      paper2_oracle_test.py measure read (as the oracle test built its pairs, P2-i)
    heldout.jsonl     the same pairs from the 16 held-out animal pairs, for the held-out preference accuracy only; nothing from a
                      held-out pair ever enters positives.jsonl or train.jsonl (checked before anything is written)
    counts.json       per animal pair: pictures called, kinds, positives, matched pairs, and why a branch pair gave no matched pair
    style-check/      with --style-sheets N: N matched training pairs side by side (two clear left, failure right) for the by-eye
                      style check P2-j's bar asks for; ids judged unmatched in style go in a file passed back with --exclude

Calls. --calls takes the first calls (one call per page across the files given). --second takes second, independent calls of some
or all pages; where a second call disagrees with the first the picture is unsettled and counts in neither set, unless --settled
gives a third call for it, which then decides. A page with no call is reported and left out. Files have the header name,kind,note
(a "picture" column is read as the page name too); kinds may be spelled "two clear" or two_clear.

Failure kinds default to the oracle test's four (hybrid, two of one kind, borrowed part, wrong species). An extra subject or an
"other" (one body or none) is reported per pair but makes no pair unless --failure-kinds names it.

Latents. The training targets are the finished latents CO3 itself produced, saved at draw time, so they decode exactly to the
called picture; the DPO run and the DreamSync run read the same files. (Encoding the picture again with the VAE gives a latent
0.18 away in relative L2, encode-check.json in paper2-oracle-test, so the saved latent is the closer target.)

Needs no GPU and no torch:
    python3 paper2_varied_select.py --key <kind-sheet>/key/key.json --design <varied-pairs>/design.json \\
        --calls <kind-sheet>/calls/list-0*.csv --second <kind-sheet>/calls/overlap-0*.csv [--settled settle.csv] \\
        --style-sheets 20 --out /datasets/mmolefe/poe_repair_min/paper2/paper2-p2m-select
    python3 paper2_varied_select.py --self-test
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper2_common import species_from_slug, with_article  # noqa: E402
from paper2_kinds import ALL_KINDS, BORROWED_PART, HYBRID, TWO_CLEAR, TWO_OF_ONE_KIND, WRONG_SPECIES  # noqa: E402

ORACLE_FAILURE_KINDS = (HYBRID, TWO_OF_ONE_KIND, BORROWED_PART, WRONG_SPECIES)


def norm_kind(k: str) -> str:
    k = k.strip().lower().replace(" ", "_")
    if k not in ALL_KINDS:
        raise SystemExit(f"unknown kind {k!r}; expected one of {ALL_KINDS}")
    return k


def slug_of(a: str, b: str) -> str:
    return f"{with_article(a).replace(' ', '_')}__x__{with_article(b).replace(' ', '_')}"


def read_calls(paths: list[Path], what: str) -> dict[str, str]:
    """name -> kind over every file; a name called twice within one set stops the run."""
    out: dict[str, str] = {}
    for p in paths:
        with open(p, newline="") as f:
            for n, row in enumerate(csv.DictReader(f), 2):
                name = (row.get("name") or row.get("picture") or "").strip()
                kind = (row.get("kind") or "").strip()
                if not name:
                    raise SystemExit(f"{p} line {n}: no name")
                if not kind:
                    continue          # an uncalled row of a template: reported as uncalled later
                if name in out:
                    raise SystemExit(f"{p} line {n}: page {name} already has a {what} call")
                out[name] = norm_kind(kind)
    return out


def settle(first: dict, second: dict, third: dict, unsettle_on: str = "kind") -> tuple[dict, dict]:
    """The settled kind per page, and a record of how each was settled. With unsettle_on "kind" two calls must agree on the
    kind; with "two-clear" (the supervisor's rule for P2-m, 2026-12-01) the first call stands unless the second differs on
    two clear or not, and only then is the page unsettled."""
    kinds, how = {}, Counter()
    for name in set(first) | set(second) | set(third):
        f, s, t = first.get(name), second.get(name), third.get(name)
        if t is not None:
            kinds[name] = t
            how["third call"] += 1
        elif f is not None and s is not None:
            if f == s:
                kinds[name] = f
                how["two calls agree"] += 1
            elif unsettle_on == "two-clear" and (f == TWO_CLEAR) == (s == TWO_CLEAR):
                kinds[name] = f
                how["two calls differ in failure kind only, first call kept"] += 1
            else:
                how["two calls disagree, unsettled"] += 1
        elif f is not None:
            kinds[name] = f
            how["one call"] += 1
        else:
            kinds[name] = s
            how["second call only"] += 1
    return kinds, dict(how)


def drawable_tagger(path: Path | None):
    """(a, b) -> "not drawable" when either species failed the species-alone check, "both drawable" when both passed, else
    "unchecked" (a species the check never drew). Every pair stays in; the tag only splits the results."""
    if path is None:
        return lambda a, b: None
    d = json.loads(Path(path).read_text())
    bad, seen = set(d["not_drawable"]), set(d["per_species"])

    def tag(a: str, b: str) -> str:
        if {a, b} & bad:
            return "not drawable"
        return "both drawable" if {a, b} <= seen else "unchecked"
    return tag


def latent_of(picture: str) -> str:
    return str(Path(picture).with_suffix(".pt"))


def select(a: argparse.Namespace) -> dict:
    key = json.loads(Path(a.key).read_text())
    if int(key.get("rules_version", 0)) != 4:
        raise SystemExit(f"{a.key} was built under rules version {key.get('rules_version')}, not 4")
    pages = key["pictures"]
    design = json.loads(Path(a.design).read_text())
    split_of = {}
    for split, slugs in (("train", design["training_pairs"]), ("heldout", design["heldout_pairs"])):
        for s in slugs:
            x, y = species_from_slug(s)
            if f"{x}|{y}" in split_of:
                raise SystemExit(f"{s} is in both splits of {a.design}")
            split_of[f"{x}|{y}"] = split
    first = read_calls(a.calls, "first")
    second = read_calls(a.second or [], "second")
    third = read_calls(a.settled or [], "settling")
    unknown = sorted((set(first) | set(second) | set(third)) - set(pages))
    if unknown:
        raise SystemExit(f"{len(unknown)} called names are not in the key, e.g. {unknown[:3]}")
    kinds, how = settle(first, second, third, a.unsettle_on)
    drawable_of = drawable_tagger(a.drawable)
    uncalled = sorted(set(pages) - set(first) - set(second) - set(third))
    failure = tuple(norm_kind(k) for k in a.failure_kinds)
    exclude = set()
    if a.exclude:
        exclude = {ln.split("#")[0].strip() for ln in Path(a.exclude).read_text().splitlines() if ln.split("#")[0].strip()}

    # every page into its branch pair: (pair, seed, step) -> {branch: page}
    groups: dict[tuple, dict] = defaultdict(dict)
    for name, e in pages.items():
        pair = e["pair"]
        if pair not in split_of:
            raise SystemExit(f"page {name}: pair {pair} is in neither split of {a.design}")
        groups[(pair, int(e["seed"]), int(e["step"]))][int(e["branch"])] = name

    positives, matched = [], {"train": [], "heldout": []}
    per_pair: dict[str, dict] = {}
    for (pair, seed, step), branches in sorted(groups.items()):
        split = split_of[pair]
        pa, pb = pair.split("|")
        tag = drawable_of(pa, pb)
        c = per_pair.setdefault(pair, {"split": split, "drawable": tag, "pictures": 0, "called": 0, "kinds": Counter(), "positives": 0,
                                       "matched_pairs": 0, "no_pair_because": Counter()})
        called = {}
        for br, name in branches.items():
            c["pictures"] += 1
            k = kinds.get(name)
            if k is None:
                continue
            c["called"] += 1
            c["kinds"][k] += 1
            called[br] = (name, k)
            if k == TWO_CLEAR and split == "train":
                pic = pages[name]["picture_path"]
                positives.append({"id": f"V-{name}", "name": name, "a": pa, "b": pb, "pair": pair, "seed": seed,
                                  "branch_step": step, "branch": br, "picture": pic, "latent": latent_of(pic), "kind": k,
                                  "drawable": tag})
                c["positives"] += 1
        if len(branches) != 2 or len(called) != 2:
            c["no_pair_because"]["a branch uncalled or unsettled" if len(branches) == 2 else "not two branches"] += 1
            continue
        (n0, k0), (n1, k1) = called[0], called[1]
        if (k0 == TWO_CLEAR) == (k1 == TWO_CLEAR):
            c["no_pair_because"]["both two clear" if k0 == TWO_CLEAR else "neither two clear"] += 1
            continue
        (wn, _), (ln, lk) = ((n0, k0), (n1, k1)) if k0 == TWO_CLEAR else ((n1, k1), (n0, k0))
        if lk not in failure:
            c["no_pair_because"][f"failure kind {lk} not used"] += 1
            continue
        pid = f"V-{wn}-{ln}"
        if pid in exclude:
            c["no_pair_because"]["style judged unmatched by eye"] += 1
            continue
        wp, lp = pages[wn]["picture_path"], pages[ln]["picture_path"]
        matched[split].append({"id": pid, "a": pa, "b": pb, "pair": pair, "seed": seed, "branch_step": step,
                               "source": "varied pairs (P2-j)", "winner": latent_of(wp), "loser": latent_of(lp),
                               "winner_picture": wp, "loser_picture": lp, "winner_name": wn, "loser_name": ln,
                               "loser_kind": lk, "split": split, "drawable": tag})
        c["matched_pairs"] += 1

    # the hold-out guard: no held-out animal pair, and no held-out animal, in either training file
    held_pairs = {p for p, s in split_of.items() if s == "heldout"}
    held_animals = {x for p in held_pairs for x in p.split("|")}
    for r in positives + matched["train"]:
        if r["pair"] in held_pairs or {r["a"], r["b"]} & held_animals:
            raise SystemExit(f"held-out pair or animal in a training file: {r['id']} {r['pair']}")
    missing = [p for r in positives for p in (r["latent"],) if not Path(p).exists()]
    missing += [p for s in matched.values() for r in s for p in (r["winner"], r["loser"]) if not Path(p).exists()]
    if missing and not a.self_test_paths:
        raise SystemExit(f"{len(missing)} saved latents are missing, e.g. {missing[:2]}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "positives.jsonl").write_text("".join(json.dumps(r) + "\n" for r in positives))
    for split in ("train", "heldout"):
        (out / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in matched[split]))
    by_pair = {p: {**v, "kinds": dict(v["kinds"]), "no_pair_because": dict(v["no_pair_because"])}
               for p, v in sorted(per_pair.items(), key=lambda kv: (kv[1]["split"] != "train", kv[0]))}
    total = {s: {"animal_pairs": sum(v["split"] == s for v in by_pair.values()),
                 "pictures": sum(v["pictures"] for v in by_pair.values() if v["split"] == s),
                 "called": sum(v["called"] for v in by_pair.values() if v["split"] == s),
                 "two_clear": sum(v["kinds"].get(TWO_CLEAR, 0) for v in by_pair.values() if v["split"] == s),
                 "matched_pairs": len(matched[s]),
                 "animal_pairs_with_a_matched_pair": len({r["pair"] for r in matched[s]})} for s in ("train", "heldout")}
    total["train"]["positives"] = len(positives)
    total["train"]["animal_pairs_with_a_positive"] = len({r["pair"] for r in positives})
    if a.drawable:
        for s_ in ("train", "heldout"):
            total[s_]["by_drawable"] = {t: {"animal_pairs": sum(v["split"] == s_ and v["drawable"] == t for v in by_pair.values()),
                                            "matched_pairs": sum(r["drawable"] == t for r in matched[s_]),
                                            **({"positives": sum(r["drawable"] == t for r in positives)} if s_ == "train" else {})}
                                        for t in sorted({v["drawable"] for v in by_pair.values()})}
    summary = {"key": str(a.key), "design": str(a.design), "calls": [str(p) for p in a.calls],
               "second": [str(p) for p in a.second or []], "settled": [str(p) for p in a.settled or []],
               "how_settled": how, "uncalled_pages": len(uncalled), "uncalled_examples": uncalled[:5],
               "unsettle_on": a.unsettle_on, "drawable_file": str(a.drawable) if a.drawable else None,
               "failure_kinds": list(failure), "excluded_by_eye": sorted(exclude), "totals": total, "per_pair": by_pair}
    (out / "counts.json").write_text(json.dumps(summary, indent=1))

    print(f"settled: {how}; uncalled pages {len(uncalled)}")
    print(f"{'pair':28s} {'split':7s} {'drawable':13s} {'called':>6s} {'2clear':>6s} {'pos':>4s} {'pairs':>5s}  no pair because")
    for p, v in by_pair.items():
        why = ", ".join(f"{k} {n}" for k, n in sorted(v["no_pair_because"].items()))
        print(f"{p:28s} {v['split']:7s} {str(v['drawable']):13s} {v['called']:6d} {v['kinds'].get(TWO_CLEAR, 0):6d} {v['positives']:4d} "
              f"{v['matched_pairs']:5d}  {why}")
    for s in ("train", "heldout"):
        print(f"{s}: {json.dumps(total[s])}")
    if a.style_sheets:
        style_sheets(matched["train"], a.style_sheets, out / "style-check")
    print(f"wrote {out}/positives.jsonl, train.jsonl, heldout.jsonl, counts.json")
    return summary


def style_sheets(rows: list[dict], n: int, folder: Path) -> None:
    """n matched training pairs, drawn by a fixed shuffle, side by side at 512 pixels: two clear left, the failure right."""
    from PIL import Image, ImageDraw
    folder.mkdir(parents=True, exist_ok=True)
    pick = sorted(rows, key=lambda r: r["id"])
    random.Random(0).shuffle(pick)
    lines = []
    for r in pick[:n]:
        canvas = Image.new("RGB", (1024, 560), "white")
        for i, side in enumerate(("winner_picture", "loser_picture")):
            canvas.paste(Image.open(r[side]).convert("RGB").resize((512, 512)), (512 * i, 48))
        ImageDraw.Draw(canvas).text((8, 12), f"{r['id']}   left: two clear   right: {r['loser_kind']}   "
                                              f"({r['a']} and {r['b']}, seed {r['seed']})", fill="black")
        canvas.save(folder / f"{r['id']}.png")
        lines.append(r["id"])
    (folder / "ids.txt").write_text("".join(f"{x}\n" for x in lines))
    print(f"style check: {len(lines)} side-by-side sheets in {folder}; ids judged unmatched in style go to a file for --exclude")


def self_test() -> None:
    """Two training pairs and one held-out pair, 2 seeds each, synthetic calls: checks pairing, settling and the hold-out guard."""
    tmp = Path(tempfile.mkdtemp(prefix="p2m-select-"))
    design = {"training_pairs": ["a_cat__x__a_dog", "a_horse__x__a_pig"], "heldout_pairs": ["a_seal__x__a_walrus"]}
    (tmp / "design.json").write_text(json.dumps(design))
    pictures, calls1, calls2 = {}, [], []
    plan = {  # (pair, seed): (kind of branch 0, kind of branch 1)
        ("cat|dog", 1): ("two clear", "hybrid"), ("cat|dog", 2): ("two clear", "two clear"),
        ("horse|pig", 1): ("extra subject", "two clear"), ("horse|pig", 2): ("two of one kind", "two clear"),
        ("seal|walrus", 1): ("two clear", "wrong species"), ("seal|walrus", 2): ("other", "other")}
    n = 0
    for (pair, seed), ks in plan.items():
        for br, k in enumerate(ks):
            name = f"n{n:03d}"
            n += 1
            pa, pb = pair.split("|")
            pictures[name] = {"a": pa, "b": pb, "pair": pair, "seed": str(seed), "step": "6", "branch": str(br),
                              "picture_path": f"/nowhere/{slug_of(pa, pb)}/seed-{seed}/step-06-branch-{br}.png"}
            calls1.append((name, k))
            if (pair, seed) == ("horse|pig", 2):
                calls2.append((name, "hybrid" if br == 0 else k))   # agrees on branch 1, disagrees on branch 0
    (tmp / "key.json").write_text(json.dumps({"rules_version": 4, "pictures": pictures}))
    for fn, rows in (("c1.csv", calls1), ("c2.csv", calls2)):
        (tmp / fn).write_text("name,kind,note\n" + "".join(f"{x},{k},\n" for x, k in rows))
    ns = argparse.Namespace(key=tmp / "key.json", design=tmp / "design.json", calls=[tmp / "c1.csv"], second=[tmp / "c2.csv"],
                            settled=None, failure_kinds=list(ORACLE_FAILURE_KINDS), exclude=None, out=tmp / "out",
                            style_sheets=0, self_test_paths=True, unsettle_on="kind", drawable=None)
    s = select(ns)
    t = s["totals"]
    assert t["train"]["positives"] == 5, t       # cat|dog s1 b0, s2 b0 and b1; horse|pig s1 b1, s2 b1 (two calls agree)
    assert t["train"]["matched_pairs"] == 1, t   # cat|dog s1 only
    assert t["heldout"]["matched_pairs"] == 1, t                # seal|walrus s1
    assert s["per_pair"]["horse|pig"]["no_pair_because"] == {"failure kind extra_subject not used": 1,
                                                             "a branch uncalled or unsettled": 1}, s["per_pair"]["horse|pig"]
    pos = [json.loads(x) for x in (tmp / "out" / "positives.jsonl").read_text().splitlines()]
    assert not any(r["pair"] == "seal|walrus" for r in pos)
    # third call settles the disagreement: horse|pig seed 2 branch 0 called two of one kind -> one more matched pair
    (tmp / "c3.csv").write_text("name,kind,note\nn006,two of one kind,\n")
    ns.settled = [tmp / "c3.csv"]
    s = select(ns)
    assert s["totals"]["train"]["matched_pairs"] == 2, s["totals"]
    # the two-clear rule: the second call on horse|pig s2 b0 (hybrid against two of one kind? no: two of one kind first, hybrid
    # second) differs only in failure kind, so the first call stands and the third call is not needed
    ns.settled, ns.unsettle_on = None, "two-clear"
    s = select(ns)
    assert s["totals"]["train"]["matched_pairs"] == 2, s["totals"]
    print("self-test passed")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--key", type=Path)
    p.add_argument("--design", type=Path)
    p.add_argument("--calls", type=Path, nargs="+", help="first calls: name,kind[,note]")
    p.add_argument("--second", type=Path, nargs="*", default=None, help="second, independent calls of some pages")
    p.add_argument("--settled", type=Path, nargs="*", default=None, help="third calls settling disagreements")
    p.add_argument("--failure-kinds", nargs="+", default=list(ORACLE_FAILURE_KINDS))
    p.add_argument("--exclude", type=Path, default=None, help="matched-pair ids judged unmatched in style by eye")
    p.add_argument("--unsettle-on", choices=("kind", "two-clear"), default="kind",
                   help="a second call that differs makes a page unsettled: on any kind, or only on two clear or not")
    p.add_argument("--drawable", type=Path, default=None,
                   help="drawable.json from the species-alone check (P2-k): tags each pair, removes nothing")
    p.add_argument("--style-sheets", type=int, default=0, help="write this many side-by-side sheets for the style check")
    p.add_argument("--out", type=Path)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        return self_test()
    for need in ("key", "design", "calls", "out"):
        if not getattr(a, need):
            raise SystemExit(f"--{need} is required")
    a.self_test_paths = False
    select(a)


if __name__ == "__main__":
    main()
