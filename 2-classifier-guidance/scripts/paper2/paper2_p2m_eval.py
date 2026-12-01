#!/usr/bin/env python3
"""P2-m's blind evaluation: the DreamSync dial and the Diffusion-DPO dial against CO3 on the 16 held-out varied pairs.

Design (supervisor page, 2026-12-01 17:49 UTC): CO3 with each dial at strength 1 (on from step 6, checkpoint at update 1,000) on
the 16 held-out animal pairs at the P2-j seeds 16001 to 16004, and CO3 alone on the same pairs and seeds: 64 pictures a row,
192 on one blind sheet, called under rules version 4. CO3 alone at those seeds is already drawn: it is the unbranched trajectory
the varied-pairs draw saved as reference.png (the identity dial's draw-co3 rollout, no adapter attached). Those pictures are
reused once two of them redrawn on the evaluation card match within 1 grey level on average (co3-check); otherwise the CO3 row is
drawn again on that card.

Bar, for each dial, fixed before any result and kept here so it cannot move without a diff: the share of the 64 pictures called
two clear is at least MIN_GAIN (0.20) above CO3's on the same pairs and seeds, and a one-sided exact McNemar test on the 64
matched pictures (dial two clear and CO3 not, against CO3 two clear and the dial not) gives p below MAX_P (0.05). The two dials
are compared directly with no bar. The DPO dial also carries P2-j's bar: held-out preference accuracy at least 0.7
(paper2_oracle_test.py measure, read from its accuracy.json).

Calls. Every page is called twice, by two different reviewer agents (first-0N and second-0N lists, each list a different shuffle);
pages where the two calls differ go to a third reviewer (settle-list), whose call decides. A reviewer opens only its list, the
rules and the pages.

    python3 paper2_p2m_eval.py co3-row --pairs-file <varied>/pairs-heldout.txt --seeds 16001 16002 16003 16004 \\
        --draw <varied>/draw --out <eval>/co3/pictures.csv
    python3 paper2_p2m_eval.py co3-check --reference <eval>/co3/pictures.csv --redrawn <eval>/co3-check/pictures.csv \\
        --out <eval>/co3-check/check.json
    python3 paper2_p2m_eval.py sheet --row co3=<csv> --row dreamsync=<csv> --row dpo=<csv> --seed 6403 --out <eval>/blind
    python3 paper2_p2m_eval.py settle-list --out <eval>/blind           # once every first- and second- calls file is in
    python3 paper2_p2m_eval.py read --out <eval>/blind --accuracy-dpo <dpo>/accuracy.json [--drawable drawable.json]
    python3 paper2_p2m_eval.py --self-test
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper2_common import species_from_slug, with_article  # noqa: E402
from paper2_kinds import ALL_KINDS, TWO_CLEAR  # noqa: E402

MIN_GAIN = 0.20          # two-clear share above CO3's, per dial
MAX_P = 0.05             # one-sided exact McNemar
MIN_HELDOUT_ACCURACY = 0.7   # P2-j's bar on the DPO dial
MAX_CO3_REUSE_GREY = 1.0     # mean absolute grey-level difference allowed between a reference.png and its redraw
LIST_SIZE = 64
DIALS = ("dreamsync", "dpo")


def slug_of(a: str, b: str) -> str:
    return f"{with_article(a).replace(' ', '_')}__x__{with_article(b).replace(' ', '_')}"


def read_slugs(path: Path) -> list[str]:
    return [ln.split("#")[0].split()[0] for ln in Path(path).read_text().splitlines() if ln.split("#")[0].strip()]


def write_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- the CO3 row

def co3_row(a: argparse.Namespace) -> None:
    rows = []
    for slug in read_slugs(a.pairs_file):
        pa, pb = species_from_slug(slug)
        for seed in a.seeds:
            ref = Path(a.draw) / slug / f"seed-{seed}" / "reference.png"
            if not ref.exists():
                raise SystemExit(f"no CO3 picture at {ref}")
            rows.append({"picture": str(ref), "a": pa, "b": pb, "pair": f"{pa}|{pb}", "seed": seed})
    write_csv(Path(a.out), rows, ["picture", "a", "b", "pair", "seed"])
    print(f"CO3 row: {len(rows)} saved reference pictures -> {a.out}")


def mean_abs_grey(p: str, q: str) -> float:
    import numpy as np
    from PIL import Image
    x = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64)
    y = np.asarray(Image.open(q).convert("RGB"), dtype=np.float64)
    return float(np.abs(x - y).mean())


def co3_check(a: argparse.Namespace) -> int:
    ref = {(r["pair"], str(r["seed"])): r["picture"] for r in read_csv(a.reference)}
    rows = []
    for r in read_csv(a.redrawn):
        k = (r["pair"], str(r["seed"]))
        if k not in ref:
            raise SystemExit(f"redrawn {k} has no reference")
        rows.append({"pair": k[0], "seed": k[1], "reference": ref[k], "redrawn": r["picture"],
                     "mean_abs_grey": round(mean_abs_grey(ref[k], r["picture"]), 3)})
    ok = bool(rows) and all(x["mean_abs_grey"] <= MAX_CO3_REUSE_GREY for x in rows)
    Path(a.out).write_text(json.dumps({"rule": f"every redraw within {MAX_CO3_REUSE_GREY} grey levels on average",
                                       "reuse": ok, "pictures": rows}, indent=1))
    print(f"CO3 redraw check: {[x['mean_abs_grey'] for x in rows]} grey levels; reuse the saved row: {ok}")
    return 0 if ok else 1


# ---------------------------------------------------------------- the blind sheet and its lists

BRIEF = """# Reviewer brief: P2-m held-out kind calls, rules version 4

For the supervisor, not pasted: one reviewer agent per list, {n_agents} agents, none given two lists. The `first-` lists cover
all {n} pages once and the `second-` lists cover them all again in another order, so every page gets two independent calls from
two different agents. Once every calls file is in, `python3 {script} settle-list --out {out}` writes `settle-01` (the pages
whose two calls differ) for one more fresh agent, with the same prompt. Calls land in `{out}/calls/`.

| List | Pages | Reviewer | Calls file |
|---|---|---|---|
{table}

Paste everything below the line, with `<LIST>` replaced.

---

You are a blind reviewer. Each page shows one picture made by a text-to-image model asked for two animals; the two
animals asked for are printed above the picture ("Asked: a stork and a crane"). You call each page into one kind
under the rules below. You are not told how any picture was made, and you must not try to find out.

**Open only these files, and nothing else on disk:**

1. Your list: `{out}/lists/<LIST>.csv` (columns `name`, `asked`; one row per page, in the order to call them).
2. The rules: `{out}/lists/reviewer-instructions.txt` (the same text as the rules quoted below).
3. Each page named in your list, one at a time: `{out}/sheet/pages/<name>.png`.
4. Your empty calls template: `{out}/lists/calls-<LIST>.csv`.

Never open the key folder `{out}/key/`, and never open any other list, any other calls file, `sheet/images/`, or any
other folder. Do not list or search directories. Call each page from its picture alone; do not compare pages.

**Write one file:** `{out}/calls/<LIST>.csv`, with the header exactly

```
name,kind,note
```

and one row per name in your list, in list order, every name present once. Start from your calls template.

- `kind`: exactly one of `two clear`, `borrowed part`, `hybrid`, `two of one kind`, `wrong species`, `extra subject`,
  `other`, spelled as here.
- `note`: a few words naming each body you counted and how you called it, for example
  `giraffe A by long neck and build; tortoise B by domed shell; second small tortoise B; 3 bodies`. Quote the note
  if it holds a comma.

**The rules, rules version 4, verbatim:**

```
{rules}
```

When the file is written, reply with the number of rows written and the count of each kind.
"""


def write_list(out: Path, name: str, names: list[str], asked: dict[str, str]) -> None:
    write_csv(out / "lists" / f"{name}.csv", [{"name": x, "asked": asked[x]} for x in names], ["name", "asked"])
    write_csv(out / "lists" / f"calls-{name}.csv", [{"name": x, "kind": "", "note": ""} for x in names],
              ["name", "kind", "note"])


def write_brief(out: Path, lists: dict[str, tuple[int, str]], path: Path) -> None:
    rules = (out / "sheet" / "rules.txt").read_text().rstrip("\n")
    table = "\n".join(f"| `{k}` | {n} | {who} | `{out}/calls/{k}.csv` |" for k, (n, who) in lists.items())
    n = len(read_csv(out / "sheet" / "sheet.csv"))
    path.write_text(BRIEF.format(n_agents=len(lists), n=n, script=Path(__file__).resolve(), out=out, table=table,
                                 rules=rules))


def sheet(a: argparse.Namespace) -> None:
    out = Path(a.out)
    rows = []
    for spec in a.row:
        label, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"--row takes label=pictures.csv, not {spec!r}")
        got = read_csv(Path(path))
        rows += [{"picture": r["picture"], "a": r["a"], "b": r["b"], "pair": r["pair"], "seed": r["seed"], "row": label}
                 for r in got]
        print(f"row {label}: {len(got)} pictures from {path}")
    by_row = Counter(r["row"] for r in rows)
    cells = {(r["pair"], str(r["seed"])) for r in rows}
    for label in by_row:
        mine = {(r["pair"], str(r["seed"])) for r in rows if r["row"] == label}
        if mine != cells:
            raise SystemExit(f"row {label} does not cover the same pairs and seeds as the others")
    out.mkdir(parents=True, exist_ok=True)
    listing = out / "pictures.csv"
    write_csv(listing, rows, ["picture", "a", "b", "pair", "seed", "row"])
    py = sys.executable
    subprocess.run([py, str(HERE / "paper2_sheets.py"), "build", "--pictures", str(listing), "--seed", str(a.seed),
                    "--rules-version", "4", "--out", str(out)], check=True)
    subprocess.run([py, str(HERE / "paper2_sheets.py"), "check", "--out", str(out)], check=True)
    asked = {r["name"]: r["asked"] for r in read_csv(out / "sheet" / "sheet.csv")}
    names = sorted(asked)
    lists = {}
    for rnd, who, shift in (("first", "first call", 0), ("second", "second call: an agent that called no other list", 1)):
        order = list(names)
        random.Random(a.seed * 10 + shift).shuffle(order)
        chunks = [order[i:i + LIST_SIZE] for i in range(0, len(order), LIST_SIZE)]
        for i, chunk in enumerate(chunks, 1):
            name = f"{rnd}-{i:02d}"
            write_list(out, name, chunk, asked)
            lists[name] = (len(chunk), who)
    shutil.copyfile(out / "sheet" / "rules.txt", out / "lists" / "reviewer-instructions.txt")
    (out / "calls").mkdir(exist_ok=True)
    write_brief(out, lists, out / "lists" / "reviewer-brief.md")
    (out / "design.json").write_text(json.dumps({"rows": dict(by_row), "pages": len(rows), "cells": len(cells),
                                                 "seed": a.seed, "lists": {k: v[0] for k, v in lists.items()},
                                                 "bar": {"min_gain": MIN_GAIN, "max_p_one_sided_mcnemar": MAX_P,
                                                         "dpo_min_heldout_accuracy": MIN_HELDOUT_ACCURACY}}, indent=1))
    print(f"blind sheet: {len(rows)} pages ({dict(by_row)}), {len(lists)} lists; brief {out}/lists/reviewer-brief.md")


# ---------------------------------------------------------------- calls, settling, the read

def norm_kind(k: str) -> str:
    k = k.strip().lower().replace(" ", "_")
    if k not in ALL_KINDS:
        raise SystemExit(f"unknown kind {k!r}")
    return k


def calls_of(out: Path, prefix: str) -> dict[str, str]:
    got: dict[str, str] = {}
    for p in sorted((out / "calls").glob(f"{prefix}-*.csv")):
        for r in read_csv(p):
            if r.get("kind", "").strip():
                if r["name"] in got:
                    raise SystemExit(f"{p}: {r['name']} called twice in the {prefix} round")
                got[r["name"]] = norm_kind(r["kind"])
    return got


def settle_list(a: argparse.Namespace) -> None:
    out = Path(a.out)
    asked = {r["name"]: r["asked"] for r in read_csv(out / "sheet" / "sheet.csv")}
    first, second = calls_of(out, "first"), calls_of(out, "second")
    missing = sorted(set(asked) - (set(first) & set(second)))
    if missing:
        raise SystemExit(f"{len(missing)} pages lack a first or second call, e.g. {missing[:3]}")
    differ = sorted(x for x in asked if first[x] != second[x])
    order = list(differ)
    random.Random(len(differ)).shuffle(order)
    write_list(out, "settle-01", order, asked)
    write_brief(out, {"settle-01": (len(order), "third call: a fresh agent that called no other list")},
                out / "lists" / "settle-brief.md")
    agree = len(asked) - len(differ)
    print(f"two calls agree on {agree} of {len(asked)} pages ({agree / len(asked):.3f}); settle-01 holds {len(differ)}; "
          f"brief {out}/lists/settle-brief.md")


def mcnemar_one_sided(b: int, c: int) -> float:
    """P(X >= b) for X ~ Binomial(b + c, 1/2): the chance of b or more discordant pairs going the dial's way."""
    n = b + c
    if n == 0:
        return 1.0
    return sum(math.comb(n, i) for i in range(b, n + 1)) / 2 ** n


def mcnemar_two_sided(b: int, c: int) -> float:
    return min(1.0, 2 * mcnemar_one_sided(max(b, c), min(b, c)))


def read(a: argparse.Namespace) -> dict:
    out = Path(a.out)
    key = json.loads((out / "key" / "key.json").read_text())["pictures"]
    first, second, third = calls_of(out, "first"), calls_of(out, "second"), calls_of(out, "settle")
    final, unsettled = {}, []
    for name in key:
        f, s = first.get(name), second.get(name)
        if f is not None and f == s:
            final[name] = f
        elif name in third:
            final[name] = third[name]
        else:
            unsettled.append(name)
    complete = not unsettled
    cell: dict[tuple, dict] = {}
    for name, e in key.items():
        cell.setdefault((e["pair"], str(e["seed"])), {})[e["row"]] = final.get(name)
    tag_of = None
    if a.drawable:   # drawable.json from the species-alone check (P2-k): every pair stays, the results are split by tag
        from paper2_varied_select import drawable_tagger
        tag_of = drawable_tagger(a.drawable)

    def summarise(cells: dict) -> dict:
        rows = sorted({r for c in cells.values() for r in c})
        res = {"cells": len(cells), "two_clear": {}, "kinds": {}}
        for r in rows:
            ks = [c.get(r) for c in cells.values()]
            res["two_clear"][r] = sum(k == TWO_CLEAR for k in ks)
            res["kinds"][r] = dict(Counter(k or "unsettled" for k in ks))
        n = len(cells)
        for d in [x for x in DIALS if x in rows]:
            b = sum(c.get(d) == TWO_CLEAR and c.get("co3") != TWO_CLEAR for c in cells.values())
            cc = sum(c.get("co3") == TWO_CLEAR and c.get(d) != TWO_CLEAR for c in cells.values())
            gain = (res["two_clear"][d] - res["two_clear"]["co3"]) / n if n else 0.0
            p = mcnemar_one_sided(b, cc)
            res[d] = {"gain": round(gain, 4), "dial_only": b, "co3_only": cc, "p_one_sided": p,
                      "bar": f"gain >= {MIN_GAIN} and p < {MAX_P}", "met": bool(gain >= MIN_GAIN and p < MAX_P)}
        if all(d in rows for d in DIALS):
            b = sum(c.get("dreamsync") == TWO_CLEAR and c.get("dpo") != TWO_CLEAR for c in cells.values())
            cc = sum(c.get("dpo") == TWO_CLEAR and c.get("dreamsync") != TWO_CLEAR for c in cells.values())
            res["dreamsync_vs_dpo"] = {"dreamsync_only": b, "dpo_only": cc, "p_two_sided": mcnemar_two_sided(b, cc),
                                       "bar": "none (compared directly)"}
        return res

    result = {"complete": complete, "unsettled": len(unsettled), "pages": len(key),
              "agreement_first_second": round(sum(first.get(x) == second.get(x) for x in key) / len(key), 4),
              "settled_by_third": sum(x in third and first.get(x) != second.get(x) for x in key),
              "all": summarise(cell)}
    parts = ["all"]
    if tag_of is not None:
        tags = {k: tag_of(*k[0].split("|")) for k in cell}
        for t in sorted(set(tags.values())):
            result[t] = summarise({k: v for k, v in cell.items() if tags[k] == t})
            parts.append(t)
    if a.accuracy_dpo:
        acc = json.loads(Path(a.accuracy_dpo).read_text())["summary"]["heldout"]
        v = acc.get("ckpt-1000_accuracy")
        result["dpo_heldout_preference_accuracy"] = {"ckpt-1000": v, "n": acc.get("n"),
                                                     "bar": f">= {MIN_HELDOUT_ACCURACY}",
                                                     "met": None if v is None else bool(v >= MIN_HELDOUT_ACCURACY)}
    if not complete:
        result["note"] = "calls incomplete: no verdict until every page has two agreeing calls or a third"
        for part in parts:
            for d in DIALS:
                if part in result and d in result[part]:
                    result[part][d]["met"] = None
    (out / "read.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return result


# ---------------------------------------------------------------- self-test

def self_test() -> None:
    assert abs(mcnemar_one_sided(13, 2) - sum(math.comb(15, i) for i in range(13, 16)) / 2 ** 15) < 1e-12
    assert mcnemar_one_sided(0, 0) == 1.0
    from PIL import Image
    tmp = Path(tempfile.mkdtemp(prefix="p2m-eval-"))
    rows = {"co3": [], "dreamsync": [], "dpo": []}
    pairs = [("seal", "walrus"), ("mink", "stoat")]
    seeds = [16001, 16002]
    rng = random.Random(0)
    for label in rows:
        for pa, pb in pairs:
            for s in seeds:
                p = tmp / label / slug_of(pa, pb) / f"seed-{s}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (1024, 1024), tuple(rng.randrange(256) for _ in range(3))).save(p)
                rows[label].append({"picture": str(p), "a": pa, "b": pb, "pair": f"{pa}|{pb}", "seed": s})
        write_csv(tmp / f"{label}.csv", rows[label], ["picture", "a", "b", "pair", "seed"])
    out = tmp / "blind"
    sheet(argparse.Namespace(row=[f"{k}={tmp / k}.csv" for k in rows], seed=1, out=out))
    key = json.loads((out / "key" / "key.json").read_text())["pictures"]
    # synthetic calls: the DPO dial two clear everywhere, CO3 and DreamSync nowhere; one disagreement settled by a third call
    calls = {n: ("two clear" if e["row"] == "dpo" else "hybrid") for n, e in key.items()}
    for rnd in ("first", "second"):
        for lst in sorted((out / "lists").glob(f"{rnd}-*.csv")):
            names = [r["name"] for r in read_csv(lst)]
            write_csv(out / "calls" / lst.name, [{"name": n, "kind": calls[n], "note": ""} for n in names],
                      ["name", "kind", "note"])
    odd = sorted(key)[0]
    second_file = next(p for p in (out / "calls").glob("second-*.csv") if odd in {r["name"] for r in read_csv(p)})
    rs = read_csv(second_file)
    for r in rs:
        if r["name"] == odd:
            r["kind"] = "other"
    write_csv(second_file, rs, ["name", "kind", "note"])
    res = read(argparse.Namespace(out=out, drawable=None, accuracy_dpo=None))
    assert not res["complete"] and res["unsettled"] == 1
    settle_list(argparse.Namespace(out=out))
    write_csv(out / "calls" / "settle-01.csv", [{"name": odd, "kind": calls[odd], "note": ""}], ["name", "kind", "note"])
    res = read(argparse.Namespace(out=out, drawable=None, accuracy_dpo=None))
    assert res["complete"] and res["all"]["two_clear"] == {"co3": 0, "dpo": 4, "dreamsync": 0}, res["all"]
    assert res["all"]["dpo"]["gain"] == 1.0 and not res["all"]["dpo"]["met"]   # 4 of 4, but p = 1/16 is not below 0.05
    print("self-test passed")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true")
    sub = p.add_subparsers(dest="cmd")
    r = sub.add_parser("co3-row")
    r.add_argument("--pairs-file", type=Path, required=True)
    r.add_argument("--seeds", type=int, nargs="+", required=True)
    r.add_argument("--draw", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("co3-check")
    c.add_argument("--reference", type=Path, required=True)
    c.add_argument("--redrawn", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--row", action="append", required=True, help="label=pictures.csv; repeat per row")
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("settle-list")
    t.add_argument("--out", type=Path, required=True)
    d = sub.add_parser("read")
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--accuracy-dpo", type=Path, default=None)
    d.add_argument("--drawable", type=Path, default=None, help="drawable.json from the species-alone check (P2-k)")
    a = p.parse_args()
    if a.self_test:
        return self_test()
    if a.cmd is None:
        p.error("a subcommand is required")
    rc = {"co3-row": co3_row, "co3-check": co3_check, "sheet": sheet, "settle-list": settle_list, "read": read}[a.cmd](a)
    sys.exit(rc if isinstance(rc, int) else 0)


if __name__ == "__main__":
    main()
