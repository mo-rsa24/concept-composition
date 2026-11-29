"""Pick sheets for the preference route: two pictures of one pair and seed side by side, a reviewer picks the one closer
to two clear animals, and the settled picks become the winner and loser latents the dial trains on.

The pictures come from `paper2_identity_lock.py draw --steps 6 --branches 2 --save-latents`: for each pair and seed, CO3
alone runs to step 6 and two branches with fresh noise finish the picture, each saved with its finished latent. One
page is one pair and seed. The layout and blinding follow paper2_sheets.py:

  <out>/sheet/   what a reviewer is given and nothing else:
                 pages/<name>.png        both pictures at 1024 by 1024, LEFT and RIGHT, under a white band that prints
                                         only "Asked: a cheetah and a cougar" and the page's own name
                 images/<name>-left.png  each picture alone, re-saved from its pixels (and -right.png)
                 sheet.csv               name, asked, in the shuffled order
                 picks-template.csv      name, pick, note: the reviewer writes left, right or tie, and a few words
                 rules.txt               the rubric (version 4 by default) and PICK_INSTRUCTION
  <out>/key/     key.json: each page's pair, seed, and for each side its picture, latent, branch and branch seed
  <out>/overlap.txt  the pages a second reviewer also picks (a seeded share, 0.2 by default), neutral names only

Which branch is shown on the left is a seeded coin per page. Page names are paper2_sheets.py's neutral names (ten
consonants from the shuffle seed). `check` searches every file under sheet/ and every file name for each picture's
and latent's source folders (the last three) and file name, the pair, the seed and the branch seeds, compares
rules.txt whole, and checks the sizes; it exits 1 on any hit.

`settle` reads the first reviewer's picks (every page) and the second reviewer's (the overlap pages), keeps the first
reviewer's pick on every page, and turns an overlap page where the two picked opposite sides into a tie. Ties do not
train. It writes preferences.jsonl (one line per non-tie page: a, b, seed, winner and loser latents and pictures) for
`paper2_identity_dial.py train --objective dpo`, and settle.json: the counts, the settled non-tie share against the
pilot bar (at least 0.5, PILOT_NON_TIE_MIN), and the agreement on the overlap pages (same pick, opposite sides, one tie).

    python3 paper2_pick_sheets.py build --draw <pilot>/draw --seed 2901 --out <pilot>/picks-sheet
    python3 paper2_pick_sheets.py check --out <pilot>/picks-sheet
    python3 paper2_pick_sheets.py settle --out <pilot>/picks-sheet --picks first.csv --second second.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from paper2_sheets import (RULES_VERSION, RULES_VERSIONS, SIZE, asked_line, contains, font,  # noqa: E402
                           neutral_names, searchable_bytes, sheet_rules)

BRANCH_STEP = 6           # the dial's window starts here; the two pictures share CO3's steps 0 to 5
GAP = 32                  # white pixels between the two pictures
BAND = 130                # the asked line, the page name, and LEFT and RIGHT over the pictures
OVERLAP_SHARE = 0.2
PILOT_NON_TIE_MIN = 0.5   # the pilot bar written on the supervisor page before any render
PICKS = ("left", "right", "tie")
PAGE_W, PAGE_H = 2 * SIZE + GAP, SIZE + BAND

PICK_INSTRUCTION = (
    "\nTwo pictures per page. Each page shows two pictures made for the same asked pair, marked LEFT and RIGHT. Judge\n"
    "each picture by the rules above, then pick the one closer to two clear animals: one plain body of each asked\n"
    "animal, each unmistakably its species. A picture you would call two clear beats one you would not. When both are\n"
    "the same kind, pick the one whose bodies are more clearly the two asked species and more clearly two separate\n"
    "animals. Write tie only when neither is closer. In picks-template.csv write left, right or tie in the pick column\n"
    "and a note of a few words (for example the kind you would call each picture) in the note column.\n"
)


def pick_rules(version: int = RULES_VERSION) -> str:
    return sheet_rules(version, False) + PICK_INSTRUCTION


def comparisons(draw: Path, step: int = BRANCH_STEP) -> list[dict]:
    """One comparison per finished pair and seed under `draw`: its two branches from `step`, each with its latent."""
    out = []
    for f in sorted(Path(draw).glob("*/seed-*/draw.json")):
        r = json.loads(f.read_text())
        br = {p["branch"]: p for p in r["pictures"] if p["step"] == step}
        if set(br) != {0, 1}:
            raise SystemExit(f"{f}: branches {sorted(br)} from step {step}; a comparison needs branches 0 and 1")
        for b in (0, 1):
            if not br[b].get("latent"):
                raise SystemExit(f"{f}: branch {b} has no latent; draw with --save-latents")
            for k in ("picture", "latent"):
                if not Path(br[b][k]).exists():
                    raise SystemExit(f"{f}: branch {b}'s {k} is missing at {br[b][k]}")
        out.append({"a": r["a"], "b": r["b"], "pair": r["pair"], "seed": int(r["seed"]), "branches": br})
    if not out:
        raise SystemExit(f"no finished draws under {draw}")
    return out


def overlap_names(names: list[str], seed: int, share: float) -> list[str]:
    n = round(share * len(names))
    return sorted(random.Random(f"overlap-{seed}").sample(sorted(names), n))


def build(a: argparse.Namespace) -> dict:
    comps = comparisons(a.draw, a.step)
    out = Path(a.out)
    sheet, keydir = out / "sheet", out / "key"
    if sheet.exists() and any(sheet.iterdir()):
        raise SystemExit(f"{sheet} is not empty; build each sheet into a new folder")
    for c in comps:
        for b in (0, 1):
            with Image.open(c["branches"][b]["picture"]) as im:
                if im.size != (SIZE, SIZE):
                    raise SystemExit(f"{c['branches'][b]['picture']} is {im.size[0]} by {im.size[1]}, not {SIZE}")
    order = list(range(len(comps)))
    random.Random(a.seed).shuffle(order)
    names = neutral_names(len(comps), a.seed)
    coin = random.Random(f"sides-{a.seed}")
    (sheet / "pages").mkdir(parents=True)
    (sheet / "images").mkdir()
    keydir.mkdir(parents=True, exist_ok=True)
    big, small = font(40), font(22)
    key, listed = {}, []
    for name, i in zip(names, order):
        c = comps[i]
        left_branch = coin.randrange(2)
        sides = {"left": c["branches"][left_branch], "right": c["branches"][1 - left_branch]}
        page = Image.new("RGB", (PAGE_W, PAGE_H), "white")
        d = ImageDraw.Draw(page)
        d.text((20, 14), asked_line(c["a"], c["b"]), fill="black", font=big)
        d.text((PAGE_W - 20, 20), name, fill=(120, 120, 120), font=small, anchor="ra")
        for j, side in enumerate(("left", "right")):
            with Image.open(sides[side]["picture"]) as im:
                pic = Image.new("RGB", (SIZE, SIZE))
                pic.paste(im.convert("RGB"))       # pixels only: no PNG text chunk travels with them
            pic.save(sheet / "images" / f"{name}-{side}.png")
            x0 = j * (SIZE + GAP)
            page.paste(pic, (x0, BAND))
            d.text((x0 + SIZE // 2, BAND - 12), side.upper(), fill="black", font=big, anchor="mb")
        page.save(sheet / "pages" / f"{name}.png")
        key[name] = {"a": c["a"], "b": c["b"], "pair": c["pair"], "seed": c["seed"],
                     **{side: {"picture_path": sides[side]["picture"], "latent": sides[side]["latent"],
                               "branch": sides[side]["branch"], "branch_seed": sides[side].get("branch_seed")}
                        for side in ("left", "right")}}
        listed.append((name, asked_line(c["a"], c["b"])[len("Asked: "):]))
    with open(sheet / "sheet.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "asked"])
        w.writerows(listed)
    with open(sheet / "picks-template.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "pick", "note"])
        w.writerows([(n, "", "") for n, _ in listed])
    (sheet / "rules.txt").write_text(pick_rules(a.rules_version))
    overlap = overlap_names(names, a.seed, a.overlap)
    (out / "overlap.txt").write_text("".join(f"{n}\n" for n in overlap))
    (keydir / "key.json").write_text(json.dumps({"seed": a.seed, "rules_version": a.rules_version, "step": a.step,
                                                 "draw": str(Path(a.draw).resolve()), "overlap_share": a.overlap,
                                                 "overlap": overlap, "pages": key}, indent=1))
    summary = {"pages": len(names), "overlap_pages": len(overlap), "sheet": str(sheet), "key": str(keydir / "key.json"),
               "overlap": str(out / "overlap.txt"), "seed": a.seed}
    print(json.dumps(summary))
    return summary


def unblinding_strings(key: dict) -> set[str]:
    found: set[str] = set()
    for e in key["pages"].values():
        for v in (e["pair"], str(e["seed"])):
            found.add(v)
        for side in ("left", "right"):
            s = e[side]
            if s.get("branch_seed") is not None:
                found.add(str(s["branch_seed"]))
            for path in (s["picture_path"], s["latent"]):
                src = Path(path)
                found.update({src.name, src.stem})
                found.update(p for p in src.parent.parts[-3:] if p not in ("/", ""))
    return {s for s in found if len(s) >= 3 or (s.isdigit() and len(s) >= 4)}


def check(a: argparse.Namespace) -> int:
    out = Path(a.out)
    sheet = out / "sheet"
    key = json.loads((out / "key" / "key.json").read_text())
    needles = sorted(unblinding_strings(key))
    rules = sheet / "rules.txt"
    hits = []
    if not rules.exists() or rules.read_text() != pick_rules(int(key["rules_version"])):
        hits.append(f"rules.txt: is not exactly the rubric, version {key['rules_version']}, with the pick instruction")
    files = sorted(p for p in sheet.rglob("*") if p.is_file() and p != rules)
    for p in files:
        data = searchable_bytes(p)
        rel = str(p.relative_to(sheet))
        for s in needles:
            if contains(rel.encode(), s) or contains(data, s):
                hits.append(f"{rel}: contains {s!r}")
    missing = [f"{n} {side}" for n, e in key["pages"].items() for side in ("left", "right")
               for k in ("picture_path", "latent") if not Path(e[side][k]).exists()]
    hits += [f"key: {m}'s picture or latent is missing" for m in missing]
    pages = sorted((sheet / "pages").glob("*.png"))
    if {p.stem for p in pages} != set(key["pages"]):
        hits.append("the pages and the key name different pages")
    overlap = [ln.strip() for ln in (out / "overlap.txt").read_text().splitlines() if ln.strip()]
    if not set(overlap) <= set(key["pages"]):
        hits.append("overlap.txt names a page the key does not hold")
    sizes, pic_sizes = set(), set()
    for p in pages:
        with Image.open(p) as im:
            sizes.add(im.size)
    for p in (sheet / "images").glob("*.png"):
        with Image.open(p) as im:
            pic_sizes.add(im.size)
    print(f"searched {len(files)} files under {sheet} (rules.txt compared whole) for {len(needles)} strings: source "
          f"folders, file names, pairs, seeds and branch seeds: {len(hits)} found")
    for h in hits:
        print("  " + h)
    print(f"pages: {len(pages)} at {sorted(sizes)}; pictures: {len(list((sheet / 'images').glob('*.png')))} at "
          f"{sorted(pic_sizes)}; overlap pages: {len(overlap)}")
    ok = not hits and sizes == {(PAGE_W, PAGE_H)} and pic_sizes == {(SIZE, SIZE)}
    print("check passed" if ok else "check FAILED")
    return 0 if ok else 1


def read_picks(path: Path, names: set[str]) -> dict[str, str]:
    picks = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            n, p = r["name"].strip(), (r.get("pick") or "").strip().lower()
            if n not in names:
                raise SystemExit(f"{path}: page {n!r} is not on the sheet")
            if p not in PICKS:
                raise SystemExit(f"{path}: page {n} has pick {p!r}; picks are {', '.join(PICKS)}")
            picks[n] = p
    return picks


def settle(a: argparse.Namespace) -> dict:
    out = Path(a.out)
    key = json.loads((out / "key" / "key.json").read_text())
    pages = key["pages"]
    names = set(pages)
    first = read_picks(a.picks, names)
    if set(first) != names:
        raise SystemExit(f"{a.picks}: {len(names - set(first))} pages have no pick")
    overlap = list(key["overlap"])
    second = read_picks(a.second, names) if a.second else {}
    if a.second and not set(overlap) <= set(second):
        raise SystemExit(f"{a.second}: {len(set(overlap) - set(second))} overlap pages have no pick")
    settled, agree = {}, {"pages": 0, "same": 0, "opposite": 0, "one_tie": 0}
    for n in sorted(names):
        p = first[n]
        if n in second:
            q = second[n]
            agree["pages"] += 1
            if p == q:
                agree["same"] += 1
            elif "tie" in (p, q):
                agree["one_tie"] += 1
            else:
                agree["opposite"] += 1
                p = "tie"
        settled[n] = p
    folder = Path(a.prefs_out) if a.prefs_out else out / "picks"
    folder.mkdir(parents=True, exist_ok=True)
    lines, by_type = [], {"left": 0, "right": 0, "tie": 0}
    for n, p in sorted(settled.items()):
        by_type[p] += 1
        if p == "tie":
            continue
        e, lose = pages[n], "right" if p == "left" else "left"
        lines.append(json.dumps({"page": n, "a": e["a"], "b": e["b"], "pair": e["pair"], "seed": e["seed"],
                                 "winner": e[p]["latent"], "loser": e[lose]["latent"],
                                 "winner_picture": e[p]["picture_path"], "loser_picture": e[lose]["picture_path"],
                                 "winner_branch": e[p]["branch"]}))
    (folder / "preferences.jsonl").write_text("".join(ln + "\n" for ln in lines))
    non_tie = len(lines) / len(names)
    report = {"pages": len(names), "settled": by_type, "non_tie": len(lines), "non_tie_share": round(non_tie, 4),
              "bar": f"settled non-tie share at least {PILOT_NON_TIE_MIN}", "informative": non_tie >= PILOT_NON_TIE_MIN,
              "first_reviewer": {k: sum(v == k for v in first.values()) for k in PICKS},
              "overlap": {**agree, "same_share": round(agree["same"] / agree["pages"], 4) if agree["pages"] else None,
                          "opposite_share": round(agree["opposite"] / agree["pages"], 4) if agree["pages"] else None},
              "branch_0_wins": sum(json.loads(ln)["winner_branch"] == 0 for ln in lines),
              "picks": str(a.picks), "second": str(a.second) if a.second else None,
              "preferences": str(folder / "preferences.jsonl")}
    (folder / "settle.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--draw", type=Path, required=True, help="paper2_identity_lock.py draw's --out, drawn with --save-latents")
    b.add_argument("--step", type=int, default=BRANCH_STEP, help="the branch step whose two branches make a page")
    b.add_argument("--seed", type=int, required=True, help="the shuffle, the names, the sides and the overlap")
    b.add_argument("--overlap", type=float, default=OVERLAP_SHARE, help="share of pages a second reviewer also picks")
    b.add_argument("--rules-version", type=int, choices=RULES_VERSIONS, default=RULES_VERSION)
    b.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("check")
    c.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("settle")
    s.add_argument("--out", type=Path, required=True, help="the sheet folder build wrote (holds key/ and overlap.txt)")
    s.add_argument("--picks", type=Path, required=True, help="the first reviewer's picks-template.csv, every page")
    s.add_argument("--second", type=Path, default=None, help="the second reviewer's picks, the overlap pages")
    s.add_argument("--prefs-out", type=Path, default=None, help="default <out>/picks")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a)
        return 0
    if a.cmd == "check":
        return check(a)
    settle(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
