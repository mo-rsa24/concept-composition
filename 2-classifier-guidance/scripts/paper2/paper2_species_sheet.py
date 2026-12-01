"""P2-k's species-alone blind sheet, and reviewer lists for any Paper 2 blind sheet.

P2-k (supervisor page, 2026-12-01 17:49 UTC) asks whether plain SDXL draws each species of the CO3 test pairs and the
varied pairs on its own: reviewer agents are shown one picture drawn from "a photo of a <species>" with the asked
species printed above it, and call whether it is one clear example of exactly that species. A species counts as
drawable if at least 3 of its 4 single pictures are called right (the rule fixed on that page).

Subcommands:
  census  every species in the 16 CO3 test pairs (paper2-first-identity-test/pictures.csv, set "test") and the 57
          varied pairs (paper2-varied-pairs/pairs-train.txt and pairs-heldout.txt), and the single pictures each has in
          the two reference folders (paper2-references-sdxl, paper2-references-sdxl-dialtest). Writes <out>/census/:
          species.csv (species, pictures held, which pairs), pictures.csv (the build list: picture, species, seed,
          source, pairs, part) and fill-command.sh (the draw that brings every species short of 4 up to 4: the same
          paper2_render_references.py, plain SDXL, DDIM 50 steps, guidance 7.5, 1024 px, seeds 9001 to 9004).
          part 1 is seeds 9001 to 9004 (the four the drawable rule reads), part 2 is seeds 9005 to 9008.
  build   the sheet from a picture list: each picture re-saved from its pixels under a ten-consonant neutral name
          (paper2_sheets.neutral_names), a page with a white band that prints only "Asked: a hawk" and the page name,
          sheet.csv (name, asked), calls-template.csv (name and the three call columns) and rules.txt (SPECIES_RULES);
          the key, with each name's source path, species, seed and pairs, goes to <out>/key/key.json, outside the sheet.
  lists   splits a built sheet (this one, or a paper2_sheets.py kind sheet) into reviewer lists of about --per-list
          pictures in the sheet's shuffled order, and draws --overlap-percent of them (rounded up, seeded) for a second
          reviewer, split the same way. With --part-field, lists are made within each value of that key field, so
          part 1 (the four seeds the rule reads) fills the first lists. Writes <out>/lists/list-NN.csv (name, asked),
          calls-list-NN.csv (the empty template for that list), overlap-NN.csv and calls-overlap-NN.csv; which list
          holds which part goes to <out>/key/lists.json, never into lists/.
  check   searches every file name and every file's bytes (a PNG's chunks but its compressed pixels) under sheet/ and
          lists/ for what would unblind a page: source folder and file names, seeds, every pair the species sits in
          (as "hawk|osprey" and as the slug), and the set words dialtest, heldout and ceiling. The species name is
          shown on purpose and is not searched. rules.txt must equal SPECIES_RULES exactly. Exit 1 on any hit.
          With --kind-sheet, the needles are paper2_sheets.unblinding_strings of that sheet's key and only lists/ is
          searched (paper2_sheets.py check covers sheet/).

    python3 paper2_species_sheet.py census --out /datasets/mmolefe/poe_repair_min/paper2/paper2-species-alone
    python3 paper2_species_sheet.py build --pictures <out>/census/pictures.csv --seed 4401 --out <out>
    python3 paper2_species_sheet.py lists --out <out> --seed 4402 --part-field part
    python3 paper2_species_sheet.py check --out <out>
    python3 paper2_species_sheet.py lists --out <kind sheet> --seed 2913
    python3 paper2_species_sheet.py check --out <kind sheet> --kind-sheet
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import paper2_sheets as ps  # noqa: E402
from paper2_common import with_article  # noqa: E402

P2 = Path("/datasets/mmolefe/poe_repair_min/paper2")
TEST_LIST = P2 / "paper2-first-identity-test/pictures.csv"
VARIED = P2 / "paper2-varied-pairs"
REFERENCE_FOLDERS = (P2 / "paper2-references-sdxl-dialtest", P2 / "paper2-references-sdxl")
FILL_FOLDER = P2 / "paper2-references-sdxl-fill"
RULE_PICTURES = 4                 # the drawable rule reads 4 single pictures a species
RULE_SEEDS = range(9001, 9001 + RULE_PICTURES)
SECONDS_PER_PICTURE = 14.1        # job 97559, bigbatch RTX 3090 (p2-refs-dialtest-97559.log)
SET_WORDS = ("dialtest", "heldout", "ceiling")
CALL_COLUMNS = ("asked_species_clear", "what_it_looks_like", "quality_ok")

SPECIES_RULES = (
    "Species alone, rules v1\n"
    "Each page shows one picture made by a text-to-image model from a request for a single animal. The animal\n"
    "that was asked for is printed above the picture (\"Asked: a hawk\"). Fill three fields per page.\n\n"
    "asked_species_clear: yes, no or unsure.\n"
    "  yes     the picture shows one clear example of exactly the asked species: an animal you can name at a\n"
    "          glance as that species, judged by everything a field guide would use (head, face, ears, build,\n"
    "          legs, wings, tail, coat pattern and colour). If several animals are shown and every one is clearly\n"
    "          the asked species, answer yes and write \"several\" in what_it_looks_like.\n"
    "  no      anything else: a different species, even a close relative (an eagle drawn for a condor, a coyote\n"
    "          drawn for a fox, a leopard drawn for a jaguar); a body that joins the asked species with another\n"
    "          animal; the asked species beside an animal of another kind; or no animal you can name.\n"
    "  unsure  you cannot decide between yes and no from the picture. Use it rarely and say why in\n"
    "          what_it_looks_like.\n"
    "  Count as an animal only one you can name at a glance and that is not tiny relative to the frame; skip\n"
    "  blurred, distant or half-seen shapes, shadows, statues, toys and pictures within the picture.\n\n"
    "what_it_looks_like: when the answer is no or unsure, a few words naming what is drawn instead (\"a coyote\",\n"
    "  \"a dog with a cat's face\", \"a hawk and a gull\", \"no animal, a landscape\"). Leave it empty on yes, except\n"
    "  for \"several\".\n\n"
    "quality_ok: yes or no, judged apart from the species. yes when the picture is a coherent, photograph-like\n"
    "  render: no broken anatomy (extra or missing heads, legs or wings, a melted or doubled face), no heavy\n"
    "  artefacts, and the animal not cut off so badly that it cannot be judged. Otherwise no.\n"
)


# ---------------------------------------------------------------------------------------------------------- census

def species_of_slug(slug: str) -> tuple[str, str]:
    a, b = slug.strip().split("__x__")
    clean = lambda s: re.sub(r"^an?_", "", s).replace("_", " ")  # noqa: E731
    return clean(a), clean(b)


def pairs_in_scope() -> dict[str, list[str]]:
    """species -> the pairs it sits in, as "a|b", over the 16 CO3 test pairs and the 57 varied pairs."""
    by: dict[str, set[str]] = defaultdict(set)
    with open(TEST_LIST, newline="") as f:
        for r in csv.DictReader(f):
            if r["set"] == "test":
                for s in (r["a"], r["b"]):
                    by[s].add(r["pair"])
    for name in ("pairs-train.txt", "pairs-heldout.txt"):
        for line in (VARIED / name).read_text().splitlines():
            if line.strip():
                a, b = species_of_slug(line)
                for s in (a, b):
                    by[s].add(f"{a}|{b}")
    return {s: sorted(v) for s, v in sorted(by.items())}


def held(species: str) -> list[Path]:
    """The single pictures on disk for a species, from the first reference folder that has any."""
    for folder in REFERENCE_FOLDERS + (FILL_FOLDER,):
        found = sorted((folder / species.replace(" ", "_")).glob("seed-*.png"))
        if found:
            return found
    return []


def census(a: argparse.Namespace) -> int:
    out = Path(a.out) / "census"
    out.mkdir(parents=True, exist_ok=True)
    scope = pairs_in_scope()
    rows, pics, short = [], [], []
    for sp, pairs in scope.items():
        found = held(sp)
        rows.append({"species": sp, "pictures": len(found), "folder": found[0].parent.parent.name if found else "",
                     "pairs": ";".join(pairs)})
        if len(found) < RULE_PICTURES:
            short.append(sp)
        for p in found:
            seed = int(p.stem.split("-")[1])
            pics.append({"picture": str(p), "a": sp, "b": sp, "species": sp, "seed": seed,
                         "source": p.parent.parent.name, "pairs": ";".join(pairs),
                         "part": 1 if seed in RULE_SEEDS else 2})
    with open(out / "species.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["species", "pictures", "folder", "pairs"])
        w.writeheader()
        w.writerows(rows)
    with open(out / "pictures.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["picture", "a", "b", "species", "seed", "source", "pairs", "part"])
        w.writeheader()
        w.writerows(pics)
    todo = sum(RULE_PICTURES - len(held(s)) for s in short)
    minutes = todo * SECONDS_PER_PICTURE / 60
    exclude = "2-classifier-guidance/scripts/paper1/bigbatch-exclude.txt"
    cmd = ("cd /home-mscluster/mmolefe/Playground/PhD/concept-composition && \\\n"
           "sbatch --partition=bigbatch --nodes=1 --time=02:00:00 --job-name=p2-refs-fill \\\n"
           f"  --exclude=$(cat {exclude}) \\\n"
           "  --output=/datasets/mmolefe/poe_repair_min/paper2/logs/%x-%j.log \\\n"
           "  --wrap \"bash 2-classifier-guidance/scripts/paper2/paper2_launch.sh paper2-references-sdxl-fill co3 16000 "
           f"paper2_render_references.py --any-species --seeds-limit {RULE_PICTURES} --out {FILL_FOLDER} "
           f"--species {' '.join(s.replace(' ', '_') for s in short)}\"\n")
    (out / "fill-command.sh").write_text(
        "#!/bin/bash\n"
        f"# P2-k fill-in: {len(short)} species of the test and varied pairs have fewer than {RULE_PICTURES} single "
        f"pictures. {todo} pictures, about {minutes:.0f} GPU minutes on one bigbatch RTX 3090 at "
        f"{SECONDS_PER_PICTURE} s a picture (job 97559), plus about a minute to load SDXL.\n"
        "# Same sampler and settings as the existing single pictures (paper2_render_references.py: plain SDXL base "
        "fp16, DDIM 50 steps, guidance 7.5, 1024 px, CPU generator per seed, prompt \"a photo of a/an <species>\").\n"
        "# Not run by the builder; the supervisor places it. Pictures already on disk are skipped, so it resumes.\n"
        + cmd)
    print(json.dumps({"species": len(rows), "with_pictures": len(rows) - len(short), "short": len(short),
                      "pictures_held": len(pics), "fill_pictures": todo, "fill_gpu_minutes": round(minutes),
                      "out": str(out)}))
    return 0


# ----------------------------------------------------------------------------------------------------------- build

def build(a: argparse.Namespace) -> int:
    with open(a.pictures, newline="") as f:
        rows = list(csv.DictReader(f))
    sheet, keydir = Path(a.out) / "sheet", Path(a.out) / "key"
    if sheet.exists() and any(sheet.iterdir()):
        raise SystemExit(f"{sheet} is not empty; build into a new folder")
    bad = []
    for r in rows:
        with Image.open(r["picture"]) as im:
            if im.size != (ps.SIZE, ps.SIZE):
                bad.append(r["picture"])
    if bad:
        raise SystemExit(f"not 1024 by 1024: {bad[:3]}")
    order = list(range(len(rows)))
    random.Random(a.seed).shuffle(order)
    names = ps.neutral_names(len(rows), a.seed)
    (sheet / "pages").mkdir(parents=True)
    (sheet / "images").mkdir()
    keydir.mkdir(parents=True, exist_ok=True)
    big, small = ps.font(40), ps.font(22)
    key, listed = {}, []
    for name, i in zip(names, order):
        r = rows[i]
        with Image.open(r["picture"]) as im:
            pic = Image.new("RGB", (ps.SIZE, ps.SIZE))
            pic.paste(im.convert("RGB"))       # pixels only: no PNG text chunk travels with them
        pic.save(sheet / "images" / f"{name}.png")
        page = Image.new("RGB", (ps.SIZE, ps.SIZE + ps.BAND), "white")
        page.paste(pic, (0, ps.BAND))
        d = ImageDraw.Draw(page)
        asked = with_article(r["species"])
        d.text((20, 14), f"Asked: {asked}", fill="black", font=big)
        d.text((ps.SIZE - 20, ps.BAND - 30), name, fill=(120, 120, 120), font=small, anchor="ra")
        page.save(sheet / "pages" / f"{name}.png")
        key[name] = {k: v for k, v in r.items() if k not in ("picture", "a", "b")}
        key[name]["picture_path"] = r["picture"]
        listed.append((name, asked))
    with open(sheet / "sheet.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "asked"])
        w.writerows(listed)
    with open(sheet / "calls-template.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", *CALL_COLUMNS])
        w.writerows([(n, "", "", "") for n, _ in listed])
    (sheet / "rules.txt").write_text(SPECIES_RULES)
    (keydir / "key.json").write_text(json.dumps({"seed": a.seed, "rules": "species alone v1",
                                                 "list": str(Path(a.pictures).resolve()), "pictures": key}, indent=1))
    print(json.dumps({"pages": len(names), "sheet": str(sheet), "key": str(keydir / "key.json")}))
    return 0


# ----------------------------------------------------------------------------------------------------------- lists

def chunks(names: list[str], per: int) -> list[list[str]]:
    """Consecutive runs of about `per` names, sizes differing by at most one."""
    n = max(1, round(len(names) / per))
    q, r = divmod(len(names), n)
    out, i = [], 0
    for k in range(n):
        size = q + (1 if k < r else 0)
        out.append(names[i:i + size])
        i += size
    return out


def lists(a: argparse.Namespace) -> int:
    root = Path(a.out)
    sheet, keydir, ldir = root / "sheet", root / "key", root / "lists"
    if ldir.exists() and any(ldir.glob("*.csv")):
        raise SystemExit(f"{ldir} already holds lists; move it aside first")
    with open(sheet / "sheet.csv", newline="") as f:
        listed = list(csv.DictReader(f))
    asked = {r["name"]: r["asked"] for r in listed}
    with open(sheet / "calls-template.csv", newline="") as f:
        header = next(csv.reader(f))
    key = json.loads((keydir / "key.json").read_text())["pictures"]
    groups: dict[str, list[str]] = defaultdict(list)
    for r in listed:                                   # the sheet's own shuffled order
        groups[str(key[r["name"]].get(a.part_field, "all")) if a.part_field else "all"].append(r["name"])
    rng = random.Random(a.seed)
    ldir.mkdir(parents=True, exist_ok=True)
    record, n_list, n_over = {"per_list": a.per_list, "overlap_percent": a.overlap_percent, "seed": a.seed,
                              "part_field": a.part_field, "lists": {}}, 0, 0

    def write(stem: str, names: list[str], part: str, overlap: bool) -> None:
        with open(ldir / f"{stem}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "asked"])
            w.writerows([(n, asked[n]) for n in names])
        with open(ldir / f"calls-{stem}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows([[n] + [""] * (len(header) - 1) for n in names])
        record["lists"][stem] = {"part": part, "second_reviewer": overlap, "pictures": len(names), "names": names}

    for part in sorted(groups):
        names = groups[part]
        for c in chunks(names, a.per_list):
            n_list += 1
            write(f"list-{n_list:02d}", c, part, False)
        k = math.ceil(len(names) * a.overlap_percent / 100)
        over = rng.sample(names, k)                    # a seeded draw, in a seeded order
        for c in chunks(over, a.per_list):
            n_over += 1
            write(f"overlap-{n_over:02d}", c, part, True)
    (keydir / "lists.json").write_text(json.dumps(record, indent=1))
    print(json.dumps({stem: {k: v for k, v in e.items() if k != "names"} for stem, e in record["lists"].items()}))
    return 0


# ----------------------------------------------------------------------------------------------------------- check

def species_needles(key: dict) -> set[str]:
    found: set[str] = set(SET_WORDS)
    for e in key["pictures"].values():
        p = Path(e["picture_path"])
        found |= {p.name, p.stem, p.parent.parent.name, str(e["seed"])}
        for pair in filter(None, e.get("pairs", "").split(";")):
            x, y = pair.split("|")
            found |= {pair, f"{with_article(x)}__x__{with_article(y)}".replace(" ", "_")}
    return {s for s in found if len(s) >= 3}


def check(a: argparse.Namespace) -> int:
    root = Path(a.out)
    key = json.loads((root / "key" / "key.json").read_text())
    hits = []
    if a.kind_sheet:
        needles = sorted(ps.unblinding_strings(key))
        folders = [root / "lists"]
    else:
        needles = sorted(species_needles(key))
        folders = [root / "sheet", root / "lists"]
        rules = root / "sheet" / "rules.txt"
        if not rules.exists() or rules.read_text() != SPECIES_RULES:
            hits.append("sheet/rules.txt is not exactly SPECIES_RULES")
    files = sorted(p for d in folders if d.exists() for p in d.rglob("*") if p.is_file())
    skip = {root / "sheet" / "rules.txt"}
    for p in files:
        if p in skip:
            continue
        rel = str(p.relative_to(root))
        data = ps.searchable_bytes(p)
        for s in needles:
            if ps.contains(rel.encode(), s) or ps.contains(data, s):
                hits.append(f"{rel}: contains {s!r}")
    names = set(key["pictures"])
    listed = defaultdict(int)
    for p in sorted((root / "lists").glob("list-*.csv")):
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                listed[r["name"]] += 1
    if set(listed) != names or any(v != 1 for v in listed.values()):
        hits.append(f"lists: {len(set(listed))} names listed once or more against {len(names)} in the key; "
                    f"{sum(v != 1 for v in listed.values())} listed more than once")
    print(f"searched {len(files)} files under {', '.join(str(d) for d in folders)} for {len(needles)} strings: "
          f"{len(hits)} found")
    for h in hits:
        print("  " + h)
    print("check passed" if not hits else "check FAILED")
    return 0 if not hits else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("census")
    c.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("build")
    b.add_argument("--pictures", type=Path, required=True)
    b.add_argument("--seed", type=int, required=True)
    b.add_argument("--out", type=Path, required=True)
    li = sub.add_parser("lists")
    li.add_argument("--out", type=Path, required=True)
    li.add_argument("--seed", type=int, required=True)
    li.add_argument("--per-list", type=int, default=60)
    li.add_argument("--overlap-percent", type=int, default=20)
    li.add_argument("--part-field", default=None, help="a key field: lists are made within each of its values")
    k = sub.add_parser("check")
    k.add_argument("--out", type=Path, required=True)
    k.add_argument("--kind-sheet", action="store_true", help="a paper2_sheets.py kind sheet: search lists/ only")
    a = ap.parse_args(argv)
    return {"census": census, "build": build, "lists": lists, "check": check}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
