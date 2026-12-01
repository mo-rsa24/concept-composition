#!/usr/bin/env python3
"""Paper 1: log one sampling read to W&B, with a plain title, an annotated picture grid and a per-picture table.

A sampling experiment writes pictures (paper1_interaction.py sample: <pictures>/count-<k>/<seed:06d>.png) and paper1_count_read.py
read writes <read>/count-read.json, keyed by picture folder, each holding per asked count the per-seed rows (seed, red_count,
blue_count, counts_right, contact, purple_share, mostly_purple, right). This script reads that file and the pictures and logs one
W&B run (job_type "paper1-read") holding:

  summary   read/cases, read/contact, read/counts_right, read/both_right, read/mostly_purple (numbers of cases), the same as shares
            (read/*_share, 0 to 1), and per asked count read/count-<k>/...; "both right" is paper1_count_read's "right": both counts
            at the asked count, the colours touching, and not mostly purple
  read/summary   a table, one row per asked count and one pooled, for this run and (with --reference) the reference
  read/grid      an annotated grid: --grid-rows rows of --grid-columns pictures per asked count, each labelled with the asked count,
                 the seed and the read red and blue counts, framed green when counts are right and red when they are wrong
  read/pictures  a table, one row per picture: picture, seed, asked count, red read, blue read, touch, counts right, mostly
                 purple, both right, note; with --reference also the reference's counts right, touch and picture, and the change
With --reference (another count-read.json; --reference-pictures picks its folder when it holds several), on the cases both reads
share: vs_reference/<line>_repaired (reference wrong, this right) and vs_reference/<line>_broken (reference right, this wrong) for
counts right, contact and both right, pooled and per asked count, and the reference's own numbers on those shared cases under
reference/* (a reference read over more cases, such as 384 against a 129-case progress check, is cut to the shared cases).

It reads only files, never a GPU, and imports no torch, so it runs on the login node. It writes <root>/<run>/wandb-read.json (the
numbers, the W&B URL) and <root>/<run>/grid.png. A failure to reach W&B is printed and exits 0 (so it never fails a job chain);
--strict makes it exit 1 instead. --no-wandb writes the local files only.

  python paper1_wandb_read.py --run paper1-p1u-schedule-early/wandb-read \\
      --read /datasets/mmolefe/poe_repair_min/paper1/paper1-p1u-schedule-early/read/count-read.json \\
      --reference /datasets/mmolefe/poe_repair_min/paper1/paper1-p1u-schedule-uniform/read/count-read.json \\
      --title "Where the correction's extra passes go: early steps" --notes "..." --group "count fixes" --tags P1-u,screen

Inside a paper1_gpu.sbatch chain it is one more step: + paper1_wandb_read.py --run <run>/<part>-wandb --read <...>/count-read.json ...
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

from PIL import Image, ImageDraw

PAPER1_ROOT = Path("/datasets/mmolefe/poe_repair_min/paper1")
WANDB_ENTITY, WANDB_PROJECT = "prime_lab", "poe-repair-animals-compose"      # paper1_disc.py's, without importing torch
LINES = (("contact", "touch"), ("counts_right", "counts right"), ("right", "both right"))
TILE, LABEL, BORDER, GAP = 128, 26, 4, 4


def find_read(path):
    """A count-read.json path, or a folder holding one directly or under read/."""
    p = Path(path)
    for c in (p, p / "count-read.json", p / "read" / "count-read.json"):
        if c.is_file():
            return c
    raise SystemExit(f"no count-read.json at {path}")


def resolve(key, root):
    """A read's folder key as a path: as written when absolute, else under the Paper 1 root (count_read keys runs given by name)."""
    k = Path(key)
    return k if k.is_absolute() else Path(root) / k


def pick_folder(read, wanted=None, root=PAPER1_ROOT):
    """(picture folder, its entry) from a count-read.json: the key equal to `wanted` (a path), else the first key."""
    if wanted:
        w = Path(wanted)
        for key in read:
            if resolve(key, root) == resolve(w, root) or str(Path(key)) == str(w):
                return resolve(key, root), read[key]
        raise SystemExit(f"{wanted} is not among the read's folders: {list(read)}")
    key = next(iter(read))
    return resolve(key, root), read[key]


def rows_of(entry):
    """Per-seed rows with the asked count added, in asked-count then seed order."""
    out = []
    for name, block in sorted(entry["per_count"].items(), key=lambda kv: int(kv[0].split("-")[1])):
        k = int(name.split("-")[1])
        out.extend({"asked_count": k, **r} for r in block["per_seed"])
    return out


def numbers(rows):
    n = len(rows)
    out = {"cases": n, **{key: sum(bool(r[key]) for r in rows) for key in ("contact", "counts_right", "right", "mostly_purple")}}
    out["both_right"] = out.pop("right")
    out.update({f"{key}_share": round(out[key] / n, 4) if n else 0.0
                for key in ("contact", "counts_right", "both_right", "mostly_purple")})
    return out


def by_count(rows):
    counts = sorted({r["asked_count"] for r in rows})
    return {k: numbers([r for r in rows if r["asked_count"] == k]) for k in counts}


def note_of(r):
    k, parts = r["asked_count"], []
    for colour, n in (("red", r["red_count"]), ("blue", r["blue_count"])):
        if n < k:
            parts.append(f"{colour} {n} of {k} (merged or dropped)")
        elif n > k:
            parts.append(f"{colour} {n} of {k} (extra)")
    if not r["contact"]:
        parts.append("not touching")
    if r["mostly_purple"]:
        parts.append("purple")
    return "; ".join(parts) or "right"


def picture_path(folder, r):
    return Path(folder) / f"count-{r['asked_count']}" / f"{r['seed']:06d}.png"


def comparison(rows, ref_rows):
    """On the cases both reads hold, per line: repaired (reference wrong, this right) and broken (reference right, this wrong)."""
    ref = {(r["asked_count"], r["seed"]): r for r in ref_rows}
    shared = [(r, ref[(r["asked_count"], r["seed"])]) for r in rows if (r["asked_count"], r["seed"]) in ref]

    def tally(pairs):
        out = {"shared_cases": len(pairs)}
        for key, _ in LINES:
            name = "both_right" if key == "right" else key
            out[f"{name}_repaired"] = sum(bool(a[key]) and not b[key] for a, b in pairs)
            out[f"{name}_broken"] = sum(bool(b[key]) and not a[key] for a, b in pairs)
            out[f"{name}_difference"] = out[f"{name}_repaired"] - out[f"{name}_broken"]
        return out
    pooled = tally(shared)
    per = {k: tally([p for p in shared if p[0]["asked_count"] == k]) for k in sorted({r["asked_count"] for r in rows})}
    return pooled, per, ref


def grid(folder, rows, path, per_count_rows=2, columns=8):
    """--grid-rows rows of --grid-columns pictures per asked count, in seed order; frame green for counts right, red for wrong."""
    counts = sorted({r["asked_count"] for r in rows})
    lines = [(k, [r for r in rows if r["asked_count"] == k][:per_count_rows * columns]) for k in counts]
    nrows = sum(-(-len(chosen) // columns) for _, chosen in lines)
    cell_w, cell_h = TILE + 2 * BORDER + GAP, TILE + 2 * BORDER + LABEL + GAP
    page = Image.new("RGB", (columns * cell_w, max(1, nrows) * cell_h + 18 * len(lines)), "white")
    d = ImageDraw.Draw(page)
    y = 0
    for k, chosen in lines:
        d.text((2, y + 3), f"asked {k} red and {k} blue: frame green = counts right, red = wrong; R/B the read counts", fill="black")
        y += 18
        for i, r in enumerate(chosen):
            x, yy = (i % columns) * cell_w, y + (i // columns) * cell_h
            colour = (40, 160, 60) if r["counts_right"] else (210, 40, 40)
            d.rectangle([x, yy, x + TILE + 2 * BORDER - 1, yy + TILE + 2 * BORDER - 1], fill=colour)
            p = picture_path(folder, r)
            if p.exists():
                page.paste(Image.open(p).convert("RGB").resize((TILE, TILE), Image.NEAREST), (x + BORDER, yy + BORDER))
            ty = yy + TILE + 2 * BORDER
            d.text((x + 2, ty), f"seed {r['seed']} asked {k}", fill="black")
            d.text((x + 2, ty + 12), f"R{r['red_count']} B{r['blue_count']} {'touch' if r['contact'] else 'apart'}"
                                     f"{' purple' if r['mostly_purple'] else ''}", fill="black" if r["counts_right"] else (190, 0, 0))
        y += -(-len(chosen) // columns) * cell_h
    page.save(path)
    return path


def summary_rows(label, rows):
    out = [[label, "all", *[numbers(rows)[x] for x in ("cases", "contact", "counts_right", "both_right", "mostly_purple")]]]
    for k, n in by_count(rows).items():
        out.append([label, str(k), *[n[x] for x in ("cases", "contact", "counts_right", "both_right", "mostly_purple")]])
    return out


def build(args):
    read_path = find_read(args.read) if args.read else find_read(Path(args.run_folder) / "read")
    read = json.loads(read_path.read_text())
    wanted = args.pictures or (str(Path(args.run_folder) / "rows") if args.run_folder and not args.read else None)
    folder, entry = pick_folder(read, wanted, args.root)
    rows = rows_of(entry)
    out = {"read": str(read_path), "pictures": str(folder), "seed_choice": entry.get("seed_choice"),
           "pooled": numbers(rows), "per_count": {str(k): v for k, v in by_count(rows).items()}}
    ref_rows = ref_folder = None
    if args.reference:
        ref_path = find_read(args.reference)
        ref_folder, ref_entry = pick_folder(json.loads(ref_path.read_text()), args.reference_pictures, args.root)
        ref_rows = rows_of(ref_entry)
        pooled, per, _ = comparison(rows, ref_rows)
        mine = {(r["asked_count"], r["seed"]) for r in rows}
        shared = [r for r in ref_rows if (r["asked_count"], r["seed"]) in mine]     # the reference on this run's cases only
        out["reference"] = {"read": str(ref_path), "pictures": str(ref_folder), "pooled": numbers(shared),
                            "per_count": {str(k): v for k, v in by_count(shared).items()},
                            "pooled_all_its_cases": numbers(ref_rows)}
        ref_rows = shared
        out["vs_reference"] = {"pooled": pooled, "per_count": {str(k): v for k, v in per.items()}}
    return out, rows, folder, ref_rows, ref_folder


def log(args, out, rows, folder, ref_rows, ref_folder, grid_path):
    import wandb
    tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()] + [f"code:{args.run}"]
    config = {"code_name": args.run, "read": out["read"], "pictures": out["pictures"], "seed_choice": out["seed_choice"]}
    if ref_rows is not None:
        config.update({"reference_read": out["reference"]["read"], "reference_pictures": out["reference"]["pictures"]})
    run = wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, job_type="paper1-read", name=args.title or args.run,
                     notes=args.notes, tags=tags, group=args.group, config=config, reinit=True)
    summ = {f"read/{k}": v for k, v in out["pooled"].items()}
    for k, v in out["per_count"].items():
        summ.update({f"read/count-{k}/{x}": y for x, y in v.items()})
    if ref_rows is not None:
        summ.update({f"reference/{k}": v for k, v in out["reference"]["pooled"].items()})
        for k, v in out["reference"]["per_count"].items():
            summ.update({f"reference/count-{k}/{x}": y for x, y in v.items()})
        summ.update({f"vs_reference/{k}": v for k, v in out["vs_reference"]["pooled"].items()})
        for k, v in out["vs_reference"]["per_count"].items():
            summ.update({f"vs_reference/count-{k}/{x}": y for x, y in v.items()})
    cols = ["line", "asked count", "cases", "touch", "counts right", "both right", "mostly purple"]
    table = wandb.Table(columns=cols, data=summary_rows("this run", rows) + (summary_rows("reference", ref_rows) if ref_rows else []))
    pic_cols = ["picture", "seed", "asked count", "red read", "blue read", "touch", "counts right", "mostly purple", "both right", "note"]
    ref = {}
    if ref_rows is not None:
        pic_cols += ["reference counts right", "reference touch", "change in counts", "reference picture"]
        ref = {(r["asked_count"], r["seed"]): r for r in ref_rows}
    pictures = wandb.Table(columns=pic_cols)
    for r in rows:
        p = picture_path(folder, r)
        img = wandb.Image(Image.open(p).convert("RGB").resize((128, 128), Image.NEAREST)) if p.exists() else None
        line = [img, r["seed"], r["asked_count"], r["red_count"], r["blue_count"], bool(r["contact"]), bool(r["counts_right"]),
                bool(r["mostly_purple"]), bool(r["right"]), note_of(r)]
        if ref_rows is not None:
            q = ref.get((r["asked_count"], r["seed"]))
            if q is None:
                line += [None, None, "not in reference", None]
            else:
                change = ("repaired" if r["counts_right"] and not q["counts_right"] else
                          "broken" if q["counts_right"] and not r["counts_right"] else "same")
                rp = picture_path(ref_folder, q)
                rimg = wandb.Image(Image.open(rp).convert("RGB").resize((128, 128), Image.NEAREST)) if rp.exists() else None
                line += [bool(q["counts_right"]), bool(q["contact"]), change, rimg]
        pictures.add_data(*line)
    run.log({"read/summary": table, "read/pictures": pictures,
             "read/grid": wandb.Image(str(grid_path), caption="rows by asked count; frame green = counts right, red = wrong; "
                                                              "R/B the read red and blue counts")})
    run.summary.update(summ)
    url = run.url
    run.finish()
    return url


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", required=True, help="where the local record goes: <root>/<run>/ (a part folder such as <run>/screen-wandb)")
    p.add_argument("--root", default=str(PAPER1_ROOT))
    p.add_argument("--read", help="count-read.json, or a folder holding it (directly or under read/)")
    p.add_argument("--run-folder", help="a run folder holding rows/ and read/count-read.json (in place of --read)")
    p.add_argument("--pictures", help="which picture folder of the read to log (default: the first in the file, the run's own)")
    p.add_argument("--reference", help="another count-read.json to compare against on the same cases")
    p.add_argument("--reference-pictures", help="which picture folder of the reference read (default: its first)")
    p.add_argument("--title", help="the W&B display name, plain English (default: --run)")
    p.add_argument("--notes", help="what the run changes, why, and the bar")
    p.add_argument("--tags", help="comma-separated tags; code:<run> is always added")
    p.add_argument("--group", help="the W&B group, such as \"count fixes\"")
    p.add_argument("--grid-rows", type=int, default=2, help="grid rows per asked count (default %(default)s)")
    p.add_argument("--grid-columns", type=int, default=8, help="pictures per grid row (default %(default)s)")
    p.add_argument("--no-wandb", dest="wandb", action="store_false", help="write the local record and grid only")
    p.add_argument("--strict", action="store_true", help="exit 1 when W&B logging fails (default: report it and exit 0)")
    args = p.parse_args(argv)
    if not args.read and not args.run_folder:
        p.error("give --read or --run-folder")
    out, rows, folder, ref_rows, ref_folder = build(args)
    dest = Path(args.root) / args.run
    dest.mkdir(parents=True, exist_ok=True)
    grid_path = grid(folder, rows, dest / "grid.png", args.grid_rows, args.grid_columns)
    out.update({"title": args.title, "group": args.group, "grid": str(grid_path), "wandb_run": None})
    if args.wandb:
        try:
            out["wandb_run"] = log(args, out, rows, folder, ref_rows, ref_folder, grid_path)
        except Exception as error:      # never fail a chain over W&B; the local record still says what happened
            out["wandb_error"] = f"{type(error).__name__}: {error}"
            traceback.print_exc()
            if args.strict:
                (dest / "wandb-read.json").write_text(json.dumps(out, indent=1) + "\n")
                sys.exit(1)
    (dest / "wandb-read.json").write_text(json.dumps(out, indent=1) + "\n")
    brief = {k: out[k] for k in ("pooled", "wandb_run")}
    if "vs_reference" in out:
        brief["vs_reference"] = out["vs_reference"]["pooled"]
    print(json.dumps(brief), flush=True)


if __name__ == "__main__":
    main()
