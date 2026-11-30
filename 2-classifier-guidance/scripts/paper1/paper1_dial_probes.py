#!/usr/bin/env python3
"""Reads Paper 1's dial probes D1 to D4 (supervisor page, 2026-11-30 12:55 UTC) from the pictures paper1_dial_probes_pod.sh drew,
with paper1_count_read's counter and contact read unchanged. CPU only. Every output goes to dial-probes/<probe>/.

  d1   paper1_count_read read over d1/scale-<s> (128 tuning touching seeds per count, delta applied twice per step): contact,
       counts right, mostly purple and the combined right per strength; read.json and grid.png (rows: seeds, columns: strengths).
  d2   asked count 2 for both experts, delta told 1, 2 or 3: per told count, the drawn (red, blue) counts, and the share whose red
       count, blue count, or both equal the told count; read.json and grid.png (columns: told 1, 2, 3).
  d3   the settle step: paper1_count_read settle on d1/scale-1 (try 0), the first step where 0.9 of seeds hold their final counts.
       Then per seed, the first of the 8 tries whose (red, blue) count at that step equals (k, k) is chosen (try 0 when none
       does); counts right among the chosen against try 0. read.json and grid.png (columns: the 8 tries' final pictures, the
       chosen one framed).
  d3b  D3's blind check on the first 64 touching check seeds per count: try 0, the pick by the count at step 22, the pick by
       the count at step 14; read.json, picks.json (which try each pick took) and items.json for paper1_sheets.py build.
  d4   own-count.json from paper1_count_lora.py sample, and grid.png (count-3 seeds, columns: strengths 0, 0.5, 1, 1.5).
  wandb  one W&B run per probe in prime_lab/poe-repair-animals-compose with the read's numbers and grid.png.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_count_read as pcr  # noqa: E402

ROOT = Path("/datasets/mmolefe/poe_repair_min/dial-probes")
SPLIT = pcr.LONE_RED / "split.json"
LIMIT, TRY_OFFSET, TRIES = 128, 1_000_000, 8
SCALES = ("0", "0.5", "1", "1.5", "2")
UP = 2


def seeds(k, limit=LIMIT):
    return sorted(json.loads(SPLIT.read_text())["tuning"][f"count-{k}"]["touching"])[:limit]


def grid(rows, path, labels, frames=None):
    """rows: list of lists of picture paths (equal length). Upscaled UP times, 2 px gaps, a header with the column labels."""
    w = 64 * UP
    n_r, n_c = len(rows), len(rows[0])
    head = 16
    img = Image.new("RGB", (n_c * (w + 2), head + n_r * (w + 2)), "white")
    d = ImageDraw.Draw(img)
    for c, lab in enumerate(labels):
        d.text((c * (w + 2) + 4, 2), lab, fill="black")
    for r, row in enumerate(rows):
        for c, p in enumerate(row):
            img.paste(Image.open(p).convert("RGB").resize((w, w), Image.NEAREST), (c * (w + 2), head + r * (w + 2)))
            if frames and frames[r] == c:
                d.rectangle([c * (w + 2), head + r * (w + 2), c * (w + 2) + w - 1, head + r * (w + 2) + w - 1], outline="lime", width=3)
    img.save(path)


def sample_rows(per_count=4):
    return [(k, s) for k in (1, 2, 3) for s in seeds(k)[:per_count]]


def cmd_d1(args):
    out = ROOT / "d1"
    pcr.main(["read", "--run", "d1", "--root", str(ROOT), "--folders", ",".join(f"d1/scale-{s}" for s in SCALES), "--split", str(SPLIT),
              "--set", "tuning", "--side", "touching", "--counts", "1,2,3", "--limit", str(LIMIT)])
    read = json.loads((out / "count-read.json").read_text())
    table = {s: {"pooled": read[f"d1/scale-{s}"]["pooled"],
                 "per_count": {c: {x: v[x] for x in ("seeds", "contact", "counts_right", "mostly_purple", "right")}
                               for c, v in read[f"d1/scale-{s}"]["per_count"].items()}} for s in SCALES}
    (out / "read.json").write_text(json.dumps({"rule": "contact rises from 0 toward its maximum as strength goes 0 to 1 and does not "
                                               "collapse at 1.5; counts reported against strength", "table": table}, indent=1) + "\n")
    rows = [[out / f"scale-{s}" / f"count-{k}" / f"{sd:06d}.png" for s in SCALES] for k, sd in sample_rows()]
    grid(rows, out / "grid.png", [f"x{s}" for s in SCALES])
    for s in SCALES:
        print(s, table[s]["pooled"])


def counts_of(folder, seed_list):
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    return list(zip(*pcr.count_objects(ps.load_pictures(folder, seed_list), empty)))


def cmd_d2(args):
    out = ROOT / "d2"
    sd = seeds(2)
    res = {}
    for t in (1, 2, 3):
        c = counts_of(out / f"told-{t}" / "count-2", sd)
        hist = {}
        for r, b in c:
            hist[f"{r},{b}"] = hist.get(f"{r},{b}", 0) + 1
        res[f"told-{t}"] = {"seeds": len(sd), "red_is_told": sum(r == t for r, _ in c), "blue_is_told": sum(b == t for _, b in c),
                            "both_told": sum(r == t and b == t for r, b in c), "both_two": sum(r == 2 and b == 2 for r, b in c),
                            "mean_red": round(float(np.mean([r for r, _ in c])), 3), "mean_blue": round(float(np.mean([b for _, b in c])), 3),
                            "red_blue_counts": dict(sorted(hist.items(), key=lambda kv: -kv[1]))}
        print(t, {k: v for k, v in res[f"told-{t}"].items() if k != "red_blue_counts"})
    (out / "read.json").write_text(json.dumps({"rule": "drawn count follows the told count on at least a third of cases (told 1 and "
                                               "3, both experts asked 2)", "per_told": res}, indent=1) + "\n")
    rows = [[out / f"told-{t}" / "count-2" / f"{s:06d}.png" for t in (1, 2, 3)] for s in sd[:12]]
    grid(rows, out / "grid.png", ["told 1", "told 2", "told 3"])


def cmd_d3(args):
    out = ROOT / "d3"
    pcr.main(["settle", "--run", "d3", "--root", str(ROOT), "--folder", str(ROOT / "d1" / "scale-1"), "--split", str(SPLIT),
              "--set", "tuning", "--side", "touching", "--counts", "1,2,3", "--limit", str(LIMIT)])
    settle = json.loads((out / "count-settle.json").read_text())
    step = settle["first_step_reaching"]["step"]
    folders = [ROOT / "d1" / "scale-1"] + [out / f"try-{j}" for j in range(1, TRIES)]
    res, chosen_rows = {}, []
    for k in (1, 2, 3):
        sd = seeds(k)
        early, final = [], []
        for j, f in enumerate(folders):
            ss = [s + j * TRY_OFFSET for s in sd]
            early.append(counts_of(f / "steps" / f"step-{step:02d}" / f"count-{k}", ss))
            final.append(counts_of(f / f"count-{k}", ss))
        pick = [next((j for j in range(TRIES) if early[j][i] == (k, k)), 0) for i in range(len(sd))]
        empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
        touch = [ps.contact(ps.load_pictures(f / f"count-{k}", [s + j * TRY_OFFSET for s in sd]), empty).tolist()
                 for j, f in enumerate(folders)]
        first_right = sum(final[0][i] == (k, k) for i in range(len(sd)))
        chosen_right = sum(final[pick[i]][i] == (k, k) for i in range(len(sd)))
        any_right = sum(any(final[j][i] == (k, k) for j in range(TRIES)) for i in range(len(sd)))
        early_hit = sum(any(early[j][i] == (k, k) for j in range(TRIES)) for i in range(len(sd)))
        # how often the count read at the settle step equals the final count, over every try
        agree = sum(early[j][i] == final[j][i] for j in range(TRIES) for i in range(len(sd))) / (TRIES * len(sd))
        res[f"count-{k}"] = {"seeds": len(sd), "first_try_counts_right": first_right, "chosen_counts_right": chosen_right,
                             "first_try_contact": sum(touch[0]), "chosen_contact": sum(touch[pick[i]][i] for i in range(len(sd))),
                             "chosen_counts_right_and_contact": sum(final[pick[i]][i] == (k, k) and touch[pick[i]][i] for i in range(len(sd))),
                             "first_try_counts_right_and_contact": sum(final[0][i] == (k, k) and touch[0][i] for i in range(len(sd))),
                             "any_try_counts_right": any_right, "seeds_with_an_early_match": early_hit,
                             "early_equals_final_share": round(agree, 4), "chosen_try_histogram": {str(j): pick.count(j) for j in range(TRIES)}}
        for i in range(4):
            chosen_rows.append(([folders[j] / f"count-{k}" / f"{sd[i] + j * TRY_OFFSET:06d}.png" for j in range(TRIES)], pick[i]))
        print(k, res[f"count-{k}"])
    pooled = {x: sum(v[x] for v in res.values()) for x in ("seeds", "first_try_counts_right", "chosen_counts_right", "any_try_counts_right",
                                                          "first_try_contact", "chosen_contact", "first_try_counts_right_and_contact",
                                                          "chosen_counts_right_and_contact")}
    (out / "read.json").write_text(json.dumps({"settle_step": step, "settle_sigma": settle["first_step_reaching"]["sigma"],
                                               "rule": "counts right among the chosen at least 20 seeds above the first try",
                                               "pick_rule": "first try whose (red, blue) count at the settle step's clean-image "
                                                            "prediction is (k, k); try 0 when none", "pooled": pooled,
                                               "gain": pooled["chosen_counts_right"] - pooled["first_try_counts_right"],
                                               "per_count": res}, indent=1) + "\n")
    print("pooled", pooled)
    grid([r for r, _ in chosen_rows], out / "grid.png", [f"try {j}" for j in range(TRIES)], frames=[p for _, p in chosen_rows])


B_LIMIT, B_STEPS = 64, (14, 22)
B_ROWS = {"first": "firsttry", 22: "pickstep22", 14: "pickstep14"}   # row names on the key only, never on the sheet


def check_seeds(k, limit=B_LIMIT):
    return sorted(json.loads(SPLIT.read_text())["check"][f"count-{k}"]["touching"])[:limit]


def cmd_d3b(args):
    """D3's blind check: on the first 64 touching check seeds per count, 8 tries each (try j from seed s + j * 1,000,000). Per seed,
    three pictures: try 0; the first try whose (red, blue) count at step 22's clean-image prediction is (k, k); the same at step 14
    (try 0 when no try matches). The counter's numbers for the three, which try each pick took, and items.json for the blind sheet."""
    out = ROOT / "d3-blind"
    folders = [out / f"try-{j}" for j in range(TRIES)]
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    res, items, picks_all = {}, [], {}
    for k in (1, 2, 3):
        sd = check_seeds(k)
        tries = [[s + j * TRY_OFFSET for s in sd] for j in range(TRIES)]
        final = [counts_of(folders[j] / f"count-{k}", tries[j]) for j in range(TRIES)]
        early = {st: [counts_of(folders[j] / "steps" / f"step-{st:02d}" / f"count-{k}", tries[j]) for j in range(TRIES)] for st in B_STEPS}
        touch = [ps.contact(ps.load_pictures(folders[j] / f"count-{k}", tries[j]), empty).tolist() for j in range(TRIES)]
        pick = {"first": [0] * len(sd)}
        for st in B_STEPS:
            pick[st] = [next((j for j in range(TRIES) if early[st][j][i] == (k, k)), 0) for i in range(len(sd))]
        per = {"seeds": len(sd), "any_try_counts_right": sum(any(final[j][i] == (k, k) for j in range(TRIES)) for i in range(len(sd)))}
        for name, p in pick.items():
            tag = name if name == "first" else f"pick_step{name}"
            per[tag] = {"counts_right": sum(final[p[i]][i] == (k, k) for i in range(len(sd))),
                        "contact": sum(touch[p[i]][i] for i in range(len(sd))),
                        "counts_right_and_contact": sum(final[p[i]][i] == (k, k) and touch[p[i]][i] for i in range(len(sd))),
                        "chosen_try_histogram": {str(j): p.count(j) for j in range(TRIES)}}
        for st in B_STEPS:
            per[f"pick_step{st}"]["seeds_with_a_match"] = sum(any(early[st][j][i] == (k, k) for j in range(TRIES)) for i in range(len(sd)))
            per[f"pick_step{st}"]["step_count_equals_final_share"] = round(
                sum(early[st][j][i] == final[j][i] for j in range(TRIES) for i in range(len(sd))) / (TRIES * len(sd)), 4)
        per["same_picture"] = {"first_and_step22": sum(pick[22][i] == 0 for i in range(len(sd))),
                               "first_and_step14": sum(pick[14][i] == 0 for i in range(len(sd))),
                               "step22_and_step14": sum(pick[22][i] == pick[14][i] for i in range(len(sd)))}
        res[f"count-{k}"] = per
        picks_all[f"count-{k}"] = [{"seed": sd[i], "first": 0, "pick_step22": pick[22][i], "pick_step14": pick[14][i],
                                    "final_counts": {"first": list(final[0][i]), "pick_step22": list(final[pick[22][i]][i]),
                                                     "pick_step14": list(final[pick[14][i]][i])}} for i in range(len(sd))]
        for name, p in pick.items():
            for i, s in enumerate(sd):
                j = p[i]
                items.append({"row": B_ROWS[name], "seed": s + j * TRY_OFFSET, "count": k, "side": "touching",
                              "path": str(folders[j] / f"count-{k}" / f"{s + j * TRY_OFFSET:06d}.png")})
        print(k, json.dumps(per), flush=True)
    pooled = {"seeds": sum(v["seeds"] for v in res.values()),
              "any_try_counts_right": sum(v["any_try_counts_right"] for v in res.values())}
    for tag in ("first", "pick_step22", "pick_step14"):
        pooled[tag] = {x: sum(v[tag][x] for v in res.values()) for x in ("counts_right", "contact", "counts_right_and_contact")}
    (out / "read.json").write_text(json.dumps({
        "seeds": "the first 64 touching check seeds per count of paper1-first-lone-red/split.json (30000 to 30127); try j from s + j * 1,000,000",
        "pick_rule": "first try whose (red, blue) count in that step's clean-image prediction is (k, k); try 0 when none",
        "counter": "paper1_count_read count_objects and paper1_sample contact, unchanged", "pooled": pooled, "per_count": res}, indent=1) + "\n")
    (out / "picks.json").write_text(json.dumps(picks_all, indent=1) + "\n")
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    (out / "items.json").write_text(json.dumps({"set": "check", "summary": {"items": len(items), "missing_files": len(missing)},
                                                "items": items}, indent=1) + "\n")
    print("pooled", json.dumps(pooled), "items", len(items), "missing", len(missing))
    if missing:
        raise SystemExit(1)


def cmd_d4(args):
    out = ROOT / "d4"
    sd = seeds(3)[:12]
    rows = [[out / f"s-{s}" / "count-3" / f"{x:06d}.png" for s in ("0", "0.5", "1", "1.5")] for x in sd]
    grid(rows, out / "grid.png", ["s 0", "s 0.5", "s 1", "s 1.5"])
    print(json.dumps(json.loads((out / "own-count.json").read_text())["rows"]))


def cmd_wandb(args):
    import wandb
    for probe in args.probes.split(","):
        out = ROOT / probe
        files = {"d1": "read.json", "d2": "read.json", "d3": "read.json", "d4": "own-count.json", "d5": "read.json"}
        read = json.loads((out / files[probe]).read_text())
        run = wandb.init(project="poe-repair-animals-compose", entity="prime_lab", name=f"dial-probe-{probe}",
                         group="dial-probes-2026-11-30", job_type="dial-probe", config={"probe": probe, "folder": str(out)})
        flat = {}

        def walk(prefix, v):
            if isinstance(v, dict):
                for kk, vv in v.items():
                    walk(f"{prefix}/{kk}" if prefix else str(kk), vv)
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                flat[prefix] = v
        walk("", read)
        run.summary.update(flat)
        imgs = sorted(out.glob("grid*.png")) + sorted((out / "sheets").glob("*.png") if (out / "sheets").exists() else [])
        run.log({"grids": [wandb.Image(str(p), caption=p.name) for p in imgs]})
        print(probe, run.url)
        run.finish()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("d1", "d2", "d3", "d3b", "d4"):
        sub.add_parser(n)
    w = sub.add_parser("wandb")
    w.add_argument("--probes", required=True)
    a = ap.parse_args()
    {"d1": cmd_d1, "d2": cmd_d2, "d3": cmd_d3, "d3b": cmd_d3b, "d4": cmd_d4, "wandb": cmd_wandb}[a.cmd](a)


if __name__ == "__main__":
    main()
