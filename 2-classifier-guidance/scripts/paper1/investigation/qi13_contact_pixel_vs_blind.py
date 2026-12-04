#!/usr/bin/env python3
"""QI13 (supervisor page, entry 'P1-cx read'): on the P1-cx blind sheet (paper1-p1cx-blind-626), the pixel contact rule against the
blind contact call, per case, for both sets (P1-ct single try, the joint model's tuned single try). CPU, saved files only, no bar.

  pixel contact   paper1_sample.contact, as qi_measure.counts_contact uses it (tuned joint 524, P1-ct 555 on the 626):
                    foreground: any channel more than MASK_THRESHOLD (0.1, on 0 to 1) from the mean empty scene (pcr.MEAN_EMPTY)
                    red: foreground and R - B > COLOUR_MARGIN (0.1); blue: foreground and B - R > COLOUR_MARGIN (0.1)
                    contact: some blue pixel inside the 3 by 3 max-pool of the red mask (a red pixel within 1 pixel, 8-neighbour)
  blind contact   the list reviewer's call (calls-list-NN.csv, never the overlap's second call): occlusion_correct not empty
                  (exp_f_blind.touching), the call rule paper1_cx_blind.py read uses.

  table   writes table.json (2x2 per set, agreement) and disagreements.csv (each case where the two differ, with diagnostics that
          guide the look and decide nothing: nearest red-to-blue distance in pixels, red and blue pixel counts, foreground pixels that
          are neither red nor blue within 2 pixels of both colours), plus review tiles in --review (the 64x64 picture at 4x, an 8x crop
          around the nearest red-blue pair, and the red/blue mask) for labelling by eye.
  sheet   reads --labels (case id, label, note; written after looking) and writes cases.csv (every disagreeing case with its pixel
          verdict, blind call and label) and one contact sheet PNG per set (up to 24 cases) with the pixel verdict, the reviewer call
          and the label under each. Refuses to overwrite.

  python qi13_contact_pixel_vs_blind.py table --review <scratch dir>
  python qi13_contact_pixel_vs_blind.py sheet --labels <labels.csv>
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import exp_f_blind as eb  # noqa: E402
import paper1_count_read as pcr  # noqa: E402
import paper1_sample as ps  # noqa: E402

ROOT = Path("/datasets/mmolefe/poe_repair_min/paper1")
SHEET = ROOT / "paper1-p1cx-blind-626"
OUT = ROOT / "paper1-qi13-contact-pixel-vs-blind"
SETS = ("joint_tuned_single", "p1ct_single")
ON_RECORD = {"joint_tuned_single": 524, "p1ct_single": 555}   # pixel contact on the 626 (qi_measure / P1-cx docstring)
LABELS = ("touching cleanly", "merged into one blob", "blended colours at the join", "gap of one or two pixels",
          "metal reflection read as contact", "other")
SHEET_MAX = 24


def load():
    key = [e for e in json.loads((SHEET / "key.json").read_text())["key"] if e["row"] in SETS]
    calls = eb.read_list_calls(SHEET / "calls", "main")
    key.sort(key=lambda e: (SETS.index(e["row"]), e["count"], e["seed"]))
    imgs = pcr.load_paths([e["path"] for e in key])
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    return key, calls, imgs, empty


def diagnostics(img, red, blue, fg):
    """Nearest red-to-blue distance (chessboard, pixels; 1 = adjacent), red and blue pixel counts, in-between pixels."""
    if not red.any() or not blue.any():
        return {"nearest": None, "red_px": int(red.sum()), "blue_px": int(blue.sum()), "between_px": 0, "at": None}
    d_red = ndimage.distance_transform_cdt(~red, metric="chessboard")
    d_blue = ndimage.distance_transform_cdt(~blue, metric="chessboard")
    near = int(d_red[blue].min())
    ys, xs = np.nonzero(blue & (d_red == near))
    other = fg & ~red & ~blue & (d_red <= 2) & (d_blue <= 2)
    return {"nearest": near, "red_px": int(red.sum()), "blue_px": int(blue.sum()), "between_px": int(other.sum()),
            "at": (int(ys[0]), int(xs[0]))}


def review_tile(img, red, blue, at, label):
    a = (img * 255).round().astype(np.uint8)
    full = Image.fromarray(a).resize((256, 256), Image.NEAREST)
    cy, cx = at if at else (32, 32)
    y0, x0 = min(max(cy - 8, 0), 48), min(max(cx - 8, 0), 48)
    crop = Image.fromarray(a[y0:y0 + 16, x0:x0 + 16]).resize((256, 256), Image.NEAREST)
    m = np.zeros((64, 64, 3), np.uint8)
    m[red] = (255, 60, 60)
    m[blue] = (60, 120, 255)
    mask = Image.fromarray(m).resize((256, 256), Image.NEAREST)
    d = ImageDraw.Draw(full)
    d.rectangle([x0 * 4, y0 * 4, (x0 + 16) * 4 - 1, (y0 + 16) * 4 - 1], outline=(255, 255, 0))
    tile = Image.new("RGB", (256 * 3 + 8, 256 + 18), (255, 255, 255))
    for i, im in enumerate((full, crop, mask)):
        tile.paste(im, (i * 260, 0))
    ImageDraw.Draw(tile).text((2, 258), label, fill=(0, 0, 0))
    return tile


def cmd_table(args):
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("table.json", "disagreements.csv"):
        if (OUT / name).exists():
            raise SystemExit(f"{OUT / name} exists; refusing to overwrite")
    key, calls, imgs, empty = load()
    pix = ps.contact(imgs, empty).numpy()
    red_m, blue_m = (m.numpy() for m in ps.colour_masks(imgs, empty))
    fg_m = ps.foreground(imgs, empty).numpy()
    review = Path(args.review)
    review.mkdir(parents=True, exist_ok=True)
    table, rows = {}, []
    for s in SETS:
        idx = [i for i, e in enumerate(key) if e["row"] == s]
        t = {"pixel_yes_blind_yes": 0, "pixel_yes_blind_no": 0, "pixel_no_blind_yes": 0, "pixel_no_blind_no": 0}
        for i in idx:
            e = key[i]
            b = eb.touching(calls[e["picture"]])
            p = bool(pix[i])
            t[f"pixel_{'yes' if p else 'no'}_blind_{'yes' if b else 'no'}"] += 1
            if p != b:
                dg = diagnostics(imgs[i].numpy(), red_m[i], blue_m[i], fg_m[i])
                c = calls[e["picture"]]
                cid = f"{s}/c{e['count']}/{e['seed']:06d}"
                rows.append({"case": cid, "set": s, "count": e["count"], "seed": e["seed"], "picture": e["picture"],
                             "pixel_contact": "yes" if p else "no", "blind_contact": "yes" if b else "no",
                             "red_count": c["red_count"], "blue_count": c["blue_count"], "blended_band": c["blended_band"],
                             "occlusion_correct": c["occlusion_correct"], "nearest_red_blue_px": dg["nearest"],
                             "red_px": dg["red_px"], "blue_px": dg["blue_px"], "between_px": dg["between_px"], "path": e["path"]})
                lab = f"{cid} pixel {'yes' if p else 'no'} blind {'yes' if b else 'no'} occ={c['occlusion_correct']} " \
                      f"blend={c['blended_band']} near={dg['nearest']} between={dg['between_px']}"
                review_tile(imgs[i].numpy(), red_m[i], blue_m[i], dg["at"], lab).save(
                    review / f"{s}__c{e['count']}__{e['seed']:06d}.png")
        n = len(idx)
        t.update({"cases": n, "pixel_contact": t["pixel_yes_blind_yes"] + t["pixel_yes_blind_no"],
                  "blind_contact": t["pixel_yes_blind_yes"] + t["pixel_no_blind_yes"],
                  "agree": t["pixel_yes_blind_yes"] + t["pixel_no_blind_no"],
                  "pixel_contact_on_record": ON_RECORD[s]})
        table[s] = t
    out = {"sheet": str(SHEET), "call_rule": "list reviewer's call (calls-list-NN.csv); blind contact = occlusion_correct not empty",
           "pixel_rule": f"paper1_sample.contact: foreground any channel > {ps.MASK_THRESHOLD} from the mean empty scene "
                         f"({pcr.MEAN_EMPTY}); red R - B > {ps.COLOUR_MARGIN}; blue B - R > {ps.COLOUR_MARGIN}; some blue pixel in the "
                         f"3x3 max-pool of the red mask", "sets": table}
    (OUT / "table.json").write_text(json.dumps(out, indent=1) + "\n")
    with open(OUT / "disagreements.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(table, indent=1))


def cmd_sheet(args):
    for name in ["cases.csv"] + [f"contact-sheet-{s}.png" for s in SETS]:
        if (OUT / name).exists():
            raise SystemExit(f"{OUT / name} exists; refusing to overwrite")
    rows = list(csv.DictReader(open(OUT / "disagreements.csv")))
    labels = {r["case"]: r for r in csv.DictReader(open(args.labels))}
    missing = [r["case"] for r in rows if r["case"] not in labels]
    if missing:
        raise SystemExit(f"{len(missing)} cases without a label, first {missing[:3]}")
    bad = [r for r in labels.values() if r["label"] not in LABELS]
    if bad:
        raise SystemExit(f"unknown label {bad[0]['label']!r}")
    for r in rows:
        r["label"], r["note"] = labels[r["case"]]["label"], labels[r["case"]].get("note", "")
    with open(OUT / "cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    counts = {}
    for s in SETS:
        sub = [r for r in rows if r["set"] == s]
        counts[s] = {d: {lab: sum(r["label"] == lab for r in sub if f"pixel_{r['pixel_contact']}_blind_{r['blind_contact']}" == d)
                         for lab in LABELS} for d in ("pixel_no_blind_yes", "pixel_yes_blind_no")}
        # Up to SHEET_MAX: every pixel-yes-blind-no case, then pixel-no-blind-yes cases taken in turn from each label (case
        # order inside a label), so each label shows; laid out grouped by direction and label.
        rev = [r for r in sub if r["pixel_contact"] == "yes"]
        groups = {}
        for r in sorted((r for r in sub if r["pixel_contact"] == "no"), key=lambda r: (int(r["count"]), int(r["seed"]))):
            groups.setdefault(r["label"], []).append(r)
        fwd = []
        while len(rev) + len(fwd) < SHEET_MAX and any(groups.values()):
            for lab in LABELS:
                if groups.get(lab) and len(rev) + len(fwd) < SHEET_MAX:
                    fwd.append(groups[lab].pop(0))
        key = lambda r: (r["pixel_contact"] == "yes", LABELS.index(r["label"]), int(r["count"]), int(r["seed"]))  # noqa: E731
        sub = sorted(fwd + rev, key=key)
        cols, tw, th = 6, 192, 192 + 52
        sheet = Image.new("RGB", (cols * (tw + 8), ((len(sub) + cols - 1) // cols) * (th + 8)), (255, 255, 255))
        d = ImageDraw.Draw(sheet)
        for j, r in enumerate(sub):
            x, y = (j % cols) * (tw + 8), (j // cols) * (th + 8)
            sheet.paste(Image.open(r["path"]).convert("RGB").resize((tw, tw), Image.NEAREST), (x, y))
            d.text((x + 2, y + tw + 2), f"c{r['count']} seed {r['seed']}", fill=(0, 0, 0))
            d.text((x + 2, y + tw + 14), f"pixel {r['pixel_contact']} / reviewer {r['blind_contact']} "
                                         f"(occ {r['occlusion_correct'] or '-'})", fill=(0, 0, 0))
            d.text((x + 2, y + tw + 26), r["label"], fill=(160, 0, 0))
            if r["note"]:
                d.text((x + 2, y + tw + 38), r["note"][:30], fill=(90, 90, 90))
        sheet.save(OUT / f"contact-sheet-{s}.png")
    (OUT / "label-counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    print(json.dumps(counts, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("table").add_argument("--review", required=True)
    sub.add_parser("sheet").add_argument("--labels", required=True)
    args = ap.parse_args(argv)
    {"table": cmd_table, "sheet": cmd_sheet}[args.stage](args)


if __name__ == "__main__":
    main()
