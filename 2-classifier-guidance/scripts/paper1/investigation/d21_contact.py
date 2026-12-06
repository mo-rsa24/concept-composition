#!/usr/bin/env python3
"""Paper 1, D21: how often objects of one colour touch or hide each other in the single-colour renders, against how often a red and a
blue object do in the joint training scenes (artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D21: how
often objects of one colour touch or hide each other in the single-colour renders', design commit 5c51dcfb). CPU only.

The renders.
  Single-colour: the 30,000 renders the experts trained on (loop-6/m10/data/r-full.zip and b-full.zip pack sets r1, r2, r3 and b1,
  b2, b3, the first 5,000 of each; m7_data.sbatch pack-labelled). Sets r1 and b1 hold one object and can show neither contact nor
  occlusion; they enter the all-30,000 shares as "no". Scene files: loop-6/m7/s2/renders/<set>/scenes/<set>_<i>.json; visible masks:
  loop-6/m7/s2/lone-masks/<set>/masks/<set>_<i>.npz (EXP-A-04 step 1; every scene replayed equal to its saved file).
  Seeds (m7_render.sbatch, a04_lone_masks.py): 6,000,000 + 100,000 x len(colour name) + 10,000 x k + i.
  Joint: the 6,546 training scenes of the method's correction (paper1-pack-joint4-touching/s1, all 7,274 minus the 728 validation
  names in paper1-methodA-joint4-w192-u48k-centre/train.json, the split paper1_rollout_train.py and paper1_d11_layout.py train on).
  Each pack name maps to its render set and index as paper1_centre_maps.SOURCES maps it. Seeds: base + index, the bases from the
  render logs (paper1/logs/paper1-first-render-joint.log 8,000,000; p1-joint2-p*.log 8,100,000; p1-joint3-p*.log 8,200,000;
  p1-joint4-p*.log 8,300,000).

The definitions, fixed here before any number is read.
  Object pixel      a 64 by 64 mask pixel the object covers at least half of (paper1_pack.MASK_COVER = 0.5, the joint pack's rule).
  Contact           two objects whose visible masks (object pixels) lie within 1 pixel of each other: paper1_pack.near, a 3 by 3
                    neighbourhood at 64 pixels, the rule that flagged the joint pack's scenes as touching. Read on the saved visible
                    masks. A scene counts once if any qualifying pair is in contact.
  Occlusion         one object hides at least OCCLUSION_MIN (5 percent) of another: for objects a and b, the share of b's full outline
                    (b drawn alone at 320 by 240, nothing in front of it) where a is the visible surface instead (hidden_by[a][b] /
                    full_px[b], from d21_rebuild_masks.py). Full masks exist in no saved file (the renders kept visible masks only), so
                    each scene is rebuilt in Blender from its saved scene file and its seed, and the rebuild is checked against the
                    saved pixel coordinates and saved visible masks; a scene that fails a check is left out of the occlusion count
                    and the number left out is reported. A scene counts once if any qualifying ordered pair qualifies.
  Qualifying pairs  single-colour: any two objects (all one colour); joint: one red and one blue object (the headline), with red-red
                    and blue-blue reported beside it, deciding nothing.
  Shares            by count of renders: the number of renders with the property over the number of renders read.

The decision written in the design (deciding nothing here): same-colour pretraining is designed only if the single-colour contact
share is at least half the joint scenes' red-blue contact share. The reader prints both shares, half the joint one, and which side
each single-colour share falls on, for the all-renders denominator and the 2-or-3-object denominator.

  python d21_contact.py lists --out <run>     the two rebuild lists (lists/lone.jsonl 20,000, lists/joint.jsonl 6,546) and checks
  python d21_contact.py read  --out <run>     d21-table.json, d21-table.md, flags.jsonl (refuses to overwrite d21-table.json)
  python d21_contact.py sheet --out <run>     sheet-contact-12.png: 12 single-colour renders called contact, masks outlined
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from paper1_pack import MASK_COVER, near  # noqa: E402  the joint pack's object-pixel rule and its contact test
from paper1_centre_maps import SOURCES, PACK  # noqa: E402  pack name -> render set and index

OCCLUSION_MIN = 0.05
D = Path("/datasets/mmolefe/poe_repair_min")
LONE_RENDERS = D / "loop-6/m7/s2/renders"
LONE_MASKS = D / "loop-6/m7/s2/lone-masks"
LONE_SETS = {"red": ["r1", "r2", "r3"], "blue": ["b1", "b2", "b3"]}
PER_SET = 5000
START_RUN = D / "paper1/paper1-methodA-joint4-w192-u48k-centre/train.json"
JOINT_SEED_BASE = {"paper1-render-joint4": 8300000, "paper1-render-joint3": 8200000, "paper1-first-render-joint": 8000000,
                   "paper1-render-joint2": 8100000}
JOINT_TRAIN = 6546


def lone_seed(group, index):
    colour = {"r": "red", "b": "blue"}[group[0]]
    return 6000000 + 100000 * len(colour) + 10000 * int(group[1:]) + index


def joint_items():
    held = set(json.loads(START_RUN.read_text())["settings"]["validation_names"])
    items = []
    for k in (1, 2, 3):
        for f in sorted((PACK / f"count-{k}").glob("*.png")):
            name = f"count-{k}/{f.name}"
            if name in held:
                continue
            num = int(f.stem)
            off, renders, _ = next(s for s in SOURCES if num >= s[0])
            idx = num - off
            rset = renders.parent.parent.name
            items.append({"group": "joint", "stem": f"{rset}__joint_{idx:06d}", "pack_name": name, "count": k,
                          "scene": str(renders / "scenes" / f"joint_{idx:06d}.json"),
                          "masks": str(renders / "masks" / f"joint_{idx:06d}.npz"),
                          "image": str(renders / "images" / f"joint_{idx:06d}.png"), "seed": JOINT_SEED_BASE[rset] + idx})
    return items, len(held)


def lone_items(group):
    return [{"group": group, "stem": f"{group}_{i:06d}", "scene": str(LONE_RENDERS / group / "scenes" / f"{group}_{i:06d}.json"),
             "masks": str(LONE_MASKS / group / "masks" / f"{group}_{i:06d}.npz"),
             "image": str(LONE_RENDERS / group / "images" / f"{group}_{i:06d}.png"), "seed": lone_seed(group, i)}
            for i in range(PER_SET)]


def cmd_lists(out):
    (out / "lists").mkdir(parents=True, exist_ok=True)
    report = {}
    lone = []
    for colour, sets in LONE_SETS.items():
        for group in sets:
            items = lone_items(group)
            counts = {}
            for it in items:
                n = len(json.loads(Path(it["scene"]).read_text())["objects"])
                cols = set(o["color"] for o in json.loads(Path(it["scene"]).read_text())["objects"])
                if n != int(group[1:]) or cols != {colour} or not Path(it["masks"]).exists():
                    raise SystemExit(f"{it['stem']}: {n} objects, colours {cols}, masks present {Path(it['masks']).exists()}")
                counts[n] = counts.get(n, 0) + 1
            checks = [json.loads(line) for p in sorted((LONE_MASKS / group).glob("check-*.jsonl")) for line in p.read_text().splitlines()]
            same = {c["stem"] for c in checks if c["same_scene"]}
            report[group] = {"renders": len(items), "objects": counts,
                             "a04_replayed_equal": sum(1 for it in items if it["stem"] in same)}
            if int(group[1:]) >= 2:
                lone += items
    joint, held = joint_items()
    for it in joint:
        cols = [o["color"] for o in json.loads(Path(it["scene"]).read_text())["objects"]]
        if cols.count("red") != it["count"] or cols.count("blue") != it["count"]:
            raise SystemExit(f"{it['stem']}: {cols} for count {it['count']}")
    if len(joint) != JOINT_TRAIN:
        raise SystemExit(f"{len(joint)} joint training scenes, expected {JOINT_TRAIN} (held out {held})")
    report["joint"] = {"scenes": len(joint), "held_out": held,
                       "per_count": {k: sum(1 for it in joint if it["count"] == k) for k in (1, 2, 3)},
                       "per_render_set": {r: sum(1 for it in joint if it["stem"].startswith(r + "__")) for r in JOINT_SEED_BASE}}
    for name, items in (("lone", lone), ("joint", joint)):
        with open(out / "lists" / f"{name}.jsonl", "w") as f:
            for it in items:
                f.write(json.dumps(it) + "\n")
    (out / "lists" / "lists-report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report))
    return 0


def object_pixels(npz_path, key="masks"):
    return np.load(npz_path)[key].astype(np.float32) / 255.0 >= MASK_COVER


def scene_flags(item, row, kinds):
    """For one scene: contact and occlusion per pair kind. kinds maps a kind name to a test on (colour a, colour b)."""
    vis = object_pixels(item["masks"])
    cols = [o["color"] for o in json.loads(Path(item["scene"]).read_text())["objects"]]
    n = len(cols)
    rebuilt_ok = row is not None and row["pixel_check"] and row["mask_diff_entries"] == 0 and row["levels"] == n
    out = {"stem": item["stem"], "group": item["group"], "objects": n, "rebuilt_ok": bool(rebuilt_ok)}
    hidden = None
    if row is not None and row["full_px"] and min(row["full_px"]) > 0:
        hidden = [[row["hidden_by"][a][b] / row["full_px"][b] for b in range(n)] for a in range(n)]
    for kind, test in kinds.items():
        pairs = [(a, b) for a in range(n) for b in range(n) if a != b and test(cols[a], cols[b])]
        contact = [(a, b) for a, b in pairs if a < b and near(vis[a], vis[b])]
        occl = [(a, b, round(hidden[a][b], 4)) for a, b in pairs if hidden is not None and hidden[a][b] >= OCCLUSION_MIN]
        out[kind] = {"contact": bool(contact), "contact_pairs": contact,
                     "occlusion": bool(occl) if rebuilt_ok else None, "occlusion_pairs": occl,
                     "max_hidden": (round(max(hidden[a][b] for a, b in pairs), 4) if hidden is not None and pairs else None)}
    return out


def load_rows(out, group):
    rows = {}
    for p in sorted((out / "rebuild" / group).glob("rows-*.jsonl")):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            rows[r["stem"]] = r
    return rows


def share(num, den):
    return {"count": num, "of": den, "share": round(num / den, 4) if den else None}


def cmd_read(out):
    if (out / "d21-table.json").exists():
        raise SystemExit(f"{out / 'd21-table.json'} exists; the read is not overwritten")
    any_pair = {"same_colour": lambda a, b: True}
    joint_kinds = {"red_blue": lambda a, b: a != b, "red_red": lambda a, b: a == b == "red",
                   "blue_blue": lambda a, b: a == b == "blue"}
    flags = []
    table = {"definitions": {"object_pixel": f"64 by 64 mask pixel covered >= {MASK_COVER}",
                             "contact": "paper1_pack.near on two objects' visible object-pixel masks (3 by 3 neighbourhood at 64 px)",
                             "occlusion": f"hidden_by[a][b] / full_px[b] >= {OCCLUSION_MIN} at 320 by 240, b's full outline drawn alone",
                             "occlusion_needs": "rebuild matched: pixel_coords equal, rebuilt visible masks equal the saved ones, one "
                                                "flat colour per object"}}
    lone = {}
    for colour, sets in LONE_SETS.items():
        c = {"renders_all": 0, "renders_2_3": 0, "contact": 0, "occlusion": 0, "occlusion_read": 0, "contact_and_occlusion": 0,
             "per_objects": {}}
        for group in sets:
            rows = load_rows(out, group) if int(group[1:]) >= 2 else {}
            for it in lone_items(group):
                c["renders_all"] += 1
                if int(group[1:]) < 2:
                    continue
                c["renders_2_3"] += 1
                f = scene_flags(it, rows.get(it["stem"]), any_pair)
                flags.append(f)
                s = f["same_colour"]
                po = c["per_objects"].setdefault(str(f["objects"]), {"renders": 0, "contact": 0, "occlusion": 0, "occlusion_read": 0})
                po["renders"] += 1
                c["contact"] += s["contact"]
                po["contact"] += s["contact"]
                if s["occlusion"] is not None:
                    c["occlusion_read"] += 1
                    po["occlusion_read"] += 1
                    c["occlusion"] += s["occlusion"]
                    po["occlusion"] += s["occlusion"]
                    c["contact_and_occlusion"] += s["contact"] and s["occlusion"]
        lone[colour] = {"contact_all": share(c["contact"], c["renders_all"]), "contact_2_3": share(c["contact"], c["renders_2_3"]),
                        "occlusion_all": share(c["occlusion"], c["renders_all"] - (c["renders_2_3"] - c["occlusion_read"])),
                        "occlusion_2_3": share(c["occlusion"], c["occlusion_read"]),
                        "left_out_of_occlusion": c["renders_2_3"] - c["occlusion_read"],
                        "contact_scenes_also_occlusion": share(c["contact_and_occlusion"], c["contact"]),
                        "per_objects": c["per_objects"]}
    both = {k: sum(lone[c][k]["count"] for c in lone) for k in ("contact_all", "occlusion_all")}
    dens = {"all": sum(lone[c]["contact_all"]["of"] for c in lone), "2_3": sum(lone[c]["contact_2_3"]["of"] for c in lone)}
    lone["both_colours"] = {"contact_all": share(both["contact_all"], dens["all"]), "contact_2_3": share(both["contact_all"], dens["2_3"])}
    rows = load_rows(out, "joint")
    items, _ = joint_items()
    j = {k: {"contact": 0, "occlusion": 0} for k in joint_kinds}
    read_ok, per_count = 0, {}
    for it in items:
        f = scene_flags(it, rows.get(it["stem"]), joint_kinds)
        flags.append(f)
        read_ok += f["rebuilt_ok"]
        pc = per_count.setdefault(str(it["count"]), {"scenes": 0, "red_blue_contact": 0, "red_blue_occlusion": 0})
        pc["scenes"] += 1
        pc["red_blue_contact"] += f["red_blue"]["contact"]
        pc["red_blue_occlusion"] += bool(f["red_blue"]["occlusion"])
        for k in joint_kinds:
            j[k]["contact"] += f[k]["contact"]
            j[k]["occlusion"] += bool(f[k]["occlusion"])
    joint = {"scenes": len(items), "occlusion_read": read_ok, "left_out_of_occlusion": len(items) - read_ok,
             "per_count": per_count}
    for k in joint_kinds:
        joint[k] = {"contact": share(j[k]["contact"], len(items)), "occlusion": share(j[k]["occlusion"], read_ok)}
    half = joint["red_blue"]["contact"]["share"] / 2
    decision = {"rule": "same-colour pretraining is designed only if the single-colour contact share is at least half the joint "
                        "scenes' red-blue contact share", "half_joint_red_blue_contact": round(half, 4), "sides": {}}
    for c in ("red", "blue", "both_colours"):
        for den in ("contact_all", "contact_2_3"):
            v = lone[c][den]["share"]
            decision["sides"][f"{c}:{den}"] = {"share": v, "at_least_half": bool(v >= half)}
    table.update({"single_colour": lone, "joint": joint, "decision_line": decision,
                  "rebuild_checks": {g: rebuild_summary(load_rows(out, g)) for g in ("r2", "r3", "b2", "b3", "joint")}})
    with open(out / "flags.jsonl", "w") as f:
        for fl in flags:
            f.write(json.dumps(fl) + "\n")
    (out / "d21-table.json").write_text(json.dumps(table, indent=1) + "\n")
    (out / "d21-table.md").write_text(markdown(table))
    print(markdown(table))
    return 0


def rebuild_summary(rows):
    rs = list(rows.values())
    return {"rows": len(rs), "pixel_check_failed": sum(not r["pixel_check"] for r in rs),
            "mask_entries_differ": sum(r["mask_diff_entries"] != 0 for r in rs),
            "largest_mask_difference": max((r["mask_max_diff"] for r in rs), default=None),
            "levels_wrong": sum(r["levels"] != len(r["colours"]) for r in rs)}


def fmt(s):
    return f"{s['count']:,} / {s['of']:,} = {s['share']:.4f}" if s["share"] is not None else "n/a"


def markdown(t):
    L = ["| Set | Renders | Contact (all renders) | Contact (2 or 3 objects) | Occlusion >= 5% (all renders) | "
         "Occlusion >= 5% (2 or 3 objects) |", "|---|---|---|---|---|---|"]
    for c in ("red", "blue"):
        s = t["single_colour"][c]
        L.append(f"| single-colour {c} | {s['contact_all']['of']:,} | {fmt(s['contact_all'])} | {fmt(s['contact_2_3'])} | "
                 f"{fmt(s['occlusion_all'])} | {fmt(s['occlusion_2_3'])} |")
    b = t["single_colour"]["both_colours"]
    L.append(f"| single-colour, both | {b['contact_all']['of']:,} | {fmt(b['contact_all'])} | {fmt(b['contact_2_3'])} | | |")
    j = t["joint"]
    for k in ("red_blue", "red_red", "blue_blue"):
        L.append(f"| joint training, {k.replace('_', '-')} pairs | {j['scenes']:,} | {fmt(j[k]['contact'])} | | "
                 f"{fmt(j[k]['occlusion'])} | |")
    d = t["decision_line"]
    L += ["", f"Half the joint red-blue contact share: {d['half_joint_red_blue_contact']:.4f}", ""]
    for key, v in d["sides"].items():
        L.append(f"- {key}: {v['share']:.4f}, {'at least half' if v['at_least_half'] else 'below half'}")
    L += ["", "Rebuild checks: " + json.dumps(t["rebuild_checks"]), ""]
    return "\n".join(L) + "\n"


OUTLINE = [(255, 230, 0), (0, 230, 255), (255, 0, 200)]


def up(mask):
    """A 64 by 64 mask to the render's 320 by 240 frame (nearest)."""
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((320, 240), Image.NEAREST)) > 0


def edge(m):
    inner = m.copy()
    inner[1:, :] &= m[:-1, :]
    inner[:-1, :] &= m[1:, :]
    inner[:, 1:] &= m[:, :-1]
    inner[:, :-1] &= m[:, 1:]
    return m & ~inner


def cmd_sheet(out):
    path = out / "sheet-contact-12.png"
    if path.exists():
        raise SystemExit(f"{path} exists; not overwritten")
    flags = [json.loads(line) for line in (out / "flags.jsonl").read_text().splitlines()]
    rng = np.random.RandomState(21)
    chosen = []
    for prefix in ("r", "b"):
        pool = sorted(f["stem"] for f in flags if f["group"][0] == prefix and f["group"] != "joint" and f["same_colour"]["contact"])
        chosen += sorted(rng.choice(pool, size=min(6, len(pool)), replace=False).tolist())
    by_stem = {f["stem"]: f for f in flags}
    tiles = []
    for stem in chosen:
        group = stem.split("_")[0]
        img = np.asarray(Image.open(LONE_RENDERS / group / "images" / f"{stem}.png").convert("RGB")).copy()
        vis = object_pixels(LONE_MASKS / group / "masks" / f"{stem}.npz")
        full = object_pixels(out / "rebuild" / group / "masks" / f"{stem}.npz", "full")
        for i in range(len(vis)):
            img[edge(up(vis[i]))] = OUTLINE[i % 3]
            dotted = edge(up(full[i]))
            yy, xx = np.nonzero(dotted)
            keep = (yy + xx) % 4 < 2
            img[yy[keep], xx[keep]] = (255, 255, 255)
        f = by_stem[stem]["same_colour"]
        tile = Image.new("RGB", (320, 240 + 34), (20, 20, 20))
        tile.paste(Image.fromarray(img), (0, 0))
        d = ImageDraw.Draw(tile)
        pairs = ", ".join(f"{a}-{b}" for a, b in f["contact_pairs"])
        d.text((4, 242), f"{stem}  contact pairs {pairs}", fill=(235, 235, 235))
        mh = f["max_hidden"]
        d.text((4, 257), f"most hidden {100 * mh:.1f}%  occlusion>=5%: {f['occlusion']}", fill=(235, 235, 235))
        tiles.append(tile)
    sheet = Image.new("RGB", (4 * 320 + 3 * 6, 3 * 274 + 2 * 6 + 30), (255, 255, 255))
    ImageDraw.Draw(sheet).text((6, 8), "D21: 12 single-colour renders called contact (6 red, 6 blue, chosen by RandomState(21)). "
                               "Solid: each object's visible mask at 64 px (object pixel = covered >= 0.5), one colour per object. "
                               "White dotted: its full outline drawn alone.", fill=(0, 0, 0))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % 4) * 326, 30 + (i // 4) * 280))
    sheet.save(path)
    (out / "sheet-contact-12.json").write_text(json.dumps({"stems": chosen, "rule": "RandomState(21).choice of 6 per colour among "
                                                           "contact renders, sorted"}, indent=1) + "\n")
    print(json.dumps({"sheet": str(path), "stems": chosen}))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("command", choices=["lists", "read", "sheet"])
    ap.add_argument("--out", default=str(D / "paper1/paper1-d21-contact"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    return {"lists": cmd_lists, "read": cmd_read, "sheet": cmd_sheet}[a.command](out)


if __name__ == "__main__":
    sys.exit(main())
