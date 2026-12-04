#!/usr/bin/env python3
"""Paper 1, P1-da: P1-ct's single try against the default joint model's best of 5 with the learned-counter pick, at about equal
network calls, blind on the 626 evaluation touching cases (supervisor page, entry 'the owner asked whether we can beat P1-ct',
2026-12-04 14:05 UTC; registered before any sheet existed; no sampling, both sets already drawn). The sheet is built as P1-cy's
(paper1_cy_blind.py): the strict contact rule word for word, 8x nearest-neighbour enlargement, the same 60 renderer-known contact
controls. Counts are called as well, with the counting rules of P1-cx's brief word for word.

The two sets:
  P1-ct single try        paper1-p1cu-626/rows (paper1_cx_blind.CT), 356.7 network calls per picture on record
  joint best of 5         paper1-p1bv-joint-learned-pick/best-of-5: EXP-F-04's five saved tries of the default joint model with
                          repair (paper1-exp-f04-matched-compute/try-0 to try-4, try j's case seed s + 1,000,000 j), picked by P1-bv's
                          rule: the first try whose learned-counter (red, blue) count on the finished picture is (k, k), try 0 when
                          none (paper1_improved_sampler.py pick-saved, summary.json, picks.json).
  items checks, each a stop: picks.json holds 626 cases with the learned-finished counter; summary.json says max_tries 5 and 626
  cases; the best-of-5 file names match P1-ct's per count; each picked try agrees with the rule applied to picks.json's learned
  counts; each best-of-5 picture is byte-identical to the try it names.
  network calls per picture, from what the runs logged: P1-ct as paper1_cx_blind.compute() (expert + correction calls per picture
  from rows-c1..c3/summary.json, weighted by cases). The joint best of 5 from each try's repairs.jsonl 'evaluations' (1 network call
  per joint evaluation, the repair's previews and re-evaluation included, EXP-F-04's unit): as run, all five tries drawn, the mean
  over cases of the five tries' sum (the registered figure; EXP-F-04's compute.json best_of_n 5 as_run is the cross-check); and,
  beside it, deciding nothing, the tries up to and including the picked one when a match exists, all five when none.

The calibration control (renderer_control): paper1_cy_blind.controls(), the same 60 EXP-F-08 renders P1-cy used (CONTROL_SEED 1293
there, 30 touching, 30 apart, k red and k blue for k = 1, 2, 3); items checks they are P1-cy's 60 by path. Their counts are known
too (k red and k blue, every object at least 8 visible pixels), so count accuracy on them is reported beside contact accuracy.

Sheet (fresh, nothing reused from an earlier sheet):
  pictures   64 by 64 enlarged 8 times by nearest neighbour to 512 by 512, saved from pixels (no text chunk travels) under a fresh
             letter-only name (paper1_sheets.neutral_names with SHUFFLE_SEED 1300; which item gets which name by
             random.Random(SHUFFLE_SEED + 1)); names are checked against every earlier sheet's key.json and must not repeat one.
             sheet/ holds the PNGs and nothing else; key.json, items.json, lists.json and sets.json sit outside it.
  lists      N_LISTS = 14 lists of 93 or 94: the 60 controls, shuffled by random.Random(LIST_SEED), dealt in turn to lists 1 to 14,
             then the 1,252 set pictures, shuffled by the same generator, dealt on from where the controls stopped; each list in
             name order. Every picture is on exactly one list.
  overlap    o1 and o2, 132 pictures in all: random.Random(OVERLAP_SEED) samples 126 of the 1,252 set pictures and 6 of the 60
             controls; each overlap list takes half of each, in name order.
  brief      calls/reviewer-brief.md (BRIEF below): P1-cy's brief with P1-cx's red_count and blue_count rules word for word; CSV
             header picture,red_count,blue_count,touching,blended.
  leaks      every file name, file text and PNG text chunk under sheet/ and calls/ searched for row names, source paths and file
             names (the best-of-5 copy and the try it came from), seeds as 6-digit stems and as numbers (case seeds and try seeds),
             and the source folder names; check.json holds hit counts per folder; any hit exits 1. calls/ must hold no CSV.
  Seeds SHUFFLE_SEED 1300 (and 1301), OVERLAP_SEED 1302, LIST_SEED 1304: none used by an earlier sheet (P1-cy used 1290 to 1294).
  1303 is reserved for symmetry with P1-cy and draws nothing: the controls are P1-cy's draw.

read (choices fixed here before any call exists):
  call       each picture's call is its own list's reviewer's (calls-list-NN.csv); the overlap calls (calls-list-oN.csv) are used only
             for agreement and for those lists' control accuracy. A missing file, pictures that differ from the list, a touching or
             blended value outside yes/no, or a count that is not a whole number stops the read (exit 1) naming the file.
  contact    touching == yes; blended reported beside it, and blended yes with touching no (read as written, not corrected).
  counts     right when red_count == k and blue_count == k; misses split as P1-cx's reader does (paper1_cx_blind.kind): too many
             (red + blue > 2k), too few (< 2k), wrong split (= 2k, not (k, k)).
  claim      contact higher for P1-ct than for the joint best of 5, one-sided exact McNemar (exp_f_common.mcnemar, P1-ct as a, the
             joint best of 5 as b), p_a_better below MAX_P (0.05). The only claim with a bar; it decides P1-da's contact question.
  counts     counts right per set and the exact McNemar both ways (p that P1-ct is better, p that the joint best of 5 is better),
             reported, judged separately from contact, with no bar.
  compute    network calls per picture for each side (items.json's summary, from the run logs).
  control    accuracy of the touching call against the renderer truth: overall with an exact binomial interval, on touching truth
             and apart truth separately, and per list (14 main lists and o1, o2); a list below CONTROL_FLAG (0.85) is flagged;
             flags are reported and change nothing. Counts right on the controls ((k, k) by the renderer) reported the same way,
             deciding nothing.
  overlap    agreement between the two reviewers of each overlap picture: same touching, same blended, same counts right, same
             (red, blue) pair, per row.
  pixel      for reference, deciding nothing: paper1_sample.contact on each set's 626 pictures (on record: P1-ct 555, the joint
             best of 5 501 from P1-bv) and its 2 by 2 against this read's call; on the controls, the pixel rule against the truth.
  on record  the learned counter's counts (P1-ct 494, joint best of 5 617), P1-ct's blind counts on P1-cx's sheet (499) and blind
             contact on P1-cy's sheet (557); the prediction (contact holds; counts favour the joint model).
  Writes blind-read.json; refuses to overwrite.

  bash launch_p1da_blind.sh             (items, build, lists)
  python paper1_da_blind.py read --run paper1-p1da-blind-626
"""
import argparse
import csv
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "investigation"))
import paper1_cx_blind as cx  # noqa: E402
import paper1_cy_blind as cy  # noqa: E402
import paper1_sheets as sh  # noqa: E402

ROOT = sh.PAPER1_ROOT
P1BV = ROOT / "paper1-p1bv-joint-learned-pick"
JB = P1BV / "best-of-5"
F04 = ROOT / "paper1-exp-f04-matched-compute"
P1CY = ROOT / "paper1-p1cy-blind-626"
TRY_OFFSET = 1_000_000          # try j of case seed s is saved as s + 1,000,000 j (EXP-F-04, P1-bv)
N_TRIES = 5
CT_SET, JB_SET, CTL = cx.CT_SET, "joint_best5_learned", cy.CTL
COUNTS = cx.COUNTS
SCALE = 8                       # 64 x 64 shown at 512 x 512, nearest neighbour
SHUFFLE_SEED, OVERLAP_SEED, LIST_SEED = 1300, 1302, 1304
N_LISTS = 14                    # 1,312 pictures, 93 or 94 per list
OVERLAP_PERCENT = 10
YESNO = ("touching", "blended")
NUMBERS = ("red_count", "blue_count")
FIELDS = NUMBERS + YESNO
MAX_P = 0.05                    # the one claim: contact higher for P1-ct with one-sided exact McNemar p below 0.05
CONTROL_FLAG = 0.85             # a list whose control contact accuracy is below this is flagged
PIXEL_ON_RECORD = {CT_SET: 555, JB_SET: 501}
LEARNED_ON_RECORD = {CT_SET: {"counts_right": 494, "contact_pixel": 555}, JB_SET: {"counts_right": 617, "contact_pixel": 501}}
BLIND_ON_RECORD = {"p1ct_counts_right_p1cx_sheet": 499, "p1ct_contact_p1cy_sheet": 557}
NETWORK_CALLS_ON_RECORD = {CT_SET: 356.7, JB_SET: 332.665}
PREDICTION = "contact holds for P1-ct; counts favour the joint model (learned: 617 against 494)"
SOURCE_NAMES = ("paper1-p1cu-626", "paper1-p1bv-joint-learned-pick", "best-of-5", "paper1-exp-f04-matched-compute",
                "paper1-exp-f08-evaluator", cy.F08_SET, "renders-64", "p1ct", "p1cu", "p1bv", "exp-f04", "exp_f04", "exp-f08",
                "exp_f08", "joint", "best5", "learned", "rival", "control")

BRIEF = """You are a blind reviewer counting objects and deciding whether objects touch in small rendered pictures. Each picture is a 64 by 64 render of simple 3D objects (cubes, spheres, cylinders) on a grey floor, enlarged 8 times to 512 by 512 so that every original pixel is an 8 by 8 square and single pixels are visible. Some objects are red, some blue.

Your list of pictures (one file name per line): {folder}/calls/<LIST>.txt
The pictures are in: {folder}/sheet/<name>
Open each picture with the Read tool and look at it carefully. Open ONLY your list and those pictures: do not open, list or search anything else under {root}/ (never key.json, items.json, lists.json, sets.json, other lists or other reviewers' calls), and do not use any code to measure or count the pictures. Your calls must come from looking.

The rule for touching, fixed before any picture was shown:
A red object and a blue object touch if their shapes meet with no floor-coloured (grey) pixel between them anywhere along the place they meet. A dark seam or shadow line between them still counts as touching. Any visible grey floor gap, even one pixel wide, means not touching. Purple or blended pixels where they meet are recorded separately and count as touching.

For each picture record:
- red_count: how many separate red objects you see. A red object partly hidden behind another object counts as one. A red and a blue object that touch count as one each. A tiny red speck or a faint smear that is not an object does not count. A blob that looks like two objects merged counts as what it most looks like; if you cannot tell, count what you see as separate solid shapes.
- blue_count: the same for blue objects.
- touching: yes if at least one red object touches at least one blue object by the rule above, else no.
- blended: yes if purple or blended pixels show where a red and a blue object meet, else no. A picture with blended yes is touching yes.

Write your calls with the Write tool, in one go at the end, to {folder}/calls/calls-<LIST>.csv with exactly this header and one row per picture in list order, each count a whole number and each touching and blended value yes or no:
picture,red_count,blue_count,touching,blended
If the write is refused, do not try another route; say so in your final message.

Final message: the number of pictures called, whether the file was written, and any genuinely ambiguous pictures with a one-line reason each.
"""

resolve = cy.resolve


# ---------------------------------------------------------------------------------------------------------------------------------------
# items


def joint_tries(picks):
    """The joint best of 5: check P1-bv's pick and files, and count network calls from EXP-F-04's try logs."""
    summary = json.loads((P1BV / "summary.json").read_text())
    if summary.get("max_tries") != N_TRIES or summary.get("cases") != 626 or summary.get("try_offset") != TRY_OFFSET:
        raise SystemExit(f"P1-bv summary.json: max_tries {summary.get('max_tries')}, cases {summary.get('cases')}, "
                         f"try_offset {summary.get('try_offset')}; expected 5, 626, {TRY_OFFSET}")
    if summary.get("tries_dir") != str(F04 / "try-{j}"):
        raise SystemExit(f"P1-bv tries_dir {summary.get('tries_dir')} is not {F04 / 'try-{j}'}")
    if len(picks) != 626 or any(p["counter"] != "learned-finished" for p in picks):
        raise SystemExit(f"P1-bv picks.json: {len(picks)} cases, counters {sorted({p['counter'] for p in picks})}")
    evals = {}
    for j in range(N_TRIES):
        for line in open(F04 / f"try-{j}" / "repairs.jsonl"):
            r = json.loads(line)
            if r["seed"] != r["case_seed"] + TRY_OFFSET * j or r["try"] != j:
                raise SystemExit(f"try-{j} repairs.jsonl: seed {r['seed']} is not case seed {r['case_seed']} + {TRY_OFFSET} x {j}")
            evals.setdefault((r["count"], r["case_seed"]), {})[j] = r["evaluations"]
    out, as_run, to_pick, wrong_rule, not_identical = {}, [], [], [], []
    for p in picks:
        k, s = p["count"], p["seed"]
        ev = evals.get((k, s), {})
        if sorted(ev) != list(range(N_TRIES)):
            raise SystemExit(f"count {k} seed {s}: tries logged {sorted(ev)}")
        chosen = p["try_by_n"][str(N_TRIES)]
        first = next((j for j in range(N_TRIES) if tuple(p["learned"][j]) == (k, k)), None)
        if chosen != (first if first is not None else 0):
            wrong_rule.append((k, s))
        best, src = JB / f"count-{k}" / f"{s:06d}.png", F04 / f"try-{chosen}" / f"count-{k}" / f"{s + TRY_OFFSET * chosen:06d}.png"
        if best.read_bytes() != src.read_bytes():
            not_identical.append((k, s))
        as_run.append(sum(ev[j] for j in range(N_TRIES)))
        to_pick.append(sum(ev[j] for j in range(first + 1 if first is not None else N_TRIES)))
        out[(k, s)] = {"try": chosen, "try_seed": s + TRY_OFFSET * chosen, "try_path": str(src), "matched": first is not None}
    if wrong_rule or not_identical:
        raise SystemExit(f"P1-bv pick: {len(wrong_rule)} picks disagree with the rule (first {wrong_rule[:3]}), "
                         f"{len(not_identical)} pictures differ from their try (first {not_identical[:3]})")
    f04 = json.loads((F04 / "compute.json").read_text())["best_of_n"][str(N_TRIES)]["as_run"]["network_calls"]
    compute = {"cases": len(picks), "network_calls_per_picture": round(float(np.mean(as_run)), 3),
               "evaluations_per_picture": round(float(np.mean(as_run)), 3),
               "network_calls_per_picture_stop_at_learned_match_deciding_nothing": round(float(np.mean(to_pick)), 3),
               "f04_compute_json_as_run_cross_check": f04,
               "pick_try_histogram": {str(j): sum(v["try"] == j for v in out.values()) for j in range(N_TRIES)},
               "cases_with_a_learned_match": sum(v["matched"] for v in out.values()),
               "source": [str(F04 / f"try-{j}" / "repairs.jsonl") for j in range(N_TRIES)],
               "rule": "sum of the five tries' logged 'evaluations' per case (1 network call per joint evaluation, the repair's "
                       "3 previews and its re-evaluation included), mean over the 626 cases; all five tries are drawn before the "
                       "learned pick on the finished pictures"}
    return out, compute


def cmd_items(args):
    folder = resolve(args.run)
    if (folder / "items.json").exists():
        raise SystemExit(f"{folder / 'items.json'} exists; refusing to overwrite")
    cs = cx.cases()
    for k in COUNTS:
        ct_names = sorted(p.name for p in (cx.CT / f"count-{k}").glob("*.png"))
        jb_names = sorted(p.name for p in (JB / f"count-{k}").glob("*.png"))
        want = sorted(f"{s:06d}.png" for kk, s in cs if kk == k)
        if ct_names != want or jb_names != want:
            raise SystemExit(f"count {k}: P1-ct {len(ct_names)}, joint best of 5 {len(jb_names)}, split {len(want)}; names differ")
    picks = json.loads((P1BV / "picks.json").read_text())
    tries, jb_compute = joint_tries(picks)
    if sorted(tries) != sorted(cs):
        raise SystemExit("P1-bv picks.json does not cover the 626 cases")
    folder.mkdir(parents=True, exist_ok=True)
    items, identical = [], 0
    for k, s in cs:
        ct, jb = cx.CT / f"count-{k}" / f"{s:06d}.png", JB / f"count-{k}" / f"{s:06d}.png"
        identical += int(ct.read_bytes() == jb.read_bytes())
        items.append({"row": CT_SET, "sets": [CT_SET], "seed": s, "count": k, "side": "touching", "path": str(ct)})
        items.append({"row": JB_SET, "sets": [JB_SET], "seed": s, "count": k, "side": "touching", "path": str(jb), **tries[(k, s)]})
    ctl = cy.controls()
    cy_ctl = sorted(it["path"] for it in json.loads((P1CY / "items.json").read_text())["items"] if it["row"] == CTL)
    if sorted(c["path"] for c in ctl) != cy_ctl:
        raise SystemExit("the 60 controls differ from P1-cy's")
    items += ctl
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    ct_compute = cx.compute()[CT_SET]
    summary = {"items": len(items), CT_SET: sum(it["row"] == CT_SET for it in items), JB_SET: sum(it["row"] == JB_SET for it in items),
               CTL: len(ctl), "controls_same_as_p1cy": True, "cases_byte_identical": identical, "missing_files": len(missing),
               "control": {"source": str(cy.F08_TRUTH), "pictures": str(cy.F08 / "renders-64" / cy.F08_SET),
                           "touching": sum(c["truth_touching"] for c in ctl), "apart": sum(not c["truth_touching"] for c in ctl),
                           "per_count": {k: sum(c["count"] == k for c in ctl) for k in COUNTS}, "seed": cy.CONTROL_SEED,
                           "drawn_by": "paper1_cy_blind.controls()"},
               "sources": {CT_SET: str(cx.CT), JB_SET: str(JB), "joint_tries": str(F04 / "try-{j}")},
               "pick_checks": {"picks_json_cases": len(picks), "counter": "learned-finished", "every_pick_follows_the_rule": True,
                               "every_picture_byte_identical_to_its_try": True},
               "compute": {CT_SET: ct_compute, JB_SET: jb_compute, "on_record": NETWORK_CALLS_ON_RECORD}}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        print("missing, first:", missing[:1])
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# build


def cmd_build(args):
    folder = resolve(args.run)
    sheet, key_path = folder / sh.SHEET_DIR, folder / "key.json"
    if key_path.exists() or (sheet.exists() and any(sheet.iterdir())):
        raise SystemExit(f"{folder} already holds a sheet; never overwrite")
    items = json.loads((folder / "items.json").read_text())["items"]
    names = [f"{n}.png" for n in sh.neutral_names(len(items), SHUFFLE_SEED)]
    clash = sorted(set(names) & cy.earlier_names(folder))
    if clash:
        raise SystemExit(f"{len(clash)} names repeat an earlier sheet's, first {clash[:3]}")
    order = list(range(len(items)))
    random.Random(SHUFFLE_SEED + 1).shuffle(order)
    sheet.mkdir(parents=True, exist_ok=True)
    key = []
    for name, i in zip(names, order):
        item = items[i]
        pixels = np.asarray(Image.open(item["path"]).convert("RGB"))
        if pixels.shape != (64, 64, 3):
            raise SystemExit(f"{item['path']}: shape {pixels.shape}, expected 64 x 64")
        Image.fromarray(pixels.repeat(SCALE, 0).repeat(SCALE, 1), "RGB").save(sheet / name)
        key.append({"picture": name, **item})
    key_path.write_text(json.dumps({"rule": "P1-da: P1-cy contact rule and P1-cx count rules (BRIEF in paper1_da_blind.py)",
                                    "scale": SCALE, "shuffle_seed": SHUFFLE_SEED, "key": key}, indent=1) + "\n")
    print(json.dumps({"pictures": len(key), "sheet": str(sheet), "key": str(key_path), "size": 64 * SCALE,
                      "names_checked_against_earlier_sheets": True}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# lists


def leak_patterns(key):
    pats = sh.leak_patterns(key)
    for e in key:
        if "try_path" in e:
            pats[f"path {e['try_path']}"] = re.compile(re.escape(e["try_path"]))
            pats[f"file {Path(e['try_path']).name}"] = re.compile(re.escape(Path(e["try_path"]).name))
            pats[f"seed {e['try_seed']}"] = re.compile(rf"(?<!\d){e['try_seed']}(?!\d)")
    for s in SOURCE_NAMES:
        pats[f"source {s}"] = re.compile(rf"(?<![A-Za-z0-9]){re.escape(s)}(?![A-Za-z0-9])", re.I)
    return pats


def cmd_lists(args):
    folder = resolve(args.run)
    sheet, calls = folder / sh.SHEET_DIR, folder / "calls"
    if calls.exists() and any(calls.iterdir()):
        raise SystemExit(f"{calls} is not empty; never overwrite")
    calls.mkdir(exist_ok=True)
    key = json.loads((folder / "key.json").read_text())["key"]
    rng = random.Random(LIST_SEED)
    ctl = sorted(e["picture"] for e in key if e["row"] == CTL)
    main = sorted(e["picture"] for e in key if e["row"] != CTL)
    rng.shuffle(ctl)
    rng.shuffle(main)
    lists = [[] for _ in range(N_LISTS)]
    for j, name in enumerate(ctl + main):
        lists[j % N_LISTS].append(name)
    written = {}
    for n, names in enumerate(lists, 1):
        (calls / f"list-{n:02d}.txt").write_text("\n".join(sorted(names)) + "\n")
        written[f"list-{n:02d}"] = sorted(names)
    orng = random.Random(OVERLAP_SEED)
    om = sorted(orng.sample(sorted(e["picture"] for e in key if e["row"] != CTL), math.ceil(len(main) * OVERLAP_PERCENT / 100)))
    oc = sorted(orng.sample(sorted(ctl), math.ceil(len(ctl) * OVERLAP_PERCENT / 100)))
    hm, hc = -(-len(om) // 2), -(-len(oc) // 2)
    for tag, part in (("o1", om[:hm] + oc[:hc]), ("o2", om[hm:] + oc[hc:])):
        (calls / f"list-{tag}.txt").write_text("\n".join(sorted(part)) + "\n")
        written[f"list-{tag}"] = sorted(part)
    (calls / "reviewer-brief.md").write_text(BRIEF.format(folder=folder, root=ROOT))
    sets = {}
    for e in key:
        sets.setdefault(e["row"], []).append({"picture": e["picture"], "seed": e["seed"], "count": e["count"],
                                              **({"truth_touching": e["truth_touching"]} if e["row"] == CTL else {})})
    for v in sets.values():
        v.sort(key=lambda r: (r["count"], r["seed"]))
    (folder / "sets.json").write_text(json.dumps(sets, indent=1) + "\n")
    pats = leak_patterns(key)
    sheet_hits, calls_hits = cy.leak_hits(folder, sh.SHEET_DIR, pats), cy.leak_hits(folder, "calls", pats)
    on_sheet = sorted(p.name for p in sheet.iterdir())
    listed = sorted(x for n, v in written.items() if not n.startswith("list-o") for x in v)
    row_of = {e["picture"]: e["row"] for e in key}
    csv_in_calls = sorted(p.name for p in calls.rglob("*.csv"))
    out = {"lists": {n: {"pictures": len(v), "controls": sum(row_of[x] == CTL for x in v), CT_SET: sum(row_of[x] == CT_SET for x in v),
                         JB_SET: sum(row_of[x] == JB_SET for x in v)} for n, v in written.items()},
           "assignment": written, "pictures_on_sheet": len(on_sheet), "pictures_listed": len(listed),
           "every_picture_once": listed == on_sheet, "sheet_holds_only_png": all(n.endswith(".png") for n in on_sheet),
           "overlap": len(om) + len(oc), "overlap_controls": len(oc), "sets": {k: len(v) for k, v in sets.items()},
           "seeds": {"shuffle": SHUFFLE_SEED, "name_assignment": SHUFFLE_SEED + 1, "overlap": OVERLAP_SEED,
                     "control": f"{cy.CONTROL_SEED} (P1-cy's draw, reused)", "list": LIST_SEED},
           "leak_patterns": len(pats), "sheet_leak_hit_count": len(sheet_hits), "calls_leak_hit_count": len(calls_hits),
           "sheet_leak_hits": sheet_hits[:20], "calls_leak_hits": calls_hits[:20], "csv_in_calls": csv_in_calls}
    (folder / "lists.json").write_text(json.dumps(out, indent=1) + "\n")
    (folder / "check.json").write_text(json.dumps({k: out[k] for k in ("leak_patterns", "sheet_leak_hit_count", "calls_leak_hit_count",
                                                                       "sheet_leak_hits", "calls_leak_hits", "csv_in_calls")},
                                                  indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "assignment"}), flush=True)
    bad = sheet_hits or calls_hits or csv_in_calls or not out["every_picture_once"] or not out["sheet_holds_only_png"]
    raise SystemExit(1 if bad else 0)


# ---------------------------------------------------------------------------------------------------------------------------------------
# read


def read_csv(path):
    with open(path, newline="") as f:
        return [{"picture": (r.get("picture") or "").strip(), **{k: sh.normalise(r.get(k)) for k in FIELDS}} for r in csv.DictReader(f)]


def well_formed(r):
    return all(r[k] in ("yes", "no") for k in YESNO) and all(re.fullmatch(r"\d+", r[k] or "") for k in NUMBERS)


def cmd_read(args):
    import exp_f_blind as eb
    import exp_f_common as fc
    import paper1_count_read as pcr
    import paper1_sample as ps
    folder = resolve(args.run)
    out_path = folder / "blind-read.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    key = json.loads((folder / "key.json").read_text())["key"]
    assignment = json.loads((folder / "lists.json").read_text())["assignment"]
    by_list, problems = {}, []
    for name, pictures in assignment.items():
        path = folder / "calls" / f"calls-{name}.csv"
        if not path.is_file():
            problems.append(f"{path.name} missing")
            continue
        rows = read_csv(path)
        got = [r["picture"] for r in rows]
        if sorted(got) != sorted(pictures) or len(set(got)) != len(got):
            problems.append(f"{path.name}: pictures differ from {name}.txt ({len(got)} rows, {len(pictures)} listed)")
        bad = [r["picture"] for r in rows if not well_formed(r)]
        if bad:
            problems.append(f"{path.name}: {len(bad)} calls not yes/no or not a whole number, first {bad[:3]}")
        by_list[name] = {r["picture"]: r for r in rows if r["picture"] in set(pictures)}
    if problems:
        raise SystemExit("cannot read: " + "; ".join(problems))
    calls = {p: c for n, v in by_list.items() if not n.startswith("list-o") for p, c in v.items()}
    second = {p: c for n, v in by_list.items() if n.startswith("list-o") for p, c in v.items()}
    missing = [e["picture"] for e in key if e["picture"] not in calls]
    if missing:
        raise SystemExit(f"{len(missing)} pictures without a call, first {missing[:3]}")
    cs = cx.cases()
    ent = {s: {(e["count"], e["seed"]): e for e in key if e["row"] == s} for s in (CT_SET, JB_SET)}
    if any(sorted(v) != sorted(cs) for v in ent.values()) or len(cs) != 626:
        raise SystemExit("a set does not cover the 626 cases")
    yes = lambda c, f: c[f] == "yes"  # noqa: E731
    out = {"sheet": str(folder), "cases": len(cs), "call_rule": "list reviewer's call; contact = touching yes; counts right = "
           "(red_count, blue_count) == (k, k); overlap calls for agreement and their lists' control accuracy only", "sets": {}}
    vec = {}
    for s in (CT_SET, JB_SET):
        c = [calls[ent[s][k]["picture"]] for k in cs]
        kinds = [cx.kind(x, k[0], eb.to_int) for x, k in zip(c, cs)]
        vec[s] = {"contact": [yes(x, "touching") for x in c], "counts": [x == "right" for x in kinds]}
        out["sets"][s] = {"contact": sum(vec[s]["contact"]),
                          "contact_by_count": [sum(t for t, k in zip(vec[s]["contact"], cs) if k[0] == n) for n in COUNTS],
                          "blended": sum(yes(x, "blended") for x in c),
                          "blended_yes_touching_no": sum(yes(x, "blended") and not yes(x, "touching") for x in c),
                          "counts_right": kinds.count("right"),
                          "counts_right_by_count": [sum(x == "right" for x, k in zip(kinds, cs) if k[0] == n) for n in COUNTS],
                          "too_many": kinds.count("too many"), "too_few": kinds.count("too few"),
                          "wrong_split": kinds.count("wrong split")}
    m_contact = fc.mcnemar(vec[CT_SET]["contact"], vec[JB_SET]["contact"])
    m_counts = fc.mcnemar(vec[CT_SET]["counts"], vec[JB_SET]["counts"])
    ct, jb = out["sets"][CT_SET], out["sets"][JB_SET]
    out["paired_p1ct_vs_joint_best5"] = {"contact": {**m_contact, "difference": ct["contact"] - jb["contact"]},
                                         "counts": {**m_counts, "difference": ct["counts_right"] - jb["counts_right"]}}
    out["claim"] = {"contact_higher_for_p1ct": {"p1ct": ct["contact"], "joint_best5": jb["contact"],
                                                "difference": ct["contact"] - jb["contact"], "p_p1ct_better": m_contact["p_a_better"],
                                                "max_p": MAX_P, "holds": ct["contact"] > jb["contact"] and m_contact["p_a_better"] < MAX_P},
                    "prediction_deciding_nothing": PREDICTION}
    out["counts_reported_both_ways_no_bar"] = {"p1ct": ct["counts_right"], "joint_best5": jb["counts_right"],
                                               "difference": ct["counts_right"] - jb["counts_right"],
                                               "only_p1ct": m_counts["only_a"], "only_joint_best5": m_counts["only_b"],
                                               "p_p1ct_better": m_counts["p_a_better"], "p_joint_best5_better": m_counts["p_b_better"]}
    out["network_calls_per_picture"] = json.loads((folder / "items.json").read_text())["summary"]["compute"]
    # calibration control
    ctl = [e for e in key if e["row"] == CTL]
    right = lambda e, c: yes(c, "touching") == e["truth_touching"]  # noqa: E731
    count_right = lambda e, c: cx.kind(c, e["count"], eb.to_int) == "right"  # noqa: E731
    hits = sum(right(e, calls[e["picture"]]) for e in ctl)
    chits = sum(count_right(e, calls[e["picture"]]) for e in ctl)
    tt = [e for e in ctl if e["truth_touching"]]
    ta = [e for e in ctl if not e["truth_touching"]]
    per_list = {}
    ctl_by_pic = {e["picture"]: e for e in ctl}
    for name, pictures in assignment.items():
        here = [ctl_by_pic[p] for p in pictures if p in ctl_by_pic]
        h = sum(right(e, by_list[name][e["picture"]]) for e in here)
        hc = sum(count_right(e, by_list[name][e["picture"]]) for e in here)
        acc = h / len(here) if here else None
        per_list[name] = {"controls": len(here), "right": h, "accuracy": None if acc is None else round(acc, 4),
                          "flagged_below_0_85": acc is not None and acc < CONTROL_FLAG, "counts_right": hc}
    out["control"] = {"source": str(cy.F08_TRUTH), "truth": "truth.json 'touching': paper1_pack.near on the renderer's object masks; "
                      "counts (k, k) by construction", "pictures": len(ctl), "right": hits, "accuracy": round(hits / len(ctl), 4),
                      "interval_exact": cy.interval(hits, len(ctl)),
                      "touching_truth": {"n": len(tt), "called_touching": sum(right(e, calls[e["picture"]]) for e in tt)},
                      "apart_truth": {"n": len(ta), "called_apart": sum(right(e, calls[e["picture"]]) for e in ta)},
                      "wrong_cases": [{"picture": e["picture"], "count": e["count"], "truth_touching": e["truth_touching"],
                                       "mask_gap_px": e["mask_gap_px"], "masks_share_edge": e["masks_share_edge"]}
                                      for e in ctl if not right(e, calls[e["picture"]])],
                      "blended_yes": sum(yes(calls[e["picture"]], "blended") for e in ctl),
                      "counts_right_deciding_nothing": {"right": chits, "accuracy": round(chits / len(ctl), 4),
                                                        "interval_exact": cy.interval(chits, len(ctl)),
                                                        "wrong": [{"picture": e["picture"], "count": e["count"],
                                                                   "called": [calls[e["picture"]][f] for f in NUMBERS]}
                                                                  for e in ctl if not count_right(e, calls[e["picture"]])]},
                      "per_list": per_list, "flagged_lists": [n for n, v in per_list.items() if v["flagged_below_0_85"]],
                      "flag_rule": f"list control contact accuracy below {CONTROL_FLAG}; reported, does not change the claim"}
    # overlap agreement
    row_of = {e["picture"]: e["row"] for e in key}
    count_of = {e["picture"]: e["count"] for e in key}
    both = sorted(p for p in second if p in calls)
    same = {"touching": lambda p: calls[p]["touching"] == second[p]["touching"],
            "blended": lambda p: calls[p]["blended"] == second[p]["blended"],
            "counts_right": lambda p: (cx.kind(calls[p], count_of[p], eb.to_int) == "right")
            == (cx.kind(second[p], count_of[p], eb.to_int) == "right"),
            "red_blue_pair": lambda p: all(eb.to_int(calls[p][f]) == eb.to_int(second[p][f]) for f in NUMBERS)}
    out["overlap_agreement"] = {"pictures": len(both), **{f"same_{n}": sum(f(p) for p in both) for n, f in same.items()},
                                "per_row": {r: {"pictures": sum(row_of[p] == r for p in both),
                                                **{f"same_{n}": sum(row_of[p] == r and f(p) for p in both) for n, f in same.items()}}
                                            for r in (CT_SET, JB_SET, CTL)}}
    # pixel rule, for reference
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    pix = {}
    for s in (CT_SET, JB_SET):
        p = ps.contact(pcr.load_paths([ent[s][k]["path"] for k in cs]), empty).numpy().astype(bool)
        b = np.asarray(vec[s]["contact"], bool)
        pix[s] = {"pixel_contact": int(p.sum()), "pixel_contact_on_record": PIXEL_ON_RECORD[s],
                  "pixel_yes_blind_yes": int((p & b).sum()), "pixel_yes_blind_no": int((p & ~b).sum()),
                  "pixel_no_blind_yes": int((~p & b).sum()), "pixel_no_blind_no": int((~p & ~b).sum())}
    pc = ps.contact(pcr.load_paths([e["path"] for e in ctl]), empty).numpy().astype(bool)
    pix["controls_against_truth"] = {"right": int(sum(bool(x) == e["truth_touching"] for x, e in zip(pc, ctl))), "pictures": len(ctl)}
    pix["rule"] = (f"paper1_sample.contact: red R - B > {ps.COLOUR_MARGIN}, blue B - R > {ps.COLOUR_MARGIN} among foreground pixels "
                   f"(any channel > {ps.MASK_THRESHOLD} from the mean empty scene); some blue pixel within 1 pixel (3 x 3) of a red one")
    out["pixel_rule_for_reference_deciding_nothing"] = pix
    out["on_record"] = {"learned_counter_and_pixel": LEARNED_ON_RECORD, "blind": BLIND_ON_RECORD}
    fc.write_json(out_path, out)
    print(json.dumps(out, indent=1), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for stage in ("items", "build", "lists", "read"):
        sub.add_parser(stage).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"items": cmd_items, "build": cmd_build, "lists": cmd_lists, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
