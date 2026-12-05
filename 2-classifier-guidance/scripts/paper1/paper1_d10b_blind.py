#!/usr/bin/env python3
"""Paper 1, D10's second part: the quality reads, the blind sheet and the read with its bar (artifacts/notes/paper-1-investigation/
review-experiment-designs.md, section 'D10, second part: retry steps 16 to 21 when the half-finished picture fails the check',
commit a51c4eff). Nothing here changes the design; this file writes down how the blind round is built and read, committed before
any reviewer exists. The sampler and stage 1 are paper1_d10b_retry.py.

The two sets (the same 626 evaluation touching cases):
  retry_steps_16_to_21      the retry method: paper1_d10b_retry.py sample --retries 8 on the 626, one run per case
                            (paper1-d10b-retry-626/rows-c<k>/count-<k>/<seed>.png)
  four_tries_reference      D10's first part: best of 4 full tries at late weight 0 picked on counts and contact
                            (paper1-d10-pick/both/best-of-4)
  Two things differ, the number of chances and where a new chance starts, so each side is read on its own, with the network calls
  per picture beside both. A case whose two pictures are byte-identical (a case that passed the check at attempt 0, whose try 0
  the reference also picked, can be) shows once, as row same_picture_both_sets, its call counting for both sets.

quality (GPU, before any call): D10's quality reads (paper1_d10_tries.cmd_quality's code, investigation/qi_measure.py unchanged) on
both sets: KID x 1000 against the 728 held-out joint renders with its 2,000-sample bootstrap 95 percent interval, learned counts and
pixel contact, ghost share, colour against real. Network calls per picture: the retry set's from its three runs' summary.json
(expert_calls_per_picture + delta_calls_per_picture weighted by cases; each case's evaluations include its retries), the reference's
best of 4 from paper1_d10_tries.compute() (the sum over its four tries). Writes paper1-d10b-quality/d10b-quality.json.

items, build, lists, recheck: D10's blind sheet with these two sets: P1-da's brief word for word (counts and P1-cy's strict contact
rule), 8x nearest neighbour to 512 x 512, P1-dd's 60 renderer-known controls, fresh letter-only names (SHUFFLE_SEED 1390, assignment by
random.Random(1391)) checked against every earlier sheet's key.json, N_LISTS = 14 lists dealt from LIST_SEED 1394, overlap lists o1
and o2 (10 percent of the set pictures and of the controls, OVERLAP_SEED 1392): 16 reviewer lists. 1393 draws nothing. Seeds 1390 to
1394 are used by no earlier sheet (D10 1360 to 1364, P1-dm 1370 to 1374). The leak check searches sheet/ and calls/ for row and set
names, source paths, file names (each picture, and for the reference the try it came from), case and try seeds, and source folder
names; any hit exits 1.
  items checks, each a stop: stage 1 went and its identity held; each full-run count ran with 8 retries on every case of the count;
  each set holds the 626 split names per count; D10's pick summary says 626 cases and 4 tries; each reference picture follows the
  pick rule on its picks.json and is byte-identical to the try it names.

read (the bar, fixed here before any call; new = the retry method, ref = D10's first part, both read on this sheet):
  call         each picture's call is its own list's reviewer's; overlap calls only for agreement and control accuracy; malformed or
               missing calls stop the read.
  contact      touching == yes.   counts right   (red_count, blue_count) == (k, k).
  KID, calls   from paper1-d10b-quality/d10b-quality.json.
  outcome, in this order (the four are disjoint):
    fail          counts right (new) more than FAIL_COUNTS_BELOW (5) below ref's, or contact (new) below FAIL_CONTACT_BELOW (590)
    pass          counts right (new) at least PASS_COUNTS_MIN (600) and at least PASS_COUNTS_ABOVE (5) above ref's, contact (new) at
                  least PASS_CONTACT_MIN (600), KID (new) at most KID_PASS_FACTOR (1.10) x KID (ref), and mean network calls per
                  picture (new) not above ref's
    null          counts right (new) within NULL_COUNTS_WITHIN (4) of ref's with contact (new) at least NULL_CONTACT_MIN (590):
                  retries buy what four tries already buy
    inconclusive  anything else, reported as a trade with every number
  Deciding nothing: exact McNemar on contact and on counts right, both ways; per count; calibration controls overall, by truth and
  per list (a list below 0.85 flagged); overlap agreement; the pixel contact rule against the calls; stage 1's numbers.
  Writes blind-read.json; refuses to overwrite.

  bash launch_d10b.sh quality | sheet
  python paper1_d10b_blind.py recheck --run paper1-d10b-blind-626
  python paper1_d10b_blind.py read --run paper1-d10b-blind-626
"""
import argparse
import json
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
import paper1_da_blind as da  # noqa: E402
import paper1_sheets as sh  # noqa: E402
import paper1_d10_tries as d10  # noqa: E402

ROOT = sh.PAPER1_ROOT
STAGE1 = ROOT / "paper1-d10b-stage1" / "read" / "stage1.json"
RETRY_RUN = ROOT / "paper1-d10b-retry-626"
QUALITY_RUN = ROOT / "paper1-d10b-quality"
QUALITY_FILE = QUALITY_RUN / "d10b-quality.json"
RETRIES = 8
NEW_SET, REF_SET, SAME_ROW, CTL = "retry_steps_16_to_21", "four_tries_reference", "same_picture_both_sets", cy.CTL
SETS = (NEW_SET, REF_SET)
ROWS = (NEW_SET, REF_SET, SAME_ROW)
COUNTS = cx.COUNTS
SCALE = da.SCALE
SHUFFLE_SEED, OVERLAP_SEED, LIST_SEED = 1390, 1392, 1394
N_LISTS = 14
NUMBERS = da.NUMBERS
CONTROL_FLAG = da.CONTROL_FLAG
# the bar (review-experiment-designs.md, D10 second part, blind round), fixed before any call
PASS_COUNTS_MIN = 600           # pass: counts right (new) at least 600 ...
PASS_COUNTS_ABOVE = 5           # ... and at least 5 above the reference's on the same sheet
PASS_CONTACT_MIN = 600          # pass: contact (new) at least 600
KID_PASS_FACTOR = 1.10          # pass: KID (new) not more than 10 percent above the reference's
                                # pass: mean network calls per picture (new) not above the reference's
FAIL_COUNTS_BELOW = 5           # fail: counts right (new) more than 5 below the reference's
FAIL_CONTACT_BELOW = 590        # fail: contact (new) below 590
NULL_COUNTS_WITHIN = 4          # null: counts right (new) within 4 of the reference's ...
NULL_CONTACT_MIN = 590          # ... with contact (new) at least 590
PREDICTION = ("stage 1 goes; counts right 596 to 606, contact 605 to 615, calls per picture about half the reference's; a pass has "
              "a 0.4 chance; a surprise would be counts below 590")
# The bare word "d10b" is not a leak word: it is in the sheet folder's own path, which the brief names so reviewers can find the
# pictures, and it names the design, not a set. Every source folder name stays.
SOURCE_NAMES = tuple(dict.fromkeys(
    d10.SOURCE_NAMES + ("paper1-d10b-retry-626", "paper1-d10b-stage1", "paper1-d10b-one-retry", "paper1-d10b-quality",
                        "retry_steps_16_to_21", "four_tries_reference", "step21", "step21-retries", "attempt", "retries",
                        "rows-c1", "rows-c2", "rows-c3")))
BRIEF = da.BRIEF
resolve = cy.resolve


def new_path(k, s):
    return RETRY_RUN / f"rows-c{k}" / f"count-{k}" / f"{s:06d}.png"


def patch_d10():
    """paper1_d10_tries' lists and recheck read these module names; set them to this design's."""
    d10.SETS, d10.ROWS, d10.SOURCE_NAMES = SETS, ROWS, SOURCE_NAMES
    d10.SHUFFLE_SEED, d10.OVERLAP_SEED, d10.LIST_SEED, d10.N_LISTS = SHUFFLE_SEED, OVERLAP_SEED, LIST_SEED, N_LISTS
    d10.BRIEF = BRIEF


# ---------------------------------------------------------------------------------------------------------------------------------------
# quality


def compute():
    per_count, sources = {}, []
    for k in COUNTS:
        p = RETRY_RUN / f"rows-c{k}" / "summary.json"
        s = json.loads(p.read_text())
        sources.append(str(p))
        per_count[str(k)] = {"cases": s["cases"], "network_calls_per_picture": s["expert_calls_per_picture"] + s["delta_calls_per_picture"],
                             "evaluations_per_picture": s["evaluations_per_picture"]}
    n = sum(v["cases"] for v in per_count.values())
    new = round(sum(v["cases"] * v["network_calls_per_picture"] for v in per_count.values()) / n, 3)
    ref = d10.compute()[d10.NEW_SET]
    return {"rule": "retry set: expert_calls_per_picture + delta_calls_per_picture per count weighted by cases (each case's "
                    "evaluations include its retries); reference: paper1_d10_tries.compute()'s best of 4 (sum over tries 0 to 3)",
            NEW_SET: {"cases": n, "network_calls_per_picture": new, "per_count": per_count, "sources": sources},
            REF_SET: {"network_calls_per_picture": ref["best_of_n_network_calls_per_picture"]["4"], "per_try": ref["per_try"],
                      "sources": ref["sources"]},
            "new_over_reference": round(new / ref["best_of_n_network_calls_per_picture"]["4"], 4),
            "joint_best_of_5_on_record": d10.JOINT_BEST5_CALLS}


def cmd_quality(args):
    import scipy.stats as stats
    import qi_measure as qm
    qm.OUT = resolve(args.run)
    target = qm.OUT / "d10b-quality.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    for k in COUNTS:
        for f in (RETRY_RUN / f"rows-c{k}" / f"count-{k}", d10.NEW / f"count-{k}"):
            if not f.is_dir():
                raise SystemExit(f"no pictures at {f}")
    qm.TUNING_SETS[NEW_SET] = str(RETRY_RUN.relative_to(ROOT)) + "/rows-c{k}/count-{k}"
    qm.TUNING_SETS[REF_SET] = str(d10.NEW.relative_to(ROOT)) + "/count-{k}"
    qm.CASE_SET.update({"set": "evaluation", "limit": None})
    qm._cache.clear()
    if len(qm.cases()) != 626:
        raise SystemExit(f"the case set holds {len(qm.cases())} cases, not 626")
    real_iso = qm.colour_iso("real")
    real_all = {c: qm.hsv_pixels("real")[c] for c in ("red", "blue")}
    out = {"cases": "626 evaluation touching cases (split.json evaluation); real = the 728 held-out joint renders weighted to the "
                    "evaluation count mix", "code": "investigation/qi_measure.py unchanged, as paper1_d10_tries.cmd_quality",
           "sources": {NEW_SET: str(RETRY_RUN / "rows-c<k>" / "count-<k>"), REF_SET: str(d10.NEW)}, "sets": {}}
    for name in SETS:
        v = {"counts_contact": qm.counts_contact(name), "ghosts": qm.ghost_split(name)}
        iso, allp = qm.colour_iso(name), qm.hsv_pixels(name)
        for colour in ("red", "blue"):
            h, w, n = iso[colour]
            rh, rw, _ = real_iso[colour]
            ah, aw = allp[colour]
            arh, arw = real_all[colour]
            v[colour] = {"isolated_objects": n,
                         "median_saturation_isolated": round(float(np.median(h[:, 1])), 4) if n else None,
                         "median_value_isolated": round(float(np.median(h[:, 2])), 4) if n else None,
                         "w1_isolated": {ch: round(float(stats.wasserstein_distance(h[:, j], rh[:, j], w, rw)), 5)
                                         for j, ch in enumerate(("hue", "saturation", "value"))} if n else None,
                         "w1_all_pixels": {ch: round(float(stats.wasserstein_distance(ah[:, j], arh[:, j], aw, arw)), 5)
                                           for j, ch in enumerate(("hue", "saturation", "value"))}}
        v["kid_vs_real"] = qm.kid_pair(name, "real")
        out["sets"][name] = v
        print(name, json.dumps(v), flush=True)
    out["real"] = {c: {"median_saturation_isolated": round(float(np.median(real_iso[c][0][:, 1])), 4),
                       "median_value_isolated": round(float(np.median(real_iso[c][0][:, 2])), 4)} for c in ("red", "blue")}
    kn, kr = out["sets"][NEW_SET]["kid_vs_real"], out["sets"][REF_SET]["kid_vs_real"]
    out["kid_new_over_reference"] = round(kn["kid_x1000"] / kr["kid_x1000"], 4)
    out["compute"] = compute()
    out["device"] = str(qm.ps.DEV)
    qm.fc.write_json(target, out)
    print(json.dumps({"kid_new_over_reference": out["kid_new_over_reference"],
                      "calls_new_over_reference": out["compute"]["new_over_reference"]}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# items and build


def run_checks(cs):
    s1 = json.loads(STAGE1.read_text())
    problems = []
    if not s1.get("go") or not all(v["identical"] for v in s1["identity"].values()):
        problems.append(f"stage 1: go {s1.get('go')}, identity {s1.get('identity')}")
    for k in COUNTS:
        r = json.loads((RETRY_RUN / f"rows-c{k}" / "d10b-retry.json").read_text())
        want = sum(kk == k for kk, _ in cs)
        if r["retries_allowed"] != RETRIES or r["cases"] != want:
            problems.append(f"full run count {k}: retries {r['retries_allowed']}, cases {r['cases']} (want {RETRIES}, {want})")
        logged = sorted(json.loads(line)["seed"] for line in (RETRY_RUN / f"rows-c{k}" / "retry-log.jsonl").read_text().splitlines())
        if logged != sorted(s for kk, s in cs if kk == k):
            problems.append(f"full run count {k}: retry-log.jsonl does not cover the count's cases once each")
    summary = json.loads((d10.PICK_RUN / "summary.json").read_text())
    if summary.get("cases") != 626 or summary.get("max_tries") != d10.N_TRIES:
        problems.append(f"D10 pick summary: cases {summary.get('cases')}, max_tries {summary.get('max_tries')}")
    if problems:
        raise SystemExit("; ".join(problems))
    picks = {(p["count"], p["seed"]): p for p in json.loads((d10.PICK_RUN / "picks.json").read_text())}
    out, bad = {}, []
    for k, s in cs:
        p = picks[(k, s)]
        j = p["try_by_n_both"][str(d10.N_TRIES)]
        ok = [tuple(p["learned"][i]) == (k, k) for i in range(d10.N_TRIES)]
        first_ok = next((i for i in range(d10.N_TRIES) if ok[i]), 0)
        rule = next((i for i in range(d10.N_TRIES) if ok[i] and p["pixel_contact"][i]), first_ok)
        rp, tp = d10.NEW / f"count-{k}" / f"{s:06d}.png", d10.try_path(d10.TRIES, k, s, j)
        if rule != j:
            bad.append(f"reference count {k} seed {s}: picked try {j}, rule {rule}")
        if rp.read_bytes() != tp.read_bytes():
            bad.append(f"reference count {k} seed {s}: the picked picture differs from try {j}")
        npth = new_path(k, s)
        out[(k, s)] = {NEW_SET: {"path": str(npth)},
                       REF_SET: {"path": str(rp), "try": j, "try_path": str(tp), "try_seed": s + d10.TRY_OFFSET * j},
                       "same_bytes": npth.read_bytes() == rp.read_bytes()}
    if bad:
        raise SystemExit(f"{len(bad)} reference checks fail, first: " + "; ".join(bad[:3]))
    return out


def cmd_items(args):
    folder = resolve(args.run)
    if (folder / "items.json").exists():
        raise SystemExit(f"{folder / 'items.json'} exists; refusing to overwrite")
    cs = cx.cases()
    if len(cs) != 626:
        raise SystemExit(f"the split holds {len(cs)} evaluation touching cases, not 626")
    for k in COUNTS:
        want = sorted(f"{s:06d}.png" for kk, s in cs if kk == k)
        got = {NEW_SET: sorted(p.name for p in (RETRY_RUN / f"rows-c{k}" / f"count-{k}").glob("*.png")),
               REF_SET: sorted(p.name for p in (d10.NEW / f"count-{k}").glob("*.png"))}
        if any(v != want for v in got.values()):
            raise SystemExit(f"count {k}: " + ", ".join(f"{x} {len(v)}" for x, v in got.items()) + f", split {len(want)}; names differ")
    checks = run_checks(cs)
    folder.mkdir(parents=True, exist_ok=True)
    items = []
    for k, s in cs:
        c = checks[(k, s)]
        base = {"seed": s, "count": k, "side": "touching"}
        r = c[REF_SET]
        if c["same_bytes"]:
            items.append({"row": SAME_ROW, "sets": list(SETS), **base, "path": c[NEW_SET]["path"], "also_path": r["path"],
                          "try": r["try"], "try_seed": r["try_seed"], "try_path": r["try_path"]})
        else:
            items.append({"row": NEW_SET, "sets": [NEW_SET], **base, "path": c[NEW_SET]["path"]})
            items.append({"row": REF_SET, "sets": [REF_SET], **base, "path": r["path"], "try": r["try"], "try_seed": r["try_seed"],
                          "try_path": r["try_path"]})
    ctl = cy.controls()
    dd_ctl = sorted(it["path"] for it in json.loads((d10.P1DD / "items.json").read_text())["items"] if it["row"] == CTL)
    if sorted(c["path"] for c in ctl) != dd_ctl:
        raise SystemExit("the 60 controls differ from P1-dd's")
    items += ctl
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), **{r: sum(it["row"] == r for it in items) for r in ROWS}, CTL: len(ctl), "cases": len(cs),
               "cases_same_picture": sum(c["same_bytes"] for c in checks.values()),
               "rule_for_shared_pictures": "a case whose two pictures are byte-identical shows one picture; its call counts for both sets",
               "controls_same_as_p1dd": True, "missing_files": len(missing),
               "sources": {NEW_SET: str(RETRY_RUN / "rows-c<k>" / "count-<k>"), REF_SET: str(d10.NEW), "reference_tries": str(d10.TRIES),
                           "reference_picks": str(d10.PICK_RUN / "picks.json"), "stage1": str(STAGE1)},
               "checks": {"stage1_go_and_identity": True, "full_run_8_retries_every_case": True, "d10_pick_summary": True,
                          "each_reference_pick_follows_the_rule_and_equals_its_try": True}}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        print("missing, first:", missing[:1])
        raise SystemExit(1)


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
    key_path.write_text(json.dumps({"rule": "D10 second part: P1-da's brief (P1-cy contact rule and P1-cx count rules); a shared "
                                            "picture's call counts for both sets", "scale": SCALE, "shuffle_seed": SHUFFLE_SEED,
                                    "key": key}, indent=1) + "\n")
    print(json.dumps({"pictures": len(key), "sheet": str(sheet), "key": str(key_path), "size": 64 * SCALE,
                      "names_checked_against_earlier_sheets": True}), flush=True)


def cmd_lists(args):
    patch_d10()
    d10.cmd_lists(args)


def cmd_recheck(args):
    patch_d10()
    d10.cmd_recheck(args)


# ---------------------------------------------------------------------------------------------------------------------------------------
# read


def outcome(new, ref, kid_new, kid_ref, calls_new, calls_ref):
    """The design's outcome lines. new, ref: {'counts_right', 'contact'} blind numbers on this sheet; kid_*: qi_measure's
    {'kid_x1000', 'ci95_x1000'}; calls_*: mean network calls per picture."""
    diff = new["counts_right"] - ref["counts_right"]
    kn, kr = kid_new["kid_x1000"], kid_ref["kid_x1000"]
    checks = {"counts_new_minus_reference": diff, "contact_new": new["contact"], "contact_reference": ref["contact"],
              "kid_new_over_reference": round(kn / kr, 4) if kr > 0 else None,
              "calls_new": calls_new, "calls_reference": calls_ref,
              "fail_counts": diff < -FAIL_COUNTS_BELOW, "fail_contact": new["contact"] < FAIL_CONTACT_BELOW,
              "pass_counts": new["counts_right"] >= PASS_COUNTS_MIN and diff >= PASS_COUNTS_ABOVE,
              "pass_contact": new["contact"] >= PASS_CONTACT_MIN,
              "pass_kid": kr > 0 and kn <= KID_PASS_FACTOR * kr,
              "pass_calls": calls_new <= calls_ref,
              "null_counts": abs(diff) <= NULL_COUNTS_WITHIN, "null_contact": new["contact"] >= NULL_CONTACT_MIN}
    if checks["fail_counts"] or checks["fail_contact"]:
        why = [f"counts right {-diff} below the reference's, more than {FAIL_COUNTS_BELOW}"] if checks["fail_counts"] else []
        why += [f"contact {new['contact']} below {FAIL_CONTACT_BELOW}"] if checks["fail_contact"] else []
        return "fail", "; ".join(why), checks
    if checks["pass_counts"] and checks["pass_contact"] and checks["pass_kid"] and checks["pass_calls"]:
        return "pass", (f"counts right {new['counts_right']} (at least {PASS_COUNTS_MIN}, {diff} above the reference's, at least "
                        f"{PASS_COUNTS_ABOVE}), contact {new['contact']} (at least {PASS_CONTACT_MIN}), KID {kn} against {kr} "
                        f"({checks['kid_new_over_reference']} of it, at most {KID_PASS_FACTOR}), calls {calls_new} against "
                        f"{calls_ref}"), checks
    if checks["null_counts"] and checks["null_contact"]:
        return "null", (f"counts right within {NULL_COUNTS_WITHIN} of the reference's ({diff:+d}) with contact {new['contact']} "
                        f"(at least {NULL_CONTACT_MIN}): retries buy what four tries already buy"), checks
    return "inconclusive", ("a trade: counts right {n} ({d:+d} against the reference), contact {c}, KID {kn} against {kr} ({q} of "
                            "it), calls {cn} against {cr}").format(n=new["counts_right"], d=diff, c=new["contact"], kn=kn, kr=kr,
                                                                   q=checks["kid_new_over_reference"], cn=calls_new,
                                                                   cr=calls_ref), checks


def cmd_read(args):
    import exp_f_blind as eb
    import exp_f_common as fc
    import paper1_count_read as pcr
    import paper1_sample as ps
    folder = resolve(args.run)
    out_path = folder / "blind-read.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    quality = json.loads(QUALITY_FILE.read_text())
    kid = {s: quality["sets"][s]["kid_vs_real"] for s in SETS}
    calls_new = quality["compute"][NEW_SET]["network_calls_per_picture"]
    calls_ref = quality["compute"][REF_SET]["network_calls_per_picture"]
    key = json.loads((folder / "key.json").read_text())["key"]
    assignment = json.loads((folder / "lists.json").read_text())["assignment"]
    by_list, problems = {}, []
    for name, pictures in assignment.items():
        path = folder / "calls" / f"calls-{name}.csv"
        if not path.is_file():
            problems.append(f"{path.name} missing")
            continue
        rows = da.read_csv(path)
        got = [r["picture"] for r in rows]
        if sorted(got) != sorted(pictures) or len(set(got)) != len(got):
            problems.append(f"{path.name}: pictures differ from {name}.txt ({len(got)} rows, {len(pictures)} listed)")
        bad = [r["picture"] for r in rows if not da.well_formed(r)]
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
    ent = {s: {(e["count"], e["seed"]): e for e in key if s in e["sets"]} for s in SETS}
    if any(sorted(v) != sorted(cs) for v in ent.values()) or len(cs) != 626:
        raise SystemExit("a set does not cover the 626 cases")
    yes = lambda c, f: c[f] == "yes"  # noqa: E731
    out = {"sheet": str(folder), "cases": len(cs),
           "call_rule": "list reviewer's call; contact = touching yes; counts right = (red_count, blue_count) == (k, k); a picture shared "
                        "by both sets counts for both; overlap calls for agreement and their lists' control accuracy only", "sets": {}}
    vec = {}
    for s in SETS:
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
                          "wrong_split": kinds.count("wrong split"),
                          "counts_right_and_contact": sum(a and b for a, b in zip(vec[s]["counts"], vec[s]["contact"])),
                          "pictures_shared_with_the_other_set": sum(ent[s][k]["row"] == SAME_ROW for k in cs)}
    m_contact = fc.mcnemar(vec[NEW_SET]["contact"], vec[REF_SET]["contact"])
    m_counts = fc.mcnemar(vec[NEW_SET]["counts"], vec[REF_SET]["counts"])
    n, r = out["sets"][NEW_SET], out["sets"][REF_SET]
    word, why, checks = outcome(n, r, kid[NEW_SET], kid[REF_SET], calls_new, calls_ref)
    out["outcome"] = {"word": word, "why": why, "checks": checks,
                      "counts_right": {"new": n["counts_right"], "reference": r["counts_right"]},
                      "contact": {"new": n["contact"], "reference": r["contact"]},
                      "kid_x1000": {NEW_SET: kid[NEW_SET], REF_SET: kid[REF_SET], "source": str(QUALITY_FILE)},
                      "network_calls_per_picture": {NEW_SET: calls_new, REF_SET: calls_ref, "source": str(QUALITY_FILE)},
                      "bar": {"fail": f"counts right (new) more than {FAIL_COUNTS_BELOW} below the reference's, or contact (new) < "
                                      f"{FAIL_CONTACT_BELOW}",
                              "pass": f"counts right (new) >= {PASS_COUNTS_MIN} and >= reference + {PASS_COUNTS_ABOVE}; contact (new) >= "
                                      f"{PASS_CONTACT_MIN}; KID (new) <= {KID_PASS_FACTOR} x KID (reference); calls per picture "
                                      "(new) <= reference's",
                              "null": f"counts right (new) within {NULL_COUNTS_WITHIN} of the reference's and contact (new) >= "
                                      f"{NULL_CONTACT_MIN}",
                              "inconclusive": "anything else, reported as a trade", "order": "fail, pass, null, inconclusive",
                              "source": "artifacts/notes/paper-1-investigation/review-experiment-designs.md, D10 second part "
                                        "(commit a51c4eff)"},
                      "prediction_deciding_nothing": PREDICTION}
    out["mcnemar_deciding_nothing"] = {
        "contact": {"only_new": m_contact["only_a"], "only_reference": m_contact["only_b"], "p_new_better": m_contact["p_a_better"],
                    "p_reference_better": m_contact["p_b_better"]},
        "counts_right": {"only_new": m_counts["only_a"], "only_reference": m_counts["only_b"], "p_new_better": m_counts["p_a_better"],
                         "p_reference_better": m_counts["p_b_better"]}}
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
    out["control"] = {"source": str(cy.F08_TRUTH), "pictures": len(ctl), "right": hits, "accuracy": round(hits / len(ctl), 4),
                      "interval_exact": cy.interval(hits, len(ctl)),
                      "touching_truth": {"n": len(tt), "called_touching": sum(right(e, calls[e["picture"]]) for e in tt)},
                      "apart_truth": {"n": len(ta), "called_apart": sum(right(e, calls[e["picture"]]) for e in ta)},
                      "blended_yes": sum(yes(calls[e["picture"]], "blended") for e in ctl),
                      "counts_right_deciding_nothing": {"right": chits, "accuracy": round(chits / len(ctl), 4),
                                                        "interval_exact": cy.interval(chits, len(ctl))},
                      "per_list": per_list, "flagged_lists": [nm for nm, v in per_list.items() if v["flagged_below_0_85"]],
                      "flag_rule": f"list control contact accuracy below {CONTROL_FLAG}; reported, does not change the outcome"}
    row_of = {e["picture"]: e["row"] for e in key}
    count_of = {e["picture"]: e["count"] for e in key}
    both = sorted(p for p in second if p in calls)
    same = {"touching": lambda p: calls[p]["touching"] == second[p]["touching"],
            "blended": lambda p: calls[p]["blended"] == second[p]["blended"],
            "counts_right": lambda p: (cx.kind(calls[p], count_of[p], eb.to_int) == "right")
            == (cx.kind(second[p], count_of[p], eb.to_int) == "right"),
            "red_blue_pair": lambda p: all(eb.to_int(calls[p][f]) == eb.to_int(second[p][f]) for f in NUMBERS)}
    out["overlap_agreement"] = {"pictures": len(both), **{f"same_{nm}": sum(f(p) for p in both) for nm, f in same.items()},
                                "per_row": {rw: {"pictures": sum(row_of[p] == rw for p in both),
                                                 **{f"same_{nm}": sum(row_of[p] == rw and f(p) for p in both) for nm, f in same.items()}}
                                            for rw in ROWS + (CTL,)}}
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    pix = {}
    for s in SETS:
        p = ps.contact(pcr.load_paths([ent[s][k]["path"] for k in cs]), empty).numpy().astype(bool)
        b = np.asarray(vec[s]["contact"], bool)
        pix[s] = {"pixel_contact": int(p.sum()), "pixel_yes_blind_yes": int((p & b).sum()), "pixel_yes_blind_no": int((p & ~b).sum()),
                  "pixel_no_blind_yes": int((~p & b).sum()), "pixel_no_blind_no": int((~p & ~b).sum())}
    out["pixel_rule_for_reference_deciding_nothing"] = pix
    out["stage1"] = {k: v for k, v in json.loads(STAGE1.read_text()).items()
                     if k in ("agreement", "finished_fail", "flagged", "flagged_share", "go")}
    fc.write_json(out_path, out)
    print(json.dumps({k: out[k] for k in ("sets", "outcome", "mcnemar_deciding_nothing", "overlap_agreement")}, indent=1), flush=True)
    print(json.dumps({k: out["control"][k] for k in ("right", "accuracy", "interval_exact", "flagged_lists")}), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for stage in ("quality", "items", "build", "lists", "recheck", "read"):
        sub.add_parser(stage).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"quality": cmd_quality, "items": cmd_items, "build": cmd_build, "lists": cmd_lists, "recheck": cmd_recheck,
     "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
