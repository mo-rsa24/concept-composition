import json, csv, glob, os
P = "/datasets/mmolefe/poe_repair_min/paper1/"
def calls(d):
    out = {}
    for f in sorted(glob.glob(P + d + "/calls/calls-list-*.csv")):
        if os.path.basename(f).startswith("calls-list-o"):
            continue
        for r in csv.DictReader(open(f)):
            out.setdefault(r["picture"], r)
    return out
def table(d, row, sets_name=None):
    """seed -> dict(path, count, red, blue, blended, occ) for one version in a blind round"""
    k = json.load(open(P + d + "/key.json"))["key"]
    c = calls(d)
    pics = None
    if sets_name:
        pics = {e["picture"] for e in json.load(open(P + d + "/sets.json"))[sets_name]}
    res = {}
    for e in k:
        if pics is not None:
            if e["picture"] not in pics: continue
        elif e["row"] != row: continue
        r = c.get(e["picture"])
        if r is None: continue
        res[(e["count"], e["seed"])] = dict(path=e["path"], count=e["count"], red=int(r["red_count"]), blue=int(r["blue_count"]),
                              blended=r["blended_band"], occ=r["occlusion_correct"])
    return res
VERSIONS = {
 "methodA": ("paper1-p1ad-blind-626", "methodA", None),
 "b442": ("paper1-p1af-blind-626", "centre_repair", None),
 "b442_best4": ("paper1-p1aq-blind-626", None, "b442_best_of_4"),
 "methodA_best4": ("paper1-p1aq-blind-626", None, "best_of_4"),
 "joint_repair": ("paper1-p1aq-blind-626", None, "joint_repair"),
}
def right(t): return t["red"] == t["count"] and t["blue"] == t["count"]
