import sys, json, collections
sys.path.insert(0, sys.argv[1]); out = sys.argv[2]
from blind import *
from PIL import Image, ImageDraw, ImageFont
import matplotlib; fp = matplotlib.get_data_path() + "/fonts/ttf/"
f = ImageFont.truetype(fp + "DejaVuSans.ttf", 13); fb = ImageFont.truetype(fp + "DejaVuSans-Bold.ttf", 14)
b = table(*VERSIONS["b442"])
keys = sorted(b)  # (count, seed)
wrong = [k for k in keys if not right(b[k])]
few = [k for k in wrong if b[k]["red"] + b[k]["blue"] < 2 * k[0]]
many = [k for k in wrong if b[k]["red"] + b[k]["blue"] > 2 * k[0]]
apart = [k for k in keys if b[k]["occ"] == ""]
unclean = [k for k in keys if b[k]["occ"] == "no"]
stats = dict(wrong=len(wrong), fewer=len(few), more=len(many), same_total_swapped=len(wrong) - len(few) - len(many),
             apart=len(apart), unclean=len(unclean),
             wrong_by_count={c: sum(1 for k in wrong if k[0] == c) for c in (1, 2, 3)},
             few_by_count={c: sum(1 for k in few if k[0] == c) for c in (1, 2, 3)},
             apart_by_count={c: sum(1 for k in apart if k[0] == c) for c in (1, 2, 3)})
print(json.dumps(stats))
def pick(lst, per=3):
    res = []
    for c in (1, 2, 3):
        res += [k for k in lst if k[0] == c][:per]
    return res
rows = [("too few objects", pick(few)), ("too many objects", pick(many)),
        ("red and blue drawn apart", pick(apart)), ("meet, but not cleanly in front", pick(unclean))]
N = max(len(r[1]) for r in rows)
T, LW, HEAD, CAP, FOOT = 128, 250, 50, 34, 64
W = LW + T * N; H = HEAD + (T + CAP + 32) * len(rows) + FOOT
im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
d.text((8, 6), "Where the best single-try version (B442) still fails, called blind. Each row: the first such cases in seed order, up to 3 per asked count.", font=fb, fill="black")
d.text((8, 26), "Chosen by failure kind (that is the point of the figure), then by seed order within it, never by how the picture looks.", font=f, fill="black")
for i, (name, lst) in enumerate(rows):
    y = HEAD + i * (T + CAP + 32)
    d.text((8, y + T // 2 - 8), name, font=fb, fill="black")
    for j, (c, s) in enumerate(lst):
        e = b[(c, s)]
        d.text((LW + j * T + 3, y), f"asked {c}+{c}", font=f, fill="#333333"); d.text((LW + j * T + 3, y + 14), f"seed {s}", font=f, fill="#333333")
        im.paste(Image.open(e["path"]).convert("RGB").resize((T, T), Image.NEAREST), (LW + j * T, y + 32))
        d.text((LW + j * T + 3, y + 32 + T + 1), f"red {e['red']} blue {e['blue']}", font=f, fill="#1a7f1a" if right(e) else "#c0392b")
        met = {"": "apart", "no": "meet, unclean", "yes": "meet"}[e["occ"]]
        d.text((LW + j * T + 3, y + 32 + T + 16), met, font=f, fill="#333333")
s = stats
d.text((8, H - FOOT + 6), f"Of 626 B442 pictures: counts wrong {s['wrong']} (too few {s['fewer']}, too many {s['more']}, right total but wrong split {s['same_total_swapped']}); "
       f"red and blue apart {s['apart']}; meet but unclean {s['unclean']}.", font=f, fill="black")
d.text((8, H - FOOT + 24), f"Counts wrong by asked count 1/2/3: {s['wrong_by_count'][1]}/{s['wrong_by_count'][2]}/{s['wrong_by_count'][3]} of 134/236/256. Calls: blind round P1-af, "
       "/datasets/mmolefe/poe_repair_min/paper1/paper1-p1af-blind-626/.", font=f, fill="black")
im.save(out); print(im.size)
