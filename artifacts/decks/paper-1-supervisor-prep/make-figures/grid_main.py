import sys, json
sys.path.insert(0, sys.argv[1]); out = sys.argv[2]
from blind import *
from PIL import Image, ImageDraw, ImageFont
split = json.load(open(P + "paper1-first-lone-red/split.json"))["evaluation"]
PER = 4
cols = [(k, s) for k in (1, 2, 3) for s in sorted(split[f"count-{k}"]["touching"])[:PER]]
tabs = {v: table(*VERSIONS[v]) for v in VERSIONS}
rows = [
 ("red expert alone", lambda k, s: (P + f"paper1-first-lone-red/count-{k}/{s:06d}.png", None)),
 ("blue expert alone", lambda k, s: (P + f"paper1-first-lone-blue/count-{k}/{s:06d}.png", None)),
 ("plain sum (no correction)", lambda k, s: (P + f"paper1-first-row-plainsum/count-{k}/{s:06d}.png", None)),
 ("Method A, 1 try (1x)", lambda k, s: (tabs["methodA"][(k, s)]["path"], tabs["methodA"][(k, s)])),
 ("best version B442, 1 try (1.06x)", lambda k, s: (tabs["b442"][(k, s)]["path"], tabs["b442"][(k, s)])),
 ("B442, best of 4 (4.2x)", lambda k, s: (tabs["b442_best4"][(k, s)]["path"], tabs["b442_best4"][(k, s)])),
 ("Method A, best of 4 (4x)", lambda k, s: (tabs["methodA_best4"][(k, s)]["path"], tabs["methodA_best4"][(k, s)])),
 ("joint model + repair (1.1x)", lambda k, s: (tabs["joint_repair"][(k, s)]["path"], tabs["joint_repair"][(k, s)])),
]
T, LW, HEAD, CAP, FOOT = 128, 270, 66, 34, 64
W = LW + T * len(cols); H = HEAD + (T + CAP) * len(rows) + FOOT
im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
try:
    f = ImageFont.truetype("DejaVuSans.ttf", 13); fb = ImageFont.truetype("DejaVuSans-Bold.ttf", 14)
except Exception:
    import matplotlib; fp = matplotlib.get_data_path() + "/fonts/ttf/"
    f = ImageFont.truetype(fp + "DejaVuSans.ttf", 13); fb = ImageFont.truetype(fp + "DejaVuSans-Bold.ttf", 14)
d.text((8, 6), "The same test cases drawn by every version. Columns: the first 4 touching test seeds for each asked count, in seed order (not chosen by result).", font=fb, fill="black")
for j, (k, s) in enumerate(cols):
    d.text((LW + j * T + 6, 28), f"asked {k}+{k}", font=f, fill="black"); d.text((LW + j * T + 6, 44), f"seed {s}", font=f, fill="black")
for i, (name, fn) in enumerate(rows):
    y = HEAD + i * (T + CAP)
    d.text((8, y + T // 2 - 8), name, font=fb, fill="black")
    for j, (k, s) in enumerate(cols):
        path, c = fn(k, s)
        im.paste(Image.open(path).convert("RGB").resize((T, T), Image.NEAREST), (LW + j * T, y))
        x0 = LW + j * T + 3
        if c is None:
            d.text((x0, y + T + 2), "not counted", font=f, fill="#777777")
            continue
        ok = right(c)
        d.text((x0, y + T + 1), f"red {c['red']} blue {c['blue']}", font=f, fill="#1a7f1a" if ok else "#c0392b")
        met = "meet" if c["occ"] else "apart"
        if c["occ"] == "no": met = "meet, unclean"
        if c["blended"] == "yes": met += ", purple"
        d.text((x0, y + T + 16), met, font=f, fill="#333333" if c["occ"] else "#c0392b")
d.text((8, H - FOOT + 6), "Labels under each picture are the blind reviewers' calls (green: both counts right; red: wrong). 'meet' = a red and a blue object touch; 'apart' = they do not.", font=f, fill="black")
d.text((8, H - FOOT + 24), "Calls from blind rounds P1-ad (Method A), P1-af (B442) and P1-aq (the rest). Lone and plain-sum pictures were never blind-counted. Compute relative to Method A in brackets.", font=f, fill="black")
d.text((8, H - FOOT + 42), "Pictures are 64x64 renders shown at 128x128. Source paths: each blind round's key.json under /datasets/mmolefe/poe_repair_min/paper1/.", font=f, fill="black")
im.save(out); print(im.size)
