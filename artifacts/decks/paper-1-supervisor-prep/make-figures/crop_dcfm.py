import pymupdf as fitz, sys
src, out = sys.argv[1], sys.argv[2]
d = fitz.open(src)
crops = {
 "dcfm-fig3-toy-missing-mode.png": (3, (303, 63, 546, 321)),
 "dcfm-fig4-method-overview.png": (5, (50, 62, 546, 297)),
 "dcfm-fig5-novel-digits.png": (5, (348, 503, 547, 573)),
 "dcfm-table1-colored-mnist-fid.png": (6, (50, 175, 293, 333)),
 "dcfm-fig8-generated-xrays.png": (7, (60, 527, 285, 675)),
 "dcfm-fig9-xray-fid-vs-utility.png": (7, (312, 60, 537, 297)),
}
for name, (p, r) in crops.items():
    pix = d[p].get_pixmap(matrix=fitz.Matrix(4, 4), clip=fitz.Rect(*r))
    pix.save(f"{out}/{name}"); print(name, pix.width, pix.height)
