"""Find cusp tips and root tips on each segmented tooth, for driving the tracer.

Usage: python3 landmarks.py out_dir film_index:file ...
Uses the same segmentation as measure_teeth.py. Writes out_dir/landmarks.json and out_dir/landmarks.jpg.
"""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure_teeth import MM_PER_PX, teeth_in  # noqa: E402

MM = 1 / MM_PER_PX


def clusters(lat, gap):
    order = np.argsort(lat)
    groups, cur = [], [order[0]]
    for a, b in zip(order[:-1], order[1:]):
        if lat[b] - lat[a] > gap:
            groups.append(cur)
            cur = []
        cur.append(b)
    groups.append(cur)
    return groups


def landmarks(g, tooth, comp):
    (x0, y0), (x1, y1) = tooth["ends_px"]
    ax = np.array([x1 - x0, y1 - y0], float)
    L = np.hypot(*ax)
    ax /= L
    nrm = np.array([-ax[1], ax[0]])
    ys, xs = np.nonzero(comp)
    s_all = (xs - x0) * ax[0] + (ys - y0) * ax[1]
    # the crown end is the brighter end (enamel)
    a = g[ys[s_all < 0.25 * L], xs[s_all < 0.25 * L]].mean()
    b = g[ys[s_all > 0.75 * L], xs[s_all > 0.75 * L]].mean()
    if b > a:  # flip so that s runs crown -> root
        x0, y0, x1, y1 = x1, y1, x0, y0
        ax = -ax
        nrm = -nrm
    er = comp & ~ndi.binary_erosion(comp)
    by, bx = np.nonzero(er)
    s = (bx - x0) * ax[0] + (by - y0) * ax[1]
    lat = (bx - x0) * nrm[0] + (by - y0) * nrm[1]
    smax, smin = s.max(), s.min()
    # root tips: boundary points in the last quarter, grouped across the root
    sel = np.nonzero(s > smax - 0.22 * (smax - smin))[0]
    apices = []
    for grp in clusters(lat[sel], 0.6 * MM):
        idx = sel[grp]
        k = idx[np.argmax(s[idx])]
        if smax - s[k] > 0.3 * (smax - smin):
            continue
        # step 0.4 mm back inside the root so the trace ends in the canal, not on the root surface
        p = np.array([bx[k], by[k]], float) - ax * 0.4 * MM
        apices.append(dict(px=p.round(1).tolist(), lat=float(lat[k]), depth_mm=float((s[k] - smin) / MM)))
    # cusp tips: local minima of the crown outline (lowest point per 0.3 mm strip across the tooth)
    sel = np.nonzero(s < smin + 3.0 * MM)[0]
    bins = np.round(lat[sel] / (0.3 * MM)).astype(int)
    prof = {}
    for idx, bn in zip(sel, bins):
        if bn not in prof or s[idx] < s[prof[bn]]:
            prof[bn] = idx
    keys = sorted(prof)
    vals = [s[prof[k]] for k in keys]
    cusps = []
    for m in range(len(keys)):
        lo, hi = max(0, m - 5), min(len(keys), m + 6)
        if vals[m] == min(vals[lo:hi]) and vals[m] < smin + 2.0 * MM:
            k = prof[keys[m]]
            cusps.append(dict(px=[float(bx[k]), float(by[k])], lat=float(lat[k])))
    return dict(axis=ax.tolist(), crown_end=[float(x0), float(y0)], apices=apices, cusps=cusps)


def main():
    od = sys.argv[1]
    out, tiles = [], []
    for arg in sys.argv[2:]:
        fi, f = arg.split(":", 1)
        g, t, teeth = teeth_in(f)
        im = Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)).convert("RGB")
        d = ImageDraw.Draw(im)
        for ti, tooth in enumerate(teeth):
            comp = tooth.pop("outline")
            comp = ndi.binary_fill_holes(ndi.binary_dilation(comp, iterations=2))
            if tooth["touches_edge"] and tooth["area_mm2"] < 40:
                continue
            lm = landmarks(g, tooth, comp)
            lm.update(film=int(fi), tooth=ti, length_mm=tooth["length_mm"], touches_edge=tooth["touches_edge"])
            out.append(lm)
            for a in lm["apices"]:
                x, y = a["px"]
                d.ellipse([x - 18, y - 18, x + 18, y + 18], outline=(0, 255, 0), width=6)
            for c in lm["cusps"]:
                x, y = c["px"]
                d.ellipse([x - 18, y - 18, x + 18, y + 18], outline=(255, 0, 255), width=6)
        d.text((20, 20), f"Film {fi}", fill=(255, 255, 0))
        im.thumbnail((420, 420))
        tiles.append(im)
    cols = 4
    W = max(t.size[0] for t in tiles)
    H = max(t.size[1] for t in tiles)
    sheet = Image.new("RGB", (cols * W, ((len(tiles) + cols - 1) // cols) * H), (40, 40, 40))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols) * W, (k // cols) * H))
    sheet.save(f"{od}/landmarks.jpg", quality=80)
    json.dump(out, open(f"{od}/landmarks.json", "w"), indent=1)
    for lm in out:
        print(lm["film"], lm["tooth"], lm["length_mm"], "apices", [[round(v) for v in a["px"]] for a in lm["apices"]],
              "cusps", [[round(v) for v in c["px"]] for c in lm["cusps"]])


if __name__ == "__main__":
    main()
