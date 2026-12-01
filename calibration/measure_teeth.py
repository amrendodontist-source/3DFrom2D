"""Measure every tooth on extracted-tooth films: outline, longest length (Feret), axis.

Usage: python3 measure_teeth.py out_dir film1.jpg film2.jpg ...
Writes out_dir/teeth.json and out_dir/sheet.jpg (numbered overlay of all films).
"""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull

MM_PER_PX = 0.0148  # Vatech HD sensor pixel pitch; these JPGs are native 2215 x 1605


def otsu(v):
    h, e = np.histogram(v, 256, (0, 256))
    p = h / h.sum()
    w = np.cumsum(p)
    m = np.cumsum(p * np.arange(256))
    mt = m[-1]
    s = (mt * w - m) ** 2 / (w * (1 - w) + 1e-12)
    return int(np.argmax(s))


def teeth_in(path):
    g = np.asarray(Image.open(path).convert("L"), float)
    H, W = g.shape
    sm = ndi.gaussian_filter(g, 4)
    # the cut corners of the sensor are pure black and would skew the threshold
    valid = sm > 8
    t = otsu(sm[valid])
    mask = sm > t
    mask = ndi.binary_opening(mask, iterations=3)
    mask = ndi.binary_fill_holes(mask)
    lab, n = ndi.label(mask)
    out = []
    for k in range(1, n + 1):
        comp = lab == k
        area = comp.sum()
        if area < 40000:
            continue
        ys, xs = np.nonzero(comp)
        edge_px = (comp[0].sum() + comp[-1].sum() + comp[:, 0].sum() + comp[:, -1].sum())
        # outline points for the hull
        er = comp & ~ndi.binary_erosion(comp)
        by, bx = np.nonzero(er)
        pts = np.column_stack([bx, by]).astype(float)
        hull = pts[ConvexHull(pts).vertices]
        d = np.sqrt(((hull[:, None, :] - hull[None, :, :]) ** 2).sum(-1))
        i, j = np.unravel_index(np.argmax(d), d.shape)
        feret = d[i, j]
        # width across the long axis
        ax = (hull[j] - hull[i]) / feret
        nrm = np.array([-ax[1], ax[0]])
        proj = pts @ nrm
        width = proj.max() - proj.min()
        mean_in = float(g[comp].mean())
        out.append(dict(
            area_mm2=round(area * MM_PER_PX ** 2, 1),
            length_mm=round(feret * MM_PER_PX, 2),
            width_mm=round(width * MM_PER_PX, 2),
            ends_px=[hull[i].round(1).tolist(), hull[j].round(1).tolist()],
            touches_edge=bool(edge_px > 30),
            mean_gray=round(mean_in, 1),
            centroid_px=[round(float(xs.mean()), 1), round(float(ys.mean()), 1)],
            outline=er,
        ))
    return g, t, out


def main():
    od = sys.argv[1]
    films = sys.argv[2:]
    tiles, rows = [], []
    letter = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 40)
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 30)
    except OSError:
        font = small = ImageFont.load_default()
    for fi, f in enumerate(films, 1):
        g, t, teeth = teeth_in(f)
        rgb = Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)).convert("RGB")
        ov = np.asarray(rgb).copy()
        for tt in teeth:
            ov[ndi.binary_dilation(tt.pop("outline"), iterations=3)] = (255, 90, 0)
        im = Image.fromarray(ov)
        d = ImageDraw.Draw(im)
        for tt in teeth:
            L = next(letter)
            tt["label"] = f"{fi}{L}"
            (x0, y0), (x1, y1) = tt["ends_px"]
            d.line([x0, y0, x1, y1], fill=(0, 200, 255), width=5)
            cx, cy = tt["centroid_px"]
            note = f"{fi}{L}  {tt['length_mm']:.1f} mm" + ("  (cut by edge)" if tt["touches_edge"] else "")
            d.text((cx - 150, cy - 20), note, fill=(255, 255, 0), font=font, stroke_width=3, stroke_fill=(0, 0, 0))
        d.text((20, 15), f"Film {fi}  {f.split('/')[-1][9:32]}", fill=(255, 255, 255), font=small, stroke_width=3, stroke_fill=(0, 0, 0))
        im.thumbnail((520, 520))
        tiles.append(im)
        rows.append(dict(film=fi, file=f.split("/")[-1], threshold=t, teeth=teeth))
    cols = 5
    tw = max(t.size[0] for t in tiles)
    th = max(t.size[1] for t in tiles)
    sheet = Image.new("RGB", (cols * tw, ((len(tiles) + cols - 1) // cols) * th), (40, 40, 40))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols) * tw + (tw - t.size[0]) // 2, (k // cols) * th + (th - t.size[1]) // 2))
    sheet.save(f"{od}/sheet.jpg", quality=85)
    json.dump(rows, open(f"{od}/teeth.json", "w"), indent=1)
    for r in rows:
        for tt in r["teeth"]:
            print(r["film"], tt["label"], tt["length_mm"], tt["width_mm"], tt["area_mm2"], "EDGE" if tt["touches_edge"] else "", tt["mean_gray"])


if __name__ == "__main__":
    main()
