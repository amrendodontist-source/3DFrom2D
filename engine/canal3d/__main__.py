"""Command line: python -m canal3d case.json [--out canal.json]

Prints the 3D measurements next to the 2D ones from each single film, so
the effect of a canal curving toward or away from the beam is visible.
"""

from __future__ import annotations

import argparse
import json

from .case import load_case
from .geometry import reconstruct
from .metrics import measure


def main() -> None:
    ap = argparse.ArgumentParser(prog="canal3d")
    ap.add_argument("case", help="case JSON file with traced points")
    ap.add_argument("--canal", help="canal name (MB, MB2, DB, P...) for a tracings.json from the Canal Tracer")
    ap.add_argument("--out", help="write the 3D centreline and results to this JSON file")
    ap.add_argument("--tooth", action="store_true",
                    help="tracings.json: align films by the canals themselves (sensor moved) and report every canal")
    args = ap.parse_args()

    if args.tooth:
        return whole_tooth(args.case)

    data, views = load_case(args.case, args.canal)
    rec = reconstruct(views)
    m3 = measure(rec.points)

    print(f"Tooth: {data.get('tooth', '-')}")
    print(f"{'':22}{'length':>9}{'Schneider':>11}{'radius':>9}")
    for v in views:
        m2 = measure(v.points)
        print(f"2D {v.label[:19]:19}{m2.length_mm:8.2f}mm{m2.schneider_deg:9.1f}°{m2.radius_mm:8.1f}mm")
    print(f"{'3D reconstruction':22}{m3.length_mm:8.2f}mm{m3.schneider_deg:9.1f}°{m3.radius_mm:8.1f}mm")
    print(f"View agreement (RMS): {rec.residual_mm:.2f} mm")
    for w in rec.warnings:
        print(f"Warning: {w}")

    if args.out:
        out = {
            "tooth": data.get("tooth"),
            "metrics_3d": m3.as_dict(),
            "residual_mm": rec.residual_mm,
            "warnings": rec.warnings,
            "centreline_mm": rec.points.round(3).tolist(),
        }
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


def whole_tooth(path: str) -> None:
    import numpy as np

    from .register import reconstruct_tooth

    data = json.loads(open(path).read())
    lr = data.get("roots_run") == "left-right"
    films, angles, known = [], [], {}
    for v in data["views"]:
        s = v["mm_per_pixel"]
        f = {}
        for n, pts in (v.get("canals_px") or {}).items():
            if len(pts) >= 3:
                p = np.asarray(pts, float) * s
                f[n] = p[:, ::-1] if lr else p
        films.append(f)
        angles.append(float(v["angle_deg"]))
        known.update({k: x for k, x in (v.get("known_mm") or {}).items() if x})
    res, poses = reconstruct_tooth(films, angles)
    for i, (v, p) in enumerate(zip(data["views"], poses)):
        print(f"Film {i + 1} {v['image']}: angle {angles[i]:+.0f}°, rotated {p['rotation_deg']:+.1f}°, "
              f"scale {p['scale']:.3f}, shift {p['shift_x_mm']:+.2f}/{p['shift_y_mm']:+.2f} mm")
    print(f"{'canal':8}{'3D mm':>8}{'true':>8}{'diff':>8}{'Schneider':>11}")
    for n, rec in res.items():
        m = measure(rec.points)
        k = known.get(n)
        diff = f"{m.length_mm - k:+8.2f}" if k else f"{'-':>8}"
        print(f"{n:8}{m.length_mm:8.2f}{(k or 0):8.1f}{diff}{m.schneider_deg:10.1f}°")


if __name__ == "__main__":
    main()
