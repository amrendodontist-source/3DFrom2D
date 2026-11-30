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
    args = ap.parse_args()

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


if __name__ == "__main__":
    main()
