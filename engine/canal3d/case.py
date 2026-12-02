"""Load a measurement case: traced pixel points on JPG radiographs.

A case is a JSON file, for example:

{
  "tooth": "36 MB",
  "views": [
    {
      "image": "36_0deg.jpg",
      "angle_deg": 0,
      "mm_per_pixel": 0.0205,
      "marker_px": [512, 80],
      "canal_px": [[400, 120], [402, 180], ...]
    },
    {
      "image": "36_20M.jpg",
      "angle_deg": 20,
      "calibration": {"from_px": [350, 100], "to_px": [372, 960], "length_mm": 21.0},
      "marker_px": [515, 82],
      "canal_px": [[...]]
    }
  ]
}

Scale, per view, either:
  mm_per_pixel   direct value, or
  calibration    two points on an object of known length (e.g. a K-file
                 from rubber stop to tip). This also removes magnification.
                 Note: a file lying at an angle to the sensor looks shorter
                 in an angled view; place the calibration object flat
                 against the sensor or use the straight-on view's scale
                 for all views (set "scale_from": 0, the index of that view).

Registration: "marker_px" is a small radiopaque marker fixed to the sensor
or holder (a metal ball or a notch). Because it touches the sensor it does
not shift between views, so it lines all views up. If the holder keeps the
sensor perfectly still and the JPGs are not cropped, it can be omitted.

Image y grows downward in JPGs; canal points must run from orifice to apex.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .geometry import View


def _scale(view: dict) -> float | None:
    if "mm_per_pixel" in view:
        return float(view["mm_per_pixel"])
    cal = view.get("calibration")
    if cal:
        a = np.asarray(cal["from_px"], float)
        b = np.asarray(cal["to_px"], float)
        return float(cal["length_mm"]) / float(np.linalg.norm(b - a))
    return None


def _from_tracer(data: dict, canal: str | None) -> dict:
    """Convert a tracings.json saved by the Canal Tracer page (tracer/index.html)."""
    names = sorted({n for v in data["views"] for n in (v.get("canals_px") or {})})
    if canal is None:
        if len(names) != 1:
            raise ValueError(f"choose a canal with --canal, one of: {', '.join(names)}")
        canal = names[0]
    views = []
    for v in data["views"]:
        pts = (v.get("canals_px") or {}).get(canal) or []
        if len(pts) < 3:
            continue
        if data.get("roots_run") == "left-right":
            pts = [[p[1], p[0]] for p in pts]
            marker = v.get("marker_px")
            marker = [marker[1], marker[0]] if marker else None
        else:
            marker = v.get("marker_px")
        view = {"image": v["image"], "angle_deg": v["angle_deg"], "mm_per_pixel": v["mm_per_pixel"], "canal_px": pts}
        if marker:
            view["marker_px"] = marker
        views.append(view)
    return {"tooth": canal, "views": views}


def load_case(path: str | Path, canal: str | None = None) -> tuple[dict, list[View]]:
    data = json.loads(Path(path).read_text())
    if data.get("tool") == "canal-tracer":
        data = _from_tracer(data, canal)
    raw = data["views"]
    scales = [_scale(v) for v in raw]
    views = []
    for i, v in enumerate(raw):
        src = v.get("scale_from")
        scale = scales[src] if src is not None else scales[i]
        if scale is None:
            raise ValueError(f"view {i}: give mm_per_pixel, calibration or scale_from")
        px = np.asarray(v["canal_px"], float)
        if "marker_px" in v:
            px = px - np.asarray(v["marker_px"], float)
        views.append(
            View(points=px * scale, angle_deg=float(v["angle_deg"]), label=v.get("image", str(i)))
        )
    return data, views
