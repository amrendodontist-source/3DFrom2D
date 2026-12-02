"""Write an example case file from a simulated canal: python examples/simulated_case.py"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from canal3d import project
from canal3d.synthetic import curved_canal

c = curved_canal(plane_deg=90, radius_mm=5, arc_deg=50)  # curve toward the beam
mm_per_px = 0.02
views = []
for a in [0, 20]:
    px = project(c, a) / mm_per_px + [600, 150]
    idx = np.linspace(0, len(px) - 1, 20).round().astype(int)
    views.append({"image": f"simulated_{a}deg.jpg", "angle_deg": a, "mm_per_pixel": mm_per_px,
                  "marker_px": [600, 150], "canal_px": px[idx].round(1).tolist()})
out = Path(__file__).with_name("simulated_case.json")
out.write_text(json.dumps({"tooth": "simulated, curve toward the beam", "views": views}, indent=1))
print(out)
