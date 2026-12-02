# Calibration on extracted teeth

Scripts used to check the tracer against extracted teeth imaged on the Vatech HD size 1.5 sensor
(0.0148 mm per pixel; the teeth lie on the sensor, so no magnification correction).

| Script | What it does |
|---|---|
| `measure_teeth.py out_dir film.jpg ...` | Finds every tooth on a film (Otsu threshold on a dark background), measures its longest straight length and width, and writes `teeth.json` plus a numbered overlay sheet. |
| `landmarks.py out_dir N:film.jpg ...` | Finds cusp tips and root tips on each tooth, used as the two clicks for the tracer. |
| `trace_film.js spec.json` | Opens `tracer/index.html` in headless Chromium, makes the clicks in `spec.json` and prints the canal table, then saves a screenshot of the film with the traces. |

Films are not stored in this repository. Results of each run are kept with the project files, not here.

## Run 1 (2026-12-01): 13 films, 9 teeth

Canal length = cusp tip to orifice (straight) plus orifice to apex (traced). The tooth length is the
longest straight length of the outline.

| Film | Tooth | Tooth length on film (mm) | Canal lengths (mm) |
|---|---|---|---|
| 1 | small molar, hooked root | 15.9 | D 17.3 |
| 4 | lower molar, 2 roots | 23.4 | M 22.5, D 23.7 |
| 6 | upper molar | 20.3 | P 21.7 |
| 7 | upper molar, 3 roots | 20.5 | MB 21.0, DB 17.7 (one correction click: DB and P roots overlap), P 20.2 |
| 8 | molar, hooked root | 20.5 | D 18.1 |
| 10 | small incisor with radiopaque disk | 16.2 | 16.3 |
| 11 | molar | 21.0 | MB 18.6, P 21.0 |
| 13 | tooth with ring at root end / 2-rooted premolar | 16.8 / 20.7 | 17.2 / B 20.3, P 20.8 |

Not traced: film 2 (same tooth as film 1), films 3, 9 and 12 (crown or apex cut by the film edge),
film 5 (tooth partly hidden by the holder edge). Pending: caliper lengths of each tooth to compare.

Regression check on the clinical canine films (untreated and obturated): 29.4 mm and 28.6 mm, unchanged
from the previous tracer version.
