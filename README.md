# 3DFROM2D

Measure root canal length and curvature in 3D from two or three periapical
radiographs taken at different horizontal angles.

**Research and teaching use only. Not a medical device.**

## Why

A single periapical film flattens the tooth. A canal that curves toward or
away from the beam (bucco-lingually) looks straight, so its curvature is
missed and its length is under-read. Taking the same tooth at 0° and 20°
(the familiar SLOB shift) lets us work out the depth of every point along
the canal and rebuild its 3D path.

## Plan

1. **Measurement engine** (this repo, `engine/`): traced canals on 2 or 3
   films in, 3D canal path, working length, Schneider angle and radius of
   curvature out. Tested on simulated canals: see [docs/accuracy.md](docs/accuracy.md).
2. **Extracted-tooth validation**: a tracing tool for JPG exports from the
   Vatech EzSensor HD (size 1.5) and a holder that keeps tooth and sensor still
   while the tube is rotated. Compare against files of known length.
3. **App** for Android, iOS and Windows: x-ray library, tracing, rotatable 3D
   view, PDF report.

## Canal Tracer

`tracer/index.html` is a single-page tool that opens in any browser. Load JPG or
uncompressed DICOM films (DICOM spacing is read from the file; patient fields are
never read), trace canals, enter known lengths, set each film's tube angle, and it
shows the 3D length live. Its saved `tracings.json` feeds the engine:

```
python -m canal3d tracings.json --canal MB
```

## How it works

See the docstring in [`engine/canal3d/geometry.py`](engine/canal3d/geometry.py).
In short: with the sensor fixed and the tube moved horizontally by angle θ,
a point at depth Z from the sensor shifts sideways by Z·tan θ on the film.
Matching points lie at the same height on every film, so for each height the
sideways position and the depth are solved by least squares across films.

Scale comes from `mm_per_pixel` or from a file of known length in the image,
which also cancels the cone's magnification. A small radiopaque marker fixed
to the sensor or holder lines the films up with each other.

## Try it

Needs Python 3.10+ and numpy.

```
cd engine
python examples/simulated_case.py      # writes examples/simulated_case.json
python -m canal3d examples/simulated_case.json
python -m pytest tests
python tools/accuracy_report.py        # regenerates docs/accuracy.md
```

The case file format is described in [`engine/canal3d/case.py`](engine/canal3d/case.py).

## Current limits

- Horizontal tube angles only, with the sensor held still between shots.
- A canal that turns back on itself vertically (an S-curve seen side on)
  needs a vertical-angle view, which is not supported yet. The engine warns.
- Tight apical curves (radius about 3 mm) read slightly straight and short.
