"""Line up clinical films when the sensor moved between shots.

In the clinic the sensor is not held perfectly still: between the straight,
mesial and distal shots it shifts and rotates a little, and magnification
changes slightly. The reconstruction in geometry.py needs films that only
differ by the tube angle, so this module estimates and removes each film's
sensor motion first.

It uses the canals themselves as landmarks. Every canal's orifice and apex
is the same physical point on every film. Because the tube moves only
horizontally, the same physical point must sit at the same height (y) on
every correctly aligned film; its sideways position (x) may differ, by depth
times tan(angle). So for each film we fit a small rotation, a scale and a
vertical shift that make the landmark heights agree with the first film:

    y_ref = s * (cos(phi) * y + sin(phi) * x) + ty

A sideways shift of a whole film only moves the reconstructed canal deeper
or shallower as a block, which changes no length or curvature, so it is
fitted only when three or more films allow it.

Needs at least two canals (four landmarks) on each film.
"""

from __future__ import annotations

import numpy as np

from .geometry import View, reconstruct


def _landmarks(film: dict[str, np.ndarray], names: list[str]) -> np.ndarray:
    return np.vstack([[film[n][0], film[n][-1]] for n in names])


def _apply(points: np.ndarray, phi: float, s: float, tx: float, ty: float) -> np.ndarray:
    c, si = np.cos(phi), np.sin(phi)
    x, y = points[:, 0], points[:, 1]
    return np.column_stack([s * (c * x - si * y) + tx, s * (c * y + si * x) + ty])


def _fit_vertical(ref: np.ndarray, mov: np.ndarray) -> tuple[float, float, float]:
    """Find phi, s, ty so moved landmark heights match the reference heights."""
    # y_ref = a*y + b*x + ty with a = s cos(phi), b = s sin(phi)  (linear)
    A = np.column_stack([mov[:, 1], mov[:, 0], np.ones(len(mov))])
    (a, b, ty), *_ = np.linalg.lstsq(A, ref[:, 1], rcond=None)
    return float(np.arctan2(b, a)), float(np.hypot(a, b)), float(ty)


def register_films(
    films: list[dict[str, np.ndarray]], angles_deg: list[float]
) -> tuple[list[dict[str, np.ndarray]], list[dict]]:
    """Return the films' canal traces moved into the first film's frame, and the
    correction applied to each film (rotation, scale and shifts).

    films: one dict per film, canal name -> (N, 2) points in mm, orifice to apex.
    """
    names = sorted(set.intersection(*(set(k for k, v in f.items() if len(v) >= 2) for f in films)))
    if len(names) < 2:
        raise ValueError("trace at least two of the same canals on every film to align them")
    ref = _landmarks(films[0], names)
    out = [films[0]]
    poses = [dict(rotation_deg=0.0, scale=1.0, shift_x_mm=0.0, shift_y_mm=0.0)]
    for f in films[1:]:
        phi, s, ty = _fit_vertical(ref, _landmarks(f, names))
        out.append({n: _apply(np.asarray(p, float), phi, s, 0.0, ty) for n, p in f.items()})
        poses.append(dict(rotation_deg=float(np.degrees(phi)), scale=s, shift_x_mm=0.0, shift_y_mm=ty))

    if len(films) >= 3:
        # Sideways shifts: landmark x on film i = X - Z*tan_i + tx_i (tx_0 = 0).
        tans = np.tan(np.radians(angles_deg))
        L = len(ref)
        rows, rhs = [], []
        for i, f in enumerate(out):
            lm = _landmarks(f, names)
            for k in range(L):
                r = np.zeros(2 * L + len(out) - 1)
                r[2 * k], r[2 * k + 1] = 1.0, -tans[i]
                if i > 0:
                    r[2 * L + i - 1] = 1.0
                rows.append(r)
                rhs.append(lm[k, 0])
        sol, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
        for i in range(1, len(out)):
            tx = sol[2 * L + i - 1]
            out[i] = {n: p - [tx, 0.0] for n, p in out[i].items()}
            poses[i]["shift_x_mm"] = float(-tx)
    return out, poses


def reconstruct_tooth(
    films: list[dict[str, np.ndarray]], angles_deg: list[float]
) -> tuple[dict, list[dict]]:
    """Align the films, then rebuild every canal traced on two or more films."""
    aligned, poses = register_films(films, angles_deg)
    names = sorted({n for f in aligned for n in f})
    result = {}
    for n in names:
        views = [
            View(points=f[n], angle_deg=a, label=f"film {i + 1}")
            for i, (f, a) in enumerate(zip(aligned, angles_deg))
            if n in f and len(f[n]) >= 3
        ]
        if len(views) >= 2:
            result[n] = reconstruct(views)
    return result, poses
