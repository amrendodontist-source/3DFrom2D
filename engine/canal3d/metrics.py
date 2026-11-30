"""Clinical measurements on a canal centreline (2D or 3D polyline, mm)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class CanalMetrics:
    length_mm: float  # along the canal, orifice to apex
    straight_mm: float  # straight line orifice to apex
    schneider_deg: float  # Schneider angle
    deviation_point_mm: float  # distance along canal where curvature starts
    radius_mm: float  # radius of the circle fitted to the curved part
    max_curvature_per_mm: float

    def as_dict(self) -> dict:
        return {k: round(v, 3) for k, v in asdict(self).items()}


def arc_length(points: np.ndarray) -> np.ndarray:
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def _fit_line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centre = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centre)
    direction = vt[0]
    if np.dot(direction, points[-1] - points[0]) < 0:
        direction = -direction
    return centre, direction


def _fit_circle(points: np.ndarray) -> tuple[float, float]:
    """Fit a circle in the best plane through the points.

    Returns (radius, rms geometric residual including out-of-plane error).
    """
    if len(points) < 4:
        return float("inf"), 0.0
    centre = points.mean(axis=0)
    q = points - centre
    out_of_plane = np.zeros(len(q))
    if points.shape[1] == 3:
        _, _, vt = np.linalg.svd(q)
        out_of_plane = q @ vt[2]
        q = q @ vt[:2].T
    # Kasa algebraic fit: x^2 + y^2 + D x + E y + F = 0
    A = np.column_stack([q[:, 0], q[:, 1], np.ones(len(q))])
    b = -(q[:, 0] ** 2 + q[:, 1] ** 2)
    (D, E, F), *_ = np.linalg.lstsq(A, b, rcond=None)
    r2 = D * D / 4 + E * E / 4 - F
    if r2 <= 0:
        return float("inf"), float("inf")
    r = float(np.sqrt(r2))
    radial = np.hypot(q[:, 0] + D / 2, q[:, 1] + E / 2) - r
    return r, float(np.sqrt(np.mean(radial**2 + out_of_plane**2)))


def _line_residual(points: np.ndarray) -> tuple[np.ndarray, float]:
    centre, axis = _fit_line(points)
    rel = points - centre
    perp = rel - np.outer(rel @ axis, axis)
    return axis, float(np.sum(perp**2))


def _curvature(points: np.ndarray, s: np.ndarray) -> np.ndarray:
    d1 = np.gradient(points, s, axis=0)
    d2 = np.gradient(d1, s, axis=0)
    if points.shape[1] == 2:
        num = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    else:
        num = np.linalg.norm(np.cross(d1, d2), axis=1)
    den = np.linalg.norm(d1, axis=1) ** 3
    return num / np.maximum(den, 1e-9)


ARC_WEIGHT = 3.0


def measure(points: np.ndarray, min_straight_fraction: float = 0.2) -> CanalMetrics:
    """Compute length and curvature measures.

    The canal is modelled as a straight coronal part followed by a circular
    arc (Schneider 1971; Pruett et al. 1997). Every candidate deviation point
    is tried and the split that best fits "line, then arc" is kept, which is
    much more stable against tracing noise than a fixed distance threshold.

    Schneider angle: between the line fitted to the straight coronal part and
    the line from the deviation point to the apex.
    Radius: of the circle fitted from the deviation point to the apex.
    """
    p = np.asarray(points, dtype=float)
    s = arc_length(p)
    length = float(s[-1])
    straight = float(np.linalg.norm(p[-1] - p[0]))
    n = len(p)

    whole_axis, whole_res = _line_residual(p)
    best = (whole_res, n - 1, whole_axis, float("inf"))
    lo = max(int(n * min_straight_fraction), 2)
    stride = max(1, n // 200)
    for k in range(lo, n - 4, stride):
        axis, res_line = _line_residual(p[: k + 1])
        r, rms_arc = _fit_circle(p[k:])
        # The arc has more free parameters than the line, so it soaks up
        # tracing noise and pulls the split too far coronally. Weighting the
        # arc residual by 3 removed that bias on simulated canals (see
        # docs/accuracy.md).
        cost = res_line + ARC_WEIGHT * rms_arc**2 * (n - k)
        if cost < best[0]:
            best = (cost, k, axis, r)
    _, dev_idx, axis, radius = best

    kappa = _curvature(p, s)
    trim = max(3, n // 50)
    max_k = float(kappa[trim:-trim].max()) if n > 2 * trim else float(kappa.max())

    to_apex = p[-1] - p[dev_idx]
    if dev_idx >= n - 1 or np.linalg.norm(to_apex) < 1e-6:
        schneider = 0.0
    else:
        cosang = np.dot(axis, to_apex) / np.linalg.norm(to_apex)
        schneider = float(np.degrees(np.arccos(np.clip(cosang, -1, 1))))
    # A barely bent canal: report it as straight rather than a noisy angle.
    if schneider < 2.0:
        schneider, radius, dev_idx = 0.0, float("inf"), n - 1

    return CanalMetrics(
        length_mm=length,
        straight_mm=straight,
        schneider_deg=schneider,
        deviation_point_mm=float(s[dev_idx]),
        radius_mm=radius,
        max_curvature_per_mm=max_k,
    )
