"""Projection model and 3D canal reconstruction from angled periapical views.

Coordinate system (millimetres, fixed to the sensor):
    x  mesio-distal, along the sensor surface
    y  vertical, along the sensor surface, increasing from crown toward apex
    z  depth, perpendicular to the sensor, positive toward the X-ray tube

Imaging model (paralleling technique, sensor held fixed relative to the tooth
in a holder, tube rotated horizontally between shots):

    A point (X, Y, Z) is projected onto the sensor along the beam direction.
    With horizontal tube angle theta (positive = tube moved toward mesial),
    the shadow lands at

        x = X - Z * tan(theta)
        y = Y

    i.e. points closer to the tube (larger Z) shift more. This is the same
    effect clinicians use in the SLOB / buccal-object rule.

    The model is parallel-beam. Divergence of the real cone adds a nearly
    uniform magnification, which the length calibration (a file of known
    length in the image) removes. Remaining error from depth-dependent
    magnification is about 1 to 2 percent at a 20 cm source distance.

Because the tube only moves horizontally, matching points between views lie
at the same y (horizontal epipolar lines). For every y the depth Z and
position X are solved by least squares across all views.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class View:
    """One radiograph after scaling to millimetres and registration.

    points: (N, 2) array of traced canal points (x, y) in mm, ordered from
        orifice to apex.
    angle_deg: horizontal tube angle for this shot, positive = mesial.
    """

    points: np.ndarray
    angle_deg: float
    label: str = ""

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=float)
        if self.points.ndim != 2 or self.points.shape[1] != 2:
            raise ValueError("points must have shape (N, 2)")
        if len(self.points) < 3:
            raise ValueError("trace at least 3 points per view")


@dataclass
class Reconstruction:
    points: np.ndarray  # (M, 3) canal centreline, orifice to apex, mm
    residual_mm: float  # RMS disagreement between views, mm
    warnings: list[str] = field(default_factory=list)


def project(points3d: np.ndarray, angle_deg: float) -> np.ndarray:
    """Project 3D points onto the sensor for a given horizontal tube angle."""
    p = np.asarray(points3d, dtype=float)
    t = np.tan(np.radians(angle_deg))
    return np.column_stack([p[:, 0] - p[:, 2] * t, p[:, 1]])


def _catmull_rom(points: np.ndarray, per_segment: int = 10) -> np.ndarray:
    """Smooth curve through the clicked points (avoids corners between clicks)."""
    p = np.vstack([2 * points[0] - points[1], points, 2 * points[-1] - points[-2]])
    t = np.linspace(0, 1, per_segment, endpoint=False)[:, None]
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        out.append(
            0.5
            * (
                2 * p1
                + (-p0 + p2) * t
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
                + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3
            )
        )
    out.append(points[-1:])
    return np.vstack(out)


def _x_of_y(points: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Interpolate x at the requested y values along a trace."""
    points = _catmull_rom(points)
    ys = points[:, 1]
    xs = points[:, 0]
    if ys[-1] < ys[0]:
        ys, xs = ys[::-1], xs[::-1]
    return np.interp(y, ys, xs)


def _monotonic_in_y(points: np.ndarray) -> bool:
    d = np.diff(points[:, 1])
    return bool(np.all(d > 0) or np.all(d < 0))


def _smooth(values: np.ndarray, sigma_samples: float) -> np.ndarray:
    if sigma_samples <= 0:
        return values
    radius = int(np.ceil(3 * sigma_samples))
    k = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (k / sigma_samples) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, radius, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def reconstruct(
    views: list[View],
    step_mm: float = 0.1,
    smooth_mm: float = 0.5,
) -> Reconstruction:
    """Rebuild the 3D canal centreline from two or more angled views."""
    if len(views) < 2:
        raise ValueError("need at least two views")
    tans = np.array([np.tan(np.radians(v.angle_deg)) for v in views])
    if np.ptp(tans) < np.tan(np.radians(5)):
        raise ValueError("views need at least about 5 degrees of angle difference")

    warnings: list[str] = []
    for v in views:
        if not _monotonic_in_y(v.points):
            warnings.append(
                f"view {v.label or v.angle_deg}: trace turns back vertically; "
                "this canal shape needs a vertical-angle view too"
            )

    # Common vertical range covered by every view.
    y_start = max(min(v.points[0, 1], v.points[-1, 1]) for v in views)
    y_end = min(max(v.points[0, 1], v.points[-1, 1]) for v in views)
    if y_end - y_start < 1.0:
        raise ValueError("traces overlap by less than 1 mm vertically")
    first_down = views[0].points[-1, 1] > views[0].points[0, 1]
    y = np.arange(y_start, y_end + step_mm / 2, step_mm)
    if not first_down:
        y = y[::-1]

    xs = np.stack([_x_of_y(v.points, y) for v in views])  # (V, M)

    # Solve x_i = X - Z * tan_i for X, Z at every y.
    A = np.column_stack([np.ones_like(tans), -tans])
    sol, *_ = np.linalg.lstsq(A, xs, rcond=None)
    X, Z = sol
    pred = A @ sol
    resid = float(np.sqrt(np.mean((pred - xs) ** 2))) if len(views) > 2 else 0.0

    sigma = smooth_mm / step_mm
    X = _smooth(X, sigma)
    Z = _smooth(Z, sigma)

    pts = np.column_stack([X, y, Z])
    if resid > 0.3:
        warnings.append(
            f"views disagree by {resid:.2f} mm RMS; check registration, "
            "tube angles and that the same canal was traced"
        )
    return Reconstruction(points=pts, residual_mm=resid, warnings=warnings)
