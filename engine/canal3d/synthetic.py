"""Simulated canals with known geometry, for testing the engine."""

from __future__ import annotations

import numpy as np

from .geometry import View, project


def curved_canal(
    straight_mm: float = 10.0,
    radius_mm: float = 6.0,
    arc_deg: float = 40.0,
    plane_deg: float = 45.0,
    depth_mm: float = 6.0,
    step_mm: float = 0.05,
) -> np.ndarray:
    """A canal that runs straight down, then bends along a circular arc.

    plane_deg is the direction of the bend seen from above: 0 = purely
    mesio-distal (fully visible on a straight-on film), 90 = purely
    bucco-lingual (invisible on a straight-on film).
    """
    n_s = int(round(straight_mm / step_mm)) + 1
    straight = np.column_stack(
        [np.zeros(n_s), np.linspace(0, straight_mm, n_s), np.zeros(n_s)]
    )
    arc_len = np.radians(arc_deg) * radius_mm
    n_a = int(round(arc_len / step_mm)) + 1
    t = np.linspace(0, np.radians(arc_deg), n_a)[1:]
    lateral = radius_mm * (1 - np.cos(t))
    down = straight_mm + radius_mm * np.sin(t)
    phi = np.radians(plane_deg)
    arc = np.column_stack([lateral * np.cos(phi), down, lateral * np.sin(phi)])
    pts = np.vstack([straight, arc])
    pts[:, 2] += depth_mm
    return pts


def simulate_views(
    canal: np.ndarray,
    angles_deg: list[float],
    noise_mm: float = 0.0,
    n_trace_points: int = 25,
    seed: int = 0,
) -> list[View]:
    """Project a canal and mimic a clinician clicking points along it."""
    rng = np.random.default_rng(seed)
    views = []
    for a in angles_deg:
        p2 = project(canal, a)
        idx = np.linspace(0, len(p2) - 1, n_trace_points).round().astype(int)
        trace = p2[idx] + rng.normal(0, noise_mm, (n_trace_points, 2))
        views.append(View(points=trace, angle_deg=a, label=f"{a:+.0f} deg"))
    return views
