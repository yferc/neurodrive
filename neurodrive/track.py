"""Procedural closed-loop race tracks.

A track is a smooth closed centerline (a periodic Catmull-Rom spline through
randomly perturbed control points) plus a constant width. From the centerline
we precompute:

* left / right boundary polylines (for lidar ray-casting and rendering),
* per-vertex arc length (so progress along the lap is a single lookup),
* segment tangents / normals.

Everything is stored as NumPy arrays so the hot paths stay vectorised.
"""

from __future__ import annotations

import numpy as np


def _catmull_rom_closed(ctrl: np.ndarray, samples_per_segment: int = 24) -> np.ndarray:
    """Interpolate a smooth closed curve through ``ctrl`` control points."""
    n = len(ctrl)
    out = []
    for i in range(n):
        p0, p1, p2, p3 = (ctrl[(i - 1) % n], ctrl[i % n],
                          ctrl[(i + 1) % n], ctrl[(i + 2) % n])
        t = np.linspace(0.0, 1.0, samples_per_segment, endpoint=False)[:, None]
        # Catmull-Rom basis.
        out.append(
            0.5 * ((2 * p1)
                   + (-p0 + p2) * t
                   + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
                   + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3)
        )
    return np.concatenate(out, axis=0)


def _resample_closed(curve: np.ndarray, n_points: int) -> np.ndarray:
    """Resample a closed curve to ``n_points`` roughly equal-arc-length points."""
    closed = np.vstack([curve, curve[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    targets = np.linspace(0.0, total, n_points, endpoint=False)
    x = np.interp(targets, s, closed[:, 0])
    y = np.interp(targets, s, closed[:, 1])
    return np.stack([x, y], axis=1)


class Track:
    """A closed race track with a precomputed geometry cache."""

    def __init__(self, centerline: np.ndarray, width: float) -> None:
        self.centerline = centerline.astype(np.float64)
        self.width = float(width)
        self.n = len(centerline)

        nxt = np.roll(self.centerline, -1, axis=0)
        seg_vec = nxt - self.centerline
        seg_len = np.linalg.norm(seg_vec, axis=1)
        self.total_length = float(seg_len.sum())
        self.arc = np.concatenate([[0.0], np.cumsum(seg_len)])[:-1]

        self.tangents = seg_vec / seg_len[:, None]
        self.normals = np.stack([-self.tangents[:, 1], self.tangents[:, 0]], axis=1)

        half = self.width / 2.0
        self.left = self.centerline + self.normals * half
        self.right = self.centerline - self.normals * half

        # Boundary segments as (start, end) arrays for vectorised ray-casting.
        self._bounds_a = np.vstack([self.left, self.right])
        self._bounds_b = np.vstack([np.roll(self.left, -1, axis=0),
                                    np.roll(self.right, -1, axis=0)])

    # -- queries -----------------------------------------------------------
    def nearest(self, x: float, y: float) -> tuple[int, float]:
        """Return (vertex index, distance) of the closest centerline point."""
        d = np.hypot(self.centerline[:, 0] - x, self.centerline[:, 1] - y)
        i = int(np.argmin(d))
        return i, float(d[i])

    def nearest_windowed(
        self, x: float, y: float, last_i: int, back: int = 5, fwd: int = 40
    ) -> tuple[int, int, float]:
        """Nearest centerline vertex searched only in a window around ``last_i``.

        A global nearest-vertex search teleports across the track when the car
        is near the start line (index 0 vs index n-1 are both close in space),
        which fakes lap wraps. Restricting the search to a window keeps progress
        continuous, and returning the *signed offset* within the window makes
        the direction of travel unambiguous even across the start seam.

        Returns:
            (global_index, signed_offset, distance)
        """
        offsets = np.arange(-back, fwd)
        idxs = (last_i + offsets) % self.n
        pts = self.centerline[idxs]
        d = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
        k = int(np.argmin(d))
        return int(idxs[k]), int(offsets[k]), float(d[k])

    def progress(self, x: float, y: float) -> float:
        """Arc length (metres) of the (global) nearest centerline point."""
        i, _ = self.nearest(x, y)
        return float(self.arc[i])

    def is_off_track(self, x: float, y: float) -> bool:
        _, dist = self.nearest(x, y)
        return dist > self.width / 2.0

    def start_pose(self) -> tuple[float, float, float]:
        """Starting position and heading (aligned with the track tangent)."""
        x, y = self.centerline[0]
        tx, ty = self.tangents[0]
        return float(x), float(y), float(np.arctan2(ty, tx))

    @property
    def boundary_segments(self) -> tuple[np.ndarray, np.ndarray]:
        return self._bounds_a, self._bounds_b

    def bounds(self) -> tuple[float, float, float, float]:
        pts = np.vstack([self.left, self.right])
        return (float(pts[:, 0].min()), float(pts[:, 1].min()),
                float(pts[:, 0].max()), float(pts[:, 1].max()))


def make_track(
    rng: np.random.Generator,
    n_control: int = 12,
    radius: float = 45.0,
    width: float = 9.0,
    jitter: float = 0.32,
    n_points: int = 600,
) -> Track:
    """Generate a random smooth closed track."""
    angles = np.linspace(0.0, 2 * np.pi, n_control, endpoint=False)
    radii = radius * (1.0 + rng.uniform(-jitter, jitter, n_control))
    ctrl = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)
    curve = _catmull_rom_closed(ctrl)
    centerline = _resample_closed(curve, n_points)
    return Track(centerline, width)
