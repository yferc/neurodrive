"""Vectorised lidar for the NeuroDrive car.

The car carries a fan of range-finder beams. Each beam is intersected against
every track-boundary segment at once (NumPy, no Python loop over segments) and
the nearest hit gives the beam reading. Readings are normalised to [0, 1] where
1 means "nothing within range", which is the observation the agent learns from.
"""

from __future__ import annotations

import numpy as np


class Lidar:
    def __init__(
        self,
        n_beams: int = 11,
        fov: float = np.deg2rad(200.0),
        max_range: float = 30.0,
    ) -> None:
        self.n_beams = n_beams
        self.max_range = max_range
        # Beams spread symmetrically around the car's heading.
        self.offsets = np.linspace(-fov / 2.0, fov / 2.0, n_beams)

    def scan(
        self,
        origin: tuple[float, float],
        heading: float,
        seg_a: np.ndarray,
        seg_b: np.ndarray,
    ) -> np.ndarray:
        """Return normalised beam distances in [0, 1].

        Args:
            origin: (x, y) beam origin (the car).
            heading: car heading in radians.
            seg_a, seg_b: (M, 2) start/end points of every boundary segment.
        """
        ox, oy = origin
        angles = heading + self.offsets                     # (B,)
        dirs = np.stack([np.cos(angles), np.sin(angles)], 1)  # (B, 2)

        # Segment vectors and origin-to-segment-start vectors.
        s = seg_b - seg_a                                   # (M, 2)
        to_start = seg_a - np.array([ox, oy])               # (M, 2)

        # Solve ray(t) = origin + t*dir  ==  seg(u) = a + u*s  for each (beam, seg).
        # Cross products broadcast to (B, M).
        denom = dirs[:, None, 0] * s[None, :, 1] - dirs[:, None, 1] * s[None, :, 0]
        safe = np.where(np.abs(denom) < 1e-12, np.nan, denom)

        t = (to_start[None, :, 0] * s[None, :, 1]
             - to_start[None, :, 1] * s[None, :, 0]) / safe
        u = (to_start[None, :, 0] * dirs[:, None, 1]
             - to_start[None, :, 1] * dirs[:, None, 0]) / safe

        # Valid hit: in front of the ray (t>=0) and within the segment (0<=u<=1).
        valid = (t >= 0.0) & (u >= 0.0) & (u <= 1.0)
        t = np.where(valid, t, np.inf)

        dist = np.nanmin(t, axis=1)                         # (B,)
        dist = np.clip(dist, 0.0, self.max_range)
        return (dist / self.max_range).astype(np.float32)

    def ray_endpoints(
        self,
        origin: tuple[float, float],
        heading: float,
        normalised: np.ndarray,
    ) -> np.ndarray:
        """Beam end points in world space (for rendering)."""
        ox, oy = origin
        angles = heading + self.offsets
        d = normalised * self.max_range
        xs = ox + d * np.cos(angles)
        ys = oy + d * np.sin(angles)
        return np.stack([xs, ys], axis=1)
