"""Pygame rendering for NeuroDrive.

Supports both ``human`` (an on-screen window) and ``rgb_array`` (an off-screen
surface returned as a NumPy frame, used to record GIFs and MP4s headlessly).
"""

from __future__ import annotations

import numpy as np
import pygame

from .car import Car
from .sensors import Lidar
from .track import Track

# Palette (dark "night circuit" theme).
_BG = (17, 21, 28)
_ROAD = (44, 51, 62)
_EDGE = (0, 224, 168)      # emerald boundary
_CENTER = (70, 80, 96)
_CAR = (255, 209, 102)     # amber car
_CAR_EDGE = (28, 24, 12)
_RAY = (0, 224, 168)
_TEXT = (233, 237, 243)


class Renderer:
    def __init__(self, mode: str, size: int = 800) -> None:
        self.mode = mode
        self.size = size
        pygame.init()
        pygame.font.init()
        self.font = pygame.font.SysFont("Menlo,Consolas,monospace", 22, bold=True)
        if mode == "human":
            self.surface = pygame.display.set_mode((size, size))
            pygame.display.set_caption("NeuroDrive")
            self.clock = pygame.time.Clock()
        else:
            self.surface = pygame.Surface((size, size))
            self.clock = None

    # -- coordinate transform ---------------------------------------------
    def _make_transform(self, track: Track):
        x0, y0, x1, y1 = track.bounds()
        pad = 30.0
        span = max(x1 - x0, y1 - y0) + 2 * pad
        scale = self.size / span
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0

        def to_screen(pts: np.ndarray) -> np.ndarray:
            pts = np.atleast_2d(pts)
            sx = (pts[:, 0] - cx) * scale + self.size / 2.0
            sy = self.size / 2.0 - (pts[:, 1] - cy) * scale   # flip y
            return np.stack([sx, sy], axis=1)

        return to_screen, scale

    # -- drawing -----------------------------------------------------------
    def draw(self, track: Track, car: Car, lidar: Lidar, laps: int):
        if self.mode == "human":
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()

        to_screen, scale = self._make_transform(track)
        self.surface.fill(_BG)

        left = to_screen(track.left)
        right = to_screen(track.right)

        # Road: one filled quad per segment between the two boundaries.
        n = len(left)
        for i in range(n):
            j = (i + 1) % n
            pygame.draw.polygon(
                self.surface, _ROAD,
                [left[i], left[j], right[j], right[i]],
            )

        # Dashed-ish centerline and solid emerald edges.
        center = to_screen(track.centerline)
        pygame.draw.lines(self.surface, _CENTER, True, center[::6].tolist(), 1)
        pygame.draw.lines(self.surface, _EDGE, True, left.tolist(), 2)
        pygame.draw.lines(self.surface, _EDGE, True, right.tolist(), 2)

        # Lidar beams.
        seg_a, seg_b = track.boundary_segments
        beams = lidar.scan(car.position, car.heading, seg_a, seg_b)
        ends = lidar.ray_endpoints(car.position, car.heading, beams)
        origin = to_screen(np.array(car.position))[0]
        for end in to_screen(ends):
            pygame.draw.line(self.surface, _RAY, origin, end, 1)

        # Car as a rotated rectangle.
        self._draw_car(to_screen, scale, car)

        # HUD.
        hud = self.font.render(
            f"lap {laps}   speed {car.speed:4.1f}", True, _TEXT)
        self.surface.blit(hud, (16, 14))

        if self.mode == "human":
            pygame.display.flip()
            if self.clock:
                self.clock.tick(self.metadata_fps())
            return None
        frame = pygame.surfarray.array3d(self.surface)
        return np.transpose(frame, (1, 0, 2))

    def _draw_car(self, to_screen, scale: float, car: Car) -> None:
        length, width = 4.0, 2.2
        cos_h, sin_h = np.cos(car.heading), np.sin(car.heading)
        corners = np.array([
            [length / 2, width / 2], [length / 2, -width / 2],
            [-length / 2, -width / 2], [-length / 2, width / 2],
        ])
        rot = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
        world = corners @ rot.T + np.array(car.position)
        pts = to_screen(world).tolist()
        pygame.draw.polygon(self.surface, _CAR, pts)
        pygame.draw.polygon(self.surface, _CAR_EDGE, pts, 2)

    @staticmethod
    def metadata_fps() -> int:
        return 30

    def close(self) -> None:
        pygame.quit()
