"""NeuroDrive: a Gymnasium environment for learning to drive from lidar.

The agent controls a car (steering + throttle) and must complete laps of a
procedurally generated closed track as fast as possible without leaving the
road. It observes the world only through a fan of lidar beams plus its own
speed and heading relative to the road — no privileged access to the map.

Observation (Box, shape=(n_beams + 3,)):
    [0:n_beams] normalised lidar ranges in [0, 1]
    [n_beams]   normalised speed
    [n_beams+1] sin(heading error to road)
    [n_beams+2] cos(heading error to road)

Action (Box, shape=(2,), range [-1, 1]):
    [0] steering   (-1 full left ... +1 full right)
    [1] throttle   (-1 full brake/reverse ... +1 full accelerate)

Reward:
    + forward progress along the centerline (metres this step)
    - small per-step time cost (encourages speed)
    + lap-completion bonus
    - crash penalty on leaving the track (episode ends)
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .car import Car, CarParams
from .sensors import Lidar
from .track import Track, make_track


class NeuroDriveEnv(gym.Env):
    """Drive-from-lidar racing environment."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        render_mode: str | None = None,
        n_beams: int = 11,
        max_steps: int = 1500,
        dt: float = 0.1,
        randomize_track: bool = True,
        progress_scale: float = 1.0,
        crash_penalty: float = 10.0,
        lap_bonus: float = 20.0,
        time_cost: float = 0.02,
    ) -> None:
        super().__init__()
        self.render_mode = render_mode
        self.n_beams = n_beams
        self.max_steps = max_steps
        self.dt = dt
        self.randomize_track = randomize_track
        self.progress_scale = progress_scale
        self.crash_penalty = crash_penalty
        self.lap_bonus = lap_bonus
        self.time_cost = time_cost

        self.car = Car(CarParams())
        self.lidar = Lidar(n_beams=n_beams)
        self.track: Track | None = None

        obs_dim = n_beams + 3
        high = np.ones(obs_dim, dtype=np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

        self._steps = 0
        self._last_progress = 0.0
        self._laps = 0
        self._renderer = None

    # -- gym API -----------------------------------------------------------
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if self.track is None or self.randomize_track:
            self.track = make_track(self.np_random)

        x, y, heading = self.track.start_pose()
        self.car.reset(x, y, heading)
        self._steps = 0
        self._laps = 0
        self._laps_awarded = 0   # highest lap for which a bonus was paid
        self._idx = 0
        self._traveled = 0.0     # cumulative signed arc length driven
        return self._obs(), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self.track is not None, "call reset() before step()"
        steer, throttle = float(action[0]), float(action[1])
        self.car.step(steer, throttle, self.dt)
        self._steps += 1

        reward = -self.time_cost
        new_idx, offset, _ = self.track.nearest_windowed(
            *self.car.position, self._idx)
        total = self.track.total_length

        # Arc moved this step; the signed window offset disambiguates the seam.
        d_arc = self.track.arc[new_idx] - self.track.arc[self._idx]
        if offset >= 0 and d_arc < 0:
            d_arc += total           # moved forward across the start line
        elif offset < 0 and d_arc > 0:
            d_arc -= total           # moved backward across the start line
        self._idx = new_idx

        self._traveled += d_arc
        # Monotonic lap bonus: only ever paid for reaching a NEW highest lap, so
        # it can never be farmed by oscillating back and forth across a lap line.
        lap_index = int(self._traveled // total) if self._traveled > 0 else 0
        if lap_index > self._laps_awarded:
            reward += self.lap_bonus * (lap_index - self._laps_awarded)
            self._laps_awarded = lap_index
        self._laps = self._laps_awarded
        reward += self.progress_scale * d_arc

        terminated = False
        truncated = False
        if self.track.is_off_track(*self.car.position):
            reward -= self.crash_penalty
            terminated = True
        if self._steps >= self.max_steps:
            truncated = True

        info = {
            "laps": self._laps,
            "traveled": self._traveled,
            "speed": self.car.speed,
        }
        return self._obs(), float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from .render import Renderer
            self._renderer = Renderer(self.render_mode)
        return self._renderer.draw(self.track, self.car, self.lidar, self._laps)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # -- helpers -----------------------------------------------------------
    def _obs(self) -> np.ndarray:
        assert self.track is not None
        seg_a, seg_b = self.track.boundary_segments
        beams = self.lidar.scan(self.car.position, self.car.heading, seg_a, seg_b)

        speed_n = self.car.speed / self.car.params.max_speed
        i, _ = self.track.nearest(*self.car.position)
        tx, ty = self.track.tangents[i]
        road_heading = np.arctan2(ty, tx)
        err = (self.car.heading - road_heading + np.pi) % (2 * np.pi) - np.pi

        extra = np.array([speed_n, np.sin(err), np.cos(err)], dtype=np.float32)
        return np.concatenate([beams, extra]).astype(np.float32)
