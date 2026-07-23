"""Kinematic bicycle model for the NeuroDrive car.

The bicycle model is the standard low-speed approximation used in vehicle
control: the car is a rigid body with a rear axle position, a heading and a
scalar speed, steered by a front-wheel angle. It is cheap to simulate yet
produces smooth, realistic-looking trajectories, which makes it a good fit for
a fast reinforcement-learning environment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class CarParams:
    """Physical parameters of the vehicle (all in SI-ish sim units)."""

    wheelbase: float = 2.5          # distance between axles
    max_speed: float = 18.0         # forward speed cap
    min_speed: float = -4.0         # allow a little reverse
    max_accel: float = 12.0         # acceleration authority
    max_steer: float = 0.6          # max front-wheel angle (radians)
    drag: float = 1.5               # linear velocity damping


class Car:
    """A single vehicle advanced with a kinematic bicycle model."""

    def __init__(self, params: CarParams | None = None) -> None:
        self.params = params or CarParams()
        self.x = 0.0
        self.y = 0.0
        self.heading = 0.0   # radians, 0 = +x axis
        self.speed = 0.0

    def reset(self, x: float, y: float, heading: float) -> None:
        self.x, self.y, self.heading, self.speed = x, y, heading, 0.0

    def step(self, steer: float, throttle: float, dt: float) -> None:
        """Advance the car one timestep.

        Args:
            steer: normalised steering command in [-1, 1].
            throttle: normalised acceleration command in [-1, 1].
            dt: integration timestep in seconds.
        """
        p = self.params
        steer = max(-1.0, min(1.0, steer)) * p.max_steer
        throttle = max(-1.0, min(1.0, throttle))

        # Longitudinal dynamics: throttle accelerates, drag decays.
        self.speed += throttle * p.max_accel * dt
        self.speed -= p.drag * self.speed * dt
        self.speed = max(p.min_speed, min(p.max_speed, self.speed))

        # Lateral dynamics: heading rate from the bicycle model.
        self.heading += (self.speed / p.wheelbase) * math.tan(steer) * dt
        self.heading = (self.heading + math.pi) % (2 * math.pi) - math.pi

        # Integrate position.
        self.x += self.speed * math.cos(self.heading) * dt
        self.y += self.speed * math.sin(self.heading) * dt

    @property
    def position(self) -> tuple[float, float]:
        return self.x, self.y
