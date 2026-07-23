"""NeuroDrive — a lidar-driven autonomous racing environment for RL."""

from gymnasium.envs.registration import register

from .car import Car, CarParams
from .env import NeuroDriveEnv
from .sensors import Lidar
from .track import Track, make_track

__version__ = "0.1.0"
__all__ = ["NeuroDriveEnv", "Car", "CarParams", "Track", "Lidar", "make_track"]

register(
    id="NeuroDrive-v0",
    entry_point="neurodrive.env:NeuroDriveEnv",
    max_episode_steps=1500,
)
