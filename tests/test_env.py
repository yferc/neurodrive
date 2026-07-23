"""Behaviour tests for the NeuroDrive environment."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from neurodrive import NeuroDriveEnv, make_track
from neurodrive.car import Car, CarParams


def test_passes_gym_api_checker():
    env = NeuroDriveEnv()
    check_env(env.unwrapped, skip_render_check=True)


def test_spaces():
    env = NeuroDriveEnv(n_beams=11)
    assert env.observation_space.shape == (14,)   # 11 beams + speed + sin + cos
    assert env.action_space.shape == (2,)


def test_reset_is_deterministic():
    env = NeuroDriveEnv()
    o1, _ = env.reset(seed=42)
    o2, _ = env.reset(seed=42)
    np.testing.assert_array_equal(o1, o2)


def test_observation_within_bounds():
    env = NeuroDriveEnv()
    obs, _ = env.reset(seed=0)
    for _ in range(100):
        obs, *_ = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)


def test_no_phantom_laps_when_idle():
    """A near-stationary car must never accumulate laps (regression test)."""
    env = NeuroDriveEnv()
    env.reset(seed=1)
    idle = np.array([0.0, 0.0], dtype=np.float32)  # no steer, no throttle
    max_laps = 0
    for _ in range(1500):
        _, _, term, trunc, info = env.step(idle)
        max_laps = max(max_laps, info["laps"])
        if term or trunc:
            break
    assert max_laps == 0


def test_leaving_track_terminates():
    """Hard steering into the wall must end the episode."""
    env = NeuroDriveEnv()
    env.reset(seed=2)
    hard = np.array([1.0, 1.0], dtype=np.float32)
    terminated = False
    for _ in range(1500):
        _, _, term, trunc, _ = env.step(hard)
        if term:
            terminated = True
            break
        if trunc:
            break
    assert terminated


def test_forward_driving_accumulates_progress():
    env = NeuroDriveEnv()
    obs, _ = env.reset(seed=0)

    def follow(o, nb=11):
        b = o[:nb]
        steer = np.clip((b[nb // 2 + 1:].mean() - b[:nb // 2].mean()) * 2.5, -1, 1)
        return np.array([steer, 0.45], dtype=np.float32)

    total = 0.0
    for _ in range(1500):
        obs, r, term, trunc, info = env.step(follow(obs))
        total += r
        if term or trunc:
            break
    assert info["traveled"] > 100.0   # a lidar-following policy clears a lap
    assert total > 0.0


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_track_generation_is_closed_and_sane(seed):
    track = make_track(np.random.default_rng(seed))
    assert track.total_length > 0
    assert len(track.left) == len(track.right) == track.n
    # first and last centerline points close the loop.
    assert np.linalg.norm(track.centerline[0] - track.centerline[-1]) < track.total_length


def test_car_respects_speed_cap():
    car = Car(CarParams(max_speed=18.0))
    car.reset(0, 0, 0)
    for _ in range(200):
        car.step(0.0, 1.0, 0.1)
    assert car.speed <= 18.0 + 1e-6
