"""Roll out a policy and save a GIF + MP4 of the drive.

Examples:
    python scripts/record.py --model models/best/best_model.zip --out docs/media/trained
    python scripts/record.py --random --out docs/media/random
"""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

import neurodrive  # noqa: F401
from neurodrive import NeuroDriveEnv

ROOT = Path(__file__).resolve().parent.parent


def rollout(model, seed: int, max_frames: int) -> tuple[list[np.ndarray], dict]:
    env = NeuroDriveEnv(render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    frames, info = [], {}
    for _ in range(max_frames):
        if model is None:
            action = env.action_space.sample()
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(action)
        frames.append(env.render())
        if term or trunc:
            break
    env.close()
    return frames, info


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--random", action="store_true")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-frames", type=int, default=1200)
    p.add_argument("--fps", type=int, default=30)
    args = p.parse_args()

    model = None
    if not args.random:
        from stable_baselines3 import PPO
        model = PPO.load(args.model)

    frames, info = rollout(model, args.seed, args.max_frames)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)

    imageio.mimsave(f"{out}.gif", frames, fps=args.fps, loop=0)
    imageio.mimsave(f"{out}.mp4", frames, fps=args.fps, quality=8)
    print(f"{out}.gif / .mp4  ({len(frames)} frames, "
          f"laps={info.get('laps')}, traveled={info.get('traveled', 0):.0f})")


if __name__ == "__main__":
    main()
