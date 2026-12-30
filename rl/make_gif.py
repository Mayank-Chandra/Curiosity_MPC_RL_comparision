"""Replay logged MPC/PPO runs in MuJoCo and save them as a GIF.

One CSV gives a single view; two CSVs are shown side by side on a common clock.
This replays logged poses: wheels do not spin and physics is not re-simulated.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from curiosity_rl import CuriosityMarsEnv

SPAWN = (-20.0, -20.0, 0.0)  # x, y, yaw used for both runs


def load(path: str) -> dict[str, np.ndarray]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    d = {k: np.array([float(r[k]) for r in rows])
         for k in ("t_sec", "x", "y", "yaw", "roll_deg", "pitch_deg")}
    d["t_sec"] -= d["t_sec"][0]
    # Move the run so that its first pose sits on the spawn pose
    turn = SPAWN[2] - d["yaw"][0]
    c, s = math.cos(turn), math.sin(turn)
    dx, dy = d["x"] - d["x"][0], d["y"] - d["y"][0]
    d["x"], d["y"] = SPAWN[0] + c * dx - s * dy, SPAWN[1] + s * dx + c * dy
    d["yaw"] = d["yaw"] + turn
    return d


def set_pose(env: CuriosityMarsEnv, d: dict, i: int) -> None:
    x, y = d["x"][i], d["y"][i]
    ground = env._ground_height(x, y)
    z = env.spawn_z
    if ground is not None and env.ride_height is not None:
        z = ground + env.ride_height
    r = math.radians(d["roll_deg"][i]) / 2
    p = math.radians(d["pitch_deg"][i]) / 2
    h = d["yaw"][i] / 2
    cr, sr, cp, sp, cy, sy = (math.cos(r), math.sin(r), math.cos(p),
                              math.sin(p), math.cos(h), math.sin(h))
    env.data.qpos[:7] = [x, y, z,
                         cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                         cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]
    mujoco.mj_forward(env.model, env.data)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="+", help="One or two log files")
    p.add_argument("--out", default="run.gif")
    p.add_argument("--speed", type=float, default=4.0, help="Playback speed-up")
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--view", choices=["follow", "top"], default="follow")
    args = p.parse_args()

    env = CuriosityMarsEnv(spawn_xy=SPAWN[:2], random_start=False)
    runs = [load(f) for f in args.csv]
    labels = ["MPC" if Path(f).name.startswith("mpc") else "PPO" for f in args.csv]

    cam = mujoco.MjvCamera()
    if args.view == "follow":
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = env.chassis_body_id
        cam.distance, cam.elevation, cam.azimuth = 12.0, -30.0, 135.0
    else:
        cam.lookat[:] = [0.0, 0.0, 0.0]
        cam.distance, cam.elevation, cam.azimuth = 70.0, -90.0, 90.0

    frames = []
    end = max(d["t_sec"][-1] for d in runs)
    times = np.append(np.arange(0.0, end, args.speed / args.fps), end)
    with mujoco.Renderer(env.model, height=360, width=480) as renderer:
        for t in times:
            views = []
            for d, label in zip(runs, labels):
                i = min(int(np.searchsorted(d["t_sec"], t)), len(d["t_sec"]) - 1)
                set_pose(env, d, i)
                renderer.update_scene(env.data, camera=cam)
                img = Image.fromarray(renderer.render())
                ImageDraw.Draw(img).text(
                    (10, 10), f"{label}  t={min(t, d['t_sec'][-1]):.1f} s", fill="white")
                views.append(np.asarray(img))
            frames.append(Image.fromarray(np.hstack(views)))

    frames[0].save(args.out, save_all=True, append_images=frames[1:],
                   duration=int(1000 / args.fps), loop=0)
    print(f"Saved {len(frames)} frames -> {args.out}")


if __name__ == "__main__":
    main()