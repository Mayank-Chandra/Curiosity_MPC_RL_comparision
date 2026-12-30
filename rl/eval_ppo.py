from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from curiosity_rl import CuriosityMarsEnv

CSV_HEADERS = [
    "t_sec", "x", "y", "yaw", "roll_deg", "pitch_deg",
    "dist_goal", "v_cmd", "delta_cmd", "tilt_scale", "step_ms", "exitflag", "infer_ms",
]


def resolve_model_path(raw: str, repo_root: Path) -> Path:
    for cand in (Path(raw), Path(f"{raw}.zip"), repo_root / raw, repo_root / f"{raw}.zip"):
        if cand.is_file():
            return cand
    raise SystemExit(f"Model not found: {raw}")


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    default_model = repo_root / "benchmarks" / "rl_runs" / "ppo_mpc_path" / "best_model.zip"

    parser = argparse.ArgumentParser(description="Evaluate PPO on the MPC square path.")
    parser.add_argument("--model", type=str, default=str(default_model), help="Path to SB3 PPO .zip")
    parser.add_argument("--half-size", type=float, default=20.0, help="Square half side length (m)")
    parser.add_argument("--corner-blend", type=float, default=1.2, help="Corner heading blend (m)")
    parser.add_argument("--spawn-x", type=float, default=-20.0, help="Bottom-left spawn X (m)")
    parser.add_argument("--spawn-y", type=float, default=-20.0, help="Bottom-left spawn Y (m)")
    parser.add_argument("--spawn-yaw-deg", type=float, default=0.0, help="Spawn yaw (deg)")
    parser.add_argument("--cw", action="store_true", help="Traverse square clockwise instead of CCW")
    parser.add_argument("--cte-limit", type=float, default=3.0, help="Stop if this far off the path (m)")
    parser.add_argument("--max-steps", type=int, default=3600, help="Max evaluation steps")
    parser.add_argument("--time-scale", type=float, default=1.0, help="Playback pacing multiplier")
    parser.add_argument("--headless", action="store_true", help="Disable MuJoCo viewer")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    model_path = resolve_model_path(args.model, repo_root)

    env = CuriosityMarsEnv(
        half_size=args.half_size,
        corner_blend=args.corner_blend,
        ccw=not args.cw,
        spawn_xy=(args.spawn_x, args.spawn_y),
        spawn_yaw_deg=args.spawn_yaw_deg,
        cte_limit=args.cte_limit,
        random_start=False,
        max_steps=args.max_steps,
    )
    # Observations are scaled inside the env, so no VecNormalize file is needed
    model = PPO.load(str(model_path), device="cpu")
    obs, _ = env.reset(seed=0)

    viewer = None
    if not args.headless:
        viewer = mujoco.viewer.launch_passive(env.model, env.data)
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = env.chassis_body_id
            viewer.cam.distance = 24.0
            viewer.cam.elevation = -32.0
            viewer.cam.azimuth = 135.0

    rows: list[list[float]] = []
    ctes: list[float] = []
    total_reward = 0.0
    info: dict = {}
    try:
        while True:
            t_loop = time.perf_counter()
            action, _ = model.predict(obs, deterministic=True)
            infer_ms = (time.perf_counter() - t_loop) * 1e3
            t_step = time.perf_counter()
            obs, reward, terminated, truncated, info = env.step(action)
            step_ms = (time.perf_counter() - t_step) * 1e3
            total_reward += reward
            ctes.append(abs(info["cte"]))

            exitflag = 0.0
            if info["flipped"]:
                exitflag = -1.0
            elif info["off_path"]:
                exitflag = -2.0
            elif info["reached"]:
                exitflag = 1.0

            rows.append([
                env.step_count * env.dt_ctrl,
                info["x"], info["y"], info["yaw"], info["roll_deg"], info["pitch_deg"],
                max(0.0, env.n_laps - info["lap_progress"]) * env.path.perimeter,
                info["v_cmd"], info["delta_cmd"], info["tilt_scale"], step_ms, exitflag, infer_ms,
            ])

            if viewer is not None:
                if not viewer.is_running():
                    break
                viewer.sync()
                if args.time_scale > 0.0:
                    rem = env.dt_ctrl / max(args.time_scale, 0.05) - (time.perf_counter() - t_loop)
                    if rem > 0.0:
                        time.sleep(rem)

            if terminated or truncated:
                break
    finally:
        if viewer is not None:
            viewer.close()
        env.close()

    log_dir = repo_root / "benchmarks" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dir_tag = "cw" if args.cw else "ccw"
    csv_path = log_dir / f"rl_ppo_square_h{args.half_size:g}_{dir_tag}_{stamp}.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADERS)
        writer.writerows(rows)

    print(
        f"Square {2*args.half_size:g}x{2*args.half_size:g}m ({dir_tag}) | "
        f"Steps: {len(rows)} | Progress: {info['lap_progress']:.3f}/1.00 | "
        f"|CTE| mean/max: {np.mean(ctes):.3f}/{np.max(ctes):.3f} m | "
        f"Reward: {total_reward:.2f} | Rem arc: {rows[-1][6]:.3f} m | Saved -> {csv_path.name}"
    )


if __name__ == "__main__":
    main()