"""Train PPO to track the MPC square path, or run one full lap with --eval."""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from curiosity_rl import CuriosityMarsEnv

RUN_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "rl_runs" / "ppo_mpc_path"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=2_000_000)
    p.add_argument("--n-envs", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--half-size", type=float, default=20.0)
    p.add_argument("--spawn-x", type=float, default=-20.0)
    p.add_argument("--spawn-y", type=float, default=-20.0)
    p.add_argument("--spawn-yaw-deg", type=float, default=0.0)
    p.add_argument("--cw", action="store_true")
    p.add_argument("--eval", type=str, default=None, metavar="MODEL.zip")
    p.add_argument("--headless", action="store_true", help="No viewer during --eval")
    return p.parse_args()


def run_lap(model_path: str, env: CuriosityMarsEnv, headless: bool) -> None:
    model = PPO.load(model_path, device="cpu")
    obs, _ = env.reset(seed=0)
    viewer = None
    if not headless:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(env.model, env.data)
    rows, done = [], False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        rows.append({"t_sec": env.step_count * env.dt_ctrl, **info})
        if viewer is not None and viewer.is_running():
            viewer.sync()
            time.sleep(env.dt_ctrl)
    if viewer is not None:
        viewer.close()

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    out = RUN_DIR / "eval_lap.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    cte = np.abs([r["cte"] for r in rows])
    last = rows[-1]
    print(f"lap={last['lap_progress']:.3f} reached={last['reached']} "
          f"off_path={last['off_path']} flipped={last['flipped']}")
    print(f"mean |cte|={cte.mean():.3f} m, max={cte.max():.3f} m, time={last['t_sec']:.1f} s")
    print(f"Saved {out}")


def main() -> None:
    args = parse_args()
    path_kwargs = dict(half_size=args.half_size, spawn_xy=(args.spawn_x, args.spawn_y),
                       spawn_yaw_deg=args.spawn_yaw_deg, ccw=not args.cw)
    lap_steps = int(8 * args.half_size / (1.2 * 0.1) * 2.5)  # 2.5x the full-speed lap
    eval_kwargs = dict(path_kwargs, random_start=False, max_steps=lap_steps)

    if args.eval:
        run_lap(args.eval, CuriosityMarsEnv(**eval_kwargs), args.headless)
        return

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    env = make_vec_env(CuriosityMarsEnv, n_envs=args.n_envs, seed=42,
                       env_kwargs=path_kwargs, vec_env_cls=SubprocVecEnv)
    # Observations are already scaled in the env; only rewards are normalised
    env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=0.995)
    eval_env = make_vec_env(CuriosityMarsEnv, n_envs=1, env_kwargs=eval_kwargs)
    eval_env = VecNormalize(eval_env, norm_obs=False, norm_reward=False, training=False)

    every = max(1, 100_000 // args.n_envs)
    callbacks = [
        CheckpointCallback(save_freq=every, save_path=str(RUN_DIR / "checkpoints")),
        EvalCallback(eval_env, eval_freq=every, n_eval_episodes=1,
                     best_model_save_path=str(RUN_DIR)),
    ]
    model = PPO("MlpPolicy", env, device="cpu", verbose=1, seed=42,
                learning_rate=3e-4, n_steps=1024, batch_size=256, n_epochs=10,
                gamma=0.995, gae_lambda=0.95, ent_coef=0.002, target_kl=0.03,
                policy_kwargs=dict(net_arch=[128, 128], log_std_init=-0.7))
    try:
        model.learn(total_timesteps=args.timesteps, callback=callbacks)
    finally:
        model.save(str(RUN_DIR / "final_model"))
        env.close()
        eval_env.close()


if __name__ == "__main__":
    main()