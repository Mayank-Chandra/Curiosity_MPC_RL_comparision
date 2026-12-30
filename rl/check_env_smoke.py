import csv
import time
import numpy as np

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from curiosity_rl import CuriosityMarsEnv

def main() -> None:
    env = CuriosityMarsEnv(goal_xy=(9.82, -10.07), max_steps=150)
    obs, _ = env.reset(seed=42)
    assert env.observation_space.contains(obs), "Initial obs out of bounds"

    total_reward = 0.0
    for _ in range(150):
        # Simple proportional-ish probe action for smoke testing
        heading_err = float(obs[3])
        action = np.array([0.8, np.clip(heading_err, -1.0, 1.0)], dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break

    out_dir = Path(__file__).resolve().parent.parent / "benchmarks" / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"rl_smoke_{time.strftime('%Y%m%d_%H%M%S')}.csv"

    headers = [
        "t_sec", "x", "y", "yaw", "roll_deg", "pitch_deg",
        "dist_goal", "v_cmd", "delta_cmd", "tilt_scale", "solve_ms", "exitflag",
    ]
    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(env.episode_rows)

    print(f"Steps: {env.step_count} | Reward: {total_reward:.2f} | Final dist: {info['dist_goal']:.3f} m")
    print(f"Mean step_ms: {np.mean([r[10] for r in env.episode_rows]):.2f} | Saved -> {out_csv}")


if __name__ == "__main__":
    main()