# Curiosity Rover: MPC vs. PPO Path Tracking in MuJoCo

A six-wheel Curiosity rover drives a **40 × 40 m square lap (160 m, counterclockwise)** over Mars-like terrain. The same path is tracked by two controllers: a **Model Predictive Controller** in MATLAB and a **PPO policy** trained in Python.

![Side-by-side MPC vs PPO replay](mpc_vs_ppo-ezgif.com-optimize.gif)

## Results

One lap per controller, from the logs `mpc_square_20261227_155919.csv` and `rl_ppo_square_h20_ccw_20261229_193344.csv`.

| Metric | MPC | PPO |
| :--- | ---: | ---: |
| Lap progress | 0.998 | 1.004 |
| Lap time (s) | 169.6 | 141.7 |
| Mean commanded speed (m/s) | 1.02 | 1.20 |
| Mean cross-track error (m) | 0.041 | 0.472 |
| RMS cross-track error (m) | 0.109 | 0.543 |
| Max cross-track error (m) | 0.756 | 1.073 |
| RMS error near corners (m) | 0.313 | 0.668 |
| RMS error on straights (m) | 0.034 | 0.527 |
| RMS steering change per step (rad) | 0.024 | 0.028 |
| Mean compute time per step (ms) | 14.2 | 0.36 |
| Max compute time per step (ms) | 33.8 | 1.28 |

**What this shows**

- MPC tracks the path much more closely, both on straights and in corners.
- PPO needs far less computation per step. Both stay well within the 100 ms control period.
- PPO's shorter lap time mainly reflects its higher speed. The MPC reference advances at 1.0 m/s, while PPO may drive up to 1.2 m/s.

## How it works

Both controllers use the same kinematics (rear steering at −0.5 × front), speed limit (1.2 m/s), steering limit (0.55 rad), rate limits and 10 Hz control period.

### MPC (`matlab_mpc/curiosity_mpc.m`)

- Solved online with `fmincon` (SQP), 12-step horizon.
- Cost penalizes position and heading error, control effort and control changes.
- Talks to MuJoCo over ROS 2: reads `/odom` and `/imu/data`, publishes `/curiosity/cmd`.

### PPO (`rl/`)

- Gymnasium environment with Stable-Baselines3 PPO.
- **Observations (21):** path preview points in the rover frame (0.3 to 4.0 m ahead), cross-track and heading error, velocities, roll, pitch and the previous command.
- **Actions:** target speed and steering angle, rate limited.
- **Reward:** progress along the path, weighted by closeness to it, with penalties for error and abrupt commands.
- Training episodes start at random points on the path and end if the rover is more than 3 m off it.

## Setup

```bash
git clone https://github.com/Mayank-Chandra/Curiosity_MPC_RL_comparision.git
cd Curiosity_MPC_RL_comparision
pip install mujoco gymnasium stable-baselines3 numpy pillow
```

The scripts expect the rover model at `mjcf/curiosity.xml`. The MPC also needs ROS 2 and MATLAB with the ROS Toolbox and Optimization Toolbox.

## Usage

Run the Python commands from the repository root.

**Train PPO** (2 million steps by default, saved to `benchmarks/rl_runs/ppo_mpc_path/`):

```bash
python3 rl/train_ppo.py
```

**Evaluate PPO** over one lap (add `--headless` to skip the viewer):

```bash
python3 rl/eval_ppo.py
```

**Run the MPC.** Start the MuJoCo bridge:

```bash
python3 workspace/curiosity_bridge/curiosity_bridge/bridge_node.py \
  --ros-args -p mjcf_path:=$PWD/mjcf/curiosity.xml
```

Then in MATLAB:

```matlab
cd matlab_mpc
curiosity_mpc
```

**Compare the logs.** Copy the PPO CSV from `benchmarks/logs/` into `matlab_mpc/benchmarks/logs/`, then run `compare_mpc_rl.mlx` from `matlab_mpc/`. It uses the newest log of each controller.

**Make the side-by-side GIF:**

```bash
python3 rl/make_gif.py \
  matlab_mpc/benchmarks/logs/mpc_square_20261227_155919.csv \
  matlab_mpc/benchmarks/logs/rl_ppo_square_h20_ccw_20261229_193344.csv \
  --out mpc_vs_ppo.gif --speed 6 --fps 12
```

The GIF replays logged poses, so the wheels do not spin and physics is not re-simulated.

## Plots

![Driven paths](matlab_mpc/Drivers_path.png)

| Corner 1 | Corner 2 |
| :---: | :---: |
| ![Corner 1](matlab_mpc/Corners1.png) | ![Corner 2](matlab_mpc/Corners.png) |
| **Corner 3** | **Corner 4** |
| ![Corner 3](matlab_mpc/Corners3.png) | ![Corner 4](matlab_mpc/Corners4.png) |

![Cross-track error, speed and steering](matlab_mpc/different_CMD.png)

![Compute time](matlab_mpc/Compute_time.png)

## Limitations and future work

- One lap on one track, with a single training seed.
- The controllers run at different target speeds.
- MPC uses `/odom` through ROS 2, while PPO reads the pose directly from MuJoCo.
- Next steps: match speeds, train several seeds, vary terrain and friction, and reduce PPO's offset on straights.

## Credits

The `curiosity-mars-rover/` package is MIT licensed, © 2024 Karimov Amir. See its `LICENSE` file.
