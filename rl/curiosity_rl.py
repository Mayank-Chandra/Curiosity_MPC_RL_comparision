"""Curiosity path-tracking env. The reference path is the one in curiosity_mpc.m."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

# Observation preview distances along the path (m). The first 1.2 m is the MPC
# horizon (N=12, ds=0.1); the longer ones let the policy see corners early.
PREVIEW_M = (0.3, 0.8, 1.2, 2.4, 4.0)


def wrap_pi(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def quat_to_rpy(w: float, x: float, y: float, z: float) -> tuple[float, float, float]:
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


class SquarePath:
    """Same construction, projection and sampling as the MATLAB functions."""

    def __init__(self, x0: float, y0: float, yaw0: float, half_size: float = 20.0,
                 corner_blend: float = 1.2, ccw: bool = True) -> None:
        side = 2.0 * half_size
        local = np.array([[0, 0], [side, 0], [side, side], [0, side], [0, 0]], dtype=float)
        if not ccw:
            local[:, 1] *= -1.0
        c, s = math.cos(yaw0), math.sin(yaw0)
        self.pts = np.array([x0, y0]) + local @ np.array([[c, -s], [s, c]]).T
        seg = np.diff(self.pts, axis=0)
        self.seg_lens = np.hypot(seg[:, 0], seg[:, 1])
        self.seg_yaws = np.arctan2(seg[:, 1], seg[:, 0])
        self.seg_cum = np.concatenate([[0.0], np.cumsum(self.seg_lens)])
        self.perimeter = float(self.seg_cum[-1])
        self.corner_blend = float(corner_blend)

    def project(self, x: float, y: float) -> tuple[float, float]:
        """Return (arc length, signed cross-track error, positive = left of path)."""
        p = np.array([x, y])
        best = (float("inf"), 0.0, 0.0)
        for i in range(4):
            a, ab = self.pts[i], self.pts[i + 1] - self.pts[i]
            t = float(np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0))
            e = p - (a + t * ab)
            d = float(np.hypot(*e))
            if d < best[0]:
                side = math.copysign(1.0, ab[0] * e[1] - ab[1] * e[0])
                best = (d, float(self.seg_cum[i] + t * self.seg_lens[i]), side * d)
        return best[1], best[2]

    def sample(self, s: float) -> tuple[float, float, float]:
        s %= self.perimeter
        i = min(int(np.searchsorted(self.seg_cum[1:] + 1e-9, s)), 3)
        t = float(np.clip((s - self.seg_cum[i]) / self.seg_lens[i], 0.0, 1.0))
        x, y = self.pts[i] + t * (self.pts[i + 1] - self.pts[i])
        yaw = float(self.seg_yaws[i])
        rem = (1.0 - t) * self.seg_lens[i]
        if rem < self.corner_blend:
            alpha = 1.0 - rem / self.corner_blend
            yaw = wrap_pi(yaw + alpha * wrap_pi(float(self.seg_yaws[(i + 1) % 4]) - yaw))
        return float(x), float(y), yaw


class CuriosityMarsEnv(gym.Env):
    metadata = {"render_modes": []}

    # Identical to the MATLAB parameters
    dt_ctrl = 0.10
    v_lim, steer_lim = 1.2, 0.55
    d_v_lim, d_steer_lim = 0.35, 0.20
    wheel_r, track_w, wheelbase, rear_ratio = 0.24, 1.16, 1.10, -0.5
    tilt_warn = math.radians(22.0)

    def __init__(self, xml_path: str | Path | None = None,
                 spawn_xy: tuple[float, float] = (-20.0, -20.0),
                 spawn_yaw_deg: float = 0.0, spawn_z: float | None = None,
                 half_size: float = 20.0, corner_blend: float = 1.2, ccw: bool = True,
                 random_start: bool = True, max_steps: int = 600,
                 cte_limit: float = 3.0, n_laps: float = 1.0) -> None:
        super().__init__()
        default_xml = Path(__file__).resolve().parent.parent / "mjcf" / "curiosity.xml"
        self.model = mujoco.MjModel.from_xml_path(str(xml_path or default_xml))
        self.data = mujoco.MjData(self.model)
        if self.model.nu < 10 or self.model.nq < 7:
            raise ValueError("Expected a free-joint rover with 10 actuators")
        self.chassis_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
        if self.chassis_body_id < 0:
            raise ValueError("No body named 'chassis' in the model")

        self.frame_skip = max(1, round(self.dt_ctrl / self.model.opt.timestep))
        self.random_start = random_start
        self.max_steps = max_steps
        self.cte_limit = cte_limit
        self.n_laps = n_laps

        yaw0 = math.radians(spawn_yaw_deg)
        self.path = SquarePath(spawn_xy[0], spawn_xy[1], yaw0, half_size, corner_blend, ccw)

        # Ride height above the terrain, so any point on the path can be a start
        mujoco.mj_forward(self.model, self.data)
        z0 = float(self.model.qpos0[2] if spawn_z is None else spawn_z)
        ground = self._ground_height(*spawn_xy)
        self.ride_height = None if ground is None else z0 - ground
        self.spawn_z = z0

        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        n_obs = 2 * len(PREVIEW_M) + 11
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n_obs,), dtype=np.float32)

    def _ground_height(self, x: float, y: float) -> float | None:
        """Height of the highest static collision geom under (x, y)."""
        pnt = np.array([x, y, 100.0])
        vec = np.array([0.0, 0.0, -1.0])
        gid = np.zeros(1, dtype=np.int32)
        m = self.model
        for _ in range(50):
            args = (m, self.data, pnt, vec, None, 1, -1, gid)
            try:
                dist = mujoco.mj_ray(*args)
            except TypeError:  # newer MuJoCo also takes a normal output
                dist = mujoco.mj_ray(*args, None)
            if dist < 0:
                return None
            g = int(gid[0])
            hit_z = pnt[2] - dist
            static = m.body_weldid[m.geom_bodyid[g]] == 0
            if static and (m.geom_contype[g] or m.geom_conaffinity[g]):
                return float(hit_z)
            pnt[2] = hit_z - 1e-3
        return None

    def _pose(self) -> tuple[float, float, float, float, float]:
        pos = self.data.xpos[self.chassis_body_id]
        roll, pitch, yaw = quat_to_rpy(*(float(q) for q in self.data.xquat[self.chassis_body_id]))
        return float(pos[0]), float(pos[1]), yaw, roll, pitch

    def _obs(self) -> np.ndarray:
        x, y, yaw, roll, pitch = self._pose()
        s, cte = self.path.project(x, y)
        c, sn = math.cos(yaw), math.sin(yaw)
        preview = []
        for ahead in PREVIEW_M:
            rx, ry, _ = self.path.sample(s + ahead)
            dx, dy = rx - x, ry - y
            preview += [(c * dx + sn * dy) / 4.0, (-sn * dx + c * dy) / 4.0]
        heading_err = wrap_pi(self.path.sample(s + PREVIEW_M[0])[2] - yaw)
        vel = np.zeros(6)  # [angular, linear] in the chassis frame
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY,
                                 self.chassis_body_id, vel, 1)
        return np.array(preview + [
            cte / 2.0, math.sin(heading_err), math.cos(heading_err),
            vel[3] / self.v_lim, vel[4] / self.v_lim, vel[2],
            roll, pitch, self.prev_v / self.v_lim, self.prev_delta / self.steer_lim,
            max(abs(roll), abs(pitch)) / self.tilt_warn,
        ], dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        rng = self.np_random
        s0, lateral, dyaw = 0.0, 0.0, 0.0
        if self.random_start:
            s0 = float(rng.uniform(0.0, self.path.perimeter))
            lateral = float(rng.uniform(-0.5, 0.5))
            dyaw = float(rng.uniform(-0.3, 0.3))
        x, y, _ = self.path.sample(s0)
        seg = min(int(np.searchsorted(self.path.seg_cum[1:], s0)), 3)
        tangent = float(self.path.seg_yaws[seg])
        x -= lateral * math.sin(tangent)
        y += lateral * math.cos(tangent)

        mujoco.mj_resetData(self.model, self.data)
        ground = self._ground_height(x, y)
        z = self.spawn_z
        if ground is not None and self.ride_height is not None:
            z = ground + self.ride_height
        half = 0.5 * (tangent + dyaw)
        self.data.qpos[:7] = [x, y, z, math.cos(half), 0.0, 0.0, math.sin(half)]
        mujoco.mj_forward(self.model, self.data)
        for _ in range(5 * self.frame_skip):  # let the suspension settle
            mujoco.mj_step(self.model, self.data)

        px, py = self._pose()[:2]
        self.prev_s = self.path.project(px, py)[0]
        self.prev_v = self.prev_delta = 0.0
        self.lap_progress = 0.0
        self.step_count = 0
        return self._obs(), {}

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        roll, pitch = self._pose()[3:]
        tilt = max(abs(roll), abs(pitch))
        tilt_scale = 1.0
        if tilt > self.tilt_warn:
            tilt_scale = max(0.2, 1.0 - (tilt - self.tilt_warn) / math.radians(20.0))

        # Action is a target command, rate limited exactly like the MPC
        v = float(np.clip(0.5 * (a[0] + 1.0) * self.v_lim,
                          self.prev_v - self.d_v_lim, self.prev_v + self.d_v_lim))
        v = min(v, max(self.v_lim * tilt_scale, self.prev_v - self.d_v_lim))
        delta = float(np.clip(a[1] * self.steer_lim,
                              self.prev_delta - self.d_steer_lim,
                              self.prev_delta + self.d_steer_lim))
        self._drive(v, delta)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self.step_count += 1

        x, y, yaw, roll, pitch = self._pose()
        s, cte = self.path.project(x, y)
        per = self.path.perimeter
        ds = float(np.clip((s - self.prev_s + 0.5 * per) % per - 0.5 * per, -1.5, 1.5))
        self.prev_s = s
        self.lap_progress += ds / per
        heading_err = wrap_pi(self.path.sample(s + PREVIEW_M[0])[2] - yaw)

        # Progress only pays well when it is made on the path
        progress = ds / (self.v_lim * self.dt_ctrl)
        reward = progress * math.exp(-2.0 * cte * cte) if progress > 0 else progress
        reward -= 0.05 * min(cte * cte, 4.0) + 0.05 * min(heading_err ** 2, 1.0)
        reward -= 0.05 * (((v - self.prev_v) / self.d_v_lim) ** 2
                          + ((delta - self.prev_delta) / self.d_steer_lim) ** 2)
        self.prev_v, self.prev_delta = v, delta

        flipped = max(abs(roll), abs(pitch)) > math.radians(65.0)
        off_path = abs(cte) > self.cte_limit
        reached = self.lap_progress >= self.n_laps
        if flipped or off_path:
            reward -= 20.0
        elif reached:
            reward += 20.0

        info = {"cte": cte, "lap_progress": self.lap_progress, "x": x, "y": y, "yaw": yaw,
                "roll_deg": math.degrees(roll), "pitch_deg": math.degrees(pitch),
                "v_cmd": v, "delta_cmd": delta, "tilt_scale": tilt_scale,
                "reached": reached, "off_path": off_path, "flipped": flipped}
        terminated = bool(flipped or off_path or reached)
        truncated = bool(self.step_count >= self.max_steps)
        return self._obs(), float(reward), terminated, truncated, info

    def _drive(self, v: float, delta: float) -> None:
        front, rear = delta, self.rear_ratio * delta
        beta = math.atan(0.5 * (math.tan(front) + math.tan(rear)))
        yaw_rate = v * math.cos(beta) * (math.tan(front) - math.tan(rear)) / self.wheelbase
        vx = v * math.cos(beta)
        w_l = float(np.clip((vx - 0.5 * self.track_w * yaw_rate) / self.wheel_r, -15, 15))
        w_r = float(np.clip((vx + 0.5 * self.track_w * yaw_rate) / self.wheel_r, -15, 15))
        self.data.ctrl[:10] = [front, front, rear, rear, w_l, w_r, w_l, w_r, w_l, w_r]