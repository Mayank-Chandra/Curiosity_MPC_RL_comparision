#!/usr/bin/env python3
"""ROS 2 bridge for the Curiosity rover MuJoCo model."""
import math
import os
import time

import mujoco
import mujoco.viewer
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray
from tf2_ros import TransformBroadcaster

JOINTS = [
    "j_rocker_L", "j_rocker_R", "j_bogie_L", "j_bogie_R",
    "j_steer_FL", "j_steer_FR", "j_steer_BL", "j_steer_BR",
    "j_drive_FL", "j_drive_FR", "j_drive_ML", "j_drive_MR", "j_drive_BL", "j_drive_BR",
]
DEFAULT_MJCF = "~/Desktop/Projects/New_Projects/curiosity_rover_MPC_RL/mjcf/curiosity.xml"
STEER_LIMIT = 0.6    # rad
DRIVE_LIMIT = 15.0   # rad/s
CMD_TIMEOUT = 0.5    # s


def set_xyz(msg, values):
    msg.x, msg.y, msg.z = map(float, values)


def set_quat(msg, wxyz):
    # MuJoCo orders quaternions w, x, y, z
    msg.w, msg.x, msg.y, msg.z = map(float, wxyz)


def yaw_to_quat_wxyz(yaw_rad: float) -> np.ndarray:
    half = 0.5 * yaw_rad
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


class CuriosityBridge(Node):
    def __init__(self):
        super().__init__("curiosity_mujoco_bridge")

        path = self.declare_parameter("mjcf_path", os.path.expanduser(DEFAULT_MJCF)).value
        rate = self.declare_parameter("publish_rate_hz", 50.0).value
        self.show_viewer = self.declare_parameter("viewer", True).value
        self.base_frame = self.declare_parameter("base_frame", "chassis").value
        self.odom_frame = self.declare_parameter("odom_frame", "odom").value
        self.zero_odom_at_start = self.declare_parameter("zero_odom_at_start", False).value

        # Bottom-left corner spawn for square-lap runs (adjust with margin if near cliff lip)
        spawn_x = float(self.declare_parameter("spawn_x", -20.0).value)
        spawn_y = float(self.declare_parameter("spawn_y", -20.0).value)
        spawn_z = float(self.declare_parameter("spawn_z", float("nan")).value)
        spawn_yaw_deg = float(self.declare_parameter("spawn_yaw_deg", 0.0).value)
        settle_steps = int(self.declare_parameter("spawn_settle_steps", 20).value)

        self.model = mujoco.MjModel.from_xml_path(path)
        self.data = mujoco.MjData(self.model)

        self._apply_spawn_pose(
            spawn_x,
            spawn_y,
            spawn_z,
            math.radians(spawn_yaw_deg),
            settle_steps=settle_steps,
        )
        self._store_default_reset_keyframe()

        self.substeps = max(1, round(1.0 / (rate * self.model.opt.timestep)))
        self.start_pos = self.data.qpos[:3].copy()
        self._spawn_qpos = self.data.qpos.copy()
        self._spawn_qvel = self.data.qvel.copy()

        # Actuator order: 4 steering (FL FR BL BR), then 6 drive (FL FR ML MR BL BR)
        self.cmd = np.zeros(self.model.nu, dtype=np.float64)
        self.cmd_time = time.monotonic()

        self.viewer = (
            mujoco.viewer.launch_passive(self.model, self.data)
            if self.show_viewer
            else None
        )

        self.tf = TransformBroadcaster(self)
        self.joint_pub = self.create_publisher(JointState, "/joint_states", 10)
        self.odom_pub = self.create_publisher(Odometry, "/odom", 10)
        self.imu_pub = self.create_publisher(Imu, "/imu/data", 10)
        self.create_subscription(Float64MultiArray, "/curiosity/cmd", self.on_cmd, 10)
        self.create_timer(self.substeps * self.model.opt.timestep, self.step)

    def _apply_spawn_pose(
        self,
        x: float,
        y: float,
        z: float,
        yaw_rad: float,
        settle_steps: int = 20,
    ) -> None:
        mujoco.mj_resetData(self.model, self.data)
        if self.model.nq >= 7:
            self.data.qpos[0] = x
            self.data.qpos[1] = y
            if math.isfinite(z):
                self.data.qpos[2] = z
            self.data.qpos[3:7] = yaw_to_quat_wxyz(yaw_rad)
        if self.model.nv >= 6:
            self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        # Brief settle so wheels/suspension rest on the heightfield without spawning mid-air/clipped
        for _ in range(max(0, settle_steps)):
            mujoco.mj_step(self.model, self.data)
        if self.model.nv >= 6:
            self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _store_default_reset_keyframe(self) -> None:
        if self.model.nkey >= 1:
            self.model.key_time[0] = 0.0
            self.model.key_qpos[0, :] = self.data.qpos
            self.model.key_qvel[0, :] = self.data.qvel
            if self.model.key_ctrl.shape[1] == self.model.nu:
                self.model.key_ctrl[0, :] = self.data.ctrl

    def _sync_after_viewer_reset(self) -> None:
        # Viewer Reset restores keyframe 0 when present; fall back to stored spawn pose if needed
        if self.model.nkey == 0 and np.linalg.norm(self.data.qpos[:2] - self._spawn_qpos[:2]) > 0.5:
            self.data.qpos[:] = self._spawn_qpos
            self.data.qvel[:] = self._spawn_qvel
            self.data.time = 0.0
            mujoco.mj_forward(self.model, self.data)
        self.cmd[:] = 0.0
        self.cmd_time = time.monotonic()
        self.start_pos = self.data.qpos[:3].copy()

    def on_cmd(self, msg):
        if len(msg.data) < self.model.nu:
            self.get_logger().warn(
                f"Need {self.model.nu} command values, got {len(msg.data)}",
                throttle_duration_sec=2.0,
            )
            return
        cmd = np.array(msg.data[: self.model.nu], dtype=np.float64)
        cmd[:4] = np.clip(cmd[:4], -STEER_LIMIT, STEER_LIMIT)
        cmd[4:] = np.clip(cmd[4:], -DRIVE_LIMIT, DRIVE_LIMIT)
        self.cmd = cmd
        self.cmd_time = time.monotonic()

    def step(self):
        prev_time = self.data.time
        ctrl = self.cmd.copy()
        # Stop the wheels if commands stop arriving; steering holds its angle
        if time.monotonic() - self.cmd_time > CMD_TIMEOUT:
            ctrl[4:] = 0.0
        self.data.ctrl[:] = ctrl

        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)

        if self.data.time < prev_time:
            self._sync_after_viewer_reset()

        if self.viewer is not None:
            if self.viewer.is_running():
                self.viewer.sync()
            else:
                self.viewer.close()
                self.viewer = None

        stamp = self.get_clock().now().to_msg()
        self.publish_odom(stamp)
        self.publish_joints(stamp)
        self.publish_imu(stamp)

    def publish_odom(self, stamp):
        pos = self.data.qpos[:3] - self.start_pos if self.zero_odom_at_start else self.data.qpos[:3]
        quat = self.data.qpos[3:7]

        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = self.odom_frame
        tf.child_frame_id = self.base_frame
        set_xyz(tf.transform.translation, pos)
        set_quat(tf.transform.rotation, quat)
        self.tf.sendTransform(tf)

        odom = Odometry()
        odom.header = tf.header
        odom.child_frame_id = self.base_frame
        set_xyz(odom.pose.pose.position, pos)
        set_quat(odom.pose.pose.orientation, quat)
        set_xyz(odom.twist.twist.linear, self.data.qvel[:3])
        set_xyz(odom.twist.twist.angular, self.data.qvel[3:6])
        self.odom_pub.publish(odom)

    def publish_joints(self, stamp):
        msg = JointState()
        msg.header.stamp = stamp
        msg.name = JOINTS
        msg.position = [float(self.data.joint(j).qpos[0]) for j in JOINTS]
        msg.velocity = [float(self.data.joint(j).qvel[0]) for j in JOINTS]
        self.joint_pub.publish(msg)

    def publish_imu(self, stamp):
        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = "imu_link"
        set_quat(imu.orientation, self.data.qpos[3:7])
        try:
            set_xyz(imu.linear_acceleration, self.data.sensor("acc").data)
            set_xyz(imu.angular_velocity, self.data.sensor("gyro").data)
        except KeyError:
            pass
        self.imu_pub.publish(imu)

    def destroy_node(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        super().destroy_node()


def main():
    rclpy.init()
    node = CuriosityBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()