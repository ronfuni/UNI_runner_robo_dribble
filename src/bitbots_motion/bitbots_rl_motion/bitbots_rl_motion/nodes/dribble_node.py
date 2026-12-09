import csv
import math
import os
from datetime import datetime

import numpy as np
import onnxruntime as rt
import rclpy
from ament_index_python import get_package_share_directory
from rclpy.executors import MultiThreadedExecutor
from std_msgs.msg import Empty

from bitbots_msgs.msg import JointCommand
from bitbots_rl_motion.handlers.ball_handler import BallHandler
from bitbots_rl_motion.handlers.command_handler import CommandHandler
from bitbots_rl_motion.handlers.gravity_handler import GravityHandler
from bitbots_rl_motion.handlers.gyro_handler import GyroHandler
from bitbots_rl_motion.handlers.joint_handler import JointHandler
from bitbots_rl_motion.handlers.robot_state_handler import RobotStateHandler
from bitbots_rl_motion.nodes.rl_node import RLNode

# Command types, in the observation order of the trained MultiCommand (the one-hot
# prefix and the concatenated command tail follow this order). Each block is
# zeroed unless it is the active type; the stand type carries no block of its own.
VELOCITY, PATH, FOOTSTEP, GOAL_POSE, KICK, STAND = range(6)
NUM_COMMAND_TYPES = 6
COMMAND_TYPE_NAMES = ("velocity", "path", "footstep", "goal_pose", "kick", "stand")

# Per-block widths of the command tail (stand contributes nothing).
VELOCITY_DIM = 3
PATH_DIM = 18  # 8 path points (x, y) + goal orientation (cos, sin)
FOOTSTEP_DIM = 32  # 4 footsteps x 8
GOAL_POSE_DIM = 4
KICK_DIM = 3  # [cos(dir_err), sin(dir_err), strength]
# Sensed ball state [ball_x, ball_y, ball_vx, ball_vy] (base frame). Its own
# observation term after the command, zeroed off the kick command.
BALL_DIM = 4


class MjLabDribbleNode(RLNode):

    def __init__(self):
        super().__init__(node_name="mjlab_dribble_node")

        self._control_dt = float(self.get_parameter("phase.control_dt").value)
        self._gait_frequency = float(self.get_parameter("phase.gait_frequency").value)

        # Same topic as the other walking policies; the HCM arbitrates.
        self._joint_command_pub = self.create_publisher(JointCommand, "walking_motor_goals", 10)

        self._gyro_handler = GyroHandler(self)
        self._gravity_handler = GravityHandler(self)
        self._joint_handler = JointHandler(self)
        self._robot_state_handler = RobotStateHandler(self)
        self._ball_handler = BallHandler(self)
        #self._command_handler = CommandHandler(self)

        # Loading model.
        model = self.get_parameter("model").value
        self.load_model(model)

    def destroy_node(self) -> None:
        super().destroy_node()

    # ------------------------------------------------------------------ #
    # gait clock (read by the footstep handler)
    # ------------------------------------------------------------------ #
    def gait_step(self) -> int:
        """Index of the next footstep touchdown, from the gait clock.

        Two footsteps land per gait period, so this is ``floor(2 * f * t)``.
        """
        return int(math.floor(2.0 * self._gait_frequency * self._gait_time))

    def _gait_phase_obs(self) -> np.ndarray:
        """[sin, cos] of the gait clock, zeroed while the command asks to stand.

        Mirrors the training-time phase term (``observations.phase``): the clock
        runs freely, and the observation is zeroed under the stand command so the
        policy plants its feet instead of marching on the spot.
        """
        theta = 2.0 * np.pi * self._gait_frequency * self._gait_time
        return np.array([np.sin(theta), np.cos(theta)], dtype=np.float32)


    def _ball_obs(self) -> np.ndarray:
        """Sensed ball state, its own term after the command; zeroed off kick."""
        ball_obs = self._ball_handler._get_ball_pos()
        if ball_obs is None:
            return np.zeros(BALL_DIM, dtype=np.float32)
        return np.concatenate([ball_obs,[0.0, 0.0]], dtype=np.float32)  # ball velocity is not observed

    # ------------------------------------------------------------------ #
    # RLNode hooks
    # ------------------------------------------------------------------ #
    def obs(self) -> np.ndarray:
        observation = np.hstack(
            [
                self._gyro_handler.get_gyro(),
                self._gravity_handler.get_gravity(),
                self._joint_handler.get_angle_data(),
                self._joint_handler.get_velocity_data(),
                self._previous_action.get_previous_action(),
                self._gait_phase_obs(),
                [1.0, 1.0, 0.0, 0.5], # wacker placeholder für kick command obs
                self._ball_obs(),   
                [0.0, 0.0, 0.15, 0.0, 0.3, 0.0, 0.45, 0.0, 0.6, 0.0, 0.75, 0.0, 0.9, 0.0, 1.05, 0.0, 1.2, 0.0], # wacker placeholder für path command obs
            ]
        ).astype(np.float32)
        return observation

    def publisher(self, onnx_pred: np.ndarray) -> None:
        joint_command = self._joint_handler.get_joint_commands(onnx_pred)
        self._joint_command_pub.publish(joint_command)

    def allowed_states(self) -> bool:
        return self._robot_state_handler.is_walkable()

    def _phase_update_hook(self) -> None:
        # The gait clock keeps advancing under every command type; only the phase
        # observation is zeroed under the stand command, exactly as in training.
        self._gait_time += self._control_dt

    def initialize_observation(self) -> None:
        # Restart the gait clock, as an episode does in training, and start the
        # previous-action feedback term from zero.
        self._gait_time = 0.0
        self._previous_action.set_previous_action(np.zeros_like(self._previous_action.get_previous_action()))


def main():
    rclpy.init()

    node = MjLabDribbleNode()

    # MultiThreadedExecutor so the kick action's timed execute callback (its own
    # reentrant callback group) runs concurrently with the control timer.
    executor = MultiThreadedExecutor()
    executor.add_node(node)

    try:
        executor.spin()
    finally:
        node.destroy_node()
        rclpy.shutdown()
