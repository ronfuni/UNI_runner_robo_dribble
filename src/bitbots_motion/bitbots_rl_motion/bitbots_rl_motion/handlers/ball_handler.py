import math
from typing import Optional

from bitbots_rl_motion.handlers import Handler
import tf2_ros
from bitbots_tf_buffer import Buffer
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
import numpy as np
from rclpy.duration import Duration
from rclpy.time import Time

class BallHandler(Handler):
    def __init__(self, node):
        self._node = node
        self._ball_pose: Optional[PoseWithCovarianceStamped] = None
        self._odom_frame = str(node.declare_parameter("odom_frame", "odom").value)
        self._base_footprint_frame = str(node.declare_parameter("base_footprint_frame", "base_footprint").value)
        # tf buffer to read the robot's yaw in odom (odom -> base_footprint).
        self._tf_buffer = Buffer(node=self._node)

    def _ball_callback(self, msg: PoseWithCovarianceStamped) -> None:
        self._ball_pose = msg

    def _get_ball_pos(self) -> Optional[np.ndarray]:
        if self._ball_pose is None:
            return None
        pose_stamped = PoseStamped()
        pose_stamped.header.frame_id = self._ball_pose.header.frame_id
        pose_stamped.header.stamp = Time(seconds=0).to_msg()
        pose_stamped.pose = self._ball_pose.pose.pose
        try:
            transformed = self._tf_buffer.transform(pose_stamped, "base_footprint", timeout=Duration(seconds=0.1))
            return np.array([transformed.pose.position.x, transformed.pose.position.y], dtype=np.float32)
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException) as e:
            self._node.get_logger().warn(f"Ball TF transform to base_footprint failed: {e}", throttle_duration_sec=1.0)
            return None

    def has_data(self) -> bool:
        # Non-blocking: missing cmd_vel/ball just yield zeros, so the policy can
        # run (standing) before any command or ball is received.
        return True
