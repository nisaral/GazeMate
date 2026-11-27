"""Runs a GazeMate controller inside ROS 2.

Subscribes: /gazemate/image (sensor_msgs/Image), /gazemate/joint_states (JointState)
Publishes:  /gazemate/cmd (JointState, absolute radians), /gazemate/target (geometry_msgs/PointStamped:
            x=u, y=v, z=visible)

Parameters:
  repo_root  path to the GazeMate repo (to import perception/ and sim2real/ code)
  policy     'ppo' | 'pd'
  ppo_path   checkpoint (default <repo_root>/checkpoints/ppo_gazemate_v2.pt; .zip also works)
  rate_hz    control rate (15 = training rate)
"""
import math
import sys
from pathlib import Path

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState


class PolicyNode(Node):
    def __init__(self):
        super().__init__('policy_node')
        root = Path(self.declare_parameter('repo_root', str(Path.home() / 'GazeMate')).value)
        policy = self.declare_parameter('policy', 'ppo').value
        ppo_path = self.declare_parameter(
            'ppo_path', str(root / 'checkpoints/ppo_gazemate_v2.pt')).value
        rate = self.declare_parameter('rate_hz', 15.0).value
        for sub in ('perception', 'sim2real', 'sim'):
            sys.path.insert(0, str(root / sub))
        from color_detector import ColorDetector
        from run_policy_http import MAX_STEP, PAN_LIM, TILT_LIM, ObsBuilder
        self.MAX_STEP, self.PAN_LIM, self.TILT_LIM = MAX_STEP, PAN_LIM, TILT_LIM

        if policy == 'ppo':
            # .pt = portable weights (sim2real/policy_io.py); works across NumPy versions.
            from policy_io import load_policy
            self.policy = load_policy(ppo_path)
        else:
            from pid_baseline import PDController
            self.policy = PDController()
        self.get_logger().info(f'policy={policy}')

        self.det, self.ob, self.bridge = ColorDetector(), ObsBuilder(), CvBridge()
        self.frame, self.joints, self.cmd = None, None, None
        self.create_subscription(Image, 'gazemate/image', self.on_image, 1)
        self.create_subscription(JointState, 'gazemate/joint_states', self.on_joints, 10)
        self.pub_cmd = self.create_publisher(JointState, 'gazemate/cmd', 10)
        self.pub_tgt = self.create_publisher(PointStamped, 'gazemate/target', 10)
        self.create_timer(1.0 / rate, self.tick)

    def on_image(self, msg):
        self.frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')

    def on_joints(self, msg):
        d = dict(zip(msg.name, msg.position))
        self.joints = (d.get('pan', 0.0), d.get('tilt', 0.0))
        if self.cmd is None:
            self.cmd = np.array(self.joints)

    def tick(self):
        if self.frame is None or self.joints is None:
            return
        u, v, vis, _ = self.det(self.frame)
        a = np.clip(self.policy(self.ob(u, v, vis, *self.joints)), -1, 1)
        self.ob.prev_action = a
        self.cmd = np.array([np.clip(self.cmd[0] + a[0] * self.MAX_STEP, *self.PAN_LIM),
                             np.clip(self.cmd[1] + a[1] * self.MAX_STEP, *self.TILT_LIM)])
        now = self.get_clock().now().to_msg()
        js = JointState(name=['pan', 'tilt'], position=[float(x) for x in self.cmd])
        js.header.stamp = now
        self.pub_cmd.publish(js)
        t = PointStamped()
        t.header.stamp, t.header.frame_id = now, 'gazemate_camera'
        t.point.x, t.point.y, t.point.z = float(u), float(v), float(vis)
        self.pub_tgt.publish(t)


def main():
    rclpy.init()
    rclpy.spin(PolicyNode())


if __name__ == '__main__':
    main()
