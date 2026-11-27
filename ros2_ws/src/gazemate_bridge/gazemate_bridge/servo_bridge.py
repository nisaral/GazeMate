"""Subscribes /gazemate/cmd (JointState, radians, 0 = centre; pan +left, tilt +up),
sends HTTP servo commands to the ESP32-CAM, and publishes /gazemate/joint_states."""
import math
import threading
import time

import requests
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState


def rad_to_deg(r: float) -> int:
    return int(round(90 + math.degrees(r)))


def deg_to_rad(d: float) -> float:
    return math.radians(d - 90)


class ServoBridge(Node):
    def __init__(self):
        super().__init__('servo_bridge')
        ip = self.declare_parameter('robot_ip', '192.168.1.50').value
        port = self.declare_parameter('ctrl_port', 80).value
        self.base = f'http://{ip}:{port}'
        self.target = None
        self.lock = threading.Lock()
        self.session = requests.Session()
        self.pub = self.create_publisher(JointState, 'gazemate/joint_states', 10)
        self.create_subscription(JointState, 'gazemate/cmd', self.on_cmd, 10)
        threading.Thread(target=self._sender, daemon=True).start()

    def on_cmd(self, msg: JointState):
        cmd = dict(zip(msg.name, msg.position))
        with self.lock:
            self.target = (cmd.get('pan', 0.0), cmd.get('tilt', 0.0))

    def _sender(self):
        # Only the newest command is sent; stale ones are dropped to keep latency low.
        period = 1.0 / 30
        while rclpy.ok():
            t0 = time.monotonic()
            with self.lock:
                t, self.target = self.target, None
            try:
                if t is not None:
                    r = self.session.get(f'{self.base}/servo', timeout=0.5, params={
                        'pan': rad_to_deg(t[0]), 'tilt': rad_to_deg(t[1])})
                else:
                    r = self.session.get(f'{self.base}/state', timeout=0.5)
                s = r.json()
                js = JointState()
                js.header.stamp = self.get_clock().now().to_msg()
                js.name = ['pan', 'tilt']
                js.position = [deg_to_rad(s['pan']), deg_to_rad(s['tilt'])]
                self.pub.publish(js)
            except Exception as e:  # noqa: BLE001
                self.get_logger().warn(f'robot unreachable: {e}', throttle_duration_sec=5.0)
                time.sleep(0.5)
            time.sleep(max(0.0, period - (time.monotonic() - t0)))


def main():
    rclpy.init()
    rclpy.spin(ServoBridge())


if __name__ == '__main__':
    main()
