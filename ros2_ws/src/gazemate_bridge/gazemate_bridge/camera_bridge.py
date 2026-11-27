"""Reads the ESP32-CAM MJPEG stream and publishes sensor_msgs/Image on /gazemate/image."""
import threading
import time

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


class CameraBridge(Node):
    def __init__(self):
        super().__init__('camera_bridge')
        ip = self.declare_parameter('robot_ip', '192.168.1.50').value
        port = self.declare_parameter('stream_port', 81).value
        self.url = f'http://{ip}:{port}/stream'
        self.pub = self.create_publisher(Image, 'gazemate/image', 1)
        self.bridge = CvBridge()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while rclpy.ok():
            cap = cv2.VideoCapture(self.url)
            if not cap.isOpened():
                self.get_logger().warn(f'cannot open {self.url}, retrying')
                time.sleep(1.0)
                continue
            self.get_logger().info(f'streaming from {self.url}')
            while rclpy.ok():
                ok, frame = cap.read()
                if not ok:
                    break
                msg = self.bridge.cv2_to_imgmsg(frame, 'bgr8')
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.header.frame_id = 'gazemate_camera'
                self.pub.publish(msg)
            cap.release()


def main():
    rclpy.init()
    rclpy.spin(CameraBridge())


if __name__ == '__main__':
    main()
