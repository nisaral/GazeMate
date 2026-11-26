"""Keyboard teleop (Linux terminal): w/s tilt, a/d pan, c centre, q quit."""
import sys
import termios
import tty

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

STEP = 0.08  # rad per key press


def getch() -> str:
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def main():
    rclpy.init()
    node = Node('key_teleop')
    pub = node.create_publisher(JointState, 'gazemate/cmd', 10)
    pan = tilt = 0.0
    print('w/s tilt, a/d pan, c centre, q quit')
    while True:
        k = getch()
        if k == 'q':
            break
        pan += {'a': STEP, 'd': -STEP}.get(k, 0.0)
        tilt += {'w': STEP, 's': -STEP}.get(k, 0.0)
        if k == 'c':
            pan = tilt = 0.0
        pan = max(-1.57, min(1.57, pan))
        tilt = max(-1.0, min(1.0, tilt))
        pub.publish(JointState(name=['pan', 'tilt'], position=[pan, tilt]))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
