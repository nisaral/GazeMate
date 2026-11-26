from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    ip = LaunchConfiguration('robot_ip')
    return LaunchDescription([
        DeclareLaunchArgument('robot_ip', default_value='192.168.1.50'),
        Node(package='gazemate_bridge', executable='camera_bridge', parameters=[{'robot_ip': ip}]),
        Node(package='gazemate_bridge', executable='servo_bridge', parameters=[{'robot_ip': ip}]),
    ])
