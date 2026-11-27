"""Real robot:  ros2 launch gazemate_bridge gazemate.launch.py robot_ip:=192.168.1.50
Mock robot:  python sim/mock_robot.py   then
             ros2 launch gazemate_bridge gazemate.launch.py robot_ip:=127.0.0.1 ctrl_port:=8080 stream_port:=8081
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    ip = LaunchConfiguration('robot_ip')
    ctrl = LaunchConfiguration('ctrl_port')
    stream = LaunchConfiguration('stream_port')
    return LaunchDescription([
        DeclareLaunchArgument('robot_ip', default_value='192.168.1.50'),
        DeclareLaunchArgument('ctrl_port', default_value='80'),
        DeclareLaunchArgument('stream_port', default_value='81'),
        Node(package='gazemate_bridge', executable='camera_bridge',
             parameters=[{'robot_ip': ip, 'stream_port': ParameterValue(stream, value_type=int)}]),
        Node(package='gazemate_bridge', executable='servo_bridge',
             parameters=[{'robot_ip': ip, 'ctrl_port': ParameterValue(ctrl, value_type=int)}]),
    ])
