"""Build script for the gazemate_bridge ROS 2 package (ament_python): installs the launch file and the
camera_bridge, servo_bridge, key_teleop and policy_node console scripts."""
from setuptools import setup

pkg = 'gazemate_bridge'
setup(
    name=pkg,
    version='0.1.0',
    packages=[pkg],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + pkg]),
        ('share/' + pkg, ['package.xml']),
        ('share/' + pkg + '/launch', ['launch/gazemate.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Keyush Nisar',
    license='MIT',
    entry_points={'console_scripts': [
        'camera_bridge = gazemate_bridge.camera_bridge:main',
        'servo_bridge = gazemate_bridge.servo_bridge:main',
        'key_teleop = gazemate_bridge.key_teleop:main',
        'policy_node = gazemate_bridge.policy_node:main',
    ]},
)
