# ROS 2 Jazzy + GazeMate bridge/policy nodes. Lets you run the ROS side on Windows/Mac via Docker.
# Build (from repo root):  docker build -f docker/Dockerfile -t gazemate-ros .
# Run against the mock robot on the host:
#   python sim/mock_robot.py
#   docker run --rm -it gazemate-ros ros2 launch gazemate_bridge gazemate.launch.py \
#       robot_ip:=host.docker.internal ctrl_port:=8080 stream_port:=8081
FROM ros:jazzy-ros-base

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-pip python3-opencv python3-requests ros-jazzy-cv-bridge \
    && rm -rf /var/lib/apt/lists/*
RUN pip3 install --break-system-packages --no-cache-dir \
        torch --index-url https://download.pytorch.org/whl/cpu \
    && pip3 install --break-system-packages --no-cache-dir stable-baselines3 gymnasium mujoco

COPY . /GazeMate
WORKDIR /GazeMate/ros2_ws
RUN . /opt/ros/jazzy/setup.sh && colcon build --symlink-install

RUN echo 'source /opt/ros/jazzy/setup.bash && source /GazeMate/ros2_ws/install/setup.bash' >> /root/.bashrc
ENTRYPOINT ["/bin/bash", "-c", "source /opt/ros/jazzy/setup.bash && source /GazeMate/ros2_ws/install/setup.bash && exec \"$@\"", "--"]
CMD ["bash"]
