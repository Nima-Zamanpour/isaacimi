# MuJoCo + ROS 2 Jazzy + Nav2. Needs no NVIDIA GPU.
#   docker build -t isaacimi-mujoco -f docker/mujoco.Dockerfile docker
FROM ros:jazzy-ros-base

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    # Rendering, with a window or headless through EGL
    libegl1 libgl1 libgl1-mesa-dri libglfw3 \
    ros-jazzy-rmw-cyclonedds-cpp \
    ros-jazzy-rviz2 \
    # Navigation + SLAM + tools
    ros-jazzy-nav2-bringup \
    ros-jazzy-slam-toolbox \
    ros-jazzy-tf2-tools \
    ros-jazzy-teleop-twist-keyboard \
    # NumPy has to be Ubuntu's version, the ROS messages are compiled against it
    python3-cerberus python3-click python3-numpy python3-pil \
    python3-pip python3-pytest python3-scipy python3-yaml \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --break-system-packages \
    "mujoco==4.2.0" "usd-core==25.11" "matplotlib>=3.7" "numpy<2" ruff

# The repository is mounted here at run time, so code changes need no rebuild
ENV PYTHONPATH=/isaacimi/src \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
WORKDIR /isaacimi

CMD ["bash"]
