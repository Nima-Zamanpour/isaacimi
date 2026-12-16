FROM nvcr.io/nvidia/isaac-sim:4.5.0

ENV DEBIAN_FRONTEND=noninteractive

# Install dependencies and remove cache
RUN --mount=type=cache,target=/var/cache/apt \
    # Some Isaac Sim base images may include deb.sury.org sources; those can
    # override Ubuntu Jammy libs and break ROS dependencies (e.g., libbrotli).
    rm -f /etc/apt/sources.list.d/*sury* \
    && if [ -f /etc/apt/sources.list ]; then sed -i '/deb\.sury\.org/d' /etc/apt/sources.list; fi \
    && if [ -d /etc/apt/sources.list.d ]; then (grep -RIl 'deb\.sury\.org' /etc/apt/sources.list.d 2>/dev/null | xargs -r rm -f) || true; fi \
    && apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    curl \
    nano \
    # ROS2 Humble
    software-properties-common \
    && add-apt-repository universe \
    && curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo jammy) main" | tee /etc/apt/sources.list.d/ros2.list > /dev/null \
    # Ensure Ubuntu Jammy's brotli libs are used (avoids dependency conflicts)
    && apt-get update \
    && apt-get install -y --no-install-recommends --allow-downgrades libbrotli1=1.0.9-2build6 \
    && apt-mark hold libbrotli1 \
    && apt-get install -y --no-install-recommends \
    ros-humble-ros-base \
    ros-humble-vision-msgs \
    ros-humble-rviz2 \
    # Install both FastRTPS and CycloneDDS
    ros-humble-rmw-cyclonedds-cpp \
    ros-humble-rmw-fastrtps-cpp \
    # This includes various dev tools including colcon
    ros-dev-tools \
    ros-humble-foxglove-bridge \
    # Navigation + SLAM + tools
    ros-humble-nav2-bringup \
    ros-humble-slam-toolbox \
    ros-humble-tf2-tools \
    ros-humble-teleop-twist-keyboard \
    && apt -y autoremove && apt clean autoclean \
    && rm -rf /var/lib/apt/lists/* \
    # Add sourcing of setup.bash to .bashrc
    && echo "source /opt/ros/humble/setup.bash" >> ${HOME}/.bashrc

ENV IN_DOCKER=1

COPY . /isaacimi
# Create symlink to Isaac Sim install
RUN ln -sf /isaac-sim /isaacimi/_isaac_sim
# Install isaacimi
RUN /isaacimi/scripts/install.sh

WORKDIR /isaacimi
