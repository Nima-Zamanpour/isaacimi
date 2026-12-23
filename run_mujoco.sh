#!/usr/bin/env bash
# Build the MuJoCo + ROS 2 image if needed and open a shell in the container. Needs no NVIDIA GPU.
# Run it again in another terminal to get a second shell in the same container.
#   ./run_mujoco.sh [command]   run a command instead of a shell
set -e
cd "$(dirname "$0")"

IMAGE=isaacimi-mujoco
NAME=isaacimi-mujoco
COMMAND=("${@:-bash}")
TERMINAL=(-i)
[ -t 0 ] && [ -t 1 ] && TERMINAL=(-it)

if ! docker image inspect "$IMAGE" > /dev/null 2>&1; then
  docker build -t "$IMAGE" -f docker/mujoco.Dockerfile docker
fi

if [ -n "$(docker ps -q -f "name=^${NAME}$")" ]; then
  exec docker exec "${TERMINAL[@]}" "$NAME" /ros_entrypoint.sh "${COMMAND[@]}"
fi
exec docker run --rm "${TERMINAL[@]}" --name "$NAME" --ipc=host \
  -e DISPLAY="${DISPLAY:-}" -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v "$PWD":/isaacimi -v isaacimi-cache:/root/.cache/isaacimi "$IMAGE" "${COMMAND[@]}"
