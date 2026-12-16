#!/usr/bin/env bash
# Build and start the Isaac Sim container, then open a shell inside it.
#   -D  run in the foreground (attached) to see container logs
set -e

# Allow local containers to open windows on the host X server
xhost +local: > /dev/null

DEBUG=false
while getopts "D" opt; do
  case $opt in
    D) DEBUG=true ;;
    *) echo "Usage: $0 [-D]"; exit 1 ;;
  esac
done

cd "$(dirname "$0")"

if [ "$DEBUG" = true ]; then
  docker compose up isaacsim
else
  echo "Starting simulation container..."
  docker compose up -d isaacsim
  docker compose exec isaacsim bash
fi
