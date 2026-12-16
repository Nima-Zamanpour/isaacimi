#!/usr/bin/env bash
# Start the ROS 2 -> MQTT bridge container.
#   -D  run in the foreground (attached) to see bridge logs
set -e

DEBUG=false
while getopts "D" opt; do
  case $opt in
    D) DEBUG=true ;;
    *) echo "Usage: $0 [-D]"; exit 1 ;;
  esac
done

cd "$(dirname "$0")"

echo "Starting MQTT bridge container..."
if [ "$DEBUG" = true ]; then
  docker compose up mqtt_bridge
else
  docker compose up -d mqtt_bridge
fi
