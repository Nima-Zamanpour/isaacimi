# ROS 2 → MQTT bridge

The bridge uses [ika-rwth-aachen/mqtt_client](https://github.com/ika-rwth-aachen/mqtt_client). [translator_node.py](../mqtt_bridge/translator_node.py) converts `/cmd_vel` (`Twist`) and `/odom/filtered` (`Odometry`) into timestamped JSON strings, and the bridge publishes them to an MQTT broker.

1. Set your broker host and port in [mqtt_bridge/bridge_config.yaml](../mqtt_bridge/bridge_config.yaml).
2. Start the bridge:
   ```bash
   ./run_pipeline.sh
   ```
3. Watch the messages with an MQTT client such as [MQTT Explorer](https://mqtt-explorer.com/).

To forward another topic:

1. Add it with its message type to `topics_to_translate` in `translator_node.py`, together with an `elif` branch that builds its payload. The translated topic is published as `<topic>_str`.
2. Add `<topic>_str` to `ros_topics` in `bridge_config.yaml`, with its own entry modelled on the existing ones.

---

[Back to the README](../README.md)
