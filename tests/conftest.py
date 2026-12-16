import copy
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_BLUEPRINTS = sorted((REPO_ROOT / "examples" / "blueprints").glob("*.yaml"))

MINIMAL_BLUEPRINT = {
    "app": {"headless": True, "renderer": "RayTracedLighting"},
    "world": {"stage_units_in_meters": 1.0, "physics_dt": 0.0166, "rendering_dt": 0.0166},
    "scene": {
        "environment": {"usd_path": "env.usd", "prim_path": "/World/environment"},
        "robots": [
            {
                "name": "robot1",
                "usd_path": "robot.usd",
                "prim_path": "/World/robot1",
                "position": [0, 0, 0],
                "orientation": [1, 0, 0, 0],
                "plugins": [{"class": "MyPlugin", "params": {"speed": 1.0}}],
            }
        ],
    },
    "robot_plugins": [{"filepath": "plugins.py", "classes": ["MyPlugin"]}],
}


@pytest.fixture
def blueprint_dict():
    """A fresh copy of a minimal valid blueprint, safe to modify in a test."""
    return copy.deepcopy(MINIMAL_BLUEPRINT)


@pytest.fixture
def write_blueprint(tmp_path):
    """Write a blueprint to a temporary directory that also contains the files it references.

    Returns a function that takes the blueprint dict and returns the blueprint path as a string.
    """
    for name in ("env.usd", "robot.usd", "plugins.py"):
        (tmp_path / name).write_text("")

    def _write(blueprint, filename="blueprint.yaml"):
        path = tmp_path / filename
        path.write_text(yaml.safe_dump(blueprint), encoding="utf-8")
        return str(path)

    return _write
