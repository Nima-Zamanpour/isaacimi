"""Loading and validation of simulation blueprints.

Nothing in this module depends on Isaac Sim or ROS 2, so blueprints can be checked
on any machine (e.g. in CI) with `isaacimi sim validate <blueprint>`.
"""
from pathlib import Path
from typing import Any, Dict, List

import yaml

from .blueprint_schema import BlueprintValidator, blueprint_schema
from .utils import resolve_path_in_blueprint

USD_EXTENSIONS = {".usd", ".usda"}
URDF_EXTENSIONS = {".urdf"}  # robot arms, only for the MuJoCo backend
PLUGIN_EXTENSIONS = {".py"}
BLUEPRINT_EXTENSIONS = {".yaml", ".yml"}


class BlueprintError(ValueError):
    """Raised when a blueprint is invalid. The message lists every problem found."""

    def __init__(self, blueprint_path: str, problems: List[str]) -> None:
        self.problems = problems
        details = "\n".join(f"  - {problem}" for problem in problems)
        super().__init__(f"Blueprint {blueprint_path} is invalid:\n{details}")


def is_urdf(path: str) -> bool:
    return Path(path).suffix.lower() in URDF_EXTENSIONS


def _flatten_errors(errors: Dict[Any, list], prefix: str = "") -> List[str]:
    """Turn Cerberus' nested error dict into readable 'field.path: message' lines."""
    lines = []
    for field, problems in errors.items():
        key = f"{prefix}.{field}" if prefix else str(field)
        for problem in problems:
            if isinstance(problem, dict):
                lines.extend(_flatten_errors(problem, key))
            else:
                lines.append(f"{key}: {problem}")
    return lines


def load_blueprint(blueprint_path: str) -> Dict[str, Any]:
    """Read a blueprint file, validate it against the schema and fill in defaults.

    Args:
        blueprint_path (str): path to the blueprint YAML file

    Raises:
        FileNotFoundError: if the blueprint file does not exist
        BlueprintError: if the file is not a YAML mapping or does not match the schema

    Returns:
        Dict[str, Any]: the normalized blueprint
    """
    path = Path(blueprint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Blueprint file {path} does not exist.")
    if path.suffix.lower() not in BLUEPRINT_EXTENSIONS:
        raise BlueprintError(blueprint_path, [f"file must have one of the extensions {sorted(BLUEPRINT_EXTENSIONS)}"])

    with open(path, "r", encoding="utf-8") as blueprint_file:
        try:
            data = yaml.safe_load(blueprint_file)
        except yaml.YAMLError as e:
            raise BlueprintError(blueprint_path, [f"invalid YAML: {e}"]) from e

    if not isinstance(data, dict):
        raise BlueprintError(blueprint_path, ["the top level of the file must be a mapping"])

    validator = BlueprintValidator(blueprint_schema)
    if not validator.validate(data):
        raise BlueprintError(blueprint_path, _flatten_errors(validator.errors))
    return validator.document


def check_blueprint_references(blueprint: Dict[str, Any], blueprint_path: str) -> List[str]:
    """Check that every file a blueprint points to exists, and that every plugin class used
    by a robot is declared under `robot_plugins`.

    Args:
        blueprint (Dict[str, Any]): a blueprint returned by `load_blueprint`
        blueprint_path (str): path to the blueprint file, used to resolve relative paths

    Returns:
        List[str]: a description of each problem found (empty if there are none)
    """
    problems: List[str] = []

    def check_file(path: str, location: str, extensions: set) -> None:
        try:
            resolve_path_in_blueprint(path, blueprint_path, allowed_extensions=extensions)
        except (FileNotFoundError, IsADirectoryError, ValueError) as e:
            problems.append(f"{location}: {e}")

    scene = blueprint["scene"]
    check_file(scene["environment"]["usd_path"], "scene.environment.usd_path", USD_EXTENSIONS)
    if "textures" in scene:
        check_file(scene["textures"], "scene.textures", {".yaml"})
    for prop in scene.get("props", []):
        check_file(prop["usd_path"], f"prop '{prop['name']}'", USD_EXTENSIONS)
    for robot in scene["robots"]:
        check_file(robot["usd_path"], f"robot '{robot['name']}'", USD_EXTENSIONS | URDF_EXTENSIONS)

    declared_classes = set()
    for index, entry in enumerate(blueprint.get("robot_plugins", [])):
        check_file(entry["filepath"], f"robot_plugins.{index}.filepath", PLUGIN_EXTENSIONS)
        declared_classes.update(entry["classes"])

    for robot in scene["robots"]:
        for plugin in robot.get("plugins", []):
            if plugin["class"] not in declared_classes:
                problems.append(
                    f"robot '{robot['name']}': plugin class '{plugin['class']}' is not listed under robot_plugins"
                )

    return problems


def validate_blueprint(blueprint_path: str) -> Dict[str, Any]:
    """Load a blueprint and run all checks that do not need Isaac Sim.

    Raises:
        FileNotFoundError: if the blueprint file does not exist
        BlueprintError: if the blueprint is invalid

    Returns:
        Dict[str, Any]: the normalized blueprint
    """
    blueprint = load_blueprint(blueprint_path)
    problems = check_blueprint_references(blueprint, blueprint_path)
    if problems:
        raise BlueprintError(blueprint_path, problems)
    return blueprint
