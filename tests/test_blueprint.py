import pytest

from isaacimi.blueprint import BlueprintError, load_blueprint, validate_blueprint

from conftest import EXAMPLE_BLUEPRINTS


@pytest.mark.parametrize("path", EXAMPLE_BLUEPRINTS, ids=lambda p: p.name)
def test_example_blueprints_are_valid(path):
    validate_blueprint(str(path))


def test_minimal_blueprint_is_valid(blueprint_dict, write_blueprint):
    blueprint = validate_blueprint(write_blueprint(blueprint_dict))
    assert blueprint["scene"]["robots"][0]["name"] == "robot1"


def test_defaults_are_filled_in(blueprint_dict, write_blueprint):
    blueprint = load_blueprint(write_blueprint(blueprint_dict))
    assert blueprint["app"]["livestream"] is False


def test_yml_extension_is_accepted(blueprint_dict, write_blueprint):
    validate_blueprint(write_blueprint(blueprint_dict, filename="blueprint.yml"))


def test_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_blueprint(str(tmp_path / "missing.yaml"))


def test_wrong_file_extension_is_rejected(blueprint_dict, write_blueprint):
    with pytest.raises(BlueprintError, match="extensions"):
        load_blueprint(write_blueprint(blueprint_dict, filename="blueprint.json"))


def test_invalid_yaml_is_rejected(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text("app: [unclosed\n")
    with pytest.raises(BlueprintError, match="invalid YAML"):
        load_blueprint(str(path))


def test_non_mapping_is_rejected(write_blueprint):
    with pytest.raises(BlueprintError, match="mapping"):
        load_blueprint(write_blueprint(["not", "a", "mapping"]))


def test_missing_required_section(blueprint_dict, write_blueprint):
    del blueprint_dict["world"]
    with pytest.raises(BlueprintError, match="world: required field"):
        load_blueprint(write_blueprint(blueprint_dict))


def test_unknown_renderer(blueprint_dict, write_blueprint):
    blueprint_dict["app"]["renderer"] = "Raster"
    with pytest.raises(BlueprintError, match="app.renderer"):
        load_blueprint(write_blueprint(blueprint_dict))


def test_error_points_to_nested_field(blueprint_dict, write_blueprint):
    blueprint_dict["scene"]["robots"][0]["position"] = [0, 0]
    with pytest.raises(BlueprintError, match=r"scene\.robots\.0\.position"):
        load_blueprint(write_blueprint(blueprint_dict))


def test_all_problems_are_reported(blueprint_dict, write_blueprint):
    blueprint_dict["app"]["renderer"] = "Raster"
    blueprint_dict["scene"]["robots"][0]["orientation"] = [1, 0, 0]
    with pytest.raises(BlueprintError) as exc_info:
        load_blueprint(write_blueprint(blueprint_dict))
    assert len(exc_info.value.problems) == 2


def test_duplicate_robot_names(blueprint_dict, write_blueprint):
    robots = blueprint_dict["scene"]["robots"]
    robots.append(dict(robots[0], prim_path="/World/robot2"))
    with pytest.raises(BlueprintError, match="must be unique"):
        load_blueprint(write_blueprint(blueprint_dict))


def test_duplicate_plugin_classes(blueprint_dict, write_blueprint):
    blueprint_dict["robot_plugins"][0]["classes"] = ["MyPlugin", "MyPlugin"]
    with pytest.raises(BlueprintError, match="no duplicate"):
        load_blueprint(write_blueprint(blueprint_dict))


def test_missing_robot_usd(blueprint_dict, write_blueprint):
    blueprint_dict["scene"]["robots"][0]["usd_path"] = "does_not_exist.usd"
    with pytest.raises(BlueprintError, match="robot 'robot1'.*does not exist"):
        validate_blueprint(write_blueprint(blueprint_dict))


def test_missing_prop_usd(blueprint_dict, write_blueprint):
    blueprint_dict["scene"]["props"] = [
        {"name": "shelf", "usd_path": "shelf.usd", "prim_path": "/World/shelf"}
    ]
    with pytest.raises(BlueprintError, match="prop 'shelf'"):
        validate_blueprint(write_blueprint(blueprint_dict))


def test_environment_with_wrong_extension(blueprint_dict, write_blueprint, tmp_path):
    (tmp_path / "env.obj").write_text("")
    blueprint_dict["scene"]["environment"]["usd_path"] = "env.obj"
    with pytest.raises(BlueprintError, match="invalid file extension"):
        validate_blueprint(write_blueprint(blueprint_dict))


def test_missing_plugin_file(blueprint_dict, write_blueprint):
    blueprint_dict["robot_plugins"][0]["filepath"] = "missing_plugins.py"
    with pytest.raises(BlueprintError, match="robot_plugins.0.filepath"):
        validate_blueprint(write_blueprint(blueprint_dict))


def test_undeclared_plugin_class(blueprint_dict, write_blueprint):
    blueprint_dict["scene"]["robots"][0]["plugins"].append({"class": "OtherPlugin"})
    with pytest.raises(BlueprintError, match="'OtherPlugin' is not listed under robot_plugins"):
        validate_blueprint(write_blueprint(blueprint_dict))


def test_remote_asset_urls_are_not_checked(blueprint_dict, write_blueprint):
    blueprint_dict["scene"]["environment"]["usd_path"] = "omniverse://localhost/Library/warehouse.usd"
    validate_blueprint(write_blueprint(blueprint_dict))
