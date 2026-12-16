from click.testing import CliRunner

from isaacimi.cli import cli_main

from conftest import EXAMPLE_BLUEPRINTS


def test_help_works_without_isaac_sim():
    result = CliRunner().invoke(cli_main, ["sim", "--help"])
    assert result.exit_code == 0
    assert "validate" in result.output
    assert "run" in result.output


def test_validate_example_blueprints():
    result = CliRunner().invoke(cli_main, ["sim", "validate", *map(str, EXAMPLE_BLUEPRINTS)])
    assert result.exit_code == 0, result.output
    assert result.output.count("OK") == len(EXAMPLE_BLUEPRINTS)


def test_validate_reports_invalid_blueprint(blueprint_dict, write_blueprint):
    blueprint_dict["app"]["renderer"] = "Raster"
    path = write_blueprint(blueprint_dict)
    result = CliRunner().invoke(cli_main, ["sim", "validate", path])
    assert result.exit_code == 1
    assert "FAIL" in result.output
    assert "app.renderer" in result.output


def test_validate_requires_a_path():
    result = CliRunner().invoke(cli_main, ["sim", "validate"])
    assert result.exit_code != 0
