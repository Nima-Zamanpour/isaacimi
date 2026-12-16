from pathlib import Path

import pytest

from isaacimi.utils import load_subclasses_from_file, resolve_path_in_blueprint


@pytest.fixture
def blueprint_path(tmp_path):
    path = tmp_path / "blueprints" / "sim.yaml"
    path.parent.mkdir()
    path.write_text("")
    return str(path)


class TestResolvePathInBlueprint:
    def test_relative_path_is_resolved_from_blueprint_directory(self, tmp_path, blueprint_path):
        asset = tmp_path / "robots" / "robot.usd"
        asset.parent.mkdir()
        asset.write_text("")
        resolved = resolve_path_in_blueprint("../robots/robot.usd", blueprint_path)
        assert Path(resolved) == asset.resolve()

    def test_absolute_path_is_kept(self, tmp_path, blueprint_path):
        asset = tmp_path / "robot.usd"
        asset.write_text("")
        assert Path(resolve_path_in_blueprint(str(asset), blueprint_path)) == asset.resolve()

    @pytest.mark.parametrize("url", [
        "http://example.com/robot.usd",
        "https://example.com/robot.usd",
        "omniverse://localhost/robot.usd",
    ])
    def test_urls_are_returned_unchanged(self, url, blueprint_path):
        assert resolve_path_in_blueprint(url, blueprint_path) == url

    def test_missing_file(self, blueprint_path):
        with pytest.raises(FileNotFoundError):
            resolve_path_in_blueprint("missing.usd", blueprint_path)

    def test_directory_is_rejected(self, tmp_path, blueprint_path):
        (tmp_path / "assets").mkdir()
        with pytest.raises(IsADirectoryError):
            resolve_path_in_blueprint("../assets", blueprint_path)

    def test_extension_is_checked_case_insensitively(self, tmp_path, blueprint_path):
        (tmp_path / "robot.USD").write_text("")
        resolve_path_in_blueprint("../robot.USD", blueprint_path, allowed_extensions={".usd"})

    def test_wrong_extension(self, tmp_path, blueprint_path):
        (tmp_path / "robot.obj").write_text("")
        with pytest.raises(ValueError, match="invalid file extension"):
            resolve_path_in_blueprint("../robot.obj", blueprint_path, allowed_extensions={".usd"})


PLUGIN_SOURCE = """
from json import JSONDecodeError  # imported subclass, must be ignored

class FirstError(Exception):
    pass

class SecondError(Exception):
    pass

class NotAnError:
    pass
"""


class TestLoadSubclassesFromFile:
    @pytest.fixture
    def plugin_file(self, tmp_path):
        path = tmp_path / "my_plugins.py"
        path.write_text(PLUGIN_SOURCE)
        return str(path)

    def test_finds_only_subclasses_defined_in_the_file(self, plugin_file):
        classes = load_subclasses_from_file(plugin_file, Exception)
        assert sorted(classes) == ["FirstError", "SecondError"]
        assert issubclass(classes["FirstError"], Exception)

    def test_allowed_names_filter(self, plugin_file):
        classes = load_subclasses_from_file(plugin_file, Exception, allowed_names=["SecondError"])
        assert list(classes) == ["SecondError"]

    def test_unknown_allowed_name(self, plugin_file):
        with pytest.raises(ValueError, match="NotAnError"):
            load_subclasses_from_file(plugin_file, Exception, allowed_names=["NotAnError"])

    def test_non_python_file(self, tmp_path):
        path = tmp_path / "plugins.txt"
        path.write_text("")
        with pytest.raises(ValueError, match="not a Python"):
            load_subclasses_from_file(str(path), Exception)

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_subclasses_from_file(str(tmp_path / "missing.py"), Exception)
