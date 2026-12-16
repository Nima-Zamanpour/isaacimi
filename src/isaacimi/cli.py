import sys

import click

from .blueprint import BlueprintError, validate_blueprint


@click.group()
@click.version_option(package_name="isaacimi")
def cli_main():
    """Run custom multi-robot simulations in Isaac Sim."""


@cli_main.group()
def sim():
    """Simulation commands."""


@sim.command()
@click.argument("blueprint_path", type=click.Path(exists=True, dir_okay=False))
def run(blueprint_path):
    """Run a simulation from a blueprint."""
    # Imported here so the rest of the CLI works without Isaac Sim and ROS 2 installed
    from .sim_runner import run_sim

    run_sim(blueprint_path)


@sim.command()
@click.argument("blueprint_paths", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False))
def validate(blueprint_paths):
    """Check blueprints for schema errors and missing files, without starting Isaac Sim."""
    failed = False
    for path in blueprint_paths:
        try:
            validate_blueprint(path)
        except (BlueprintError, FileNotFoundError) as e:
            failed = True
            click.secho(f"FAIL  {path}", fg="red", bold=True)
            click.echo(str(e))
        else:
            click.secho(f"OK    {path}", fg="green")
    if failed:
        sys.exit(1)


@cli_main.command()
@click.argument("pytest_args", nargs=-1, type=click.UNPROCESSED)
def test(pytest_args):
    """Run the test suite with pytest."""
    try:
        import pytest
    except ImportError:
        click.echo("The 'test' command requires additional dependencies. Please install isaacimi with:")
        click.echo("    scripts/install.sh --test")
        sys.exit(1)
    sys.exit(pytest.main(list(pytest_args)))


if __name__ == "__main__":
    cli_main(prog_name="isaacimi")
