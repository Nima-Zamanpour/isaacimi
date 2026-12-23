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


@cli_main.group()
def sim2d():
    """Lightweight 2D simulation, without Isaac Sim and ROS 2."""


@sim2d.command("run")
@click.argument("scenario_path", type=click.Path(exists=True, dir_okay=False))
@click.option("-o", "--output", type=click.Path(dir_okay=False, writable=True), help="Save the recording (.npz).")
@click.option("--plot", type=click.Path(dir_okay=False, writable=True), help="Save a figure of the run (.png).")
@click.option(
    "--noise",
    type=click.Choice(["none", "low", "medium", "high"]),
    help="Odometry noise. Overrides the scenario.",
)
@click.option("--seed", type=click.IntRange(min=0), help="Random seed. Overrides the scenario.")
def run_2d(scenario_path, output, plot, noise, seed):
    """Drive the route of a scenario and record lidar, odometry and the true poses."""
    try:
        from dataclasses import replace

        from .sim2d import ScenarioError, load_scenario, run_scenario

        if plot:
            from .sim2d.plot import plot_recording
    except ModuleNotFoundError as e:
        raise click.ClickException(f"{e}. Install the requirements with: pip install -e \".[sim2d]\"") from e

    try:
        scenario = load_scenario(scenario_path)
        if noise is not None:
            scenario = replace(scenario, odometry_noise=noise)
        if seed is not None:
            scenario = replace(scenario, seed=seed)
        recording = run_scenario(scenario)
    except (ScenarioError, FileNotFoundError) as e:
        raise click.ClickException(str(e)) from e

    errors = recording.position_errors(recording.aligned_odom_poses)
    click.echo(
        f"Drove {recording.distance_travelled:.1f} m in {recording.times[-1]:.1f} s (simulated), "
        f"{len(recording.scans)} scans"
    )
    click.echo(f"Odometry error: {errors[-1]:.2f} m at the end, {errors.max():.2f} m at most")
    if output:
        recording.save(output)
        click.echo(f"Recording saved to {output}")
    if plot:
        plot_recording(recording, scenario.world, plot)
        click.echo(f"Figure saved to {plot}")


@cli_main.command()
@click.argument("recording_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--map", "map_path", type=click.Path(dir_okay=False), help="Save the map (.yaml and .pgm) for Nav2.")
@click.option("--plot", type=click.Path(dir_okay=False, writable=True), help="Save a figure of the result (.png).")
@click.option("--no-loop-closure", is_flag=True, help="Use scan matching only.")
def slam(recording_path, map_path, plot, no_loop_closure):
    """Run SLAM on a recording made with 'sim2d run' and compare it with the true path."""
    try:
        from .sim2d import Recording
        from .sim2d.motion import compose
        from .slam import SlamConfig, run_slam

        if plot:
            from .slam.plot import plot_slam
    except ModuleNotFoundError as e:
        raise click.ClickException(f"{e}. Install the requirements with: pip install -e \".[sim2d]\"") from e

    try:
        recording = Recording.load(recording_path)
    except (KeyError, ValueError, OSError) as e:
        raise click.ClickException(f"{recording_path} is not a recording made with 'sim2d run'") from e
    result = run_slam(recording, SlamConfig(loop_closure=not no_loop_closure))

    click.echo(f"{len(result.keyframe_poses)} keyframes, {len(result.loop_closures)} loop closures")
    estimates = {"Odometry": recording.aligned_odom_poses, "SLAM": compose(recording.true_poses[0], result.poses)}
    for name, poses in estimates.items():
        errors = recording.position_errors(poses)
        rms = (errors**2).mean() ** 0.5
        click.echo(f"{name + ' error:':<16} {errors[-1]:.2f} m at the end, {rms:.2f} m RMS over the whole path")
    if map_path or plot:
        grid = result.build_map()
        if map_path:
            grid.save_map(map_path)
            click.echo(f"Map saved to {map_path}")
        if plot:
            plot_slam(recording, result, grid, plot)
            click.echo(f"Figure saved to {plot}")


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
