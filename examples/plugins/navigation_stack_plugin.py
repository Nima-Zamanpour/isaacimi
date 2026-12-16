"""
ROS Navigation Stack Plugin for Isaac Sim Integration

This plugin integrates localization, mapping, and navigation capabilities
from the ROS packages into the Isaac Sim environment.
"""

from isaacimi.robot_plugin import ImiRobotPlugin

import os
import signal
import shlex
import subprocess
import time

from ament_index_python.packages import get_package_share_directory


class NavigationStackPlugin(ImiRobotPlugin):
    """
    Plugin to launch ROS navigation stack (SLAM, localization, navigation).
    
    This plugin spawns ROS launch files as separate processes that run alongside
    the Isaac Sim simulation. It manages the lifecycle of these processes.
    """
    
    def on_plugin_load(self, mode="slam", slam_params_file=None, 
                       localization_params_file=None, navigation_params_file=None,
                       map_yaml_file=None):
        """
        Initialize the navigation stack plugin.
        
        Args:
            mode (str): Operation mode - 'slam', 'localization', or 'navigation'
                       - 'slam': Run SLAM for mapping
                       - 'localization': Run AMCL localization with existing map
                       - 'navigation': Run full navigation stack with localization
            slam_params_file (str): Path to SLAM parameters YAML (optional)
            localization_params_file (str): Path to localization parameters YAML (optional)
            navigation_params_file (str): Path to navigation parameters YAML (optional)
            map_yaml_file (str): Path to map YAML file for localization mode (optional)
        """
        self.mode = mode
        self.slam_params_file = slam_params_file
        self.localization_params_file = localization_params_file
        self.navigation_params_file = navigation_params_file
        self.map_yaml_file = map_yaml_file
        self.processes = []
        self._log_files = []
        self._env = None
        self._default_slam_params = None
        self._default_localization_params = None
        self._default_navigation_params = None
        self._configured = False
        
        # Validate mode
        valid_modes = ['slam', 'localization', 'navigation', 'pathplanner']
        if self.mode not in valid_modes:
            raise ValueError(f"Invalid mode '{self.mode}'. Must be one of: {valid_modes}")
        
        print(f"[NavigationStackPlugin] Initialized in '{self.mode}' mode for robot: {self._robot_name}")
    
    def set_up_scene(self, robot, scene):
        """
        Called when the scene is being set up.

        IMPORTANT: Isaac Sim may call world.reset() when playback is started, which can trigger
        task cleanup. To avoid starting ROS subprocesses just to have them immediately killed,
        we only *configure* here and actually start subprocesses in initialize().
        """
        print(f"[NavigationStackPlugin] Setting up navigation stack for {robot.name}")

        # Resolve config paths from package share directories.
        # Prefer the user's ros_humble_ws 'bringup' package (if built + sourced), otherwise fall back
        # to upstream package defaults so SLAM can still run out-of-the-box.
        bringup_share = None
        try:
            bringup_share = get_package_share_directory('bringup')
        except Exception:
            pass

        if bringup_share:
            default_localization_params = os.path.join(bringup_share, 'config', 'localization', 'localization_params.yaml')
            default_navigation_params = os.path.join(bringup_share, 'config', 'navigation', 'navigation_params.yaml')
            default_slam_params = os.path.join(bringup_share, 'config', 'slam', 'mapper_params_online_async.yaml')
        else:
            # If the ROS package index doesn't see 'bringup', but the workspace is mounted,
            # prefer the on-disk bringup configs (common inside the container).
            workspace_bringup = '/isaacimi/ros_humble_ws/bringup/config'
            workspace_localization = os.path.join(workspace_bringup, 'localization', 'localization_params.yaml')
            workspace_navigation = os.path.join(workspace_bringup, 'navigation', 'navigation_params.yaml')
            workspace_slam = os.path.join(workspace_bringup, 'slam', 'mapper_params_online_async.yaml')

            if os.path.exists(workspace_navigation):
                default_localization_params = workspace_localization if os.path.exists(workspace_localization) else None
                default_navigation_params = workspace_navigation
                default_slam_params = workspace_slam if os.path.exists(workspace_slam) else None
                print("[NavigationStackPlugin] Using workspace bringup configs from /isaacimi/ros_humble_ws/bringup/config")
            else:
                # SLAM toolbox ships a usable default mapper params file.
                slam_share = get_package_share_directory('slam_toolbox')
                default_slam_params = os.path.join(slam_share, 'config', 'mapper_params_online_async.yaml')

                # Nav2 bringup ships a combined nav2 params file (used for AMCL+map_server+nav stack).
                nav2_bringup_share = get_package_share_directory('nav2_bringup')
                default_localization_params = os.path.join(nav2_bringup_share, 'params', 'nav2_params.yaml')
                default_navigation_params = os.path.join(nav2_bringup_share, 'params', 'nav2_params.yaml')

                print("[NavigationStackPlugin] Note: ROS package 'bringup' not found.")
                print("[NavigationStackPlugin] Using upstream defaults from 'slam_toolbox' and 'nav2_bringup'.")
        
        # Prepare environment
        env = os.environ.copy()

        # Allow Python subprocesses to import this workspace's Python package.
        # Inside the container, the repo is typically mounted at /isaacimi.
        workspace_src = env.get('ISAACIMI_PYTHON_SRC', '/isaacimi/src')
        if os.path.isdir(workspace_src):
            existing_pp = env.get('PYTHONPATH', '')
            if workspace_src not in existing_pp.split(':'):
                env['PYTHONPATH'] = (workspace_src + ((':' + existing_pp) if existing_pp else ''))

        # Common remaps to connect Nav2/AMCL to Isaac Sim topics.
        # IsaacSim plugins publish/subscribe under /<robot>/..., while many Nav2 configs use /scan or cmd_vel.
        # Use explicit namespace remap so all nodes run under /<robot> regardless of shell env.
        self._common_ros_args = [
            '--ros-args',
            '-r', f'__ns:=/{robot.name}',
            '-r', '/scan:=/' + robot.name + '/scan',
            '-r', 'scan:=/' + robot.name + '/scan',
            '-r', '/goal_pose:=/' + robot.name + '/goal_pose',
            '-r', 'goal_pose:=/' + robot.name + '/goal_pose',
            '-r', '/initialpose:=/' + robot.name + '/initialpose',
            '-r', 'initialpose:=/' + robot.name + '/initialpose',
            '-r', '/cmd_vel:=/' + robot.name + '/cmd_vel',
            '-r', 'cmd_vel:=/' + robot.name + '/cmd_vel',
            '-r', '/odom:=/' + robot.name + '/odom',
            '-r', 'odom:=/' + robot.name + '/odom',
            # Keep TF global
            '-r', '/tf:=/tf',
            '-r', '/tf_static:=/tf_static',
            '-r', 'tf:=/tf',
            '-r', 'tf_static:=/tf_static',
        ]
        
        self._env = env
        self._default_slam_params = default_slam_params
        self._default_localization_params = default_localization_params
        self._default_navigation_params = default_navigation_params
        self._configured = True

    def initialize(self, robot):
        """Start ROS subprocesses after Isaac Sim reset/playback initialization."""
        if not self._configured:
            print("[NavigationStackPlugin] Not configured yet; skipping start.")
            return

        # Safety: kill any leftover Nav2 processes from prior runs to avoid duplicate nodes.
        self._kill_nav2_processes()

        # If we're re-initializing (e.g., due to reset), ensure old processes are not hanging around.
        if self.processes:
            print("[NavigationStackPlugin] initialize() called with existing processes; cleaning up first.")
            self.cleanup(None)

        env = self._env or os.environ.copy()

        # Launch appropriate nodes based on mode
        if self.mode == 'slam':
            self._launch_slam(self._default_slam_params, env)
        elif self.mode == 'localization':
            self._launch_localization(self._default_localization_params, env)
        elif self.mode == 'navigation':
            self._launch_navigation(self._default_localization_params, self._default_navigation_params, env)
        elif self.mode == 'pathplanner':
            self._launch_pathplanner(env)

    def _launch_pathplanner(self, env):
        """Launch a minimal navigation pipeline using the in-repo 'pathplanner' package.

        Starts map_server + AMCL for map->odom, then planner_server + controller_server,
        and finally a small bridge node that converts PoseStamped goals into
        ComputePathToPose + FollowPath actions.
        """

        if not self.map_yaml_file:
            print("[NavigationStackPlugin] Warning: pathplanner mode requires map_yaml_file.")
            return

        # Prefer on-disk config shipped with this repo inside the container.
        # (The package may not be installed into the ROS overlay.)
        params_dir = env.get('ISAACIMI_PATHPLANNER_CONFIG_DIR', '/isaacimi/pathplanner/config')
        localization_params = os.path.join(params_dir, 'localization_params.yaml')
        planner_params = os.path.join(params_dir, 'planner_server_params.yaml')
        controller_params = os.path.join(params_dir, 'controller_params.yaml')

        # Map server
        cmd_map_server = [
            'ros2', 'run', 'nav2_map_server', 'map_server',
            '--ros-args',
            '-r', '__node:=map_server',
            '--params-file', localization_params,
            '-p', 'use_sim_time:=true',
            '-p', f'yaml_filename:={self.map_yaml_file}',
        ]
        cmd_map_server.extend(self._common_ros_args[1:])
        self._start_process(cmd_map_server, env)

        # AMCL
        cmd_amcl = [
            'ros2', 'run', 'nav2_amcl', 'amcl',
            '--ros-args',
            '-r', '__node:=amcl',
            '--params-file', localization_params,
            '-p', 'use_sim_time:=true',
            '-p', 'scan_topic:=scan',
            '-p', 'tf_broadcast:=true',
        ]
        cmd_amcl.extend(self._common_ros_args[1:])
        self._start_process(cmd_amcl, env)

        # Planner server
        cmd_planner = [
            'ros2', 'run', 'nav2_planner', 'planner_server',
            '--ros-args',
            '-r', '__node:=planner_server',
            '--params-file', planner_params,
            '-p', 'use_sim_time:=true',
        ]
        cmd_planner.extend(self._common_ros_args[1:])
        self._start_process(cmd_planner, env)

        # Controller server
        cmd_controller = [
            'ros2', 'run', 'nav2_controller', 'controller_server',
            '--ros-args',
            '-r', '__node:=controller_server',
            '--params-file', controller_params,
            '-p', 'use_sim_time:=true',
        ]
        cmd_controller.extend(self._common_ros_args[1:])
        self._start_process(cmd_controller, env)

        # Lifecycle manager
        cmd_lc = [
            'ros2', 'run', 'nav2_lifecycle_manager', 'lifecycle_manager',
            '--ros-args',
            '-r', '__node:=pathplanner_lifecycle_manager',
            '-p', 'use_sim_time:=true',
            '-p', 'autostart:=true',
            '-p', 'node_names:=[map_server, amcl, planner_server, controller_server]',
        ]
        cmd_lc.extend(self._common_ros_args[1:])
        self._start_process(cmd_lc, env)

        # Goal bridge: PoseStamped /goal_pose -> ComputePathToPose -> FollowPath
        cmd_bridge = [
            'python3', '-m', 'isaacimi.pathplanner_bridge',
            '--ros-args',
            '-r', '__node:=pathplanner_bridge',
            '-p', 'use_sim_time:=true',
        ]
        cmd_bridge.extend(self._common_ros_args[1:])
        self._start_process(cmd_bridge, env)

    def _kill_nav2_processes(self):
        try:
            subprocess.run(
                [
                    'bash', '-lc',
                    # Be intentionally broad: Isaac Sim resets can leave orphaned Nav2 processes
                    # that keep publishing cmd_vel and TF, causing oscillations/spin recoveries.
                    "pkill -f 'nav2_|controller_server|planner_server|bt_navigator|behavior_server|smoother_server|waypoint_follower|nav2_amcl|amcl(\\s|$)|nav2_map_server|map_server|nav2_lifecycle_manager|lifecycle_manager' || true"
                ],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print("[NavigationStackPlugin] Killed stale Nav2 processes (if any).")
        except Exception as e:
            print(f"[NavigationStackPlugin] Failed to kill stale Nav2 processes: {e}")

    def _start_process(self, cmd, env):
        # Ensure ROS environment is available for subprocesses.
        # When running inside the Isaac Sim container, /opt/ros/humble/setup.bash exists but
        # is not automatically sourced for subprocesses.
        setup_bash = env.get('ISAACIMI_ROS_SETUP_BASH', '/opt/ros/humble/setup.bash')
        if os.path.exists(setup_bash):
            cmd_str = ' '.join(shlex.quote(x) for x in cmd)
            # Some ROS setup scripts override PYTHONPATH. Preserve the caller-provided value
            # so workspace Python modules remain importable in subprocesses.
            pythonpath = env.get('PYTHONPATH', '')
            export_pp = f"export PYTHONPATH={shlex.quote(pythonpath)} && " if pythonpath else ""
            run_cmd = ['bash', '-lc', f"source {shlex.quote(setup_bash)} && {export_pp}exec {cmd_str}"]
        else:
            run_cmd = cmd

        log_dir = env.get('ISAACIMI_NAVSTACK_LOG_DIR', '/tmp/isaacimi_navstack_logs')
        os.makedirs(log_dir, exist_ok=True)
        # Include executable name so multiple processes started in the same second don't clobber logs.
        exe_name = None
        try:
            if len(cmd) >= 4 and cmd[0] == 'ros2' and cmd[1] == 'run':
                exe_name = cmd[3]
        except Exception:
            exe_name = None
        exe_name = exe_name or 'process'
        log_path = os.path.join(log_dir, f"{self._robot_name}_{self.mode}_{exe_name}_{int(time.time())}.log")
        log_f = open(log_path, 'ab', buffering=0)
        self._log_files.append(log_f)

        print(f"[NavigationStackPlugin] Starting: {' '.join(run_cmd)}")
        print(f"[NavigationStackPlugin] Logging to: {log_path}")
        process = subprocess.Popen(
            run_cmd,
            env=env,
            preexec_fn=os.setsid,
            stdout=log_f,
            stderr=log_f,
        )
        self.processes.append(process)
        print(f"[NavigationStackPlugin] Started PID: {process.pid}")

        return process
    
    def _launch_slam(self, default_slam_params_file, env):
        """Launch SLAM Toolbox for mapping (without relying on bringup launch args)."""
        slam_params = self.slam_params_file or default_slam_params_file

        # SLAM toolbox node
        cmd_slam = [
            'ros2', 'run', 'slam_toolbox', 'async_slam_toolbox_node',
            '--ros-args',
            '-r', '__node:=slam_toolbox',
            '--params-file', slam_params,
            '-p', 'use_sim_time:=true',
            # Match sim TF frame ids so slam_toolbox can compute poses and publish /map.
            '-p', 'base_frame:=base_link',
            '-p', 'odom_frame:=odom',
            '-p', 'map_frame:=map',
            '-p', 'scan_topic:=scan',
        ]
        cmd_slam.extend(self._common_ros_args[1:])
        self._start_process(cmd_slam, env)

        # Lifecycle manager for slam_toolbox
        cmd_lc = [
            'ros2', 'run', 'nav2_lifecycle_manager', 'lifecycle_manager',
            '--ros-args',
            '-r', '__node:=slam_lifecycle_manager',
            '-p', 'use_sim_time:=true',
            '-p', 'autostart:=true',
            '-p', 'node_names:=[slam_toolbox]',
        ]
        cmd_lc.extend(self._common_ros_args[1:])
        self._start_process(cmd_lc, env)
    
    def _launch_localization(self, default_localization_params_file, env):
        """Launch map_server + AMCL + lifecycle manager (no ros_humble_ws edits required)."""
        if not self.map_yaml_file:
            print("[NavigationStackPlugin] Warning: localization mode requires map_yaml_file.")
            return

        params_file = self.localization_params_file or default_localization_params_file

        cmd_map_server = [
            'ros2', 'run', 'nav2_map_server', 'map_server',
            '--ros-args',
            '-r', '__node:=map_server',
            '--params-file', params_file,
            '-p', 'use_sim_time:=true',
            '-p', f'yaml_filename:={self.map_yaml_file}',
        ]
        cmd_map_server.extend(self._common_ros_args[1:])
        self._start_process(cmd_map_server, env)

        cmd_amcl = [
            'ros2', 'run', 'nav2_amcl', 'amcl',
            '--ros-args',
            '-r', '__node:=amcl',
            '--params-file', params_file,
            '-p', 'use_sim_time:=true',
            '-p', 'scan_topic:=scan',
            # Respect bringup localization_params.yaml for frames and model.
            '-p', 'tf_broadcast:=true',
        ]
        cmd_amcl.extend(self._common_ros_args[1:])
        self._start_process(cmd_amcl, env)

        cmd_lc = [
            'ros2', 'run', 'nav2_lifecycle_manager', 'lifecycle_manager',
            '--ros-args',
            '-r', '__node:=localization_lifecycle_manager',
            '-p', 'use_sim_time:=true',
            '-p', 'autostart:=true',
            '-p', 'node_names:=[map_server, amcl]',
        ]
        cmd_lc.extend(self._common_ros_args[1:])
        self._start_process(cmd_lc, env)
    
    def _launch_navigation(self, default_localization_params_file, default_navigation_params_file, env):
        """Launch localization + full Nav2 navigation stack."""
        self._launch_localization(default_localization_params_file, env)

        # Nav2 expects a fairly complete parameter set. Users often want to provide a small
        # override YAML (tuning only). ROS 2 supports multiple --params-file arguments: later
        # files override earlier ones.
        base_params_file = default_navigation_params_file
        override_params_file = self.navigation_params_file
        params_args = ['--params-file', base_params_file]
        if override_params_file and os.path.abspath(override_params_file) != os.path.abspath(base_params_file):
            params_args.extend(['--params-file', override_params_file])

        cmd_planner = [
            'ros2', 'run', 'nav2_planner', 'planner_server',
            '--ros-args',
            '-r', '__node:=planner_server',
            *params_args,
            '-p', 'use_sim_time:=true',
        ]
        cmd_planner.extend(self._common_ros_args[1:])
        self._start_process(cmd_planner, env)

        controller_params_args = params_args
        if self.navigation_params_file:
            controller_params_args = ['--params-file', self.navigation_params_file]

        cmd_controller = [
            'ros2', 'run', 'nav2_controller', 'controller_server',
            '--ros-args',
            '-r', '__node:=controller_server',
            *controller_params_args,
            '-p', 'use_sim_time:=true',
            # Ensure the controller plugin is MPPI as expected by the bringup config.
            '-p', 'controller_plugins:=[FollowPath]',
            '-p', 'FollowPath.plugin:=nav2_mppi_controller::MPPIController',
        ]
        cmd_controller.extend(self._common_ros_args[1:])
        self._start_process(cmd_controller, env)

        cmd_smoother = [
            'ros2', 'run', 'nav2_smoother', 'smoother_server',
            '--ros-args',
            '-r', '__node:=smoother_server',
            *params_args,
            '-p', 'use_sim_time:=true',
        ]
        cmd_smoother.extend(self._common_ros_args[1:])
        self._start_process(cmd_smoother, env)

        cmd_behaviors = [
            'ros2', 'run', 'nav2_behaviors', 'behavior_server',
            '--ros-args',
            '-r', '__node:=behavior_server',
            *params_args,
            '-p', 'use_sim_time:=true',
        ]
        cmd_behaviors.extend(self._common_ros_args[1:])
        self._start_process(cmd_behaviors, env)

        cmd_bt = [
            'ros2', 'run', 'nav2_bt_navigator', 'bt_navigator',
            '--ros-args',
            '-r', '__node:=bt_navigator',
            *params_args,
            '-p', 'use_sim_time:=true',
        ]
        cmd_bt.extend(self._common_ros_args[1:])
        self._start_process(cmd_bt, env)

        cmd_waypoint = [
            'ros2', 'run', 'nav2_waypoint_follower', 'waypoint_follower',
            '--ros-args',
            '-r', '__node:=waypoint_follower',
            *params_args,
            '-p', 'use_sim_time:=true',
        ]
        cmd_waypoint.extend(self._common_ros_args[1:])
        self._start_process(cmd_waypoint, env)

        cmd_lc = [
            'ros2', 'run', 'nav2_lifecycle_manager', 'lifecycle_manager',
            '--ros-args',
            '-r', '__node:=navigation_lifecycle_manager',
            '-p', 'use_sim_time:=true',
            '-p', 'autostart:=true',
            '-p', 'node_names:=[planner_server, controller_server, smoother_server, behavior_server, bt_navigator, waypoint_follower]',
        ]
        cmd_lc.extend(self._common_ros_args[1:])
        self._start_process(cmd_lc, env)
    
    def cleanup(self, scene):
        """
        Called before reset. Terminate all launched ROS processes.
        """
        print("[NavigationStackPlugin] Cleaning up navigation stack processes...")
        
        for process in self.processes:
            try:
                # Kill the entire process group
                os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                process.wait(timeout=5)
                print(f"[NavigationStackPlugin] Terminated process {process.pid}")
            except ProcessLookupError:
                print(f"[NavigationStackPlugin] Process {process.pid} already terminated")
            except subprocess.TimeoutExpired:
                print(f"[NavigationStackPlugin] Process {process.pid} didn't terminate, forcing kill...")
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            except Exception as e:
                print(f"[NavigationStackPlugin] Error terminating process: {e}")
        
        self.processes.clear()
        for f in self._log_files:
            try:
                f.close()
            except Exception:
                pass
        self._log_files.clear()
        print("[NavigationStackPlugin] Cleanup complete")


class SLAMPlugin(NavigationStackPlugin):
    """Convenience plugin pre-configured for SLAM mapping."""
    
    def on_plugin_load(self, slam_params_file=None):
        super().on_plugin_load(mode='slam', slam_params_file=slam_params_file)


class LocalizationPlugin(NavigationStackPlugin):
    """Convenience plugin pre-configured for localization with existing map."""
    
    def on_plugin_load(self, map_yaml_file, localization_params_file=None):
        super().on_plugin_load(
            mode='localization',
            map_yaml_file=map_yaml_file,
            localization_params_file=localization_params_file
        )


class FullNavigationPlugin(NavigationStackPlugin):
    """Convenience plugin pre-configured for full navigation stack."""
    
    def on_plugin_load(self, map_yaml_file, localization_params_file=None, 
                       navigation_params_file=None):
        super().on_plugin_load(
            mode='navigation',
            map_yaml_file=map_yaml_file,
            localization_params_file=localization_params_file,
            navigation_params_file=navigation_params_file
        )


class PathPlannerPlugin(NavigationStackPlugin):
    """Minimal planner+controller navigation using the in-repo 'pathplanner' package."""

    def on_plugin_load(self, map_yaml_file):
        super().on_plugin_load(
            mode='pathplanner',
            map_yaml_file=map_yaml_file,
        )
