"""2D lidar SLAM: scan matching against recent scans, plus loop closure with a pose graph."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..sim2d.motion import compose, relative
from ..sim2d.recording import Recording
from ..sim2d.world import GridWorld
from .mapping import build_map
from .pose_graph import PoseGraph
from .scan_matching import ScanMatcher, ScanPoints, transform


@dataclass(frozen=True)
class SlamConfig:
    # A scan becomes a keyframe once the robot has moved or turned this far. Only keyframes are matched.
    keyframe_distance: float = 0.3  # metres
    keyframe_angle: float = math.radians(10)
    local_keyframes: int = 12  # number of recent keyframes that a new scan is matched against
    min_match_score: float = 0.3  # below this, the odometry is used instead of the match

    loop_closure: bool = True
    loop_min_travel: float = 10.0  # metres driven since the old place was seen
    loop_radius: float = 3.0  # metres between the current and an old position
    loop_angle: float = math.radians(20)  # heading error that a loop closure can correct
    loop_interval: float = 1.0  # metres between attempts
    loop_keyframes: int = 6  # keyframes before and after the old one to match against
    loop_min_score: float = 0.6

    # Accuracy of the pose graph edges, in metres and radians
    odometry_std: tuple[float, float] = (0.05, 0.03)
    match_std: tuple[float, float] = (0.01, 0.003)
    loop_std: tuple[float, float] = (0.02, 0.005)


@dataclass(frozen=True)
class LoopClosure:
    keyframe: int
    matched_keyframe: int
    score: float


class Slam:
    """Online SLAM: feed it one odometry pose and scan at a time.

    The map frame starts at the first pose, because SLAM cannot know where in the world the robot is. If you know it,
    pass it as ``start_pose``.
    """

    def __init__(self, angles: np.ndarray, config: SlamConfig | None = None, start_pose=(0.0, 0.0, 0.0)) -> None:
        self.config = config or SlamConfig()
        self.loop_closures: list[LoopClosure] = []
        self._angles = np.asarray(angles, dtype=float)
        self._start_pose = np.array(start_pose, dtype=float)
        self._graph = PoseGraph()
        # Per keyframe
        self._poses = np.empty((0, 3))
        self._odom: list[np.ndarray] = []
        self._scans: list[np.ndarray] = []
        self._points: list[ScanPoints] = []
        self._travel: list[float] = []  # metres driven, according to the odometry
        # Per scan: the keyframe it belongs to and its pose relative to that keyframe
        self._scan_keyframes: list[int] = []
        self._scan_offsets: list[np.ndarray] = []
        self._last_loop_attempt = 0.0

    @property
    def angles(self) -> np.ndarray:
        """Directions of the lidar beams."""
        return self._angles

    @property
    def keyframe_scans(self) -> np.ndarray:
        return np.array(self._scans)

    @property
    def keyframe_poses(self) -> np.ndarray:
        return self._poses.copy()

    @property
    def poses(self) -> np.ndarray:
        """Current estimate of the pose of every scan so far. Loop closures also correct the past."""
        return compose(self._poses[self._scan_keyframes], np.array(self._scan_offsets))

    def add_scan(self, odom_pose: np.ndarray, scan: np.ndarray) -> np.ndarray:
        """Process one scan and return the estimated pose of the robot."""
        odom_pose = np.array(odom_pose, dtype=float)
        if not self._odom:
            self._add_keyframe(self._start_pose, odom_pose, scan, travel=0.0)
        else:
            motion = relative(self._odom[-1], odom_pose)
            distance = math.hypot(motion[0], motion[1])
            if distance >= self.config.keyframe_distance or abs(motion[2]) >= self.config.keyframe_angle:
                self._match_and_add_keyframe(motion, odom_pose, scan, self._travel[-1] + distance)
                if self.config.loop_closure:
                    self._try_loop_closure()
        self._scan_keyframes.append(len(self._odom) - 1)
        self._scan_offsets.append(relative(self._odom[-1], odom_pose))
        return compose(self._poses[-1], self._scan_offsets[-1])

    def build_map(self, resolution: float = 0.05) -> GridWorld:
        """Occupancy grid from all keyframes at their current poses."""
        return build_map(self._poses, self.keyframe_scans, self._angles, resolution)

    def _add_keyframe(self, pose: np.ndarray, odom_pose: np.ndarray, scan: np.ndarray, travel: float) -> None:
        scan = np.asarray(scan, dtype=float)
        self._poses = np.vstack([self._poses, pose])
        self._odom.append(odom_pose)
        self._scans.append(scan)
        self._points.append(ScanPoints.from_scan(scan, self._angles))
        self._travel.append(travel)

    def _outline_of(self, keyframes: range) -> np.ndarray:
        return np.concatenate([transform(self._poses[k], self._points[k].outline) for k in keyframes])

    def _match_and_add_keyframe(self, motion: np.ndarray, odom_pose: np.ndarray, scan: np.ndarray, travel: float):
        config, new = self.config, len(self._odom)
        pose = compose(self._poses[-1], motion)
        std = config.odometry_std
        self._add_keyframe(pose, odom_pose, scan, travel)
        reference = self._outline_of(range(max(0, new - config.local_keyframes), new))
        if len(reference) and len(self._points[new]):
            match = ScanMatcher(reference).refine(self._points[new], pose, config.odometry_std)
            if match.score >= config.min_match_score:
                self._poses[new] = match.pose
                std = config.match_std
        self._graph.add_edge(new - 1, new, relative(self._poses[new - 1], self._poses[new]), std)

    def _try_loop_closure(self) -> None:
        config, new = self.config, len(self._odom) - 1
        travel = np.array(self._travel)
        if travel[new] - self._last_loop_attempt < config.loop_interval or not len(self._points[new]):
            return
        distance = np.linalg.norm(self._poses[:, :2] - self._poses[new, :2], axis=1)
        distance[travel[new] - travel < config.loop_min_travel] = np.inf
        old = int(distance.argmin())
        if distance[old] > config.loop_radius:
            return
        self._last_loop_attempt = travel[new]

        neighbours = range(max(0, old - config.loop_keyframes), min(new, old + config.loop_keyframes + 1))
        reference = self._outline_of(neighbours)
        if not len(reference):
            return
        match = ScanMatcher(reference).search(
            self._points[new], self._poses[new], config.loop_radius, config.loop_angle
        )
        if match.score < config.loop_min_score:
            return
        self._graph.add_edge(old, new, relative(self._poses[old], match.pose), config.loop_std, robust=True)
        self.loop_closures.append(LoopClosure(new, old, match.score))
        self._poses = self._graph.optimize(self._poses)


def run_slam(recording: Recording, config: SlamConfig | None = None) -> Slam:
    """Run SLAM on the scans and odometry of a recording. The true poses are not used."""
    slam = Slam(recording.angles, config)
    for odom_pose, scan in zip(recording.odom_poses, recording.scans):
        slam.add_scan(odom_pose, scan)
    return slam
