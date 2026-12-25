"""Builds a MuJoCo model from the USD files that a blueprint refers to.

Every mesh is imported twice: as it looks, for the camera and the lidar, and as convex parts, for collisions.
Bodies, joints and frames keep their USD prim path as their name, e.g. ``/World/dingo1/base_link``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import mujoco
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from .geometry import cached_convex_parts, hull_volume, simplify, triangulate
from .textures import Textures, box_mesh, project_from_sides
from .urdf_import import add_arm, tune_motors

VISUAL_GROUP = 2  # shown by the viewer and seen by the lidar
COLLISION_GROUP = 3  # hidden by the viewer
MAX_VISUAL_FACES = 20000

# The defaults of Isaac Sim for shapes without a material
DEFAULT_FRICTION = 0.5
DEFAULT_DENSITY = 1000.0


@dataclass
class RobotModel:
    """Where to find a robot in the compiled MuJoCo model."""

    name: str
    prim_path: str
    root_body: str | None  # None for arms, which are fixed in the world
    root_to_prim: np.ndarray  # pose of the robot prim in the frame of the root body
    dof_names: list[str] = field(default_factory=list)
    base_pose: tuple | None = None  # position and orientation of an arm


@dataclass
class _Shape:
    """A geometry prim with its pose in the frame of the body it belongs to."""

    prim: Usd.Prim
    pose: np.ndarray
    is_visual: bool
    is_collider: bool


class ModelBuilder:
    """Collects environments, props and robots, and compiles them into one MuJoCo model."""

    def __init__(self, timestep: float, textures: str | None = None) -> None:
        self.spec = mujoco.MjSpec()
        self._textures = Textures(self.spec, textures)
        self.spec.compiler.degree = False
        self.spec.option.timestep = timestep
        # Handles stiff wheel motors and keeps wheels from creeping
        self.spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        self.spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        self.spec.option.impratio = 10
        # Things that lie still cost no time until something touches them
        self.spec.option.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
        self.spec.option.sleep_tolerance = 0.005  # m/s, bins that lean on each other never get much slower
        self.spec.visual.global_.offwidth = 1920
        self.spec.visual.global_.offheight = 1080
        self.spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
        self.spec.worldbody.add_light(
            pos=[0, 0, 20], dir=[0.2, 0.3, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=False
        )
        self.robots: list[RobotModel] = []
        self._arms: list = []  # (prefix, joint names)
        self.warnings: Counter = Counter()
        self._ground_heights: list[float] = []
        self._meshes: dict = {}
        self._parts: dict = {}  # convex parts of a mesh, and the scaling they were made with

    def compile(self) -> mujoco.MjModel:
        model = self.spec.compile()
        # USD files often ask for motors that are close to infinitely stiff. PhysX limits them on its own, MuJoCo
        # becomes unstable. With these limits, a wheel reaches its target speed within a few time steps.
        motors = model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT  # all but suction cups
        inertia = model.dof_M0[model.jnt_dofadr[model.actuator_trnid[motors, 0]]]
        limits = {1: inertia / model.opt.timestep**2, 2: 2 * inertia / model.opt.timestep}
        for column, limit in limits.items():
            model.actuator_biasprm[motors, column] = np.maximum(model.actuator_biasprm[motors, column], -limit)
        for prefix, joints in self._arms:
            tune_motors(model, prefix, joints)
        return model

    # Environment and props

    def add_scenery(self, usd_path, prim_path: str, position=None, orientation=None, scale=None) -> None:
        """Add an environment or a prop. Values that are not given are taken from the file.

        Rigid bodies can be pushed and lifted, everything else is fixed.
        """
        stage, root = _open(usd_path)
        cache = UsdGeom.XformCache()
        root_world = _matrix(cache.GetLocalToWorldTransform(root))
        placed = _replace_transform(root_world, position, orientation, scale) @ np.linalg.inv(root_world)
        prims = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
        movable = [p for p in prims if _is_movable(p)]
        if movable and any(p.IsA(UsdPhysics.Joint) for p in prims):
            self.warnings["props with joints, which are fixed in place"] += 1
            movable = []
        for prim in movable:
            pose = _rigid(placed @ _matrix(cache.GetLocalToWorldTransform(prim)))
            body = self.spec.worldbody.add_body(
                name=prim_path + str(prim.GetPath())[len(str(root.GetPath())) :],
                pos=pose[:3, 3],
                quat=_quaternion(pose[:3, :3]),
            )
            body.add_freejoint()
            self._add_link_shapes(body, prim, cache, placed)

        shapes = [
            _Shape(s.prim, placed @ s.pose, s.is_visual, s.is_collider)
            for s in _shapes(root, cache, np.eye(4), set(movable))
        ]
        for shape in shapes:
            if shape.prim.IsA(UsdGeom.Plane) and shape.is_collider:
                self._add_ground(shape)
        for shape in shapes:
            if not shape.prim.IsA(UsdGeom.Plane):
                self._add_shape(self.spec.worldbody, shape, static=True)

    def _add_ground(self, shape: _Shape) -> None:
        """Colliding planes are infinite in USD, whatever size they are drawn with."""
        rotation, _ = _split_scale(shape.pose)
        axis = UsdGeom.Plane(shape.prim).GetAxisAttr().Get()
        rotation = rotation @ _axis_rotation(axis)
        self.spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[25, 25, 1],
            pos=shape.pose[:3, 3],
            quat=_quaternion(rotation),
            group=COLLISION_GROUP,
            rgba=[0.5, 0.5, 0.5, 1],
        )
        if rotation[2, 2] > 0.999:
            self._ground_heights.append(float(shape.pose[2, 3]))

    # Robots

    def add_robot(self, usd_path, prim_path: str, name: str, position, orientation) -> RobotModel:
        """Add the rigid bodies of a USD file, connected by its joints, as a robot that can move freely."""
        stage, root = _open(usd_path)
        cache = UsdGeom.XformCache()
        root_world = _matrix(cache.GetLocalToWorldTransform(root))
        placed = _replace_transform(root_world, position, orientation, None) @ np.linalg.inv(root_world)

        def rename(path) -> str:
            return prim_path + str(path)[len(str(root.GetPath())) :]

        prims = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
        links = {p.GetPath(): p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        if not links:
            raise ValueError(f"{usd_path} has no rigid bodies, so it cannot be used as a robot")
        poses = {path: _rigid(placed @ _matrix(cache.GetLocalToWorldTransform(p))) for path, p in links.items()}
        joints = [UsdPhysics.Joint(p) for p in prims if p.IsA(UsdPhysics.Joint)]
        parents, base = _joint_tree(links, joints)

        root_pose = _rigid(placed @ root_world)
        robot = RobotModel(name, prim_path, rename(base), np.linalg.inv(poses[base]) @ root_pose)
        bodies = {}
        for path in _parents_first(parents, base):
            joint, parent, reverse = parents.get(path, (None, None, False))
            pose = poses[path] if parent is None else np.linalg.inv(poses[parent]) @ poses[path]
            body = (self.spec.worldbody if parent is None else bodies[parent]).add_body(
                name=rename(path), pos=pose[:3, 3], quat=_quaternion(pose[:3, :3])
            )
            bodies[path] = body
            if parent is None:
                body.add_freejoint(name=rename(path) + "/free")
                body.sleep = mujoco.mjtSleepPolicy.mjSLEEP_NEVER  # plugins may move it at any time
            else:
                self._add_joint(body, joint, reverse, rename(joint.GetPath()), robot)

            self._add_link_shapes(body, links[path], cache, placed)
            self._add_frames(body, links[path], cache, rename)

        # Isaac Sim ignores contacts between the parts of one robot as well
        names = [rename(path) for path in bodies]
        for i, first in enumerate(names):
            for second in names[i + 1 :]:
                self.spec.add_exclude(bodyname1=first, bodyname2=second)
        self.robots.append(robot)
        return robot

    def add_arm(self, urdf_path, prim_path: str, name: str, position, orientation) -> RobotModel:
        """Add a robot arm from a URDF file. It stands fixed in the world."""
        arm = add_arm(self.spec, urdf_path, prim_path, position, orientation, VISUAL_GROUP)
        self._add_boxes(arm, prim_path)
        base_pose = (np.array(position, dtype=float), np.array(orientation, dtype=float))
        robot = RobotModel(name, prim_path, None, np.eye(4), list(arm.joints), base_pose)
        self._arms.append((prim_path + "/", list(arm.joints)))
        self.robots.append(robot)
        return robot

    def _add_boxes(self, arm, prim_path: str) -> None:
        """Show the visual boxes of a URDF file, which can have different materials, instead of the collision shapes."""
        for link, boxes in arm.boxes.items():
            body = self.spec.body(f"{prim_path}/{link}")
            if not any(self._textures.find(box.color, box.material) for box in boxes):
                continue
            for geom in body.geoms:
                geom.group = COLLISION_GROUP
            for box in boxes:
                looks = {"rgba": box.color, **self._textures.find(box.color, box.material)}
                body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_MESH, meshname=self._box(box.half_size), pos=box.position, quat=box.quaternion,
                    contype=0, conaffinity=0, group=VISUAL_GROUP, mass=0, **looks,
                )  # fmt: skip

    def _add_joint(self, body, joint: UsdPhysics.Joint, reverse: bool, name: str, robot: RobotModel) -> None:
        prim = joint.GetPrim()
        if prim.IsA(UsdPhysics.FixedJoint):
            return
        if prim.IsA(UsdPhysics.RevoluteJoint):
            kind, drive_name, unit = mujoco.mjtJoint.mjJNT_HINGE, "angular", np.pi / 180
            typed = UsdPhysics.RevoluteJoint(prim)
        elif prim.IsA(UsdPhysics.PrismaticJoint):
            kind, drive_name, unit = mujoco.mjtJoint.mjJNT_SLIDE, "linear", 1.0
            typed = UsdPhysics.PrismaticJoint(prim)
        else:
            raise ValueError(f"Joint {prim.GetPath()} has the unsupported type {prim.GetTypeName()}")

        position = joint.GetLocalPos0Attr() if reverse else joint.GetLocalPos1Attr()
        rotation = joint.GetLocalRot0Attr() if reverse else joint.GetLocalRot1Attr()
        axis = np.eye(3)["XYZ".index(typed.GetAxisAttr().Get())]
        axis = _rotation(rotation.Get()) @ axis * (-1 if reverse else 1)
        lower, upper = typed.GetLowerLimitAttr().Get() * unit, typed.GetUpperLimitAttr().Get() * unit
        limited = bool(np.isfinite([lower, upper]).all() and lower <= upper and upper - lower < 1e6)
        # force = stiffness * (target position - position) + damping * (target velocity - velocity), as in PhysX.
        # The control signal is the part that depends on the targets.
        drive = UsdPhysics.DriveAPI.Get(prim, drive_name)
        stiffness = (drive.GetStiffnessAttr().Get() or 0.0) / unit if drive else 0.0
        damping = (drive.GetDampingAttr().Get() or 0.0) / unit if drive else 0.0
        max_force = drive.GetMaxForceAttr().Get() if drive else None
        body.add_joint(
            name=name,
            type=kind,
            pos=np.array(position.Get(), dtype=float),
            axis=axis,
            limited=int(limited),
            range=[lower, upper] if limited else [0, 0],
            # The rotor of the motor, seen through its gears. Motors that hold a position have strong gears. Without
            # this inertia they would have to be so soft (see ``compile``) that a robot on its lift starts to hop.
            armature=0.05 if stiffness > 0 else 1e-3,
        )
        robot.dof_names.append(prim.GetName())
        actuator = self.spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        actuator.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        actuator.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        actuator.gainprm[0] = 1.0
        actuator.biasprm[:3] = [0.0, -stiffness, -damping]
        if max_force is not None and np.isfinite(max_force) and max_force < 1e30:
            actuator.forcelimited = 1
            actuator.forcerange = [-max_force, max_force]

    def _add_link_shapes(self, body, link: Usd.Prim, cache: UsdGeom.XformCache, placed: np.ndarray) -> None:
        """Add the shapes of a rigid body. ``placed`` is the transform from the USD file to the simulated world."""
        geoms = []
        to_link = np.linalg.inv(_rigid(placed @ _matrix(cache.GetLocalToWorldTransform(link)))) @ placed
        for shape in _shapes(link, cache, np.linalg.inv(to_link)):
            geoms += self._add_shape(body, shape, static=False)
        volumes = np.array([volume for _, volume, _ in geoms])
        masses = np.array([v * DEFAULT_DENSITY if m is None else m for _, v, m in geoms])

        api = UsdPhysics.MassAPI(link)
        mass = api.GetMassAttr().Get() if link.HasAPI(UsdPhysics.MassAPI) else None
        inertia = np.array(api.GetDiagonalInertiaAttr().Get() or np.zeros(3), dtype=float) if mass else np.zeros(3)
        if mass and (inertia > 0).all():
            centre = np.array(api.GetCenterOfMassAttr().Get(), dtype=float)
            axes = api.GetPrincipalAxesAttr().Get()
            body.explicitinertial = True
            body.mass, body.inertia = mass, inertia
            body.ipos = centre if np.isfinite(centre).all() else np.zeros(3)
            body.iquat = [axes.GetReal(), *axes.GetImaginary()] if axes.GetLength() > 0 else [1, 0, 0, 0]
        elif mass and volumes.sum() > 0:
            masses = mass * volumes / volumes.sum()
        elif mass or masses.sum() <= 0:
            body.explicitinertial = True
            body.mass, body.inertia = mass or 0.1, np.full(3, 1e-3 * (mass or 0.1))
            self.warnings["bodies without a usable inertia"] += 1
        for (geom, _, _), value in zip(geoms, masses):
            geom.mass = value

    def _add_frames(self, body, link: Usd.Prim, cache: UsdGeom.XformCache, rename) -> None:
        """Keep the plain Xform prims of a link as sites, so that sensors can be attached to them."""
        to_link = np.linalg.inv(_rigid(_matrix(cache.GetLocalToWorldTransform(link))))
        for prim in _own_prims(link):
            if prim != link and prim.GetTypeName() == "Xform":
                pose = _rigid(to_link @ _matrix(cache.GetLocalToWorldTransform(prim)))
                body.add_site(
                    name=rename(prim.GetPath()), pos=pose[:3, 3], quat=_quaternion(pose[:3, :3]), group=5, size=[0.01] * 3
                )

    # Geometry

    def _add_shape(self, body, shape: _Shape, static: bool) -> list:
        """Add the visual and collision geoms of a prim. Returns the latter as (geom, volume, given mass)."""
        prim, pose = shape.prim, shape.pose
        rotation, stretch = _split_scale(pose)
        placement = {"pos": pose[:3, 3], "quat": _quaternion(rotation)}
        visual = {"contype": 0, "conaffinity": 0, "group": VISUAL_GROUP, "mass": 0, "rgba": _color(prim)}
        texture = self._textures.find(visual["rgba"], _material_name(prim), str(prim.GetPath()))
        visual.update(texture)
        collision = {"group": COLLISION_GROUP, **_contact(prim, static)}
        given_mass = UsdPhysics.MassAPI(prim).GetMassAttr().Get() if prim.HasAPI(UsdPhysics.MassAPI) else None

        if not prim.IsA(UsdGeom.Mesh):
            primitive = _primitive(prim, stretch)
            if primitive is None:
                self.warnings[f"skipped shapes of type {prim.GetTypeName()}"] += 1
                return []
            kind, size, turn, volume = primitive
            values = {**placement, "quat": _quaternion(rotation @ turn), "type": kind, "size": size}
            if shape.is_visual and texture and kind == mujoco.mjtGeom.mjGEOM_BOX:
                body.add_geom(**{**values, "type": mujoco.mjtGeom.mjGEOM_MESH}, **visual, meshname=self._box(size))
            elif shape.is_visual:
                body.add_geom(**values, **visual)
            if not shape.is_collider:
                return []
            return [(body.add_geom(**values, **collision), volume, given_mass or None)]

        added = []
        key, vertices, faces = self._load_mesh(prim, stretch)
        if len(faces) == 0:
            return []
        if shape.is_visual:
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=self._visual_mesh(key, vertices, faces),
                          **placement, **visual)
        if shape.is_collider:
            approximation = ""
            if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
            parts = self._collision_meshes(key, vertices, faces, stretch, approximation == "convexHull")
            total = sum(volume for _, _, volume in parts)
            for name, points, volume in parts:
                if static and self._is_floor_cover(points @ rotation.T + pose[:3, 3]):
                    continue
                geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, **placement, **collision)
                added.append((geom, volume, given_mass * volume / total if given_mass and total else None))
        return added

    def _is_floor_cover(self, points: np.ndarray) -> bool:
        """Floor tiles and markings lie on the ground plane, which already does their job."""
        low, high = points[:, 2].min(), points[:, 2].max()
        return any(abs(low - ground) < 0.01 and abs(high - ground) < 0.01 for ground in self._ground_heights)

    def _load_mesh(self, prim: Usd.Prim, stretch: np.ndarray) -> tuple:
        mesh = UsdGeom.Mesh(prim)
        points = np.array(mesh.GetPointsAttr().Get(), dtype=float).reshape(-1, 3)
        indices = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
        key = (hash((points.tobytes(), indices.tobytes())), np.round(stretch, 9).tobytes())
        faces = triangulate(np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=int), indices)
        if np.linalg.det(stretch) < 0:
            faces = faces[:, ::-1]
        return key, points @ stretch.T, faces

    def _visual_mesh(self, key, vertices, faces) -> str:
        if ("visual", key) not in self._meshes:
            name = f"visual_{len(self._meshes)}"
            vertices, faces = simplify(vertices, faces, MAX_VISUAL_FACES)
            faces = without_repeats(vertices, faces)
            used, faces = np.unique(faces, return_inverse=True)
            self.spec.add_mesh(
                name=name,
                uservert=vertices[used].ravel(),
                userface=faces.ravel(),
                usertexcoord=project_from_sides(vertices[used], faces.reshape(-1, 3)).ravel(),
                userfacetexcoord=np.arange(faces.size),
                inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,  # visual meshes may be open or flat
            )
            self._meshes["visual", key] = name
        return self._meshes["visual", key]

    def _box(self, half_size) -> str:
        """A mesh that looks like a box, but can have a texture."""
        return self._visual_mesh(("box", *np.round(half_size, 6)), *box_mesh(half_size))

    def _collision_meshes(self, key, vertices, faces, stretch: np.ndarray, single: bool) -> list:
        """Names, points and volumes of the convex parts of a mesh."""
        if ("collision", key, single) not in self._meshes:
            # Splitting takes a while, so do it once for copies of a mesh that have nearly the same size. A larger
            # tolerance would move the boards of a shelf by centimetres, depending on which copy is loaded first.
            known, made_with = self._parts.get((key[0], single), (None, stretch))
            change = stretch @ np.linalg.inv(made_with)
            if known is None or np.abs(change - np.eye(3)).max() > 0.002:
                known, change = cached_convex_parts(vertices, faces, max_depth=0 if single else 8), np.eye(3)
                self._parts[key[0], single] = known, stretch
            parts = []
            for points in (part @ change.T for part in known):
                name = f"collision_{len(self._meshes)}_{len(parts)}"
                self.spec.add_mesh(name=name, uservert=points.ravel())
                parts.append((name, points, hull_volume(points)))
            self._meshes["collision", key, single] = parts
        return self._meshes["collision", key, single]


def without_repeats(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Drop triangles that lie exactly on another one and face the same way. They only cost time."""
    if len(faces) == 0:
        return faces
    _, corners = np.unique(vertices.round(6), axis=0, return_inverse=True)
    corners = corners.ravel()[faces]
    # The same triangle can start at any of its corners, so let all of them start at the one with the lowest number
    turn = corners.argmin(axis=1)[:, None] + np.arange(3)
    _, first = np.unique(np.take_along_axis(corners, turn % 3, axis=1), axis=0, return_index=True)
    return faces[np.sort(first)]


# USD helpers


def _open(usd_path) -> tuple[Usd.Stage, Usd.Prim]:
    stage = Usd.Stage.Open(str(usd_path))
    root = stage.GetDefaultPrim()
    if not root:
        raise ValueError(f"{usd_path} has no default prim")
    return stage, root


def _is_movable(prim: Usd.Prim) -> bool:
    body = UsdPhysics.RigidBodyAPI(prim)
    return (
        prim.HasAPI(UsdPhysics.RigidBodyAPI)
        and body.GetRigidBodyEnabledAttr().Get() is not False
        and body.GetKinematicEnabledAttr().Get() is not True
    )


def _own_prims(link: Usd.Prim, bodies: set | None = None):
    """All prims below a link that do not belong to another rigid body (of the given ones, by default any)."""
    prims = Usd.PrimRange(link, Usd.TraverseInstanceProxies())
    iterator = iter(prims)
    for prim in iterator:
        if (prim in bodies) if bodies is not None else (prim != link and prim.HasAPI(UsdPhysics.RigidBodyAPI)):
            iterator.PruneChildren()
            continue
        yield prim


def _shapes(root: Usd.Prim, cache: UsdGeom.XformCache, frame: np.ndarray, bodies: set | None = None) -> list[_Shape]:
    """All geometry below a prim, with poses relative to the given frame."""
    to_frame = np.linalg.inv(frame)
    shapes = []
    for prim in _own_prims(root, bodies):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        image = UsdGeom.Imageable(prim)
        is_visual = (
            image.ComputeVisibility() != UsdGeom.Tokens.invisible and image.ComputePurpose() != UsdGeom.Tokens.guide
        )
        is_collider = prim.HasAPI(UsdPhysics.CollisionAPI) and (
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
        )
        if is_visual or is_collider:
            shapes.append(_Shape(prim, to_frame @ _matrix(cache.GetLocalToWorldTransform(prim)), is_visual, is_collider))
    return shapes


def _joint_tree(links: dict, joints: list) -> tuple[dict, object]:
    """Find the parent of every link: {child: (joint, parent, whether the joint is defined the other way round)}."""
    edges = []
    for joint in joints:
        ends = [next(iter(rel.GetTargets()), None) for rel in (joint.GetBody0Rel(), joint.GetBody1Rel())]
        if all(end in links for end in ends):  # joints to the world only hold a robot in place
            edges.append((joint, *ends))
    children = {body1 for _, _, body1 in edges}
    base = next((path for path in links if path not in children), next(iter(links)))
    parents, reached = {}, [base]
    for path in reached:
        for joint, body0, body1 in edges:
            for parent, child, reverse in ((body0, body1, False), (body1, body0, True)):
                if parent == path and child not in reached:
                    parents[child] = (joint, parent, reverse)
                    reached.append(child)
    missing = [str(path) for path in links if path not in reached]
    if missing:
        raise ValueError(f"These bodies are not connected to {base} by joints: {', '.join(missing)}")
    return parents, base


def _parents_first(parents: dict, base) -> list:
    return [base, *parents]  # links are found starting from the base, so parents are already in order


def _primitive(prim: Usd.Prim, stretch: np.ndarray):
    """MuJoCo type, size, extra rotation and volume of a basic USD shape."""
    scale = np.abs(np.diag(stretch))
    if prim.IsA(UsdGeom.Cube):
        size = UsdGeom.Cube(prim).GetSizeAttr().Get() * scale / 2
        return mujoco.mjtGeom.mjGEOM_BOX, size, np.eye(3), 8 * size.prod()
    if prim.IsA(UsdGeom.Sphere):
        radius = UsdGeom.Sphere(prim).GetRadiusAttr().Get() * scale.max()
        return mujoco.mjtGeom.mjGEOM_SPHERE, [radius, 0, 0], np.eye(3), 4 / 3 * np.pi * radius**3
    if prim.IsA(UsdGeom.Cylinder) or prim.IsA(UsdGeom.Capsule):
        is_cylinder = prim.IsA(UsdGeom.Cylinder)
        shape = UsdGeom.Cylinder(prim) if is_cylinder else UsdGeom.Capsule(prim)
        axis = "XYZ".index(shape.GetAxisAttr().Get())
        radius = shape.GetRadiusAttr().Get() * np.delete(scale, axis).max()
        half = shape.GetHeightAttr().Get() * scale[axis] / 2
        kind = mujoco.mjtGeom.mjGEOM_CYLINDER if is_cylinder else mujoco.mjtGeom.mjGEOM_CAPSULE
        volume = np.pi * radius**2 * (2 * half + (0 if is_cylinder else 4 / 3 * radius))
        return kind, [radius, half, 0], _axis_rotation("XYZ"[axis]), volume
    return None


def _contact(prim: Usd.Prim, static: bool) -> dict:
    """Collision settings of a shape. Where a robot touches something, MuJoCo only uses the friction of the robot.

    The friction is therefore combined with that of a default floor. PhysX takes the average, but the geometric mean
    keeps parts without friction, such as the ball that replaces a caster wheel, from rubbing and rattling.
    """
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
    friction = DEFAULT_FRICTION
    if material and material.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
        friction = UsdPhysics.MaterialAPI(material.GetPrim()).GetDynamicFrictionAttr().Get()
    if static:
        return {"friction": [friction, 0.005, 0.0001]}
    return {"friction": [np.sqrt(friction * DEFAULT_FRICTION), 0.005, 0.0001], "priority": 1}


def _material_name(prim: Usd.Prim) -> str:
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    return material.GetPrim().GetName() if material else ""


def _color(prim: Usd.Prim) -> list[float]:
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if not material:  # the parts of the mesh may have materials of their own
        for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(prim)):
            material, _ = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()
            if material:
                break
    if material:
        for child in Usd.PrimRange(material.GetPrim(), Usd.TraverseInstanceProxies()):
            shader = UsdShade.Shader(child)
            for name in ("diffuse_color_constant", "diffuseColor", "diffuse_tint"):
                value = shader.GetInput(name).Get() if shader and shader.GetInput(name) else None
                if value is not None:
                    return [*map(float, value), 1.0]
    colors = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
    return [*map(float, colors[0]), 1.0] if colors else [0.6, 0.6, 0.6, 1.0]


# Transforms, as 4x4 matrices that are multiplied with column vectors


def _matrix(gf_matrix) -> np.ndarray:
    return np.array(gf_matrix, dtype=float).T


def _split_scale(pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split the linear part of a transform into a rotation and the scaling to apply before it."""
    u, s, vt = np.linalg.svd(pose[:3, :3])
    rotation, stretch = u @ vt, vt.T @ np.diag(s) @ vt
    if np.linalg.det(rotation) < 0:
        rotation, stretch = -rotation, -stretch
    return rotation, stretch


def _rigid(pose: np.ndarray) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = _split_scale(pose)[0]
    result[:3, 3] = pose[:3, 3]
    return result


def _replace_transform(pose: np.ndarray, position, orientation, scale) -> np.ndarray:
    """Overwrite the given parts of a transform, as setting them on the prim in Isaac Sim does."""
    rotation, stretch = _split_scale(pose)
    if orientation is not None:
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, np.array(orientation, dtype=float) / np.linalg.norm(orientation))
        rotation = rotation.reshape(3, 3)
    if scale is not None:
        stretch = np.diag(np.array(scale, dtype=float))
    result = np.eye(4)
    result[:3, :3] = rotation @ stretch
    result[:3, 3] = pose[:3, 3] if position is None else position
    return result


def _quaternion(rotation: np.ndarray) -> np.ndarray:
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, np.asarray(rotation, dtype=float).ravel())
    return quaternion


def _rotation(gf_quaternion) -> np.ndarray:
    matrix = np.empty(9)
    q = np.array([gf_quaternion.GetReal(), *gf_quaternion.GetImaginary()], dtype=float)
    mujoco.mju_quat2Mat(matrix, q / np.linalg.norm(q))
    return matrix.reshape(3, 3)


def _axis_rotation(axis: str) -> np.ndarray:
    """Rotation that turns the z axis into the given one."""
    return {
        "X": np.array([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]]),
        "Y": np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]),
        "Z": np.eye(3),
    }[axis]
