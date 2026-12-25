"""Adds robot arms from URDF files. Their first link is fixed in the world, as the base of an arm usually is."""

from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

MAX_ERROR = 0.005  # rad or m, a motor uses its full force when it is this far from its target
ARMATURE = 0.5  # kg m^2, inertia of a motor and its gears, seen from the joint
BANDWIDTH = 50.0  # rad/s. Stiffer motors make contacts chatter, and a held object then slides down a suction cup.
CUP_GAP = 0.002  # m, that the soft lip of a suction cup can bridge


@dataclass
class Box:
    """A visual shape of a link."""

    material: str
    color: list
    position: list
    quaternion: list
    half_size: list


@dataclass
class Arm:
    joints: dict = field(default_factory=dict)  # name -> force limit of the motor
    suction: dict = field(default_factory=dict)  # link -> holding force in N
    belts: list = field(default_factory=list)  # links
    colors: dict = field(default_factory=dict)  # link -> [r, g, b, a]
    boxes: dict = field(default_factory=dict)  # link -> visual shapes, if all of them are boxes with a material


def load_arm(urdf_path) -> tuple[mujoco.MjSpec, Arm]:
    """Read a URDF file.

    Besides standard URDF, it may contain ``<suction link="cup" force="300"/>``: a suction cup that can hold up to
    ``force`` newtons once it touches something. ``<belt link="belt"/>`` marks the belt of a conveyor.
    """
    root = ET.parse(urdf_path).getroot()
    arm = Arm()
    for joint in root.findall("joint"):
        if joint.get("type") in ("revolute", "continuous", "prismatic"):
            limit = joint.find("limit")
            arm.joints[joint.get("name")] = float(limit.get("effort")) if limit is not None else 0.0
    for suction in root.findall("suction"):
        arm.suction[suction.get("link")] = float(suction.get("force"))
    arm.belts = [belt.get("link") for belt in root.findall("belt")]

    materials = {material.get("name"): material for material in root.findall("material")}
    for link in root.findall("link"):
        boxes = [_visual_box(visual, materials) for visual in link.findall("visual")]
        if boxes and all(boxes):
            arm.boxes[link.get("name")] = boxes
        # MuJoCo cannot read the usual visual meshes (.dae), so the collision shapes are shown instead. They get the
        # colour of the first visual shape that has one.
        for material in link.findall("visual/material"):
            color = material.find("color")
            if color is None and material.get("name") in materials:
                color = materials[material.get("name")].find("color")
            if color is not None:
                arm.colors.setdefault(link.get("name"), [float(value) for value in color.get("rgba").split()])
        for visual in link.findall("visual"):
            link.remove(visual)
    for mesh in root.iter("mesh"):
        mesh.set("filename", _resolve(mesh.get("filename"), Path(urdf_path).parent))
    for extension in root.findall("mujoco"):
        root.remove(extension)
    options = ET.SubElement(root, "mujoco")
    ET.SubElement(options, "compiler", strippath="false", fusestatic="false", balanceinertia="true")

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "arm.urdf"
        ET.ElementTree(root).write(path)
        return mujoco.MjSpec.from_file(str(path)), arm


def add_arm(spec: mujoco.MjSpec, urdf_path, prim_path: str, position, orientation, group: int) -> Arm:
    """Add an arm to a model. Its links and joints are called ``<prim_path>/<name in the URDF>``."""
    child, arm = load_arm(urdf_path)
    for geom in child.geoms:
        geom.group = group  # one shape for looks, lidar and collisions
        geom.priority = 1  # as for other robots, the friction of the robot counts
    for link, color in arm.colors.items():
        for geom in child.body(link).geoms:
            geom.rgba = color
    for link in arm.suction:
        for geom in child.body(link).geoms:
            geom.margin = geom.gap = CUP_GAP  # the cup pulls inside this gap, but it does not push there
    for link in arm.belts:
        for geom in child.body(link).geoms:
            geom.surfacevel[0] = 1e-9  # MuJoCo leaves out the calculation if nothing moves at the start
    for body in child.bodies[1:]:
        body.gravcomp = 1.0  # the controllers of real arms compensate for their own weight, but not for the load
    names = [body.name for body in child.bodies[1:]]
    moving = [body for body in child.bodies[1:] if body.joints]
    if moving:
        moving[0].sleep = mujoco.mjtSleepPolicy.mjSLEEP_NEVER  # new targets do not wake up a sleeping arm

    prefix = prim_path + "/"
    frame = spec.worldbody.add_frame(pos=position, quat=orientation)
    spec.attach(child, prefix=prefix, frame=frame)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            spec.add_exclude(bodyname1=prefix + first, bodyname2=prefix + second)

    for name, effort in arm.joints.items():
        if effort <= 0:
            raise ValueError(f"Joint {name} in {urdf_path} needs an effort limit")
        joint = spec.joint(prefix + name)
        joint.armature = ARMATURE
        # The import limits the sum of all actuator forces on a joint. This would cut off the pull of a suction cup,
        # but not the push of the contact that belongs to it. The motor gets the limit instead.
        joint.actfrclimited = 0
        motor = spec.add_actuator(name=prefix + name, target=prefix + name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        motor.gaintype, motor.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        motor.gainprm[0] = 1.0
        motor.biasprm[1] = -effort / MAX_ERROR
        motor.forcelimited, motor.forcerange = 1, [-effort, effort]
    for link, force in arm.suction.items():
        cup = spec.add_actuator(name=prefix + link, target=prefix + link, trntype=mujoco.mjtTrn.mjTRN_BODY)
        cup.gaintype, cup.gainprm[0] = mujoco.mjtGain.mjGAIN_FIXED, force
        cup.ctrllimited, cup.ctrlrange = 1, [0, 1]
    return arm


def tune_motors(model: mujoco.MjModel, prefix: str, joints) -> None:
    """Make the motors of an arm as stiff as their inertia allows, and damp them so that they do not overshoot."""
    for name in joints:
        index = model.actuator(prefix + name).id
        inertia = model.dof_M0[model.jnt_dofadr[model.actuator_trnid[index, 0]]]
        stiffness = min(-model.actuator_biasprm[index, 1], BANDWIDTH**2 * inertia)
        model.actuator_biasprm[index, 1:3] = -stiffness, -2 * np.sqrt(stiffness * inertia)


def _visual_box(visual: ET.Element, materials: dict) -> Box | None:
    box, material = visual.find("geometry/box"), visual.find("material")
    if box is None or material is None:
        return None
    color = material.find("color")
    if color is None:
        known = materials.get(material.get("name"))
        color = known.find("color") if known is not None else None
    if color is None:
        return None
    origin = visual.find("origin")
    position, angles = (
        [float(value) for value in (origin.get(key) if origin is not None and origin.get(key) else "0 0 0").split()]
        for key in ("xyz", "rpy")
    )
    quaternion = np.empty(4)
    mujoco.mju_euler2Quat(quaternion, angles, "XYZ")  # turns around the fixed axes, as URDF does
    half_size = [float(value) / 2 for value in box.get("size").split()]
    rgba = [float(value) for value in color.get("rgba").split()]
    return Box(material.get("name", ""), rgba, position, quaternion.tolist(), half_size)


def _resolve(filename: str, folder: Path) -> str:
    if filename.startswith("package://"):
        from ament_index_python.packages import get_package_share_directory

        package, _, rest = filename[len("package://") :].partition("/")
        return str(Path(get_package_share_directory(package)) / rest)
    if filename.startswith("file://"):
        return filename[len("file://") :]
    return str(folder / filename)
