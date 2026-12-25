import ast
import math

import numpy as np
import pytest
from conftest import REPO_ROOT

pytest.importorskip("mujoco")
pytest.importorskip("pxr")

from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: E402

from isaacimi.mujoco_sim import MujocoSimulation, RayLidar  # noqa: E402
from isaacimi.mujoco_sim.geometry import (  # noqa: E402
    cached_convex_parts,
    convex_parts,
    hull_volume,
    triangulate,
)
from isaacimi.mujoco_sim.usd_import import ModelBuilder, without_repeats  # noqa: E402

DINGO_BLUEPRINT = REPO_ROOT / "examples" / "blueprints" / "dingo_3x_warehouse_two_shelves.yaml"
WHEEL_RADIUS, WHEEL_BASE = 0.049, 0.45232
WALL_X, SKIRTING_X = 9.412, 9.383  # as in the USD file; the skirting board is lower than the lidar


def box(low, high):
    """Vertices and triangles of a box."""
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=float)
    quads = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    low, high = np.array(low, dtype=float), np.array(high, dtype=float)
    return low + corners * (high - low), triangulate([4] * 6, np.ravel(quads))


def joined(*meshes):
    vertices, faces, offset = [], [], 0
    for v, f in meshes:
        vertices.append(v)
        faces.append(f + offset)
        offset += len(v)
    return np.concatenate(vertices), np.concatenate(faces)


def is_covered(parts, point):
    """Whether a point is inside one of the convex parts: then, adding it does not make the hull bigger."""
    return any(hull_volume(np.vstack([part, point])) < hull_volume(part) * (1 + 1e-9) + 1e-12 for part in parts)


# Geometry


def test_triangulate_mixes_polygon_sizes():
    faces = triangulate([3, 5], [0, 1, 2, 3, 4, 5, 6, 7])
    assert faces.tolist() == [[0, 1, 2], [3, 4, 5], [3, 5, 6], [3, 6, 7]]


def test_only_exact_repeats_of_triangles_are_dropped():
    vertices, faces = box([0, 0, 0], [1, 2, 3])
    turned, other_side = faces[:, [1, 2, 0]], faces[:, ::-1]
    # The second box has its own vertices, in the same places
    twice, all_faces = joined((vertices, faces), (vertices, np.concatenate([turned, other_side])))
    left = without_repeats(twice, all_faces)
    assert np.allclose(twice[left], vertices[np.concatenate([faces, other_side])])


def test_convex_mesh_stays_in_one_piece():
    parts = convex_parts(*box([0, 0, 0], [1, 2, 3]))
    assert len(parts) == 1
    assert hull_volume(parts[0]) == pytest.approx(6)


def test_room_corner_is_not_filled():
    parts = convex_parts(*joined(box([0, 0, 0], [3, 0.2, 3]), box([0, 0.2, 0], [0.2, 3, 3])))
    assert is_covered(parts, [2.5, 0.1, 1]) and is_covered(parts, [0.1, 2.5, 1])
    assert not is_covered(parts, [0.8, 0.8, 1])


def test_space_under_a_table_is_free():
    legs = [box([x, y, 0], [x + 0.05, y + 0.05, 0.7]) for x in (0, 0.95) for y in (0, 0.55)]
    parts = convex_parts(*joined(box([0, 0, 0.7], [1, 0.6, 0.75]), *legs))
    assert not is_covered(parts, [0.5, 0.3, 0.3])
    assert is_covered(parts, [0.02, 0.02, 0.3]) and is_covered(parts, [0.5, 0.3, 0.72])


def test_space_between_shelf_boards_is_free():
    posts = [box([x, y, 0], [x + 0.04, y + 0.04, 1.6]) for x in (0, 0.66) for y in (0, 0.86)]
    boards = [box([0, 0, z], [0.7, 0.9, z + 0.04]) for z in (0.3, 0.9, 1.5)]
    parts = convex_parts(*joined(*boards, *posts))
    for z in (0.15, 0.6, 1.2):
        assert not is_covered(parts, [0.35, 0.45, z])
    for z in (0.32, 0.92, 1.52):
        assert is_covered(parts, [0.35, 0.45, z])


def test_parts_are_remembered_on_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("ISAACIMI_CACHE", str(tmp_path))
    mesh = joined(box([0, 0, 0], [3, 0.2, 3]), box([0, 0.2, 0], [0.2, 3, 3]))
    first = cached_convex_parts(*mesh)
    assert len(list(tmp_path.iterdir())) == 1
    monkeypatch.setattr("isaacimi.mujoco_sim.geometry.convex_parts", None)  # must not be needed again
    second = cached_convex_parts(*mesh)
    assert len(first) == len(second) and all(np.array_equal(a, b) for a, b in zip(first, second))


def test_flat_mesh_gets_a_volume():
    parts = convex_parts(np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.0]]), triangulate([4], [0, 1, 2, 3]))
    assert len(parts) == 1
    assert 0 < hull_volume(parts[0]) < 0.02


# A small robot made in code, to check the import against known numbers


@pytest.fixture
def cart_usd(tmp_path):
    """A 10 kg box on a slider that is limited to 0.5 m, and an arm hinged to it. The hinge is defined arm first."""
    path = str(tmp_path / "cart.usda")
    stage = Usd.Stage.CreateNew(path)
    root = UsdGeom.Xform.Define(stage, "/cart")
    stage.SetDefaultPrim(root.GetPrim())

    def link(name, position, size, mass):
        prim = UsdGeom.Xform.Define(stage, f"/cart/{name}")
        prim.AddTranslateOp().Set(Gf.Vec3d(*position))
        UsdPhysics.RigidBodyAPI.Apply(prim.GetPrim())
        UsdPhysics.MassAPI.Apply(prim.GetPrim()).CreateMassAttr(mass)
        cube = UsdGeom.Cube.Define(stage, f"/cart/{name}/shape")
        cube.CreateSizeAttr(1.0)
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

    link("base", (0, 0, 0.5), (1, 1, 1), 10.0)
    link("slider", (0, 0, 1.1), (0.2, 0.2, 0.2), 1.0)
    link("arm", (0.5, 0, 1.1), (0.6, 0.1, 0.1), 2.0)
    UsdGeom.Xform.Define(stage, "/cart/base/sensor").AddTranslateOp().Set(Gf.Vec3d(0, 0, 2.0))

    slide = UsdPhysics.PrismaticJoint.Define(stage, "/cart/slide")
    slide.CreateBody0Rel().SetTargets(["/cart/base"])
    slide.CreateBody1Rel().SetTargets(["/cart/slider"])
    slide.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0.6))
    slide.CreateAxisAttr("Z")
    slide.CreateLowerLimitAttr(0.0)
    slide.CreateUpperLimitAttr(0.5)
    drive = UsdPhysics.DriveAPI.Apply(slide.GetPrim(), "linear")
    drive.CreateStiffnessAttr(5000.0)
    drive.CreateDampingAttr(200.0)

    hinge = UsdPhysics.RevoluteJoint.Define(stage, "/cart/hinge")
    hinge.CreateBody0Rel().SetTargets(["/cart/arm"])
    hinge.CreateBody1Rel().SetTargets(["/cart/slider"])
    hinge.CreateLocalPos0Attr(Gf.Vec3f(-0.5, 0, 0))
    hinge.CreateAxisAttr("Z")
    drive = UsdPhysics.DriveAPI.Apply(hinge.GetPrim(), "angular")
    drive.CreateStiffnessAttr(2.0)
    drive.CreateDampingAttr(0.5)
    stage.Save()
    return path


@pytest.fixture
def cart(cart_usd):
    import mujoco

    from isaacimi.mujoco_sim.robot import MujocoRobot

    builder = ModelBuilder(0.002)
    builder.spec.option.gravity = [0, 0, 0]
    info = builder.add_robot(cart_usd, "/World/cart", "cart", [1, 2, 0], [math.sqrt(0.5), 0, 0, math.sqrt(0.5)])
    model = builder.compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)

    def update():
        mujoco.mj_kinematics(model, data)

    def run(steps):
        mujoco.mj_step(model, data, steps)
        update()

    return MujocoRobot(model, data, info), model, run, update


def test_import_keeps_masses_joints_and_frames(cart):
    robot, model, _, _ = cart
    assert robot.dof_names == ["slide", "hinge"]
    assert model.body("/World/cart/base").mass == pytest.approx(10)
    assert model.body("/World/cart/base").inertia == pytest.approx([10 / 6] * 3)
    assert model.joint("/World/cart/slide").range == pytest.approx([0, 0.5])
    position, orientation = robot.get_prim_pose("/World/cart/base/sensor")
    assert position == pytest.approx([1, 2, 2.5])
    assert orientation == pytest.approx([math.sqrt(0.5), 0, 0, math.sqrt(0.5)])
    # The arm points along x in the file, and the robot is turned by 90 degrees
    assert robot.get_prim_pose("World/cart/arm")[0] == pytest.approx([1, 2.5, 1.1])


def test_motors_reach_their_targets(cart):
    robot, _, run, _ = cart
    robot.set_joint_targets(positions=[0.3, 0.5])
    run(3000)
    assert robot.get_joint_positions() == pytest.approx([0.3, 0.5], abs=0.01)


def test_joint_that_is_defined_from_child_to_parent_turns_the_right_way(cart):
    robot, _, _, update = cart
    before = robot.get_prim_pose("/World/cart/arm")[1]
    robot.set_joint_positions([0.0, 0.4])
    update()
    after = robot.get_prim_pose("/World/cart/arm")[1]
    turned = 2 * (math.atan2(after[3], after[0]) - math.atan2(before[3], before[0]))
    # Body 1 (the slider) turns by +0.4 relative to body 0 (the arm), so the arm turns by -0.4
    assert turned == pytest.approx(-0.4)


def test_set_world_pose(cart):
    robot, _, _, _ = cart
    robot.set_world_pose([3, 4, 5], [1, 0, 0, 0])
    position, orientation = robot.get_world_pose()
    assert position == pytest.approx([3, 4, 5]) and orientation == pytest.approx([1, 0, 0, 0])
    robot.set_world_pose(position=[0, 0, 1])
    assert robot.get_world_pose()[1] == pytest.approx([1, 0, 0, 0])


def test_unknown_names_are_explained(cart):
    robot, _, _, _ = cart
    with pytest.raises(ValueError, match="slide, hinge"):
        robot.get_dof_index("wheel")
    with pytest.raises(ValueError, match="/World/cart/nothing"):
        robot.get_prim_pose("/World/cart/nothing")


def test_scale_and_position_of_props(tmp_path):
    path = str(tmp_path / "prop.usda")
    stage = Usd.Stage.CreateNew(path)
    root = UsdGeom.Xform.Define(stage, "/prop")
    root.AddTranslateOp().Set(Gf.Vec3d(7, 7, 7))
    stage.SetDefaultPrim(root.GetPrim())
    cube = UsdGeom.Cube.Define(stage, "/prop/cube")
    cube.CreateSizeAttr(1000.0)  # millimetres
    cube.AddTranslateOp().Set(Gf.Vec3d(0, 0, 500))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    stage.Save()

    builder = ModelBuilder(0.002)
    builder.add_scenery(path, "/World/prop", position=[1, 2, 0], scale=[0.001] * 3)
    model = builder.compile()
    assert model.ngeom == 2  # visual and collision
    assert model.geom_pos == pytest.approx(np.array([[1, 2, 0.5]] * 2))
    assert model.geom_size == pytest.approx(np.full((2, 3), 0.5))


def make_box(stage, path, position, size, mass=None):
    prim = UsdGeom.Xform.Define(stage, path)
    prim.AddTranslateOp().Set(Gf.Vec3d(*position))
    cube = UsdGeom.Cube.Define(stage, f"{path}/shape")
    cube.CreateSizeAttr(1.0)
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    if mass is not None:
        UsdPhysics.RigidBodyAPI.Apply(prim.GetPrim())
        UsdPhysics.MassAPI.Apply(prim.GetPrim()).CreateMassAttr(mass)


def test_only_rigid_bodies_in_props_can_move(tmp_path):
    import mujoco

    path = str(tmp_path / "props.usda")
    stage = Usd.Stage.CreateNew(path)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/props").GetPrim())
    make_box(stage, "/props/table", (0, 0, 0.5), (2, 2, 1))
    make_box(stage, "/props/crate", (0, 0, 1.6), (0.5, 0.5, 0.5), mass=3.0)
    stage.Save()

    builder = ModelBuilder(0.002)
    builder.add_scenery(path, "/World/props", position=[4, 0, 0])
    model = builder.compile()
    data = mujoco.MjData(model)
    assert model.nbody == 2 and model.body("/World/props/crate").mass == pytest.approx(3)
    assert data.body("/World/props/crate").name  # exists under its prim path
    mujoco.mj_step(model, data, 1500)
    assert data.body("/World/props/crate").xpos == pytest.approx([4, 0, 1.25], abs=0.002)  # fell on the table


# An arm from a URDF file with a suction cup

CRANE = """
<robot name="crane">
  <link name="mast">
    <collision><origin xyz="-0.5 0 0.5"/><geometry><box size="0.1 0.1 1"/></geometry></collision>
    <inertial><mass value="10"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial>
  </link>
  <link name="cup">
    <collision><geometry><sphere radius="0.03"/></geometry></collision>
    <inertial><mass value="1"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
  </link>
  <joint name="slide" type="prismatic">
    <parent link="mast"/><child link="cup"/><origin xyz="0 0 1"/><axis xyz="0 0 1"/>
    <limit lower="-1" upper="0" effort="100" velocity="1"/>
  </joint>
  <suction link="cup" force="FORCE"/>
</robot>
"""


@pytest.fixture
def crane(tmp_path):
    """A crane above a box. The mass of the box and the force of the cup can be chosen."""
    import mujoco

    from isaacimi.mujoco_sim.robot import MujocoRobot

    def build(mass, force=150):
        (tmp_path / "crane.urdf").write_text(CRANE.replace("FORCE", str(force)), encoding="utf-8")
        path = str(tmp_path / f"box_{mass}.usda")
        stage = Usd.Stage.CreateNew(path)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/props").GetPrim())
        make_box(stage, "/props/floor", (0, 0, -0.5), (4, 4, 1))
        make_box(stage, "/props/crate", (0, 0, 0.1), (0.3, 0.3, 0.2), mass=mass)
        stage.Save()
        builder = ModelBuilder(0.002)
        builder.add_scenery(path, "/World/props", position=[2, 1, 0])
        info = builder.add_arm(str(tmp_path / "crane.urdf"), "/World/crane", "crane", [2, 1, 0], [1, 0, 0, 0])
        model = builder.compile()
        data = mujoco.MjData(model)
        robot = MujocoRobot(model, data, info)

        def move(height, seconds=2.0):
            """Lower or lift the cup slowly, so that its tip is at a height, and return the height of the crate."""
            start, steps = robot.get_joint_positions()[0], int(seconds / 0.002)
            for i in range(steps):
                robot.set_joint_targets(positions=[start + (height + 0.03 - 1 - start) * min(1, 2 * i / steps)])
                mujoco.mj_step(model, data)
            return data.body("/World/props/crate").xpos[2]

        return robot, move

    return build


def test_arm_is_fixed_and_reaches_its_target(crane):
    robot, move = crane(1.0)
    move(0.5)
    assert robot.get_joint_positions() == pytest.approx([-0.47], abs=1e-3)
    assert robot.get_world_pose()[0] == pytest.approx([2, 1, 0])
    with pytest.raises(ValueError, match="fixed"):
        robot.set_world_pose(position=[0, 0, 0])


def test_suction_cup_carries_a_box_until_it_is_switched_off(crane):
    robot, move = crane(3.0)
    robot.set_suction("cup", True)
    move(0.3)
    assert not robot.is_holding("cup")  # nothing in reach yet
    move(0.199)
    assert robot.is_holding("cup")
    # The cup pulls with more than the limit of the motor. This force stays inside the contact, it is no load.
    assert move(0.6) == pytest.approx(0.5, abs=0.01)
    assert robot.get_center_of_mass("/World/props/crate") == pytest.approx([2, 1, 0.5], abs=0.01)
    robot.set_suction("cup", False)
    assert move(0.6) == pytest.approx(0.1, abs=0.005)
    assert not robot.is_holding("cup")


def test_suction_cup_loses_a_box_that_is_too_heavy(crane):
    robot, move = crane(8.0, force=50)
    robot.set_suction("cup", True)
    move(0.199)
    assert robot.is_holding("cup")
    assert move(0.6) == pytest.approx(0.1, abs=0.005)
    assert not robot.is_holding("cup")


def test_unknown_suction_cup_is_explained(crane):
    with pytest.raises(ValueError, match="no suction cup"):
        crane(1.0)[0].set_suction("hook", True)


# A conveyor and a camera, from a URDF file

CONVEYOR = """
<robot name="conveyor">
  <link name="frame">
    <collision><origin xyz="0 0 0.3"/><geometry><box size="0.2 0.2 0.6"/></geometry></collision>
    <inertial><mass value="10"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial>
  </link>
  <material name="black"><color rgba="0.1 0.1 0.1 1"/></material>
  <link name="belt">
    <visual><geometry><box size="3 0.5 0.1"/></geometry><material name="black"/></visual>
    <collision><geometry><box size="3 0.5 0.1"/></geometry></collision>
    <inertial><mass value="10"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial>
  </link>
  <joint name="belt_joint" type="fixed">
    <parent link="frame"/><child link="belt"/><origin xyz="0 0 0.75" rpy="0 0 1.5707963"/>
  </joint>
  <link name="barrier"/>
  <joint name="barrier_joint" type="fixed">
    <parent link="frame"/><child link="barrier"/><origin xyz="-0.3 0.5 0.9"/>
  </joint>
  <link name="camera"/>
  <joint name="camera_joint" type="fixed">
    <parent link="frame"/><child link="camera"/><origin xyz="0 -0.5 2" rpy="3.1415927 0 0"/>
  </joint>
  <belt link="belt"/>
</robot>
"""


@pytest.fixture
def conveyor(tmp_path):
    """A belt that runs along y, with a crate at y = -0.5."""
    import mujoco

    from isaacimi.mujoco_sim.robot import MujocoRobot

    (tmp_path / "conveyor.urdf").write_text(CONVEYOR, encoding="utf-8")
    path = str(tmp_path / "crate.usda")
    stage = Usd.Stage.CreateNew(path)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/props").GetPrim())
    make_box(stage, "/props/crate", (0, -0.5, 0.9), (0.2, 0.2, 0.2), mass=2.0)
    UsdGeom.Cube(stage.GetPrimAtPath("/props/crate/shape")).CreateDisplayColorAttr([(0.0, 0.0, 1.0)])
    stage.Save()
    builder = ModelBuilder(0.002)
    builder.add_scenery(path, "/World/props")
    info = builder.add_arm(str(tmp_path / "conveyor.urdf"), "/World/conveyor", "conveyor", [0, 0, 0], [1, 0, 0, 0])
    model = builder.compile()
    data = mujoco.MjData(model)
    robot = MujocoRobot(model, data, info)

    def run(seconds):
        mujoco.mj_step(model, data, int(seconds / 0.002))
        return data.body("/World/props/crate").xpos[1]

    return model, data, robot, run


def test_belt_moves_a_crate_that_was_at_rest(conveyor):
    _, _, robot, run = conveyor
    start = run(3)  # long enough to fall asleep
    assert start == pytest.approx(-0.5, abs=0.001)
    robot.set_belt_velocity("belt", [0.3, 0, 0])
    assert run(2) == pytest.approx(start + 0.6, abs=0.03)
    robot.set_belt_velocity("belt", [0, 0, 0])
    stopped = run(0.2)
    assert run(1) == pytest.approx(stopped, abs=0.001)


def test_shapes_have_the_colour_of_the_urdf(conveyor):
    model = conveyor[0]
    belt = model.body("/World/conveyor/belt")
    assert model.geom_rgba[belt.geomadr[0]] == pytest.approx([0.1, 0.1, 0.1, 1])


def test_texture_changes_the_look_but_not_the_physics(tmp_path):
    import cv2
    import mujoco

    cv2.imwrite(str(tmp_path / "image.png"), np.full((16, 16), 200, dtype=np.uint8))
    (tmp_path / "textures.yaml").write_text(
        "textures:\n"
        "  - {match: black, file: image.png, size: 0.5}\n"
        "  - {match: /props/crate/.*, file: image.png, size: 0.5, color: [1, 0, 0]}\n",
        encoding="utf-8",
    )
    (tmp_path / "conveyor.urdf").write_text(CONVEYOR, encoding="utf-8")
    path = str(tmp_path / "crate.usda")
    stage = Usd.Stage.CreateNew(path)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/props").GetPrim())
    make_box(stage, "/props/crate", (0, -0.5, 0.9), (0.2, 0.3, 0.4), mass=2.0)
    stage.Save()

    def build(textures):
        builder = ModelBuilder(0.002, textures)
        builder.add_scenery(path, "/World/props")
        builder.add_arm(str(tmp_path / "conveyor.urdf"), "/World/conveyor", "conveyor", [0, 0, 0], [1, 0, 0, 0])
        return builder.compile()

    plain, textured = build(None), build(str(tmp_path / "textures.yaml"))
    assert np.array_equal(plain.body_mass, textured.body_mass)
    assert np.array_equal(plain.body_inertia, textured.body_inertia)
    for name, color in (("/World/conveyor/belt", [0.1, 0.1, 0.1, 1]), ("/World/props/crate", [1, 0, 0, 1])):
        assert all(plain.geom_matid[plain.geom_bodyid == plain.body(name).id] == -1)
        geoms = (textured.geom_bodyid == textured.body(name).id) & (textured.geom_matid >= 0)
        assert geoms.sum() == 1
        assert textured.geom_rgba[geoms][0] == pytest.approx(color)
    # The laser sees the same surfaces
    distances = []
    for model in (plain, textured):
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        seen = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)
        for start, direction in (([0, -0.5, 3], [0, 0, -1]), ([0.1, 1, 3], [0, 0, -1]), ([2, -0.5, 0.9], [-1, 0, 0])):
            ray = np.array(start, dtype=float), np.array(direction, dtype=float)
            distances.append(mujoco.mj_ray(model, data, *ray, seen, 1, -1, np.zeros(1, dtype=np.int32)))
    assert distances[:3] == pytest.approx(distances[3:], abs=1e-6)
    assert distances[0] == pytest.approx(1.9, abs=1e-6)


def test_missing_texture_is_explained(tmp_path):
    (tmp_path / "textures.yaml").write_text("textures: [{match: a, file: nothing.png, size: 1}]", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="nothing.png"):
        ModelBuilder(0.002, str(tmp_path / "textures.yaml"))


def test_bodies_are_found_by_their_path(conveyor):
    assert conveyor[2].find_bodies("/World/props/") == ["/World/props/crate"]


def test_crate_blocks_the_light_barrier(conveyor):
    _, _, robot, run = conveyor
    run(0.1)
    assert not robot.is_beam_blocked("barrier", 0.6)
    robot.set_belt_velocity("belt", [0.5, 0, 0])
    run(2)
    assert robot.is_beam_blocked("barrier", 0.6)
    assert not robot.is_beam_blocked("barrier", 0.1)  # the crate is further away


def test_camera_measures_colour_and_distance(conveyor):
    from isaacimi.mujoco_sim.camera import DepthCamera

    model, data, _, run = conveyor
    run(0.5)
    camera = DepthCamera(model, data, "/World/conveyor/camera", 320, 240, 45)
    color, depth = camera.capture()
    camera.close()
    assert color.shape == (240, 320, 3) and depth.shape == (240, 320)
    assert depth[120, 160] == pytest.approx(1.0, abs=0.005)  # from 2 m down to the crate, 1 m high
    assert color[120, 160, 2] > 2 * color[120, 160, 0]
    # The crate is 20 cm wide, and its top is 1 m away
    assert (np.abs(depth[120] - 1.0) < 0.01).sum() == pytest.approx(0.2 * camera.matrix[0, 0], abs=3)


# The evorobot lifts a shelf


@pytest.fixture(scope="module")
def shelf_simulation(tmp_path_factory):
    folder = tmp_path_factory.mktemp("shelf")
    stage = Usd.Stage.CreateNew(str(folder / "floor.usda"))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/floor").GetPrim())
    UsdPhysics.CollisionAPI.Apply(UsdGeom.Plane.Define(stage, "/floor/plane").GetPrim())
    UsdGeom.SetStageUpAxis(stage, "Z")
    stage.Save()
    examples = (REPO_ROOT / "examples").as_posix()
    (folder / "scene.yaml").write_text(
        f"""
app: {{headless: true, renderer: RayTracedLighting, livestream: false}}
world: {{stage_units_in_meters: 1.0, physics_dt: 0.0166, rendering_dt: 0.0166}}
scene:
  environment: {{usd_path: floor.usda, prim_path: /World/floor}}
  props:
    - {{name: shelves, usd_path: "{examples}/environments/shelf_group_light.usda", prim_path: /World/shelves,
       position: [0, 0, 0.02]}}
  robots:
    - {{name: evorobot, usd_path: "{examples}/robots/evorobot_lift.usda", prim_path: /World/evorobot,
       position: [2.3, -2.77, 0.02], orientation: [1, 0, 0, 0]}}
""",
        encoding="utf-8",
    )
    return MujocoSimulation(str(folder / "scene.yaml"))


def test_robot_lifts_and_carries_a_shelf(shelf_simulation):
    """Lower, drive under, lift, drive sideways. All of it with forces: the bins are loose and only lie on the shelf."""
    simulation = shelf_simulation
    robot, data = simulation.robots["evorobot"], simulation.data
    robot.make_frictionless([f"{corner}_roller_link" for corner in ("bl", "br", "fl", "fr")])
    names = [simulation.model.body(i).name for i in range(simulation.model.nbody)]
    shelf, *bins = [i for i, name in enumerate(names) if "/shelf_with_bins_04/" in name]
    lift_joints = [robot.get_dof_index(f"base_link_2_{end}_pndlm_link") for end in ("back", "front")]
    speed, angles = np.zeros(3), np.zeros(robot.num_dof)

    def run(seconds, velocity=(0, 0, 0), lift=None):
        for _ in range(round(seconds / simulation.dt)):
            speed[:] += np.clip(np.array(velocity) - speed, -0.5 * simulation.dt, 0.5 * simulation.dt)
            if lift is not None:
                step = 0.5 * simulation.dt
                angles[lift_joints] += np.clip(lift - angles[lift_joints], -step, step)
            robot.set_joint_targets(positions=angles)
            robot.drive_base(speed, 300, 100)
            simulation.step()

    run(3)  # until the bins lie still
    height, start = robot.get_world_pose()[0][2], data.xpos[shelf].copy()
    run(4, lift=1.5)
    assert height - robot.get_world_pose()[0][2] == pytest.approx(0.056, abs=0.003)
    heights = []
    for _ in range(30):
        run(simulation.dt)
        heights.append(robot.get_world_pose()[0][2])
    assert np.ptp(heights) < 0.0005  # the lift holds still

    run(3.7, (0.4, 0, 0))
    run(1.0)
    assert robot.get_world_pose()[0][0] == pytest.approx(3.77, abs=0.06)  # under the shelf
    assert data.xpos[shelf] == pytest.approx(start, abs=0.002)  # without touching it

    run(4, lift=0.0)
    lifted = data.xpos[[shelf, *bins]].copy()
    # 3.8 cm by the exact shapes, up to 1 cm more because the collision shape of the shelf is simplified
    assert 0.034 < lifted[0, 2] - start[2] < 0.05

    before = robot.get_world_pose()[0]
    run(3.0, (0, -0.4, 0))
    run(1.5)
    moved = robot.get_world_pose()[0] - before
    assert moved[1] < -1.0
    assert data.xpos[[shelf, *bins]] - lifted == pytest.approx(np.tile(moved, (7, 1)), abs=0.02)


def test_drive_force_is_limited(shelf_simulation):
    robot = shelf_simulation.robots["evorobot"]
    robot.drive_base((100, 0, 100), max_force=50, max_torque=10)
    applied = shelf_simulation.data.xfrc_applied[robot._root_id]
    assert np.linalg.norm(applied[:2]) == pytest.approx(50) and applied[5] == pytest.approx(10)
    robot.drive_base((0, 0, 0), 0, 0)
    with pytest.raises(ValueError, match="no link 'fifth_wheel'"):
        robot.make_frictionless(["fifth_wheel"])


# The example with three Dingos


@pytest.fixture(scope="module")
def loaded():
    simulation = MujocoSimulation(str(DINGO_BLUEPRINT))
    for _ in range(30):
        simulation.step()
    return simulation, simulation.data.qpos.copy()


@pytest.fixture
def dingos(loaded):
    """The simulation with all robots standing still at their start."""
    simulation, start = loaded
    simulation.data.qpos[:] = start
    simulation.data.qvel[:] = 0
    simulation.data.ctrl[:] = 0
    simulation.update_poses()
    return simulation


def drive(simulation, robot, speed, turn_rate, seconds, acceleration=1.0):
    """Drive with wheel speeds that change gradually."""
    wanted = np.array([speed - turn_rate * WHEEL_BASE / 2, speed + turn_rate * WHEEL_BASE / 2])
    current = robot.get_joint_velocities() * WHEEL_RADIUS
    for _ in range(round(seconds / simulation.dt)):
        limit = acceleration * simulation.dt
        current += np.clip(wanted - current, -limit, limit)
        robot.set_joint_targets(velocities=current / WHEEL_RADIUS)
        simulation.step()


def yaw(robot):
    w, x, y, z = robot.get_world_pose()[1]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def test_robots_stand_still_at_their_start(dingos):
    for name, y in (("dingo1", 0), ("dingo2", 3), ("dingo3", -3)):
        robot = dingos.robots[name]
        assert robot.get_world_pose()[0][:2] == pytest.approx([2, y], abs=0.01)
        assert np.linalg.norm(robot.get_linear_velocity()) < 0.01


def test_step_uses_the_time_step_of_the_blueprint(dingos):
    before = dingos.time
    dingos.step()
    assert dingos.time - before == pytest.approx(0.0166)
    assert dingos.model.opt.timestep <= 0.002


def test_drives_straight_without_tipping(dingos):
    robot = dingos.robots["dingo1"]
    drive(dingos, robot, 0.5, 0.0, 3.0)
    position, orientation = robot.get_world_pose()
    assert position[0] - 2 == pytest.approx(3.0 * 0.5 - 0.125, abs=0.05)  # 0.5 s to speed up
    assert abs(position[1]) < 0.02
    assert abs(orientation[1]) + abs(orientation[2]) < 0.02
    assert dingos.robots["dingo2"].get_world_pose()[0][:2] == pytest.approx([2, 3], abs=0.01)


def test_turns_on_the_spot(dingos):
    robot = dingos.robots["dingo1"]
    drive(dingos, robot, 0.0, 1.0, 2.0)
    assert yaw(robot) == pytest.approx(2.0, abs=0.2)
    drive(dingos, robot, 0.0, 0.0, 0.5)


def test_wall_stops_the_robot(dingos):
    robot = dingos.robots["dingo1"]
    robot.set_world_pose([8.5, 0, robot.get_world_pose()[0][2]])
    drive(dingos, robot, 0.5, 0.0, 3.0)
    # The front of the robot is 0.29 m ahead of its centre
    assert robot.get_world_pose()[0][0] == pytest.approx(SKIRTING_X - 0.29, abs=0.03)


def test_lidar_measures_walls_and_other_robots(dingos):
    lidar = RayLidar(dingos.model, dingos.data, "/World/dingo1/base_link", [0.04, 0, 0.2], num_beams=360)
    ranges = lidar.scan()[0]
    ahead, left = 180, 270
    assert lidar.angles[ahead] == pytest.approx(0) and lidar.angles[left] == pytest.approx(math.pi / 2)
    assert ranges[ahead] == pytest.approx(WALL_X - 2.04, abs=0.02)
    assert ranges[left] == pytest.approx(2.95, abs=0.06)  # the lidar on top of dingo2
    assert ranges.min() > 0.5  # it does not see its own robot


def test_lidar_turns_with_the_robot_and_respects_its_range(dingos):
    robot = dingos.robots["dingo1"]
    robot.set_world_pose(orientation=[math.sqrt(0.5), 0, 0, math.sqrt(0.5)])
    dingos.update_poses()
    lidar = RayLidar(dingos.model, dingos.data, "/World/dingo1/base_link", [0, 0, 0.2], num_beams=360, max_range=5.0)
    ranges = lidar.scan()[0]
    assert ranges[180] == pytest.approx(2.95, abs=0.06)
    assert np.isinf(ranges[90])  # the wall is too far away


def test_scan_noise_depends_on_the_seed(dingos):
    def scan(seed):
        return RayLidar(
            dingos.model, dingos.data, "/World/dingo1/base_link", [0, 0, 0.2], range_std=0.01, seed=seed
        ).scan()

    assert np.array_equal(scan(1), scan(1))
    assert not np.array_equal(scan(1), scan(2))


# Plugins. Their files need ROS 2 or Isaac Sim, so only their source code is read here.


def plugin_parameters(path):
    parameters = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, ast.FunctionDef) and method.name == "on_plugin_load":
                    parameters[node.name] = {a.arg for a in method.args.args if a.arg != "self"}
    return parameters


def test_replaced_plugins_accept_the_same_parameters():
    replacements = plugin_parameters(REPO_ROOT / "src" / "isaacimi" / "mujoco_sim" / "plugins.py")
    originals = {}
    for path in (REPO_ROOT / "examples" / "plugins").glob("*.py"):
        originals.update(plugin_parameters(path))
    assert len(replacements) == 6
    for name, parameters in replacements.items():
        assert originals[name] <= parameters, name
