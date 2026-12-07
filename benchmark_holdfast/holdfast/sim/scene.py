"""Scene assembly for HoldFast: one cargo hold, one robot, a feeder belt end
and a pool of bags.

Bags are created once and parked far below the hold, floating with gravity
compensation, so no contacts are computed for them. A task spawns a bag by
moving it onto the feeder pad and turning its gravity back on. This keeps the
model fixed for the whole episode, which MuJoCo needs.

The feeder pad is a mocap body that stands for the end of a telescopic belt.
It follows the robot as the hold fills up.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from holdfast.bags.build import add_bag, default_spec
from holdfast.bags.spec import BagSpec, sample_bags
from holdfast.hold import add_hold
from holdfast.hold.specs import HOLDS, HoldSpec
from holdfast.robot.build import add_robot
from holdfast.robot.specs import BaseSpec

PARK_Z = -20.0  # parking depth for unused bags (m)
PARK_STEP = 2.5  # spacing between parked bags (m)
PAD_SIZE = (0.45, 0.35, 0.10)  # half sizes of the feeder pad box (m)
PAD_TOP = 0.20  # height of the pad top above the cargo floor (m)


@dataclass
class Scene:
    """A built HoldFast scene: the MuJoCo model and data, the hold spec and
    its build metadata, the robot names, the bag specs with their body and
    free joint addresses, the mocap index of the feeder pad and a flag per
    bag that tells whether it is spawned."""

    model: mujoco.MjModel
    data: mujoco.MjData
    hold: HoldSpec
    meta: dict
    robot: dict
    bags: list
    bag_body: np.ndarray  # body id per bag
    bag_qadr: np.ndarray  # qpos address of each bag free joint
    bag_dadr: np.ndarray  # qvel address of each bag free joint
    pad_mocap: int
    spawned: np.ndarray = field(default=None)

    # -------------------------------------------------------------- #
    @property
    def ceiling(self) -> float:
        """Ceiling height of the hold above the cargo floor (m)."""
        return float(self.meta["dims"]["height"])

    def park_pos(self, k: int) -> np.ndarray:
        """Parking position of bag k far below the hold (m)."""
        return np.array([PARK_STEP * (k % 10), PARK_STEP * (k // 10), PARK_Z])

    def set_pad(self, x: float, y: float, yaw: float = 0.0):
        """Move the feeder belt end to (x, y) in m with yaw in rad. Its top stays at PAD_TOP."""
        self.data.mocap_pos[self.pad_mocap] = [x, y, PAD_TOP - PAD_SIZE[2]]
        self.data.mocap_quat[self.pad_mocap] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def pad_pose(self):
        """Center of the top face of the feeder pad (m), taking its top as PAD_TOP."""
        p = self.data.mocap_pos[self.pad_mocap].copy()
        p[2] = PAD_TOP
        return p

    def spawn(self, k: int, pos=None, quat=(1.0, 0.0, 0.0, 0.0)):
        """Put bag k on the feeder pad (or at pos, in m) with orientation quat and turn its gravity back on."""
        bag = self.bags[k]
        if pos is None:
            p = self.pad_pose()
            pos = (p[0], p[1], PAD_TOP + bag.dims[2] / 2 + 0.003)
        a, v = self.bag_qadr[k], self.bag_dadr[k]
        self.data.qpos[a : a + 3] = pos
        self.data.qpos[a + 3 : a + 7] = quat
        self.data.qvel[v : v + 6] = 0.0
        self.model.body_gravcomp[self.bag_body[k]] = 0.0
        self.spawned[k] = True
        mujoco.mj_forward(self.model, self.data)

    def park(self, k: int):
        """Send bag k back to its parking position and turn on its gravity compensation."""
        a, v = self.bag_qadr[k], self.bag_dadr[k]
        self.data.qpos[a : a + 3] = self.park_pos(k)
        self.data.qpos[a + 3 : a + 7] = (1, 0, 0, 0)
        self.data.qvel[v : v + 6] = 0.0
        self.model.body_gravcomp[self.bag_body[k]] = 1.0
        self.spawned[k] = False

    def bag_pose(self, k: int):
        """Position (m) and quaternion (w, x, y, z) of bag k."""
        b = self.bag_body[k]
        return self.data.xpos[b].copy(), self.data.xquat[b].copy()

    def bags_in_hold(self) -> np.ndarray:
        """Indices of spawned bags whose center lies inside the section (x >= 0)."""
        idx = np.flatnonzero(self.spawned)
        return np.array([k for k in idx if self.data.xpos[self.bag_body[k]][0] >= 0.0], dtype=int)

    def reset(self):
        """Reset the simulation state and park every bag."""
        mujoco.mj_resetData(self.model, self.data)
        for k in range(len(self.bags)):
            self.park(k)
        mujoco.mj_forward(self.model, self.data)


def default_robot_pose(hold: HoldSpec):
    """Base pose (x, y, yaw) just inside the section, on the centerline, facing +x.

    The pose does not depend on the hold.
    """
    return (BaseSpec().length / 2 + 0.05, 0.0, 0.0)


def build_scene(
    hold: str = "b737_aft",
    n_bags: int = 40,
    split: str = "train",
    seed: int = 0,
    bags: list[BagSpec] | None = None,
    robot_pose=None,
    arm: str = "ur30",
    nets: bool = False,
    visual_detail: bool = True,
    bag_visual: bool = True,
    spec_hook=None,
) -> Scene:
    """Build the scene for one hold and return it with every bag parked.

    hold: key of holdfast.hold.specs.HOLDS. bags: the bag specs, or None to
    sample n_bags of the given split with seed. robot_pose: base pose
    (x, y, yaw), default_robot_pose when None. arm: arm model name. nets adds
    the restraint nets of the hold, and visual_detail and bag_visual add the
    visual geometry. spec_hook(spec, meta), when given, runs just before
    compile so other modules can add parts (for example a restraint net).
    The feeder pad starts right behind the base.
    """
    hs = HOLDS[hold]
    spec = default_spec(f"holdfast_{hold}")
    meta = add_hold(spec, hs, nets=nets, visual_detail=visual_detail)
    spec.visual.map.shadowscale = 0.3

    rng = np.random.default_rng(seed)
    bag_specs = list(bags) if bags is not None else sample_bags(rng, n_bags, split)
    names = []
    for k, b in enumerate(bag_specs):
        pos = [PARK_STEP * (k % 10), PARK_STEP * (k // 10), PARK_Z]
        body = add_bag(spec, b, f"{k:03d}", pos=pos, visual=bag_visual)
        body.gravcomp = 1.0
        names.append(body.name)

    pad = spec.worldbody.add_body(name="feeder_pad", mocap=True, pos=[0.0, 0.0, PAD_TOP - PAD_SIZE[2]])
    pad_mat = spec.add_material(name="feeder_belt", rgba=[0.12, 0.12, 0.13, 1.0])
    pad_mat.specular = 0.2
    pad.add_geom(
        name="feeder_pad_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=list(PAD_SIZE),
        material="feeder_belt",
        friction=[0.6, 0.005, 0.0001],
    )

    if robot_pose is None:
        robot_pose = default_robot_pose(hs)
    rinfo = add_robot(spec, prefix="robot", base_pose=robot_pose, arm=arm)
    if spec_hook is not None:
        spec_hook(spec, meta)

    model = spec.compile()
    data = mujoco.MjData(model)
    body_ids = np.array([model.body(n).id for n in names], dtype=int)
    jids = [model.body_jntadr[b] for b in body_ids]
    scene = Scene(
        model=model,
        data=data,
        hold=hs,
        meta=meta,
        robot=rinfo,
        bags=bag_specs,
        bag_body=body_ids,
        bag_qadr=np.array([model.jnt_qposadr[j] for j in jids], dtype=int),
        bag_dadr=np.array([model.jnt_dofadr[j] for j in jids], dtype=int),
        pad_mocap=int(model.body_mocapid[model.body("feeder_pad").id]),
        spawned=np.zeros(len(bag_specs), dtype=bool),
    )
    scene.reset()
    bx = robot_pose[0] - BaseSpec().length / 2 - PAD_SIZE[0] - 0.05
    scene.set_pad(bx, 0.0)
    mujoco.mj_forward(model, data)
    return scene


def render(
    scene: Scene, camera: str = "hold_cam_door", width: int = 1280, height: int = 720, hide_ceiling: bool = False
) -> np.ndarray:
    """RGB image (height x width x 3) from a named camera, with collision
    geoms (group 3) hidden. hide_ceiling hides the ceiling for this image only."""
    from holdfast.hold.build import set_ceiling_visible

    if hide_ceiling:
        set_ceiling_visible(scene.model, scene.meta, False)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0
    with mujoco.Renderer(scene.model, height, width) as r:
        r.update_scene(scene.data, camera=camera, scene_option=opt)
        img = r.render()
    if hide_ceiling:
        set_ceiling_visible(scene.model, scene.meta, True)
    return img
