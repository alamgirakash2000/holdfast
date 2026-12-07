"""Build the HoldFast robot (tracked base, UR30 arm, foam vacuum plate gripper) into a MuJoCo MjSpec.

The arm is built from the published UR DH table. Each MuJoCo body frame is the
DH frame of its link, so the published center of mass (CoM) and inertia values
are used as they are. Link shapes are cylinders and capsules sized after the
real housings.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from holdfast.robot.payload import gripper_spec
from holdfast.robot.specs import ARMS, BAGGAGE_GRIPPER, ArmSpec, BaseSpec, GripperSpec

# Foam contact grid of the baggage gripper (cells along tool x, along tool y).
# MuJoCo gives a box on a box at most a few contact points, and when the plate
# tips by about one degree they drop to one point at an edge. When the plate
# covers only a narrow strip of a bag face, the bag then peels off. A real foam
# pad keeps its contact over the whole overlap area, so the foam is split into
# a grid of cells. Every cell is a collision box with the foam settings, and
# each cell on the bag face keeps its own contact points. The suction actuator
# acts on the suction body, and MuJoCo spreads its force evenly over all
# contacts of that body, so the total pull stays the rated pull of the gripper
# (GripperSpec.suction_force) and is only spread over the cells that touch.
# The plate gripper keeps a single foam box.
# A finer 5 x 4 grid makes a bag cycle about 40 percent slower. With 4 x 2
# cells (0.10 x 0.14 m each) the grips on narrow strips hold, and a bag cycle
# costs about 14 percent more CPU time than with a single box.
FOAM_CELLS = (4, 2)
FOAM_TIMECONST = 0.005  # solref time constant of the single foam box [s]

# Collision bits. Robot geoms use contype 2 and conaffinity 1, so they hit the
# world and the bags (contype 1 and conaffinity 1 by default) but not each
# other. The chassis box also has conaffinity bit 2, so the arm cannot pass
# through the deck.
ROBOT_CONTYPE = 2
ROBOT_CONAFFINITY = 1
CHASSIS_CONAFFINITY = 3

# MuJoCo geom groups: visual-only geoms, and collision geoms that are not drawn.
VISUAL_GROUP = 1
COLLISION_ONLY_GROUP = 3

# Colors of a UR e-Series style arm and a dark crawler base.
COLORS = {
    "link": (0.80, 0.81, 0.82, 1.0),
    "cover": (0.16, 0.17, 0.19, 1.0),
    "flange": (0.55, 0.56, 0.58, 1.0),
    "chassis": (0.13, 0.14, 0.15, 1.0),
    "deck": (0.20, 0.21, 0.22, 1.0),
    "track": (0.05, 0.05, 0.05, 1.0),
    "wheel": (0.30, 0.31, 0.32, 1.0),
    "accent": (0.95, 0.65, 0.10, 1.0),
    "estop": (0.80, 0.08, 0.06, 1.0),
    "plate": (0.62, 0.64, 0.67, 1.0),
    "foam": (0.10, 0.10, 0.11, 1.0),
    "block": (0.16, 0.30, 0.55, 1.0),
    "sensor": (0.08, 0.08, 0.09, 1.0),
}


def _quat_rx(a: float) -> list:
    """Quaternion (w, x, y, z) of a rotation by a [rad] about x."""
    return [math.cos(a / 2), math.sin(a / 2), 0.0, 0.0]


def _quat_rz(a: float) -> list:
    """Quaternion (w, x, y, z) of a rotation by a [rad] about z."""
    return [math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]


def _sym_inertia_ok(full) -> bool:
    """True if the inertia (ixx, iyy, izz, ixy, ixz, iyz) is positive definite."""
    ixx, iyy, izz, ixy, ixz, iyz = full
    m = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
    return bool(np.all(np.linalg.eigvalsh(m) > 0))


class _Builder:
    """Adds the named geoms and materials of one robot to an MjSpec.

    It records the names of the collision geoms and the visual geoms it adds.
    """

    def __init__(self, spec: mujoco.MjSpec, prefix: str):
        """Create the materials of the robot in spec. Every name gets the prefix f"{prefix}/"."""
        self.spec = spec
        self.prefix = prefix
        self.collision_geoms: list[str] = []
        self.visual_geoms: list[str] = []
        self._count = 0
        self._make_materials()

    def n(self, name: str) -> str:
        """Full element name, f"{prefix}/{name}"."""
        return f"{self.prefix}/{name}"

    def _make_materials(self):
        s = self.spec
        # Rubber tread texture for the tracks.
        tex = s.add_texture(name=self.n("tread_tex"))
        tex.type = mujoco.mjtTexture.mjTEXTURE_2D
        tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
        tex.rgb1 = [0.07, 0.07, 0.07]
        tex.rgb2 = [0.025, 0.025, 0.025]
        tex.width = 64
        tex.height = 64
        # Diamond plate look for the deck.
        dtex = s.add_texture(name=self.n("deck_tex"))
        dtex.type = mujoco.mjtTexture.mjTEXTURE_2D
        dtex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
        dtex.rgb1 = [0.22, 0.23, 0.24]
        dtex.rgb2 = [0.17, 0.18, 0.19]
        dtex.width = 32
        dtex.height = 32
        specs = {
            "link": dict(specular=0.35, shininess=0.45),
            "cover": dict(specular=0.25, shininess=0.3),
            "flange": dict(specular=0.6, shininess=0.7),
            "chassis": dict(specular=0.2, shininess=0.2),
            "deck": dict(specular=0.3, shininess=0.3),
            "track": dict(specular=0.05, shininess=0.05),
            "wheel": dict(specular=0.4, shininess=0.4),
            "accent": dict(specular=0.3, shininess=0.3, emission=0.3),
            "estop": dict(specular=0.4, shininess=0.5),
            "plate": dict(specular=0.5, shininess=0.6),
            "foam": dict(specular=0.02, shininess=0.02),
            "block": dict(specular=0.4, shininess=0.4),
            "sensor": dict(specular=0.6, shininess=0.8),
        }
        for key, extra in specs.items():
            mat = s.add_material(name=self.n(f"mat_{key}"))
            mat.rgba = list(COLORS[key])
            for k, v in extra.items():
                setattr(mat, k, v)
            if key == "track":
                mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = self.n("tread_tex")
                mat.texrepeat = [24, 2]
                mat.rgba = [1, 1, 1, 1]
            if key == "deck":
                mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = self.n("deck_tex")
                mat.texrepeat = [30, 20]
                mat.texuniform = False
                mat.rgba = [1, 1, 1, 1]

    def mat(self, key: str) -> str:
        """Name of the material of a color key of COLORS."""
        return self.n(f"mat_{key}")

    def _name(self, name: str | None, kind: str) -> str:
        self._count += 1
        return self.n(name) if name else self.n(f"{kind}{self._count}")

    def geom(self, parent, gtype, *, name=None, collide=True, color="link", chassis=False, **kw):
        """Add one massless geom to parent and return it.

        collide=False makes it a visual-only geom. chassis=True also lets the
        arm collide with it. The masses of the robot come from the explicit
        body inertials, not from the geoms.
        """
        gname = self._name(name, "g")
        g = parent.add_geom(name=gname, type=gtype, material=self.mat(color), **kw)
        if collide:
            g.contype = ROBOT_CONTYPE
            g.conaffinity = CHASSIS_CONAFFINITY if chassis else ROBOT_CONAFFINITY
            g.group = 0
            g.condim = 3
            self.collision_geoms.append(gname)
        else:
            g.contype = 0
            g.conaffinity = 0
            g.group = VISUAL_GROUP
            self.visual_geoms.append(gname)
        g.mass = 0.0
        g.density = 0.0
        return g

    def cyl(self, parent, p0, p1, r, **kw):
        """Add a cylinder of radius r from point p0 to point p1 [m]."""
        return self.geom(parent, mujoco.mjtGeom.mjGEOM_CYLINDER, fromto=list(p0) + list(p1), size=[r, 0, 0], **kw)

    def cap(self, parent, p0, p1, r, **kw):
        """Add a capsule of radius r from point p0 to point p1 [m]."""
        return self.geom(parent, mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=list(p0) + list(p1), size=[r, 0, 0], **kw)

    def box(self, parent, pos, half, **kw):
        """Add a box at pos with half sizes half [m]."""
        return self.geom(parent, mujoco.mjtGeom.mjGEOM_BOX, pos=list(pos), size=list(half), **kw)


def _set_inertial(body, mass, com, full):
    """Set an explicit inertial: mass [kg], CoM [m] and full inertia (ixx, iyy, izz, ixy, ixz, iyz) [kg m^2]."""
    body.explicitinertial = True
    body.mass = float(mass)
    body.ipos = list(com)
    ixx, iyy, izz, ixy, ixz, iyz = full
    body.fullinertia = [ixx, iyy, izz, ixy, ixz, iyz]


def _add_base(b: _Builder, base_pose, base: BaseSpec):
    """Add the tracked base: one body with planar x and y slides and a yaw hinge.

    base_pose is the start pose (x, y, yaw) [m, m, rad]. Returns the base
    body, the chassis frame and the three base joints.
    """
    x0, y0, yaw0 = base_pose
    body = b.spec.worldbody.add_body(name=b.n("base"), pos=[x0, y0, 0.0])
    jx = body.add_joint(name=b.n("base_x"), type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0])
    jy = body.add_joint(name=b.n("base_y"), type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0])
    jyaw = body.add_joint(name=b.n("base_yaw"), type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1])
    for j in (jx, jy, jyaw):
        j.armature = 0.0
        j.damping = [0.0, 0.0, 0.0]
        j.limited = mujoco.mjtLimited.mjLIMITED_FALSE

    L, W, H = base.length, base.width, base.height
    m = base.mass
    body.explicitinertial = True
    body.mass = m
    body.ipos = [0.0, 0.0, base.com_height]
    body.iquat = _quat_rz(yaw0)
    body.inertia = [m * (W**2 + H**2) / 12, m * (L**2 + H**2) / 12, m * (L**2 + W**2) / 12]

    # Everything on the chassis goes into a frame turned by the start yaw, so
    # the slides stay along world x and y.
    f = body.add_frame(name=b.n("chassis_frame"), quat=_quat_rz(yaw0))

    gz = base.ground_gap
    col = b.box(
        f, (0, 0, (gz + H) / 2), (L / 2, W / 2, (H - gz) / 2), name="chassis_col", chassis=True, color="chassis"
    )
    # The collision box is not drawn (group 3).
    col.group = COLLISION_ONLY_GROUP

    tw = base.track_width
    hull_w = W - 2 * tw - 0.02
    b.box(f, (0, 0, 0.165), (L / 2 - 0.02, hull_w / 2, 0.115), collide=False, color="chassis", name="hull")
    b.box(f, (0, 0, H - 0.01), (L / 2, W / 2, 0.01), collide=False, color="deck", name="deck")
    # Front and rear bumpers with an amber strip.
    for sx in (1, -1):
        b.box(f, (sx * (L / 2 - 0.01), 0, 0.17), (0.012, hull_w / 2, 0.08), collide=False, color="cover")
        b.box(f, (sx * (L / 2 + 0.001), 0, 0.255), (0.004, hull_w / 2 - 0.02, 0.012), collide=False, color="accent")
    # Tracks: a belt with a sprocket and an idler, and road wheel hubs.
    tr = 0.105
    tx = L / 2 - tr - 0.005
    for sy in (1, -1):
        yc = sy * (W / 2 - tw / 2)
        b.box(f, (0, yc, tr), (tx, tw / 2, tr), collide=False, color="track")
        for sx in (1, -1):
            b.cyl(f, (sx * tx, yc - tw / 2, tr), (sx * tx, yc + tw / 2, tr), tr, collide=False, color="track")
            yo = yc + sy * (tw / 2 + 0.004)
            b.cyl(f, (sx * tx, yc + sy * tw / 2, tr), (sx * tx, yo, tr), 0.07, collide=False, color="wheel")
        for xw in (-0.18, 0.0, 0.18):
            yo = yc + sy * (tw / 2 + 0.003)
            b.cyl(f, (xw, yc + sy * tw / 2, 0.075), (xw, yo, 0.075), 0.05, collide=False, color="wheel")
        # Fender over the track.
        b.box(f, (0, yc, H - 0.035), (L / 2, tw / 2 + 0.005, 0.015), collide=False, color="chassis")
    # Safety laser scanners at two corners, a status light and an e-stop.
    for sx, sy in ((1, 1), (-1, -1)):
        px, py = sx * (L / 2 - 0.06), sy * (W / 2 - 0.06)
        b.cyl(f, (px, py, H), (px, py, H + 0.06), 0.04, collide=False, color="sensor")
        b.cyl(f, (px, py, H + 0.06), (px, py, H + 0.075), 0.042, collide=False, color="accent")
    b.cyl(
        f, (-L / 2 + 0.08, W / 2 - 0.08, H), (-L / 2 + 0.08, W / 2 - 0.08, H + 0.03), 0.03, collide=False, color="estop"
    )
    b.box(f, (-L / 2 + 0.2, 0, H + 0.04), (0.1, 0.15, 0.04), collide=False, color="cover", name="electronics")

    # Site at floor level under the base center. The force and torque sensors
    # on it give the floor reaction, which RobotController.tip_margin uses for
    # a tip-over margin.
    f.add_site(name=b.n("base_site"), pos=[0, 0, 0], size=[0.02, 0.02, 0.02])
    cam = f.add_camera(name=b.n("front_cam"), pos=[L / 2 - 0.05, 0, H + 0.12])
    cam.quat = _cam_quat(forward=(1, 0, -0.25), up=(0, 0, 1))
    cam.fovy = 80
    return body, f, (jx, jy, jyaw)


def _cam_quat(forward, up):
    """Camera quaternion for a view direction and an up vector.

    MuJoCo cameras look along their -z axis with y up.
    """
    fwd = np.asarray(forward, float)
    fwd /= np.linalg.norm(fwd)
    upv = np.asarray(up, float)
    z = -fwd
    x = np.cross(upv, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    mat = np.stack([x, y, z], axis=1).reshape(-1)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, mat)
    return list(q)


def _add_arm(b: _Builder, mount_parent, mount_pos, arm: ArmSpec):
    """Add the arm base and the six links of the arm under mount_parent at mount_pos.

    Body k has the DH frame of link k. Returns the six link bodies and the six joints.
    """
    s = b.spec
    # Frame 0: z up, turned 180 deg so that a pan angle of zero points the
    # stretched arm toward the front of the base.
    base_body = mount_parent.add_body(name=b.n("arm_base"), pos=list(mount_pos), quat=_quat_rz(math.pi))
    _set_inertial(base_body, arm.fixed_base_mass, (0, 0, 0.02), (0.012, 0.012, 0.02, 0, 0, 0))
    b.cyl(base_body, (0, 0, 0), (0, 0, 0.015), arm.footprint_diameter / 2, color="cover", name="arm_mount")
    b.cyl(base_body, (0, 0, 0.015), (0, 0, 0.032), 0.105, color="link")

    a, d, al = arm.a, arm.d, arm.alpha
    L2, L3 = abs(a[1]), abs(a[2])
    d4, d5, d6 = d[3], d[4], d[5]

    bodies = []
    joints = []
    parent = base_body
    for k in range(6):
        body = parent.add_body(name=b.n(f"link{k + 1}"), pos=[a[k], 0.0, d[k]], quat=_quat_rx(al[k]))
        sa, ca = math.sin(al[k]), math.cos(al[k])
        jn = arm.joint_names[k]
        j = body.add_joint(
            name=b.n(jn), type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0.0, sa, ca], pos=[-a[k], -d[k] * sa, -d[k] * ca]
        )
        # MjSpec converts the joint range from degrees when the spec uses
        # degrees (no other angle here is converted), so the range follows the
        # angle unit of the parent spec.
        unit = 180.0 / math.pi if s.compiler.degree else 1.0
        j.range = [v * unit for v in arm.joint_range[k]]
        j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        j.armature = arm.armature[k]
        j.damping = [arm.damping[k], 0.0, 0.0]
        assert _sym_inertia_ok(arm.link_inertia[k]), f"bad inertia on link {k}"
        _set_inertial(body, arm.link_mass[k], arm.link_com[k], arm.link_inertia[k])
        bodies.append(body)
        joints.append(j)
        parent = body
    l1, l2, l3, l4, l5, l6 = bodies

    # Link 1 (shoulder). y1 is up, z1 is the shoulder axis.
    b.cyl(l1, (0, -d[0] + 0.032, 0), (0, -0.03, 0), 0.105, color="link", name="pan_housing")
    b.cyl(l1, (0, -d[0] + 0.030, 0), (0, -d[0] + 0.048, 0), 0.108, collide=False, color="cover")
    b.cyl(l1, (0, 0, -0.10), (0, 0, 0.13), 0.105, color="link", name="shoulder_housing")
    b.cyl(l1, (0, 0, -0.112), (0, 0, -0.099), 0.095, collide=False, color="cover")

    # Link 2 (upper arm). Frame at the elbow axis, the shoulder is at x = L2.
    zu = arm.link_com[1][2]
    b.cyl(l2, (L2, 0, 0.13), (L2, 0, 0.152), 0.107, collide=False, color="cover")
    b.cyl(l2, (L2, 0, 0.15), (L2, 0, 0.275), 0.105, color="link", name="upper_shoulder_end")
    b.cyl(l2, (L2, 0, 0.274), (L2, 0, 0.288), 0.095, collide=False, color="cover")
    b.cap(l2, (L2 - 0.09, 0, zu), (0.08, 0, zu), 0.072, color="link", name="upper_tube")
    b.cyl(l2, (0, 0, 0.012), (0, 0, 0.275), 0.088, color="link", name="elbow_housing")
    b.cyl(l2, (0, 0, 0.274), (0, 0, 0.288), 0.078, collide=False, color="cover")

    # Link 3 (forearm). Frame at the wrist 1 axis, the elbow is at x = L3.
    zf = arm.link_com[2][2]
    b.cyl(l3, (L3, 0, -0.004), (L3, 0, 0.014), 0.09, collide=False, color="cover")
    b.cap(l3, (L3 - 0.07, 0, zf), (0.06, 0, zf), 0.058, color="link", name="forearm_tube")
    b.cyl(l3, (0, 0, 0.012), (0, 0, d4 - 0.064), 0.064, color="link", name="wrist1_housing")
    b.cyl(l3, (0, 0, 0.0), (0, 0, 0.013), 0.058, collide=False, color="cover")

    # Link 4 (wrist 1). y4 is the wrist 1 axis, z4 the wrist 2 axis.
    b.cyl(l4, (0, -0.074, 0), (0, -0.060, 0), 0.066, collide=False, color="cover")
    b.cyl(l4, (0, 0, -0.064), (0, 0, d5 - 0.064), 0.064, color="link", name="wrist2_housing")
    b.cyl(l4, (0, 0, -0.076), (0, 0, -0.063), 0.057, collide=False, color="cover")

    # Link 5 (wrist 2). -y5 is the wrist 2 axis, z5 the wrist 3 axis.
    b.cyl(l5, (0, 0.074, 0), (0, 0.060, 0), 0.066, collide=False, color="cover")
    b.cyl(l5, (0, 0, -0.064), (0, 0, d6 - 0.042), 0.064, color="link", name="wrist3_housing")
    b.cyl(l5, (0, 0, -0.076), (0, 0, -0.063), 0.057, collide=False, color="cover")

    # Link 6 (tool flange). Frame on the flange face, z6 out of the tool.
    b.cyl(l6, (0, 0, -0.043), (0, 0, -0.026), 0.066, collide=False, color="cover")
    b.cyl(l6, (0, 0, -0.027), (0, 0, 0.0), 0.05, color="flange", name="flange")
    return bodies, joints


def _foam_geom(g, grip: GripperSpec):
    """Apply the foam friction and contact settings of grip to one foam geom and return it."""
    g.friction = [grip.foam_friction, 0.02, 0.002]
    # Priority 3 is above both bag classes (rigid 1, soft 2), so the foam
    # friction and contact settings decide every foam contact.
    g.priority = 3
    # In MuJoCo 4 the gap is an extra detection band outside the geom: contacts
    # in it take no solver force, but the adhesion actuator still pulls on them.
    g.margin = 0.0
    g.gap = grip.reach_gap
    # Stiff contact for the pad. With the default contact softness the bag
    # creeps along the pad under shear (9 mm in 5 s for 23 kg hanging from a
    # side face). With these values the creep is 0.3 mm in 5 s.
    g.solref = [FOAM_TIMECONST, 1.0]
    g.solimp = [0.99, 0.999, 0.001, 0.5, 2.0]
    return g


def _add_gripper(b: _Builder, flange_body, grip: GripperSpec):
    """Add the foam vacuum plate gripper on an ISO flange adapter to flange_body.

    The plate size, part lengths and masses come from grip (plate or baggage
    gripper). Returns the gripper body and the suction pad body.
    """
    body = flange_body.add_body(name=b.n("gripper"), pos=[0, 0, 0])
    px, py = grip.plate_size
    za = grip.adapter_length
    zb = za + grip.block_length
    zp = zb + grip.plate_thickness
    m_body = grip.mass_adapter + grip.mass_block + grip.mass_plate
    # Inertial of adapter, block and plate together, as a block at their CoM.
    zc = (grip.mass_adapter * za / 2 + grip.mass_block * (za + zb) / 2 + grip.mass_plate * (zb + zp) / 2) / m_body
    _set_inertial(
        body,
        m_body,
        (0, 0, zc),
        (m_body * (py**2 + 0.05**2) / 12, m_body * (px**2 + 0.05**2) / 12, m_body * (px**2 + py**2) / 12, 0, 0, 0),
    )
    b.cyl(body, (0, 0, 0), (0, 0, za), 0.045, color="flange", name="adapter")
    b.box(body, (0, 0, (za + zb) / 2), (0.075, 0.06, (zb - za) / 2), color="block", name="vacuum_block")
    b.box(body, (0, 0, (zb + zp) / 2), (px / 2, py / 2, (zp - zb) / 2), color="plate", name="plate")
    # Vacuum hose stub and four plate bolts, visual only.
    b.cyl(body, (0.075, 0, (za + zb) / 2), (0.11, 0, (za + zb) / 2 + 0.03), 0.012, collide=False, color="cover")
    for sx in (1, -1):
        for sy in (1, -1):
            b.cyl(
                body,
                (sx * (px / 2 - 0.02), sy * (py / 2 - 0.02), zb - 0.003),
                (sx * (px / 2 - 0.02), sy * (py / 2 - 0.02), zb),
                0.008,
                collide=False,
                color="flange",
            )
    body.add_site(name=b.n("ft_site"), pos=[0, 0, 0], size=[0.01, 0.01, 0.01])
    cam = body.add_camera(name=b.n("wrist_cam"), pos=[0.0, py / 2 + 0.02, za])
    cam.quat = _cam_quat(forward=(0, -0.15, 1), up=(1, 0, 0))
    cam.fovy = 75

    # The suction pad is its own body so that the adhesion actuator only acts
    # on contacts of the foam face.
    pad = body.add_body(name=b.n("suction"), pos=[0, 0, zp])
    _set_inertial(
        pad,
        grip.mass_foam,
        (0, 0, grip.foam_thickness / 2),
        (
            grip.mass_foam * (py**2 + grip.foam_thickness**2) / 12,
            grip.mass_foam * (px**2 + grip.foam_thickness**2) / 12,
            grip.mass_foam * (px**2 + py**2) / 12,
            0,
            0,
            0,
        ),
    )
    tf = grip.foam_thickness
    cells = FOAM_CELLS if grip == BAGGAGE_GRIPPER else (1, 1)
    if cells == (1, 1):
        _foam_geom(b.box(pad, (0, 0, tf / 2), (px / 2, py / 2, tf / 2), color="foam", name="suction_pad"), grip)
    else:
        # The full foam box stays as a visual geom (and for the ceiling and
        # planning checks, which read every robot geom). The cells collide.
        full = b.box(pad, (0, 0, tf / 2), (px / 2, py / 2, tf / 2), collide=False, color="foam", name="suction_pad")
        _foam_geom(full, grip)
        nx, ny = cells
        hx, hy = px / (2 * nx), py / (2 * ny)
        for i in range(nx):
            for j in range(ny):
                cx = -px / 2 + (2 * i + 1) * hx
                cy = -py / 2 + (2 * j + 1) * hy
                c = b.box(pad, (cx, cy, tf / 2), (hx, hy, tf / 2), color="foam", name=f"suction_cell_{i}_{j}")
                c.group = COLLISION_ONLY_GROUP
                _foam_geom(c, grip)
                # Each cell gets as many contact points as a single foam box,
                # so each cell is made softer by the square root of the cell
                # count. In full contact the whole pad then has the stiffness
                # of the single box. With the single box value on every cell,
                # the bag chatters on the floor during the push and the guarded
                # push stops at once.
                c.solref = [FOAM_TIMECONST * math.sqrt(nx * ny), 1.0]
    # TCP: center of the foam face, z out of the face.
    pad.add_site(name=b.n("tcp"), pos=[0, 0, grip.foam_thickness], size=[0.01, 0.01, 0.01], rgba=[1.0, 0.2, 0.2, 0.0])
    t = pad.add_site(
        name=b.n("suction_zone"),
        pos=[0, 0, grip.foam_thickness],
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[px / 2 + 0.005, py / 2 + 0.005, 0.012],
        rgba=[0, 1, 0, 0.0],
    )
    t.group = 4
    return body, pad


def add_robot(
    spec: mujoco.MjSpec,
    prefix: str = "robot",
    base_pose=(0.0, 0.0, 0.0),
    arm: str = "ur30",
    base: BaseSpec | None = None,
    gripper: GripperSpec | None = None,
) -> dict:
    """Add the robot to `spec` and return the names a controller needs.

    base_pose is (x, y, yaw) of the base center on the floor in the hold frame
    [m, m, rad]. At qpos = 0 the base sits at base_pose. arm is a key of
    ARMS ("ur30" or "ur20"). base defaults to BaseSpec(), and gripper to the
    active gripper (payload.set_gripper). All names start with f"{prefix}/".

    Returns a dict with the names of the bodies, joints, actuators, sites,
    sensors, cameras and geoms of the robot, and the joint torque limits
    [N m], joint speed limits [rad/s], rated payload [kg], full suction force
    [N] and gripper mass [kg].
    """
    arm_spec = ARMS[arm]
    base = base or BaseSpec()
    grip = gripper or gripper_spec()
    b = _Builder(spec, prefix)

    base_body, frame, base_joints = _add_base(b, base_pose, base)
    links, arm_joints = _add_arm(b, frame, (base.arm_mount_x, 0.0, base.height), arm_spec)
    grip_body, pad = _add_gripper(b, links[-1], grip)

    # Arm actuators: position servos with damping. The controller adds the
    # gravity and payload feed-forward by shifting the setpoint, so the
    # actuator force is the whole motor torque and its force range clips it at
    # the published joint torque. MuJoCo gravity compensation with a joint
    # force range is not used here: that range also clips the adhesion force,
    # which MuJoCo counts as an actuator force on the arm joints, so the arm
    # would break loose when the suction turns on.
    kp = (15000.0, 15000.0, 8000.0, 2500.0, 2500.0, 1500.0)
    kv = (1500.0, 1500.0, 800.0, 150.0, 150.0, 80.0)
    arm_act = []
    for k, jn in enumerate(arm_spec.joint_names):
        act = spec.add_actuator(name=b.n(f"act_{jn}"), target=b.n(jn), trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=kp[k], kv=kv[k])
        act.ctrlrange = list(arm_spec.joint_range[k])
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        tl = arm_spec.torque_limit[k]
        act.forcerange = [-tl, tl]
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        arm_act.append(act.name)

    # Base actuators: integrated velocity servos. ctrl is a velocity, the
    # activation is the position setpoint, so the base holds still at ctrl 0.
    base_act = []
    total_mass = base.mass + arm_spec.weight + grip.mass
    for jn, vmax, fmax, kpb, inertia in (
        ("base_x", base.max_speed, base.traction_force, 2.0e5, total_mass),
        ("base_y", base.max_speed, base.traction_force, 2.0e5, total_mass),
        ("base_yaw", base.max_yaw_rate, base.yaw_torque, 4.0e4, 45.0),
    ):
        act = spec.add_actuator(name=b.n(f"act_{jn}"), target=b.n(jn), trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_intvelocity(kp=kpb, kv=2.0 * 1.0 * math.sqrt(kpb * inertia))
        act.ctrlrange = [-vmax, vmax]
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcerange = [-fmax, fmax]
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.actrange = [-1.0e3, 1.0e3]
        act.actlimited = mujoco.mjtLimited.mjLIMITED_TRUE
        base_act.append(act.name)

    suction = spec.add_actuator(name=b.n("act_suction"), target=b.n("suction"), trntype=mujoco.mjtTrn.mjTRN_BODY)
    suction.set_to_adhesion(gain=grip.suction_force)
    suction.ctrlrange = [0.0, 1.0]
    suction.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE

    # Sensors.
    sensors = {}

    def sensor(name, stype, objtype, objname, **kw):
        """Add one sensor named f"{prefix}/{name}" and record its name in sensors."""
        se = spec.add_sensor(name=b.n(name), type=stype, objtype=objtype, objname=objname)
        for k, v in kw.items():
            setattr(se, k, v)
        sensors[name] = se.name
        return se

    J = mujoco.mjtObj.mjOBJ_JOINT
    S = mujoco.mjtObj.mjOBJ_SITE
    for jn in arm_spec.joint_names:
        sensor(f"q_{jn}", mujoco.mjtSensor.mjSENS_JOINTPOS, J, b.n(jn))
    for jn in arm_spec.joint_names:
        sensor(f"qd_{jn}", mujoco.mjtSensor.mjSENS_JOINTVEL, J, b.n(jn))
    for jn, an in zip(arm_spec.joint_names, arm_act):
        sensor(f"tau_{jn}", mujoco.mjtSensor.mjSENS_ACTUATORFRC, mujoco.mjtObj.mjOBJ_ACTUATOR, an)
    for jn in ("base_x", "base_y", "base_yaw"):
        sensor(f"q_{jn}", mujoco.mjtSensor.mjSENS_JOINTPOS, J, b.n(jn))
        sensor(f"qd_{jn}", mujoco.mjtSensor.mjSENS_JOINTVEL, J, b.n(jn))
    sensor("wrist_force", mujoco.mjtSensor.mjSENS_FORCE, S, b.n("ft_site"))
    sensor("wrist_torque", mujoco.mjtSensor.mjSENS_TORQUE, S, b.n("ft_site"))
    sensor("suction_touch", mujoco.mjtSensor.mjSENS_TOUCH, S, b.n("suction_zone"))
    # Found flag plus the net contact force on the pad (data bits found and
    # force, reduce = netforce).
    sensor(
        "suction_contact", mujoco.mjtSensor.mjSENS_CONTACT, mujoco.mjtObj.mjOBJ_BODY, b.n("suction"), intprm=[3, 3, 1]
    )
    sensor("tcp_pos", mujoco.mjtSensor.mjSENS_FRAMEPOS, S, b.n("tcp"))
    sensor("tcp_quat", mujoco.mjtSensor.mjSENS_FRAMEQUAT, S, b.n("tcp"))
    sensor("base_pos", mujoco.mjtSensor.mjSENS_FRAMEPOS, S, b.n("base_site"))
    sensor("base_quat", mujoco.mjtSensor.mjSENS_FRAMEQUAT, S, b.n("base_site"))
    sensor("base_force", mujoco.mjtSensor.mjSENS_FORCE, S, b.n("base_site"))
    sensor("base_torque", mujoco.mjtSensor.mjSENS_TORQUE, S, b.n("base_site"))

    return {
        "prefix": prefix,
        "arm": arm_spec.name,
        "base_pose": tuple(float(v) for v in base_pose),
        "base_body": base_body.name,
        "link_bodies": [l.name for l in links],
        "gripper_body": grip_body.name,
        "suction_body": pad.name,
        "arm_joints": [j.name for j in arm_joints],
        "base_joints": [j.name for j in base_joints],
        "arm_actuators": arm_act,
        "base_actuators": base_act,
        "suction_actuator": suction.name,
        "ee_site": b.n("tcp"),
        "ft_site": b.n("ft_site"),
        "base_site": b.n("base_site"),
        "sensors": sensors,
        "cameras": [b.n("front_cam"), b.n("wrist_cam")],
        "collision_geoms": list(b.collision_geoms),
        "visual_geoms": list(b.visual_geoms),
        "torque_limits": list(arm_spec.torque_limit),
        "speed_limits": list(arm_spec.speed_limit),
        "payload_rated": arm_spec.payload,
        "suction_force": grip.suction_force,
        "gripper_mass": grip.mass,
    }
