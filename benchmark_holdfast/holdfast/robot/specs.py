"""Published numbers for the UR arms, and estimated numbers for the base and the grippers.

The sources of the arm numbers are the URLs in ARM_SOURCES. The numbers of
the baggage gripper follow public Schmalz product data (see the comment
above BAGGAGE_GRIPPER). Numbers without a public source are estimated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

DEG = math.pi / 180.0

ARM_SOURCES = {
    "dh_and_mass": "https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/",
    "ur30_datasheet": "https://www.universal-robots.com/manuals/latest/en/datasheets/ur30/",
    "ur30_techsheet": "https://www.universal-robots.com/manuals/latest/en/techsheets/ur30/",
    "ur20_datasheet": "https://www.universal-robots.com/manuals/latest/en/datasheets/ur20/",
    "joint_torque_by_size": "https://universal-robots.com/articles/ur/robot-care-maintenance/max-joint-torques-ur20",
    "joint_limits_ros": "https://github.com/UniversalRobots/Universal_Robots_ROS2_Description/blob/rolling/config/ur30/joint_limits.yaml",
}


@dataclass(frozen=True)
class ArmSpec:
    """Kinematics, inertia and limits of one 6-joint UR arm.

    DH convention is the one UR uses (standard DH, theta offsets of zero),
    so joint angles in the model match the angles on the real robot.
    Link k in the lists below is the moving link after joint k + 1
    (UR calls the first one "Link 0").
    """

    name: str
    payload: float  # rated payload [kg]
    payload_max: float  # payload with boundary conditions from the manual [kg]
    reach: float  # [m]
    weight: float  # arm weight without cable [kg]
    footprint_diameter: float  # [m]
    d: tuple  # DH d [m]
    a: tuple  # DH a [m]
    alpha: tuple  # DH alpha [rad]
    link_mass: tuple  # [kg]
    link_com: tuple  # CoM in the DH frame of the link [m]
    link_inertia: tuple  # (ixx, iyy, izz, ixy, ixz, iyz) at the CoM [kg m^2]
    torque_limit: tuple  # max joint torque [N m]
    speed_limit: tuple  # max joint speed [rad/s]
    joint_range: tuple  # (lo, hi) [rad]
    joint_names: tuple = (
        "shoulder_pan",
        "shoulder_lift",
        "elbow",
        "wrist_1",
        "wrist_2",
        "wrist_3",
    )
    # Estimated drive values: reflected rotor inertia and viscous friction.
    armature: tuple = (0.8, 0.8, 0.4, 0.1, 0.1, 0.1)
    damping: tuple = (30.0, 30.0, 20.0, 5.0, 5.0, 5.0)

    @property
    def fixed_base_mass(self) -> float:
        """Mass [kg] of the fixed part below joint 1, so that the arm adds up to its published weight."""
        return self.weight - sum(self.link_mass)


# Joint sizes of the UR20 and UR30: base and shoulder size 5 (738 N m),
# elbow size 4 (433 N m), the three wrists size 2.5 (107 N m). The torque per
# size is on the UR page "Max. joint torques UR20/UR30" and the per-joint
# values are the ones in the official UR ROS 2 description (joint_limits.yaml).
_UR_BIG_TORQUE = (738.0, 738.0, 433.0, 107.0, 107.0, 107.0)
_UR_BIG_SPEED = tuple(v * DEG for v in (120.0, 120.0, 150.0, 210.0, 210.0, 210.0))
# The datasheets give +-360 deg on every joint. The elbow is limited to
# +-180 deg because the upper arm blocks it beyond that (same choice as the
# UR ROS 2 description).
_UR_BIG_RANGE = (
    (-2 * math.pi, 2 * math.pi),
    (-2 * math.pi, 2 * math.pi),
    (-math.pi, math.pi),
    (-2 * math.pi, 2 * math.pi),
    (-2 * math.pi, 2 * math.pi),
    (-2 * math.pi, 2 * math.pi),
)

UR30 = ArmSpec(
    name="ur30",
    payload=30.0,
    payload_max=35.0,
    reach=1.300,
    weight=63.5,
    footprint_diameter=0.245,
    d=(0.2363, 0.0, 0.0, 0.2010, 0.1593, 0.1543),
    a=(0.0, -0.6370, -0.5037, 0.0, 0.0, 0.0),
    alpha=(math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0),
    link_mass=(16.343, 28.542, 7.156, 3.054, 3.126, 0.926),
    link_com=(
        (-0.0001, -0.0600, 0.0069),
        (0.3894, 0.0, 0.2103),
        (0.2257, 0.0, 0.0629),
        (0.0, -0.0048, 0.0353),
        (0.0, 0.0046, 0.0341),
        (0.0, 0.0, -0.0293),
    ),
    # UR page values. The page does not name the frame. They are read as
    # taken at the CoM with the axes of the DH link frame (the UR ROS 2
    # description reads them the same way).
    link_inertia=(
        (0.0883, 0.0764, 0.0830, -0.0001, -0.0001, 0.0076),
        (0.1379, 2.5013, 2.4751, 0.0001, -0.0451, 0.0000),
        (0.0236, 0.3388, 0.3353, 0.0000, -0.0168, 0.0001),
        (0.0056, 0.0051, 0.0043, 0.0000, 0.0000, 0.0006),
        (0.0060, 0.0056, 0.0046, 0.0000, 0.0000, -0.0006),
        (0.0009, 0.0009, 0.0012, 0.0000, 0.0000, 0.0000),
    ),
    torque_limit=_UR_BIG_TORQUE,
    speed_limit=_UR_BIG_SPEED,
    joint_range=_UR_BIG_RANGE,
)

UR20 = ArmSpec(
    name="ur20",
    payload=20.0,
    payload_max=25.0,
    reach=1.750,
    weight=64.0,
    footprint_diameter=0.245,
    d=(0.2363, 0.0, 0.0, 0.2010, 0.1593, 0.1543),
    a=(0.0, -0.8620, -0.7287, 0.0, 0.0, 0.0),
    alpha=(math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0),
    link_mass=(16.343, 29.632, 7.879, 3.054, 3.126, 0.846),
    link_com=(
        (0.0, -0.0610, 0.0062),
        (0.5226, 0.0, 0.2098),
        (0.3234, 0.0, 0.0604),
        (0.0, -0.0026, 0.0393),
        (0.0, 0.0024, 0.0379),
        (0.0, -0.0003, -0.0318),
    ),
    link_inertia=(
        (0.0887, 0.0763, 0.0842, -0.0001, -0.0001, 0.0072),
        (0.1467, 4.6659, 4.6348, 0.0002, -0.0516, 0.0000),
        (0.0261, 0.7576, 0.7533, -0.0001, -0.0290, 0.0000),
        (0.0056, 0.0054, 0.0040, 0.0000, 0.0000, 0.0004),
        (0.0059, 0.0058, 0.0043, 0.0000, 0.0000, -0.0004),
        (0.0009, 0.0009, 0.0012, 0.0000, 0.0000, 0.0000),
    ),
    torque_limit=_UR_BIG_TORQUE,
    speed_limit=_UR_BIG_SPEED,
    joint_range=_UR_BIG_RANGE,
)

ARMS = {"ur30": UR30, "ur20": UR20}


@dataclass(frozen=True)
class BaseSpec:
    """Low tracked base. All numbers are estimated. Lengths in m, mass in kg."""

    length: float = 0.95
    width: float = 0.62
    height: float = 0.30  # top of the deck
    ground_gap: float = 0.02  # collision box starts this high, tracks are visual
    mass: float = 250.0  # estimated: steel frame, two track drives, batteries
    com_height: float = 0.13
    arm_mount_x: float = 0.0  # arm mount on the deck, in the base frame
    track_width: float = 0.12
    # Drive limits (estimated for a slow in-hold crawler).
    max_speed: float = 0.5  # [m/s]
    max_yaw_rate: float = 0.8  # [rad/s]
    traction_force: float = 3000.0  # [N], about mu 0.9 times the robot weight
    yaw_torque: float = 1500.0  # [N m]


@dataclass(frozen=True)
class GripperSpec:
    """Foam vacuum plate gripper. Lengths in m, masses in kg, force in N.

    The default values describe the small plate gripper, with estimated
    masses and force. BAGGAGE_GRIPPER below is the large baggage gripper.
    """

    plate_size: tuple = (0.25, 0.20)  # (along tool x, along tool y) [m]
    adapter_length: float = 0.04
    block_length: float = 0.04
    plate_thickness: float = 0.015
    foam_thickness: float = 0.025
    mass_adapter: float = 0.4
    mass_block: float = 1.0
    mass_plate: float = 1.4
    mass_foam: float = 0.2
    # 1500 N over 0.05 m^2 is a mean vacuum of 30 kPa, about half of what a
    # vacuum generator reaches on a sealed surface. Estimated.
    suction_force: float = 1500.0
    foam_friction: float = 1.0
    reach_gap: float = 0.005  # suction pulls from this far away [m]

    @property
    def length(self) -> float:
        """Distance [m] from the flange face to the foam face (the TCP)."""
        return self.adapter_length + self.block_length + self.plate_thickness + self.foam_thickness

    @property
    def mass(self) -> float:
        """Total gripper mass [kg]."""
        return self.mass_adapter + self.mass_block + self.mass_plate + self.mass_foam


# Baggage gripper: a large foam plate on a high-flow vacuum blower, made for
# luggage and other porous goods. Plate 400 x 280 mm with 20 mm open foam, as
# the Schmalz FQE-V Xc R 400x280 SW80 O20. Mass 4.5 kg: two Schmalz FMP-SVK
# 442 3R18 O20 area grippers for external vacuum cover about the same area and
# weigh 4.2 kg, plus the ISO flange adapter. Pull at full vacuum on a sealed
# face: 0.4 of the blower vacuum (-0.4 bar, Schmalz SB blowers reach 40
# percent vacuum) over the plate area, 0.4 x 40 kPa x 0.112 m^2 = 1792 N. The
# factor 0.4 is what the Schmalz FXP-i and FMHD data give for force over
# vacuum times area.
BAGGAGE_GRIPPER = GripperSpec(
    plate_size=(0.40, 0.28),
    adapter_length=0.04,
    block_length=0.045,
    plate_thickness=0.02,
    foam_thickness=0.02,
    mass_adapter=0.4,
    mass_block=1.2,
    mass_plate=2.5,
    mass_foam=0.4,
    suction_force=1792.0,
)

# The two gripper types, chosen with holdfast.robot.payload.set_gripper.
GRIPPERS = {"plate": GripperSpec(), "baggage": BAGGAGE_GRIPPER}
