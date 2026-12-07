"""Robot of HoldFast: a tracked mobile base, a UR30 arm and a foam vacuum plate gripper.

The subpackage builds the MuJoCo model (build), drives it (control), holds the
published and estimated numbers (specs), the payload and grip rules (payload)
and the reach tables (reach).
"""

from holdfast.robot.build import add_robot
from holdfast.robot.control import RobotController
from holdfast.robot.specs import ARMS, UR20, UR30, BaseSpec, GripperSpec

__all__ = ["add_robot", "RobotController", "ARMS", "UR20", "UR30", "BaseSpec", "GripperSpec"]
