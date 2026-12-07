"""HoldFast cargo hold: hold specs and the MjSpec builder of the narrow-body bulk cargo hold scene."""

from holdfast.hold.build import add_hold, look_at, set_ceiling_visible
from holdfast.hold.specs import HOLDS, HoldSpec

__all__ = ["HOLDS", "HoldSpec", "add_hold", "set_ceiling_visible", "look_at"]
