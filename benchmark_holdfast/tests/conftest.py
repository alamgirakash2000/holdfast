"""Shared fixtures of the test suite: temporary asset folders, reach tables and the gripper option."""

from __future__ import annotations

import os
import sys

if sys.platform.startswith("linux"):
    # offscreen rendering on a machine without a display
    os.environ.setdefault("MUJOCO_GL", "egl")

import pytest


@pytest.fixture(autouse=True, scope="session")
def asset_dirs(tmp_path_factory):
    """Bag meshes and textures and hold textures that the tests generate go to
    a temporary folder, so a test run leaves the asset folder as it is."""
    from holdfast.bags import meshes, textures
    from holdfast.hold import textures as hold_textures

    root = tmp_path_factory.mktemp("assets")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(meshes, "MESH_DIR", root / "bag_meshes")
        mp.setattr(textures, "TEX_DIR", root / "bag_textures")
        mp.setattr(hold_textures, "TEXTURE_DIR", root / "hold_textures")
        yield root


@pytest.fixture
def gripper():
    """The gripper setter (payload.set_gripper). The gripper of the process
    goes back to what it was when the test ends."""
    from holdfast.robot import payload as PL

    old = PL.gripper_name()
    yield PL.set_gripper
    PL.set_gripper(old)


@pytest.fixture(scope="session")
def reach():
    """reach(hold) gives the reach table of a hold for the active gripper
    (loaded once per process), or skips the test when the table is missing."""
    from holdfast import runner
    from holdfast.robot.reach import cache_path

    def get(hold):
        p = cache_path(hold)
        if not p.exists():
            pytest.skip(f"no reach table {p.name}, get it with scripts/download_assets.py")
        return runner.reach_table(hold)

    return get


@pytest.fixture(scope="session")
def checkpoint():
    """checkpoint(name) gives the path of a trained checkpoint of the assets,
    or skips the test when it is missing."""
    from holdfast import paths

    def get(name):
        p = paths.CHECKPOINTS / f"{name}.pt"
        if not p.exists():
            pytest.skip(f"no checkpoint {p.name}, get it with scripts/download_assets.py")
        return p

    return get
