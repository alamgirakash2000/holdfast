"""Run options of a job: pick floor scale, start pose noise, world settings, gripper and bag split."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from holdfast import runner
from holdfast.planners import heightmap as P
from holdfast.robot import RobotController
from holdfast.robot import payload as PL
from holdfast.runner import RunOptions
from holdfast.sim import capability as CAP
from holdfast.sim import executor as E
from holdfast.sim import scene as SC
from holdfast.sim import world as W

HOLD = "b737_aft"


# ---------------------------------------------------------------------- options
def test_defaults_are_the_paper_settings():
    o = RunOptions()
    assert (o.repeat, o.replay, o.gripper, o.pick_floor_scale, o.world) == (0, False, "baggage", 1.0, None)
    assert o.changed() == {} and RunOptions.of(None) == o and RunOptions.of(o) is o
    assert CAP.pick_floor_scale() == 1.0 and PL.gripper_name() == "baggage"
    with pytest.raises(ValueError):
        RunOptions.of(dict(pickfloor=1.2))


def test_changed_options_go_into_the_row():
    assert RunOptions(pick_floor_scale=1.2).changed() == {"pick_floor_scale": 1.2}
    assert RunOptions(repeat=3, replay=True).changed() == {}
    assert RunOptions.of(dict(gripper="plate", world="friction_0.8")).changed() == dict(
        gripper="plate", world="friction_0.8"
    )


def test_applied_sets_and_restores():
    with runner.applied(RunOptions(gripper="plate", pick_floor_scale=1.2)) as hits:
        assert PL.gripper_name() == "plate" and CAP.pick_floor_scale() == 1.2
        assert hits == dict(bag_geoms=0, controllers=0, materials=0)
    assert PL.gripper_name() == "baggage" and CAP.pick_floor_scale() == 1.0
    with pytest.raises(ValueError):
        with runner.applied(RunOptions(pick_floor_scale=0.0)):
            pass
    assert PL.gripper_name() == "baggage" and CAP.pick_floor_scale() == 1.0


# ---------------------------------------------------------------------- pick floor
def test_bad_pick_floor_values():
    for v in (-1, 0, "abc", math.inf):
        with pytest.raises(ValueError):
            CAP.set_pick_floor_scale(v)
    assert CAP.pick_floor_scale() == 1.0


def test_pick_floor():
    bx, x_free, far_rel = 5.0, 2.0, 1.0
    x1 = E.pick_base_x(bx, x_free, far_rel)
    assert x1 == min(bx, x_free - far_rel - 0.08)
    with runner.applied(RunOptions(pick_floor_scale=1.2)):
        x12 = E.pick_base_x(bx, x_free, far_rel)
    with runner.applied(RunOptions(pick_floor_scale=0.8)):
        x08 = E.pick_base_x(bx, x_free, far_rel)
    assert x08 > x1 > x12
    # the free floor in front of the base scales with the option
    front1 = x_free - (x1 + E.BASE.length / 2)
    assert abs((x_free - (x12 + E.BASE.length / 2)) - 1.2 * front1) < 1e-9
    assert abs((x_free - (x08 + E.BASE.length / 2)) - 0.8 * front1) < 1e-9
    # the stand x stays the upper bound
    assert E.pick_base_x(0.0, x_free, far_rel) == 0.0


# ---------------------------------------------------------------------- start pose noise
def test_start_pose_default_is_unchanged():
    pos, quat = (1.0, 2.0, 0.5), (1.0, 0.0, 0.0, 0.0)
    assert E._start_perturb(SimpleNamespace(), 3, pos, quat) == (pos, quat)
    assert E._start_perturb(SimpleNamespace(start_perturb=None), 3, pos, quat) == (pos, quat)


def test_start_pose_noise_is_seeded_and_small():
    sc = SimpleNamespace(start_perturb=(1, 100))
    pos, quat = (1.0, 2.0, 0.5), (1.0, 0.0, 0.0, 0.0)
    a = E._start_perturb(sc, 3, pos, quat)
    assert a == E._start_perturb(sc, 3, pos, quat)
    assert a != E._start_perturb(SimpleNamespace(start_perturb=(2, 100)), 3, pos, quat)
    assert a[0][2] == 0.5 and 0 < abs(a[0][0] - 1.0) < 0.005
    d = [E._start_perturb(SimpleNamespace(start_perturb=(r, 100)), 3, pos, quat) for r in range(400)]
    dx = np.array([p[0] - 1.0 for p, _ in d])
    yaw = np.degrees([2 * math.atan2(q[3], q[0]) for _, q in d])
    assert abs(dx.std() - 0.0005) < 0.0001 and abs(yaw.std() - 0.05) < 0.01


# ---------------------------------------------------------------------- world settings
def test_world_settings_change_and_come_back():
    bag = P.stream_for(HOLD, 100)[0]
    bag.uid = 0

    def world():
        sc = SC.build_scene(HOLD, bags=[bag], bag_visual=False, visual_detail=False)
        rc = RobotController(sc.model, sc.data, "robot")
        g = [i for i in range(sc.model.ngeom) if sc.model.geom_bodyid[i] == sc.bag_body[0]]
        return (
            float(sc.model.geom_friction[g[0], 0]),
            rc.torque_limit.copy(),
            sc.model.actuator_forcerange[rc.arm_act, 1].copy(),
        )

    fr0, tl0, fc0 = world()
    with W.perturb("friction_0.8") as hits:
        fr, _, _ = world()
    assert fr == pytest.approx(0.8 * fr0) and hits["bag_geoms"] >= 1
    with W.perturb("torque_0.9") as hits:
        _, tl, fc = world()
    assert np.allclose(tl, 0.9 * tl0) and np.allclose(fc, 0.9 * fc0) and hits["controllers"] == 1
    with W.perturb("fabric_vacuum_0.6") as hits:
        assert PL.vacuum_table()["polyester"] == 0.6 and PL.vacuum_table()["nylon"] == 0.6
    assert hits["materials"] == 2
    fr1, tl1, fc1 = world()
    assert fr1 == fr0 and np.allclose(tl1, tl0) and np.allclose(fc1, fc0)
    assert PL.vacuum_table()["polyester"] == 0.7


def test_world_settings_refuse_unknown_keys_and_the_plate_vacuum(gripper):
    with pytest.raises(KeyError):
        with W.perturb("friction_0.1"):
            pass
    gripper("plate")
    with pytest.raises(ValueError):
        with W.perturb("fabric_vacuum_0.6"):
            pass
    assert PL.vacuum_table("baggage")["polyester"] == 0.7


# ---------------------------------------------------------------------- jobs
def _plan(tmp_path, split="train", options=None):
    (job,) = runner.make_jobs(
        tmp_path, [HOLD], [100], ["far_to_near"], mode="plan", split=split, n_bags=3, options=options
    )
    return job, runner.run_job(job)


def test_test_split_job_packs_the_test_stream(tmp_path):
    """A job with the test split packs the test stream of its seed, and its
    row records the split. A job without one keeps the train stream."""
    test, train = P.stream_for(HOLD, 100, split="test"), P.stream_for(HOLD, 100)
    assert [b.dims for b in test[:3]] != [b.dims for b in train[:3]]
    job, res = _plan(tmp_path / "t", split="test")
    assert not res.startswith("error"), res
    d = json.loads(runner.job_file(job).read_text(encoding="utf-8"))
    assert d["row"]["split"] == "test"
    ids = [p["id"] for p in d["placed"]] + list(d["rejected"])
    assert sorted(ids) == [0, 1, 2]
    for p in d["placed"]:
        assert sorted(round(v, 6) for v in p["size"]) == sorted(round(float(v), 6) for v in test[p["id"]].dims)
    job, res = _plan(tmp_path / "r")
    assert json.loads(runner.job_file(job).read_text(encoding="utf-8"))["row"]["split"] == "train"
    # an unknown split is an error of the job, written to the error log
    job, res = _plan(tmp_path / "x", split="dev")
    assert res.startswith("error") and "split" in res
    assert (tmp_path / "x" / "errors.log").exists() and not runner.job_file(job).exists()


def test_world_setting_is_recorded_in_the_row(tmp_path):
    job, res = _plan(tmp_path, options=dict(world="friction_0.8"))
    assert not res.startswith("error"), res
    row = json.loads(runner.job_file(job).read_text(encoding="utf-8"))["row"]
    assert row["world"] == "friction_0.8" and row["world_hits"]["bag_geoms"] >= 1
