"""Bag library: sampling of the train and test splits, airline limits, visual meshes and MuJoCo bodies."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from holdfast.bags import meshes as M
from holdfast.bags import spec as S
from holdfast.bags.build import COLLISION_GROUP, VISUAL_GROUP, add_bag, default_spec


@pytest.fixture(scope="module")
def train_bags():
    return S.sample_bags(np.random.default_rng(123), 600, "train")


@pytest.fixture(scope="module")
def test_bags():
    return S.sample_bags(np.random.default_rng(123), 600, "test")


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------
def _check_valid(b: S.BagSpec):
    info = S.KINDS[b.kind]
    assert len(b.dims) == 3 and all(d > 0 for d in b.dims)
    assert b.softness in ("rigid", "soft") and b.softness == info.softness
    assert len(b.solref) == 2 and len(b.solimp) == 5
    assert info.friction[0] <= b.friction <= info.friction[1]
    assert all(abs(c) <= d / 2 for c, d in zip(b.com_offset, b.dims))
    assert b.mesh_path.endswith("_body.obj")
    assert b.has_wheels == info.wheels and b.has_handle == info.handle
    assert info.mass_range[0] - 1e-9 <= b.mass <= info.mass_range[1] + 1e-9
    assert np.all(b.inertia() > 0)
    assert 0 <= b.design <= 3
    assert len(b.color) == 3


def test_sample_bags_valid(train_bags, test_bags):
    for b in train_bags:
        _check_valid(b)
        assert b.split == "train"
    for b in test_bags:
        _check_valid(b)
        assert b.split == "test"
    assert len(S.sample_bags(np.random.default_rng(0), 7)) == 7
    with pytest.raises(ValueError):
        S.sample_bags(np.random.default_rng(0), 3, "val")


def test_sampling_is_reproducible():
    a = S.sample_bags(np.random.default_rng(5), 20, "train")
    b = S.sample_bags(np.random.default_rng(5), 20, "train")
    assert [x.to_dict() for x in a] == [y.to_dict() for y in b]


def test_train_and_test_splits_differ(train_bags, test_bags):
    train_kinds = {b.kind for b in train_bags}
    test_kinds = {b.kind for b in test_bags}
    # held-out shape: the trunk case appears only in the test split
    assert "hard_trunk" not in train_kinds and "hard_trunk" in test_kinds
    # held-out mesh designs
    assert {b.design for b in train_bags}.isdisjoint({b.design for b in test_bags})
    # held-out size band: test bags come from the thick end of every height range
    cut = 1 - S.HOLDOUT_H_FRACTION
    assert max(b.extra["h_frac"] for b in train_bags) < cut
    assert min(b.extra["h_frac"] for b in test_bags) >= cut
    for k in train_kinds & test_kinds:
        r_tr = np.mean([b.dims[2] / b.dims[0] for b in train_bags if b.kind == k])
        r_te = np.mean([b.dims[2] / b.dims[0] for b in test_bags if b.kind == k])
        assert r_te > r_tr, k


def test_masses_and_dims_within_airline_limits(train_bags, test_bags):
    for b in train_bags + test_bags:
        assert S.MASS_MIN <= b.mass <= S.MASS_MAX
        if S.KINDS[b.kind].special:
            assert b.linear_dim <= S.SPECIAL_LINEAR_MAX + 1e-6
        else:
            assert b.linear_dim <= S.STANDARD_LINEAR_MAX + 1e-6
            assert max(b.dims) <= S.STANDARD_LONGEST_MAX + 1e-6
        assert min(b.dims) >= S.SHORTEST_MIN
        # the density stays physical
        assert S.DENSITY_MIN - 1e-6 <= b.mass / b.volume <= S.DENSITY_MAX + 1e-6


def test_mass_mixture_matches_easa():
    bags = S.sample_bags(np.random.default_rng(0), 6000, "train")
    m = np.array([b.mass for b in bags])
    # EASA 2009: mean 16.7 kg, SD 5.8 kg over all bags, 16.2 kg on medium haul
    assert 15.5 <= m.mean() <= 17.5
    assert 4.8 <= m.std() <= 6.8
    assert (m > S.MASS_RECOMMENDED).mean() < 0.2


# ---------------------------------------------------------------------------
# meshes and model building
# ---------------------------------------------------------------------------
def _all_kind_bags():
    out = []
    for k in S.KINDS:
        split = "test" if S.KINDS[k].share_train == 0 else "train"
        for design in S.TEST_DESIGNS if split == "test" else S.TRAIN_DESIGNS:
            out.append(S.example_bag(k, split=split, seed=4, design=design))
        out.append(S.example_bag(k, split="test", seed=4, design=3))
    return out


def test_every_bag_compiles_with_positive_inertia():
    spec = default_spec("all_kinds")
    bags = _all_kind_bags()
    for i, b in enumerate(bags):
        add_bag(spec, b, f"k{i}", pos=(1.5 * i, 0.0, 1.0))
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for i, b in enumerate(bags):
        bid = model.body(f"bag_k{i}").id
        assert model.body_mass[bid] == pytest.approx(b.mass)
        inertia = model.body_inertia[bid]
        assert np.all(inertia > 0)
        assert inertia[0] + inertia[1] >= inertia[2] - 1e-9
        assert inertia[1] + inertia[2] >= inertia[0] - 1e-9
        assert inertia[0] + inertia[2] >= inertia[1] - 1e-9
        assert np.allclose(model.body_ipos[bid], b.com_offset, atol=1e-9)
    for g in range(model.ngeom):
        name = model.geom(g).name
        if "_vis_" in name:
            assert model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0
            assert model.geom_group[g] == VISUAL_GROUP
        elif "_col" in name:
            assert model.geom_group[g] == COLLISION_GROUP
            assert model.geom_contype[g] == 1


def test_visual_meshes_fit_the_collision_box():
    for b in _all_kind_bags():
        paths = M.ensure_meshes(b.kind, b.dims, b.design)
        lo, hi = M.mesh_bounds(paths)
        q = np.asarray(M.quantize_dims(b.dims, b.kind))
        assert np.all(lo >= -q / 2 - 1e-3), (b.kind, lo, q)
        assert np.all(hi <= q / 2 + 1e-3), (b.kind, hi, q)
        # the mesh fills most of the box, so the picture matches the physics
        assert np.all((hi - lo) >= 0.9 * q), (b.kind, hi - lo, q)


def test_mesh_cache_reuses_files():
    b = S.example_bag("hard_medium", seed=11)
    p1 = M.ensure_meshes(b.kind, b.dims, b.design)
    t1 = {g: p.stat().st_mtime_ns for g, p in p1.items()}
    p2 = M.ensure_meshes(b.kind, b.dims, b.design)
    assert p1 == p2
    assert t1 == {g: p.stat().st_mtime_ns for g, p in p2.items()}
    assert M.mesh_key(b.kind, b.dims, b.design) == M.mesh_key(b.kind, tuple(d + 0.001 for d in b.dims), b.design)
    assert M.mesh_key(b.kind, b.dims, 0) != M.mesh_key(b.kind, b.dims, 1)
    assert Path(b.mesh_path) == p1["body"]


def test_meshes_go_to_the_mesh_folder(asset_dirs):
    """The test run writes the generated meshes to its temporary folder."""
    b = S.example_bag("duffel", seed=2)
    paths = M.ensure_meshes(b.kind, b.dims, b.design)
    assert all(Path(p).parent == M.MESH_DIR for p in paths.values())
    assert M.MESH_DIR.is_relative_to(asset_dirs)


def test_golf_bag_uses_capsule_and_box():
    spec = default_spec("golf")
    b = S.example_bag("golf", seed=1)
    add_bag(spec, b, "g", visual=False)
    model = spec.compile()
    types = sorted(int(model.geom_type[g]) for g in range(model.ngeom))
    assert types == sorted([int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_BOX)])


def test_bag_priority_and_no_lights():
    spec = default_spec("priority")
    add_bag(spec, S.example_bag("hard_large", seed=1), "a", visual=True)
    add_bag(spec, S.example_bag("duffel", seed=1), "b", pos=(1, 0, 0), visual=True)
    model = spec.compile()
    assert model.nlight == 0
    for g in range(model.ngeom):
        if "_col" in model.geom(g).name:
            assert model.geom_priority[g] >= 1
