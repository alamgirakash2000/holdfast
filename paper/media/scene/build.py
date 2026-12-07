"""Scene states of the rendered figures, and their export for Blender.

A scene state is a small JSON record of one moment: the hold, the stream the
bags come from (hold, seed, split), every bag in the scene with its pose, the
base pose and joint angles of the robot, and how the belt is laid out. The
states are made from the recorded replays of the paper runs (or of a new run)
with the functions below, and export() turns one state into a folder that the
render stage reads: the robot gets the recorded base pose and joint angles,
every bag its recorded pose, and mujoco.mj_forward places every geom. Nothing
is simulated.

The belt: the benchmark scene has only the belt end (the feeder pad). The
renders add the belt loader, the door belts and the extendable conveyor
(conveyor.py), and draw the belt end in one of three ways:
- lane: the extendable belt runs along the side wall away from the robot to
  x_end. Its front section, which turns in to the handover point or lies
  dropped along the wall, is drawn in Blender from the "front" record.
- pad: the belt end stands at a given point and the lane runs to it.
- face: the belt end stands just behind the robot, and the lane runs to it
  from the door, or stays folded when the robot stands near the door.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

from holdfast.hold.specs import HOLDS
from holdfast.planners.heightmap import stream_for
from holdfast.robot import RobotController
from holdfast.robot.control import mat_from_quat
from holdfast.robot.specs import BaseSpec
from holdfast.sim import scene as SC

from . import conveyor as CV
from . import export as EX

PAD = SC.PAD_SIZE  # half sizes (x, y, z) of the belt end box
RAIL_W, RAIL_H, ROLL_R = 0.018, 0.035, 0.035  # side rails and end rollers drawn on the belt end
R_TURN, HALF_W, TOP = 0.35, 0.25, 0.20  # front section: turn radius, half width and top height (m)
STOP_RUN = 8  # arriving bags in a row not placed that end a load (the stopping point)


# ---------------------------------------------------------------- replays


class Replay:
    """A recorded load: <stem>.json (bags, snapshots) and <stem>_path.npy (one row every 0.1 s:
    time, bag, base x, y, yaw, six joint angles, carried bag position and quaternion)."""

    def __init__(self, stem, hold, seed, split="train"):
        self.stem = Path(stem)
        self.hold, self.seed, self.split = hold, int(seed), split
        self.rp = json.loads(Path(str(stem) + ".json").read_text(encoding="utf-8"))
        self.path = np.load(str(stem) + "_path.npy").astype(float)
        self.stream = stream_for(hold, int(seed), split=split)
        self.bags = {int(b["id"]): b for b in self.rp["bags"]}
        self.snaps = self.rp["snapshots"]
        self.placed = [b for b in self.rp["bags"] if b.get("in_hold")]

    def source(self):
        return dict(hold=self.hold, seed=self.seed, split=self.split)

    def rows(self, k):
        return self.path[self.path[:, 1] == k]

    def snap_before(self, k):
        return next(s for s in self.snaps if int(s["next_bag"]) == k)

    def snap_after_time(self, t):
        return next((s for s in self.snaps if float(s["t"]) > t), None)

    @staticmethod
    def poses(snap):
        return {int(i): (v[:3], v[3:]) for i, v in snap["bags"].items()}

    def at(self, t):
        """Path row at replay time t. Between two rows the base, the joints and the carried bag
        are interpolated linearly (quaternions normalized). Returns (row, weight)."""
        p = self.path
        i = int(np.searchsorted(p[:, 0], t))
        if i <= 0:
            return p[0].copy(), 0.0
        if i >= len(p):
            return p[-1].copy(), 0.0
        a, b = p[i - 1], p[i]
        if abs(b[0] - t) < 1e-6:
            return b.copy(), 0.0
        if abs(a[0] - t) < 1e-6 or a[1] != b[1]:
            return a.copy(), 0.0
        w = (t - a[0]) / (b[0] - a[0])
        r = a + w * (b - a)
        r[0], r[1] = t, a[1]
        if np.all(np.isfinite(a[11:18])) and np.all(np.isfinite(b[11:18])):
            qa, qb = a[14:18], b[14:18]
            if np.dot(qa, qb) < 0:
                qb = -qb
            q = qa + w * (qb - qa)
            r[14:18] = q / np.linalg.norm(q)
        return r, float(w)

    def handover(self, k):
        """Pose of bag k on the belt end (its first carried pose), and the times of the last row
        before the lift and of the first row of the lift (the bag 1 mm higher)."""
        rows = self.rows(k)
        rows = rows[np.isfinite(rows[:, 11])]
        p0 = rows[0, 11:14]
        lift = int(np.argmax(rows[:, 13] > p0[2] + 0.001))
        return p0, float(rows[lift - 1, 0]), float(rows[lift, 0])


def stop_index(result_json):
    """Stopping point of an executed load: the index of the first of STOP_RUN arriving bags in a
    row that were not placed, and the number of bags placed before it."""
    bags = json.loads(Path(result_json).read_text(encoding="utf-8"))["bags"]
    flags = [bool(b.get("planned")) and bool(b.get("success")) for b in bags]
    n = len(flags)
    for i in range(n - STOP_RUN + 1):
        if not any(flags[i : i + STOP_RUN]):
            return i, sum(flags[:i])
    return n, sum(flags)


# ---------------------------------------------------------------- front section of the belt


def front_turn(p0, y_side, dirn):
    """The front section turned in from the side belt to the belt end under the bag at p0."""
    x_c = float(p0[0])
    return dict(
        mode="turn", dir=dirn, x_c=x_c, x_e=x_c - R_TURN, y_end=float(p0[1]) + dirn * 0.30, top=TOP,
        y_side=y_side, r=R_TURN, half_w=HALF_W,
    )


def front_low(turn, x_stop):
    """The same section dropped to 5 cm and lying along the side wall, ending 5 cm before x_stop."""
    ln = float(np.pi / 2 * turn["r"] + abs(turn["y_end"] - (turn["y_side"] + turn["dir"] * turn["r"])))
    ln = max(0.3, min(ln, x_stop - 0.05 - turn["x_e"]))
    return dict(mode="low", dir=turn["dir"], x_e=turn["x_e"], length=ln, top=0.05, y_side=turn["y_side"], half_w=HALF_W)


def box_of(pos, quat, dims):
    c = np.asarray(pos, float)
    half = np.abs(mat_from_quat(np.asarray(quat, float))) @ (np.asarray(dims, float) / 2)
    return c - half, c + half


def side_stop(poses, stream, y_side, x_from):
    """Smallest x of a bag box that reaches into the side belt strip, beyond x_from."""
    xs = []
    for i, (c, q) in poses.items():
        c = np.asarray(c, float)
        if c[0] < -0.3 or c[2] < -1.0:
            continue
        half = np.abs(mat_from_quat(np.asarray(q, float))) @ (np.asarray(stream[int(i)].dims) / 2)
        if abs(c[1] - y_side) < half[1] + HALF_W + 0.02 and c[0] - half[0] > x_from:
            xs.append(float(c[0] - half[0]))
    return min(xs) if xs else 10.0


# ---------------------------------------------------------------- belt layout


class Belt:
    """Places the mocap sections of the door belts and of the extendable conveyor."""

    def __init__(self, scene, cmeta: dict):
        m = scene.model
        self.s, self.m, self.d, self.c = scene, m, scene.data, cmeta
        self.hold = scene.hold
        self.side = int(self.hold.door_side)
        self.mid = {k: int(m.body_mocapid[m.body(n).id]) for k, n in cmeta["mocap"].items()}
        self.park = np.array(CV.PARK, float)
        self.pad_top = float(cmeta["pad_top"])
        self.z_d = float(cmeta["z_d"])
        jids = [m.joint(n).id for n in cmeta["carrier_joints"]]
        self.qa = np.array([m.jnt_qposadr[j] for j in jids])
        self.layout = self.default_layout()

    def _hw(self, z):
        return float(self.hold.half_width_at(z))

    def lane_ok(self, y, hy):
        """Room between the lane and the hold walls at y."""
        wb = CV.BELT_HW + CV.RAIL_W
        if abs(y) + wb > self._hw(self.pad_top - CV.BED_D) + 0.01:
            return False
        return abs(y) + hy <= self._hw(self.pad_top + 0.01) - 0.015

    def x0(self):
        """Start of the lane sections, at the curve exit."""
        return float(self.hold.door_x) + CV.CURVE_R + CV.RAMP_L

    def default_layout(self):
        """Short stub on the door side, clear of a robot on the centerline."""
        y = self.side * (0.31 + 0.03 + CV.BELT_HW + CV.RAIL_W)
        # a narrow hold (A220) has no room for the stub beside a robot on the centerline: there the
        # lane sections and the ramp stay folded away
        self.stub_ok = self.lane_ok(y, 0.0)
        if not self.stub_ok:
            y = self.side * (self._hw(self.pad_top - CV.BED_D) - CV.BELT_HW - CV.RAIL_W - 0.005)
        mode = "flat" if self.z_d >= self.pad_top - 1e-6 else "low"
        return dict(y=float(y), x_end=self.x0() + CV.SECTION_L, mode=mode)

    def set_body(self, key, pos, yaw):
        i = self.mid[key]
        self.d.mocap_pos[i] = pos
        self.d.mocap_quat[i] = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))

    def park_body(self, key):
        i = self.mid[key]
        self.d.mocap_pos[i] = self.park
        self.d.mocap_quat[i] = (1.0, 0.0, 0.0, 0.0)

    def reset(self):
        self.d.qpos[self.qa] = 0.0
        self.layout = self.default_layout()
        self.draw(self.layout, 0.0)

    def draw(self, layout, e):
        """Place the sections for a lane layout and an extension e in [0, 1]."""
        hold = self.hold
        y = float(layout["y"])
        x0 = self.x0()
        x_e = x0 + CV.SECTION_L + max(0.0, e) * max(0.0, layout["x_end"] - x0 - CV.SECTION_L)
        n = self.c["n_lane"]
        folded = e <= 0.0 and not self.stub_ok
        for i in range(n):
            xi = x0 + (x_e - x0 - CV.SECTION_L) * (i / (n - 1) if n > 1 else 0.0)
            if folded:
                self.park_body(f"lane{i}")
            else:
                self.set_body(f"lane{i}", (xi, y, self.pad_top), 0.0)
        tip = np.array(self.c["loader"]["tip"])
        head = math.atan2(-self.side, 0.0)
        mode = layout.get("mode", "low")
        y_turn = y + self.side * CV.CURVE_R
        start = np.array([hold.door_x, tip[1] + self.side * 0.05, self.z_d])
        span = max(0.0, (tip[1] - y_turn) * self.side + 0.05)
        self.park_body("door_ramp")
        if mode == "flat":
            self.set_body("ramp_flat", (hold.door_x + CV.CURVE_R, y, self.pad_top), 0.0)
            self.park_body("ramp")
        else:
            self.set_body("ramp", (hold.door_x + CV.CURVE_R, y, self.z_d), 0.0)
            self.park_body("ramp_flat")
        for i in range(2):
            off = 0.0 if i == 0 else max(0.0, span - CV.DOOR_L)
            self.set_body(f"door{i}", start + np.array([0.0, -self.side * off, 0.0]), head)
        turn = "curve_l" if self.side > 0 else "curve_r"
        other = "curve_r" if self.side > 0 else "curve_l"
        self.set_body(turn, (hold.door_x, y_turn, self.z_d), head)
        self.park_body(other)
        if folded:
            self.park_body("ramp")
            self.park_body("ramp_flat")

    def fold_lane(self):
        for i in range(self.c["n_lane"]):
            self.park_body(f"lane{i}")


def _belt_end_hook(hold_spec, cmeta_out):
    """spec_hook of build_scene: rails and end rollers on the belt end, then the conveyor."""

    def hook(spec, meta):
        pad = spec.body("feeder_pad")
        rail = spec.add_material(name="tele_rail", rgba=[0.62, 0.64, 0.67, 1.0])
        rail.specular, rail.shininess = 0.6, 0.7
        spec.add_material(name="tele_roller", rgba=[0.08, 0.08, 0.09, 1.0])
        hx, hy, hz = PAD

        def vis(g):
            g.contype = g.conaffinity = 0
            g.group = 2
            g.mass = 0.0

        for s in (-1, 1):
            vis(
                pad.add_geom(
                    name=f"feeder_pad_rail_{'l' if s > 0 else 'r'}", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[0.0, s * (hy + RAIL_W), hz - 0.01], size=[hx, RAIL_W, RAIL_H], material="tele_rail",
                )
            )
        for i, x in enumerate((-hx, hx)):
            vis(
                pad.add_geom(
                    name=f"feeder_pad_roller{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[x, 0.0, hz - ROLL_R],
                    quat=[0.7071068, 0.7071068, 0.0, 0.0], size=[ROLL_R, hy], material="tele_roller",
                )
            )
        cmeta_out.update(CV.add_conveyor(spec, hold_spec, meta, SC.PAD_TOP))
        for b in spec.worldbody.bodies:
            if b.name.startswith("bag_"):
                for g in b.geoms:
                    if g.conaffinity:
                        g.conaffinity = g.conaffinity | CV.CARRIER_GROUP_BIT

    return hook



def set_pad_length(scene, hx):
    """Half length of the drawn belt end: the box, its rails and end rollers."""
    m = scene.model
    for g in range(m.ngeom):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if n == "feeder_pad_geom" or n.startswith("feeder_pad_rail_"):
            m.geom_size[g][0] = hx
        elif n.startswith("feeder_pad_roller"):
            m.geom_pos[g][0] = -hx if n.endswith("0") else hx


def place_belt(scene, robot_pose, belt):
    """Lay out the belt for a state. belt: {"lane": [y, x_end]}, {"pad": [x, y]} or {"face": x_face}."""
    conv = scene.conveyor
    x = float(robot_pose[0]) - BaseSpec().length / 2 - PAD[0] - 0.05
    y = float(robot_pose[1])
    lay = conv.default_layout()
    stub_end = conv.x0() + CV.SECTION_L
    if "lane" in belt:
        y_l, x_end = map(float, belt["lane"])
        lay.update(y=y_l, x_end=max(x_end, stub_end))
        conv.draw(lay, 1.0 if x_end > stub_end else 0.0)
        scene.set_pad(-40.0, 0.0)
        return
    if "pad" in belt:
        x, y = map(float, belt["pad"])
        if x - PAD[0] >= stub_end - 0.02:
            lay.update(y=y, x_end=x - PAD[0] + 0.02)
            conv.draw(lay, 1.0)
        else:
            conv.draw(lay, 0.0)
        scene.set_pad(x, y)
        scene.data.mocap_pos[scene.pad_mocap][2] += 0.004
        return
    x_face = belt.get("face")
    if not conv.lane_ok(y, 0.0):
        y = 0.0
    bs = BaseSpec()
    rx, ry = float(robot_pose[0]), float(robot_pose[1])
    if x - PAD[0] >= stub_end - 0.02:
        lay.update(y=y, x_end=x - PAD[0] + 0.02)
        conv.draw(lay, 1.0)
    elif conv.stub_ok and (x_face is None or stub_end + 2 * PAD[0] + 0.05 <= x_face):
        # the robot stands near the door: the lane stays on its stub and the belt end sits at its end
        conv.draw(lay, 0.0)
        x, y = stub_end + PAD[0] - 0.02, float(lay["y"])
        if abs(x - rx) < PAD[0] + bs.length / 2 and abs(y - ry) < PAD[1] + bs.width / 2:
            x = rx - bs.length / 2 - PAD[0] - 0.05
    else:
        # no room for the stub: the lane is retracted and the belt end follows the curve exit,
        # shortened so that it ends in front of the bags
        conv.draw(lay, 0.0)
        low = lay.get("mode") == "low"
        conv.fold_lane()
        conv.park_body("ramp_flat")
        if not low:
            conv.park_body("ramp")
        rear = conv.x0() if low else float(scene.hold.door_x) + CV.CURVE_R
        front = rear + 2 * PAD[0]
        if x_face is not None:
            front = min(front, x_face - 0.03)
        y = float(lay["y"])
        if abs(y - ry) < PAD[1] + bs.width / 2 and rx > rear:
            front = min(front, rx - bs.length / 2 - 0.03)
        hx = (front - rear) / 2
        x = rear + hx
        clash = abs(x - rx) < hx + bs.length / 2 and abs(y - ry) < PAD[1] + bs.width / 2
        if hx < 0.125 or clash:
            set_pad_length(scene, PAD[0])
            scene.set_pad(-40.0, 0.0)
            return
        set_pad_length(scene, hx)
    scene.set_pad(x, y)
    scene.data.mocap_pos[scene.pad_mocap][2] += 0.004


# ---------------------------------------------------------------- scene of a state


def bag_specs(source, ids):
    stream = stream_for(source["hold"], int(source["seed"]), split=source.get("split", "train"))
    return stream, [stream[int(i)] for i in ids]


def build(state):
    """MuJoCo scene of a scene state, every geom placed. Returns (scene, robot controller)."""
    hold = state["hold"]
    ids = [int(b[0]) for b in state["bags"]]
    if "bag_specs" in state:
        from holdfast.bags.spec import BagSpec

        bags = [BagSpec(**{**s, "dims": tuple(s["dims"])}) for s in state["bag_specs"]]
    else:
        _, bags = bag_specs(state["source"], ids)
    base = tuple(float(v) for v in state["robot"]["base"])
    cmeta = {}
    scene = SC.build_scene(hold, bags=bags, robot_pose=base, spec_hook=_belt_end_hook(HOLDS[hold], cmeta))
    scene.meta["conveyor"] = cmeta
    scene.conveyor = Belt(scene, cmeta)
    scene.conveyor.reset()
    bx = base[0] - BaseSpec().length / 2 - PAD[0] - 0.05
    scene.set_pad(bx, 0.0)
    mujoco.mj_forward(scene.model, scene.data)
    place_belt(scene, base, state.get("belt", {}))
    mujoco.mj_forward(scene.model, scene.data)
    rc = RobotController(scene.model, scene.data, "robot")
    rc.reset(q_arm=[float(v) for v in state["robot"]["q"]], base_pose=base)
    for j, b in enumerate(state["bags"]):
        scene.spawn(j, pos=tuple(map(float, b[1])), quat=tuple(map(float, b[2])))
    mujoco.mj_forward(scene.model, scene.data)
    return scene, rc


def groups(scene):
    """Geoms that a render can hide: the ceiling (every hold geom above 1.0 m), the side walls below
    that, the fuselage skin with the cabin windows, and the belt end."""
    m, d = scene.model, scene.data
    out = {"ceiling": [], "wall_left": [], "wall_right": [], "skin": [], "pick_pad": []}
    for g in range(m.ngeom):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name.startswith("conv_skin") or name.startswith("conv_window"):
            out["skin"].append(g)
            continue
        if name.startswith("feeder_pad"):
            out["pick_pad"].append(g)
            continue
        if name.startswith(("bag", "robot", "conv", "feeder")):
            continue
        x, y, z = d.geom_xpos[g]
        if z > 1.0:
            out["ceiling"].append(g)
        elif y < -0.3:
            out["wall_left"].append(g)
        elif y > 0.3:
            out["wall_right"].append(g)
    return out


def export(state, out):
    """Write the export folder of a scene state (meshes, poses, materials, textures, state_info.json)."""
    scene, rc = build(state)
    m = scene.model
    gname = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g))  # noqa: E731
    tags = {k: [gname(g) for g in v if gname(g)] for k, v in groups(scene).items()}
    info = EX.scene_info(scene)
    bs = BaseSpec()
    base = [float(v) for v in state["robot"]["base"]]
    info.update(
        masses={f"bag_{j:03d}": float(b.mass) for j, b in enumerate(scene.bags)},
        fovy=float(m.vis.global_.fovy),
        stream_ids=[int(b[0]) for b in state["bags"]],
        base=base,
        robot_box=[base[0] - bs.length / 2, base[0] + bs.length / 2, base[1] - bs.width / 2, base[1] + bs.width / 2],
        pad=[float(v) for v in scene.data.mocap_pos[scene.pad_mocap]],
        **state.get("info", {}),
    )
    EX.export_state(m, scene.data, out, tags=tags, info=info)
    Path(out, "state_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def state_record(source, poses, row, belt, info=None, order=None):
    """Scene state from bag poses {id: (pos, quat)}, a replay path row (base and joints) and a belt layout."""
    ids = list(order) if order is not None else sorted(poses)
    return dict(
        hold=source["hold"],
        source=dict(source),
        bags=[[int(i), [float(v) for v in poses[i][0]], [float(v) for v in poses[i][1]]] for i in ids],
        robot=dict(base=[float(row[2]), float(row[3]), float(row[4])], q=[float(v) for v in row[5:11]]),
        belt=belt,
        info=info or {},
    )


def write_state(state, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(state, indent=1), encoding="utf-8")


def read_state(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def carry_state(rp, n_bags, held_at=0.6, n_waiting=2):
    """Scene state with the first n_bags placed bags at their final poses, the robot carrying the
    next placed bag at held_at of its recorded carry, and the next n_waiting arriving bags waiting
    on the belt, the first on the belt end behind the robot and the others on the lane behind it."""
    placed = rp.placed
    keep = placed[:n_bags]
    held = placed[n_bags]
    rows = rp.path[(rp.path[:, 1] == float(held["id"])) & np.isfinite(rp.path[:, 11])]
    row = rows[int(float(held_at) * (len(rows) - 1))]
    nxt = int(held["id"]) + 1
    waiting = list(range(nxt, min(nxt + n_waiting, len(rp.stream))))
    poses = {int(b["id"]): (b["final_center"], b["final_quat"]) for b in keep}
    poses[int(held["id"])] = (list(row[11:14]), list(row[14:18]))
    order = [int(b["id"]) for b in keep] + [int(held["id"])]
    x_face = min(float(b["final_center"][0]) - float(rp.stream[int(b["id"])].dims[0]) / 2 for b in keep)
    st = state_record(rp.source(), poses, row, {"face": x_face}, order=order)
    if waiting:
        # the belt end of this layout is known only after the scene is built
        scene, _ = build(st)
        pad = scene.data.mocap_pos[scene.pad_mocap].copy()
        gid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_GEOM, "feeder_pad_geom")
        x = float(pad[0]) + float(scene.model.geom_size[gid][0]) - 0.03
        y, top = float(pad[1]), SC.PAD_TOP
        x_lo = float(scene.meta["dims"]["x_min"]) + 0.35
        for i in waiting:
            L, h = float(rp.stream[i].dims[0]), float(rp.stream[i].dims[2]) / 2 + 0.006
            x -= L / 2
            if x < x_lo:
                break
            st["bags"].append([i, [x, y, top + h], [1.0, 0.0, 0.0, 0.0]])
            x -= L / 2 + 0.12
    st["info"] = dict(n_in_hold=len(keep), held_id=int(held["id"]), held_fraction=float(held_at))
    return st
