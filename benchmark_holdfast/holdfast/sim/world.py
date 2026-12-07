"""Physics settings of the simulated world for the sensitivity experiment.

Each setting changes one value of the simulated world for one job, and only
the world: the planners, the reach tables and the exact arm checks keep the
values as built, so a run shows how the plans hold up when the physics
estimate is off.

- friction_*: the sliding friction of every bag contact times the factor. It
  goes to every bag of every scene, so the settle check of HALO, which runs
  physics, sees it too.
- fabric_vacuum_*: the vacuum share of polyester and nylon bags with the
  baggage gripper (0.7 as built).
- torque_*: the joint torque limits of the arm of the executed scene times
  the factor (the actuator force range and the limits of its controller).

Every result row records the setting and how many bag geoms, controllers or
materials it changed.
"""

from __future__ import annotations

from contextlib import contextmanager

# setting key: (what changes, factor or vacuum share)
WORLD_SETTINGS = {
    "friction_0.5": ("friction", 0.5),
    "friction_0.8": ("friction", 0.8),
    "friction_1.2": ("friction", 1.2),
    "fabric_vacuum_0.6": ("vacuum", 0.6),
    "fabric_vacuum_0.8": ("vacuum", 0.8),
    "torque_0.9": ("torque", 0.9),
    "torque_1.1": ("torque", 1.1),
}
FABRICS = ("polyester", "nylon")  # bag materials of the fabric vacuum setting


@contextmanager
def perturb(key):
    """Change one value of the simulated world while the block runs.

    key: a key of WORLD_SETTINGS, or an empty value for the world as built.
    Yields a dict that counts what was changed (bag_geoms, controllers,
    materials). Everything is put back at the end, so a worker process can
    run jobs of other settings after it. Raises KeyError for an unknown key.
    """
    hits = dict(bag_geoms=0, controllers=0, materials=0)
    if not key:
        yield hits
        return
    if key not in WORLD_SETTINGS:
        raise KeyError(f"unknown world setting {key!r}, known settings: {', '.join(WORLD_SETTINGS)}")
    what, val = WORLD_SETTINGS[key]
    undo = []
    try:
        if what == "friction":
            from holdfast.bags import build as BB

            orig = BB._contact

            def _contact(geom, bag):
                orig(geom, bag)
                fr = [float(x) for x in geom.friction]
                fr[0] *= val
                geom.friction = fr
                hits["bag_geoms"] += 1

            BB._contact = _contact
            undo.append(lambda: setattr(BB, "_contact", orig))
        elif what == "vacuum":
            from holdfast.robot import payload as PL

            if PL.gripper_name() != "baggage":
                raise ValueError("the fabric vacuum setting is for the baggage gripper")
            table = PL.SUCTION_LEVEL_BAGGAGE
            old = {m: table[m] for m in FABRICS}
            for m in FABRICS:
                table[m] = float(val)
                hits["materials"] += 1
            undo.append(lambda: table.update(old))
        elif what == "torque":
            from holdfast.robot import control as C
            from holdfast.sim import scene as SC

            scenes = set()
            orig_build, orig_init = SC.build_scene, C.RobotController.__init__

            def build_scene(*a, **kw):
                sc = orig_build(*a, **kw)
                scenes.add(id(sc.model))
                return sc

            def init(self, model, data, *a, **kw):
                orig_init(self, model, data, *a, **kw)
                if id(model) in scenes:
                    # the arm of the executed scene: its real limits change
                    self.torque_limit = self.torque_limit * val
                    self.int_limit = 0.15 * self.torque_limit
                    model.actuator_forcerange[self.arm_act] = model.actuator_forcerange[self.arm_act] * val
                    scenes.discard(id(model))
                    hits["controllers"] += 1

            SC.build_scene = build_scene
            C.RobotController.__init__ = init
            undo.append(lambda: setattr(SC, "build_scene", orig_build))
            undo.append(lambda: setattr(C.RobotController, "__init__", orig_init))
        yield hits
    finally:
        for f in reversed(undo):
            f()
