"""Bag specifications and the sampler for train and test bag streams.

Every number that comes from a public source has a source key, and the keys
map to URLs in SOURCES below. Values marked EST are estimates without a
published source.

The test split differs from the train split in three ways: the trunk case
(hard_trunk) appears only in test, test bags draw their height from the upper
30 percent of each height range (expanded or overfilled bags), and test bags
use mesh design 3.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from holdfast.bags import meshes

SOURCES = {
    "IATA": "https://www.iata.org/en/programs/ops-infra/baggage/check-bag/",
    "IATA_RULES": "https://www.iata.org/en/programs/ops-infra/baggage/passenger-baggage-rules/",
    "AA": "https://www.aa.com/i18n/travel-info/baggage/oversize-and-overweight-baggage.html",
    "AA_SPORTS": "https://www.aa.com/web/i18n/travel-info/baggage/specialty-and-sports.html",
    "IBERIA": "https://www.iberia.com/luggage/allowance-in-hold/",
    "WIKI": "https://en.wikipedia.org/wiki/Baggage_allowance",
    "ISO12604": "https://cdn.standards.iteh.ai/samples/66360/377e6c9d8dff47d69ee160319fd542c8/ISO-12604-1-2017.pdf",
    "EASA2009": "https://www.easa.europa.eu/sites/default/files/dfu/Weight%20Survey%20R20090095%20Final.pdf",
    "EASA2022": "https://www.easa.europa.eu/en/newsroom-and-events/news/easa-review-standard-passenger-weights-2022-shows-no-significant-change",
    "HSE2005": "https://www.hse.gov.uk/airtransport/assets/docs/baggage.pdf",
    "SAMSONITE_L": "https://samsonite.co.uk/large-suitcases",
    "ESSENS75": "https://www.rollingluggage.com/samsonite-essens-spinner-4-wheels-75cm-sage/146912-1773.html",
    "ESSENS81": "https://www.rollingluggage.com/samsonite-essens/152056.html",
    "ESSENS_TRUNK": "https://www.rollingluggage.com/samsonite-essens-spinner-4-wheels-80cm-trunk-graphite/160139-1374.html",
    "TNF_XL": "https://www.thenorthface.com/en-us/p/bags-and-gear/luggage-and-duffels/duffel-bags-224547/base-camp-duffelxl-132l-NF0A52SC",
    "TNF_XXL": "https://www.thenorthface.com/en-us/p/bags-and-gear/luggage-and-duffels/duffel-bags-224547/base-camp-duffelxxl-150l-NF0A52SD",
    "KUBE_GOLF": "https://www.decathlon.ie/p/1100381815-5098097-kube-wheeled-golf-travel-cover-navy-cavalry.html",
    "UHAUL_BOX": "https://www.uhaul.com/MovingSupplies/Shipping-Boxes-Supplies/Shipping-Boxes/24%E2%80%9D-X-18%E2%80%9D-X-18%E2%80%9D-Box/?id=8409",
    "TOOLBOX_FRICTION": "https://www.engineeringtoolbox.com/friction-coefficients-d_778.html",
}

# Airline limits used as hard bounds in sampling and in the tests.
STANDARD_LINEAR_MAX = 1.58  # m, sum of sides [IATA], [AA], [IBERIA]
STANDARD_LONGEST_MAX = 0.915  # m, longest side for a standard bag [ISO12604]
SHORTEST_MIN = 0.12  # m, shortest side for a standard bag [ISO12604]
SPECIAL_LINEAR_MAX = 2.92  # m, sports equipment such as golf bags [AA_SPORTS]
MASS_MAX = 32.0  # kg, hard per bag limit in the EU and US [IATA], [IBERIA]
MASS_MIN = 2.0  # kg, ISO standard bag lower bound [ISO12604]
MASS_RECOMMENDED = 23.0  # kg [IATA]

# MuJoCo contact settings, tuned so that a wall of 12 bags stands still (drift
# under 5 mm in 10 s) and soft bags squash a little (about 2 to 3 cm under a
# 20 kg case). The rigid time constant of 0.01 s is five time steps, so it stays
# stable. The soft impedance starts low (0.35) and rises to 0.97 at 3 cm, so a
# soft bag squashes about the same amount whatever its own mass.
RIGID_SOLREF = (0.01, 1.0)
RIGID_SOLIMP = (0.95, 0.99, 0.002, 0.5, 2.0)
SOFT_SOLREF = (0.03, 1.2)
SOFT_SOLIMP = (0.35, 0.97, 0.030, 0.5, 2.0)
CONTACT_MARGIN = 0.0  # m. MuJoCo adds the margins of both geoms, so a margin would leave gaps between bags.
CONDIM = 3
IMPRATIO = 10.0  # friction impedance ratio, see default_spec() in holdfast.bags.build


@dataclass
class KindInfo:
    """Sampling ranges for one bag kind.

    Lengths in m, mass in kg. l, w, h: side ranges. mass_mean, mass_sd,
    mass_range: truncated normal mass. friction: range of the sliding
    friction coefficient. share_train, share_test: share of the kind in the
    train and test streams. sources: keys of SOURCES.
    """

    l: tuple[float, float]
    w: tuple[float, float]
    h: tuple[float, float]
    mass_mean: float
    mass_sd: float
    mass_range: tuple[float, float]
    friction: tuple[float, float]
    softness: str
    material: str
    handle: bool
    wheels: bool
    special: bool
    share_train: float
    share_test: float
    colors: tuple
    sources: tuple[str, ...]
    notes: str = ""


# Palettes (linear rgb in 0..1) of common luggage colors, chosen by eye.
HARD_COLORS = (
    (0.05, 0.05, 0.06),
    (0.10, 0.11, 0.13),
    (0.55, 0.57, 0.60),
    (0.75, 0.76, 0.78),
    (0.08, 0.13, 0.30),
    (0.12, 0.22, 0.45),
    (0.55, 0.06, 0.07),
    (0.32, 0.05, 0.09),
    (0.05, 0.35, 0.38),
    (0.55, 0.75, 0.68),
    (0.78, 0.62, 0.50),
    (0.85, 0.40, 0.08),
    (0.30, 0.22, 0.45),
    (0.90, 0.88, 0.84),
)
FABRIC_COLORS = (
    (0.04, 0.04, 0.05),
    (0.07, 0.10, 0.20),
    (0.55, 0.06, 0.06),
    (0.85, 0.62, 0.05),
    (0.22, 0.26, 0.15),
    (0.30, 0.31, 0.33),
    (0.80, 0.30, 0.05),
    (0.10, 0.25, 0.40),
    (0.45, 0.10, 0.25),
)
CARDBOARD_COLORS = ((1.0, 1.0, 1.0), (0.92, 0.88, 0.82), (1.0, 0.95, 0.88))

# Friction ranges are EST: no published value was found for a bag sliding on an
# aluminium hold floor. The Engineering ToolBox table [TOOLBOX_FRICTION] gives
# nylon on nylon 0.15 to 0.25 static, polystyrene 0.5 and cotton threads 0.3,
# which led to 0.30 to 0.42 for hard plastic and 0.38 to 0.55 for fabric and
# cardboard. The type mix (train and test shares) is EST: no public count of
# checked bag types was found.
KINDS: dict[str, KindInfo] = {
    # 75 cm class: 75x51x31 [SAMSONITE_L], 75x52x33 [ESSENS75], 76x52x29/32 [SAMSONITE_L].
    "hard_large": KindInfo(
        (0.72, 0.79),
        (0.49, 0.54),
        (0.27, 0.34),
        21.0,
        5.3,
        (6.0, 32.0),
        (0.30, 0.42),
        "rigid",
        "polycarbonate",
        True,
        True,
        False,
        0.24,
        0.17,
        HARD_COLORS,
        ("SAMSONITE_L", "ESSENS75", "ESSENS81"),
    ),
    # 69 cm class. Only the 69 cm height is sourced [ESSENS81 size list], w and h are EST by proportion.
    "hard_medium": KindInfo(
        (0.64, 0.70),
        (0.43, 0.48),
        (0.24, 0.30),
        17.0,
        4.8,
        (4.0, 28.0),
        (0.30, 0.42),
        "rigid",
        "polycarbonate",
        True,
        True,
        False,
        0.26,
        0.26,
        HARD_COLORS,
        ("ESSENS81",),
        "w and h EST",
    ),
    # 55 cm class, checked as a small bag. Cabin guide 56x45x25 [IATA_RULES].
    "hard_small": KindInfo(
        (0.53, 0.58),
        (0.36, 0.42),
        (0.20, 0.25),
        11.0,
        3.5,
        (3.0, 18.0),
        (0.30, 0.42),
        "rigid",
        "polycarbonate",
        True,
        True,
        False,
        0.09,
        0.09,
        HARD_COLORS,
        ("IATA_RULES", "ESSENS81"),
    ),
    # Trunk style deep case, 80x43x37 [ESSENS_TRUNK]. Held out: only in the test split.
    "hard_trunk": KindInfo(
        (0.74, 0.80),
        (0.41, 0.45),
        (0.33, 0.38),
        19.0,
        5.5,
        (6.0, 32.0),
        (0.30, 0.42),
        "rigid",
        "polycarbonate",
        True,
        True,
        False,
        0.0,
        0.07,
        HARD_COLORS,
        ("ESSENS_TRUNK",),
    ),
    # Duffels: 76x46x46 [TNF_XL], 80x48x48 [TNF_XXL], smaller sizes EST.
    "duffel": KindInfo(
        (0.60, 0.80),
        (0.34, 0.48),
        (0.30, 0.46),
        15.0,
        5.8,
        (3.0, 30.0),
        (0.38, 0.55),
        "soft",
        "polyester",
        True,
        False,
        False,
        0.15,
        0.15,
        FABRIC_COLORS,
        ("TNF_XL", "TNF_XXL"),
        "lower sizes EST",
    ),
    # Travel backpack 60 to 80 L, all EST.
    "backpack": KindInfo(
        (0.62, 0.80),
        (0.32, 0.40),
        (0.24, 0.34),
        13.0,
        4.5,
        (3.0, 24.0),
        (0.38, 0.55),
        "soft",
        "nylon",
        True,
        False,
        False,
        0.08,
        0.08,
        FABRIC_COLORS,
        (),
        "all dims EST",
    ),
    # Golf travel cover 132x33x37 [KUBE_GOLF], spread EST. Sports item, 292 cm rule [AA_SPORTS].
    "golf": KindInfo(
        (1.20, 1.34),
        (0.31, 0.36),
        (0.33, 0.40),
        15.0,
        3.5,
        (8.0, 23.0),
        (0.38, 0.55),
        "rigid",
        "polyester",
        True,
        True,
        True,
        0.03,
        0.03,
        FABRIC_COLORS[:3] + FABRIC_COLORS[5:6],
        ("KUBE_GOLF", "AA_SPORTS"),
        "mass EST",
    ),
    # Cartons: 61x46x46 cm box rated to 65 lb gross [UHAUL_BOX], smaller sizes EST.
    "carton": KindInfo(
        (0.40, 0.62),
        (0.30, 0.48),
        (0.28, 0.46),
        17.0,
        6.5,
        (3.0, 29.5),
        (0.40, 0.55),
        "rigid",
        "cardboard",
        False,
        False,
        False,
        0.11,
        0.11,
        CARDBOARD_COLORS,
        ("UHAUL_BOX",),
        "lower sizes EST",
    ),
    # Child car seat in a padded travel bag, all EST.
    "child_seat": KindInfo(
        (0.55, 0.70),
        (0.40, 0.48),
        (0.32, 0.44),
        8.0,
        2.0,
        (3.5, 13.0),
        (0.40, 0.55),
        "rigid",
        "nylon",
        True,
        False,
        False,
        0.04,
        0.04,
        FABRIC_COLORS[:3] + FABRIC_COLORS[5:6],
        (),
        "all values EST",
    ),
}

# The upper 30 percent of each height range is held out for the test split
# (expanded or overfilled bags). Train draws h from the lower 70 percent.
HOLDOUT_H_FRACTION = 0.30
# Mesh design variants. Design 3 is held out for the test split.
TRAIN_DESIGNS = (0, 1, 2)
TEST_DESIGNS = (3,)
# Density bounds (kg/m^3) to keep mass and volume consistent, EST.
DENSITY_MIN = 30.0
DENSITY_MAX = 600.0


@dataclass
class BagSpec:
    """One sampled bag: size, mass, contact settings and visual design.

    split is "train" or "test", uid is the index of the bag in its stream, and
    extra holds "h_frac" (position of h in the full height range of the kind)
    and "size_u" (the uniform draw that set the size).
    """

    kind: str
    dims: tuple[float, float, float]  # l, w, h in m, full bounding box with wheels and handles
    mass: float  # kg
    com_offset: tuple[float, float, float]  # m, from the box center in the bag frame
    friction: float  # sliding friction coefficient
    softness: str  # "rigid" or "soft"
    solref: tuple[float, float]
    solimp: tuple[float, float, float, float, float]
    material: str
    color: tuple[float, float, float]
    design: int
    mesh_path: str  # body OBJ of the visual mesh (built on demand)
    has_handle: bool
    has_wheels: bool
    split: str = "train"
    uid: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def linear_dim(self) -> float:
        """Sum of the three sides (m), the airline size measure."""
        return float(sum(self.dims))

    @property
    def volume(self) -> float:
        """Volume of the bounding box (m^3)."""
        l, w, h = self.dims
        return l * w * h

    def inertia(self) -> np.ndarray:
        """Principal inertia (kg m^2) of a solid box with this mass and dims, about the center of mass."""
        l, w, h = self.dims
        m = self.mass
        return np.array([m * (w * w + h * h), m * (l * l + h * h), m * (l * l + w * w)]) / 12.0

    def to_dict(self) -> dict:
        """All fields as a plain dict."""
        return asdict(self)


def _trunc_normal(rng, mean, sd, lo, hi):
    """Normal draw cut to [lo, hi] by rejection (100 tries, then the clipped mean)."""
    for _ in range(100):
        x = rng.normal(mean, sd)
        if lo <= x <= hi:
            return float(x)
    return float(np.clip(mean, lo, hi))


def _shares(split: str):
    """Kind names and their normalized sampling shares for a split."""
    kinds = list(KINDS)
    p = np.array([KINDS[k].share_test if split == "test" else KINDS[k].share_train for k in kinds])
    return kinds, p / p.sum()


def make_bag(rng: np.random.Generator, kind: str, split: str = "train", uid: int = 0) -> BagSpec:
    """Sample one bag of a kind for a split.

    Sides that break the airline limits (158 cm sum and 91.5 cm longest side
    for a standard bag, 292 cm sum for sports items) are shrunk by one common
    factor, and all sides are rounded down to 0.1 mm so the limits still hold.
    The mass is a truncated normal, also bounded by the density limits.
    """
    info = KINDS[kind]
    u = rng.random()
    # sizes move together: a bigger case is longer, wider and a bit deeper
    l = info.l[0] + (info.l[1] - info.l[0]) * u
    w = info.w[0] + (info.w[1] - info.w[0]) * float(np.clip(u + rng.normal(0, 0.25), 0, 1))
    h_lo, h_hi = info.h
    cut = h_lo + (1 - HOLDOUT_H_FRACTION) * (h_hi - h_lo)
    if split == "test":
        h = rng.uniform(cut, h_hi)
    else:
        h = rng.uniform(h_lo, cut)
    h_frac = (h - h_lo) / (h_hi - h_lo)
    dims = np.array([l, w, h])
    limit = SPECIAL_LINEAR_MAX if info.special else STANDARD_LINEAR_MAX
    if dims.sum() > limit:
        dims *= limit / dims.sum()
    if not info.special and dims.max() > STANDARD_LONGEST_MAX:
        dims *= STANDARD_LONGEST_MAX / dims.max()
    dims = tuple(float(np.floor(d * 1e4) / 1e4) for d in dims)  # round down so the limits still hold
    vol = dims[0] * dims[1] * dims[2]
    m_lo = max(info.mass_range[0], MASS_MIN, DENSITY_MIN * vol)
    m_hi = min(info.mass_range[1], MASS_MAX, DENSITY_MAX * vol)
    mass = _trunc_normal(rng, info.mass_mean, info.mass_sd, m_lo, m_hi)
    # center of mass: contents shift inside the bag (EST, up to 8 percent of each side)
    com = rng.uniform(-0.08, 0.08, 3) * np.array(dims)
    if info.wheels and kind.startswith("hard"):
        com[0] -= 0.02  # wheels and trolley tubes sit low (EST)
    friction = float(rng.uniform(*info.friction))
    designs = TEST_DESIGNS if split == "test" else TRAIN_DESIGNS
    design = int(rng.choice(designs))
    color = tuple(float(c) for c in info.colors[int(rng.integers(len(info.colors)))])
    soft = info.softness == "soft"
    mesh_dir_path = meshes.manifest_path(kind, dims, design).with_suffix("")
    return BagSpec(
        kind=kind,
        dims=dims,
        mass=round(mass, 3),
        com_offset=tuple(float(round(c, 4)) for c in com),
        friction=round(friction, 3),
        softness=info.softness,
        solref=SOFT_SOLREF if soft else RIGID_SOLREF,
        solimp=SOFT_SOLIMP if soft else RIGID_SOLIMP,
        material=info.material,
        color=color,
        design=design,
        mesh_path=str(mesh_dir_path) + "_body.obj",
        has_handle=info.handle,
        has_wheels=info.wheels,
        split=split,
        uid=uid,
        extra={"h_frac": round(float(h_frac), 4), "size_u": round(float(u), 4)},
    )


def sample_bags(rng: np.random.Generator, n: int, split: str = "train") -> list[BagSpec]:
    """Draw n bags for the given split ("train" or "test"). rng is a numpy Generator or an integer seed."""
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    if isinstance(rng, (int, np.integer)):
        rng = np.random.default_rng(int(rng))
    kinds, p = _shares(split)
    out = []
    for i in range(n):
        kind = kinds[int(rng.choice(len(kinds), p=p))]
        out.append(make_bag(rng, kind, split, uid=i))
    return out


def example_bag(kind: str, split: str = "train", seed: int = 0, design: Optional[int] = None) -> BagSpec:
    """One bag of a given kind from a seed, with an optional mesh design override (for lineups and tests)."""
    rng = np.random.default_rng(seed)
    bag = make_bag(rng, kind, split)
    if design is not None and design != bag.design:
        bag.design = int(design)
        bag.mesh_path = str(meshes.manifest_path(kind, bag.dims, bag.design).with_suffix("")) + "_body.obj"
    return bag
