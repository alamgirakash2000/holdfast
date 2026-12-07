"""Geometry of the bulk cargo holds used in HoldFast.

Frame (shared by all modules): x = 0 at the door-side end of the section to be
filled and +x toward the deep end wall, y = 0 on the aircraft centerline with
+y to the left when looking toward +x, z = 0 on the top of the cargo floor.

Each hold is modeled as a straight (prismatic) tube with a flat floor, a flat
ceiling and two side walls that follow a circular arc from the floor edge up to
the ceiling corner. The hold runs from x = -bay_length to x = section_length.
The door bay (x < 0) holds the side cargo door, and the section to be filled
(0 <= x <= section_length) ends at the deep end wall. The door-side end of the
section (x = 0) is open toward the door bay.

Every number has a status in `status`: "sourced" means it comes from a
document listed in `sources`, "read" means the number is printed in a source
figure but the figure does not label it, so its meaning is an interpretation,
and "estimated" means it is a modeling choice (the reason is in `notes`).
Lengths are in m.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

URL_A320_AC = "https://aircraft.airbus.com/sites/g/files/jlcbta126/files/2024-06/AC_A320_0624.pdf"
URL_ETIHAD = (
    "https://www.etihad.com/content/dam/eag/etihadairways/etihadcom/2025/pdf/medical/cargo-hold-information-36.pdf"
)
URL_URAL_A320 = "https://cargo.uralairlines.ru/en/planes/airbus-a320"
URL_JETBLUE = "https://jetblue.com/magnoliaauthor/dam/ui-assets/p/Maximum_Dimension_Guide-A320-and-A321-5.pdf"
URL_B737MAX_AC = "https://www.boeing.com/content/dam/boeing/v2/airports/acaps/737MAX_RevK.pdf"
URL_B737NG_AC = "https://www.boeing.com/content/dam/boeing/v2/airports/acaps/737NG_REV_C.pdf"
URL_POLAR_737 = "https://www.polaraircargo.com/wp-content/uploads/2019/04/737-800BCF_A4OneSheet_final.pdf"
URL_A220_AC = "https://aircraft.airbus.com/sites/g/files/jlcbta126/files/2023-11/A220-300APP-Issue031-00-19Oct2023.pdf"
URL_A220_ACP = "https://aircraft.airbus.com/sites/g/files/jlcbta126/files/2025-05/A220-ACP-Issue009-00-24Apr2025.PDF"

INCH = 0.0254  # m


def arc_wall(floor_width: float, top_width: float, height: float, radius: float, n_seg: int = 5):
    """Points of the right (+y) side wall, from the floor edge to the ceiling corner.

    The points lie on a circle of the given radius that bulges outward, split
    into n_seg segments. Returns a list of (y, z) tuples in m. Raises
    ValueError if the radius is too small for the chord.
    """
    p0 = np.array([floor_width / 2.0, 0.0])
    p1 = np.array([top_width / 2.0, height])
    c = p1 - p0
    chord = float(np.linalg.norm(c))
    if radius < chord / 2.0:
        raise ValueError(f"radius {radius} too small for chord {chord}")
    mid = 0.5 * (p0 + p1)
    h = np.sqrt(radius * radius - (chord / 2.0) ** 2)
    normal = np.array([-c[1], c[0]]) / chord  # points inboard and up
    center = mid + h * normal
    a0 = np.arctan2(p0[1] - center[1], p0[0] - center[0])
    a1 = np.arctan2(p1[1] - center[1], p1[0] - center[0])
    ang = np.linspace(a0, a1, n_seg + 1)
    pts = np.stack([center[0] + radius * np.cos(ang), center[1] + radius * np.sin(ang)], axis=1)
    pts[0] = p0
    pts[-1] = p1
    return [tuple(map(float, p)) for p in pts]


def section_polygon(right_wall):
    """Closed, counter-clockwise (y, z) cross-section polygon from the right wall chain.

    Order: floor from -y to +y, right wall up, ceiling from +y to -y, left wall down.
    """
    left = [(-y, z) for (y, z) in reversed(right_wall)]
    return [(-right_wall[0][0], 0.0)] + list(right_wall) + left[:-1]


def polygon_area(poly) -> float:
    """Area of a closed (y, z) polygon (shoelace formula), in m^2."""
    p = np.asarray(poly, float)
    y, z = p[:, 0], p[:, 1]
    return float(0.5 * abs(np.dot(y, np.roll(z, -1)) - np.dot(z, np.roll(y, -1))))


@dataclass(frozen=True)
class HoldSpec:
    """Geometry of one hold in the frame of the module docstring, with sources, status and notes per value."""

    name: str
    aircraft: str
    compartment: str
    section_length: float  # m, length of the section to fill (0 <= x <= L)
    bay_length: float  # m, door bay in front of the section (-bay <= x < 0)
    height: float  # m, usable height floor to ceiling
    floor_width: float  # m
    top_width: float  # m, width at the ceiling
    wall_radius: float  # m, radius of the side wall arc
    polygon: tuple  # ((y, z), ...) closed counter-clockwise, symmetric
    door_width: float  # m, clear opening along x
    door_height: float  # m, clear opening along z
    door_x: float  # m, x of the door center (inside the bay, so < 0)
    door_sill: float  # m, z of the bottom of the door opening
    door_side: int  # +1 if the door is in the +y wall
    compartment_length: float  # m, full compartment length in the source
    floor_load: str  # free text with sources
    sources: tuple  # URLs
    status: dict = field(default_factory=dict)  # field name -> sourced / read / estimated
    notes: dict = field(default_factory=dict)  # field name -> short explanation
    kind: str = "aircraft"  # "aircraft": side door in the +y or -y wall

    # ------------------------------------------------------------------ helpers
    @property
    def door_position(self):
        """(x center, side, sill z) of the door opening."""
        return (self.door_x, self.door_side, self.door_sill)

    @property
    def right_wall(self):
        """Right (+y) wall chain from the floor edge to the ceiling corner."""
        n = len(self.polygon) // 2 + 1
        return [tuple(p) for p in self.polygon[1:n]]

    @property
    def x_min(self) -> float:
        """x of the door-side end of the hold (start of the door bay), m."""
        return -self.bay_length

    @property
    def x_max(self) -> float:
        """x of the deep end wall, m."""
        return self.section_length

    @property
    def area(self) -> float:
        """Cross-section area, m^2."""
        return polygon_area(self.polygon)

    def half_width_at(self, z):
        """Half width of the cross-section at height z (0 outside 0..height)."""
        chain = np.asarray(self.right_wall, float)
        z = np.asarray(z, float)
        out = np.interp(z, chain[:, 1], chain[:, 0])
        return np.where((z < 0.0) | (z > self.height + 1e-12), 0.0, out)

    def width_at(self, z):
        """Full width of the cross-section at height z (0 outside 0..height)."""
        w = 2.0 * self.half_width_at(z)
        return float(w) if np.ndim(w) == 0 else w


def _make(
    name,
    aircraft,
    compartment,
    *,
    F,
    D,
    H,
    R,
    L,
    door_w,
    door_h,
    door_sill,
    compartment_length,
    floor_load,
    sources,
    status,
    notes,
    door_side=1,
    fwd_margin=0.15,
    aft_margin=0.10,
    n_seg=5,
):
    """Build a HoldSpec from the section numbers.

    F: floor width, D: ceiling width, H: height, R: wall arc radius, L:
    section length (all m). The door bay is the door width plus fwd_margin in
    front of the door and aft_margin behind it, and the door sits in the bay
    next to the section.
    """
    wall = arc_wall(F, D, H, R, n_seg)
    poly = tuple(section_polygon(wall))
    bay = fwd_margin + door_w + aft_margin
    door_x = -aft_margin - door_w / 2.0
    status = dict(status)
    notes = dict(notes)
    status.setdefault("bay_length", "estimated")
    status.setdefault("door_x", "estimated")
    notes.setdefault("bay_length", f"door width plus {fwd_margin} m in front of the door and {aft_margin} m behind it")
    notes.setdefault(
        "door_x", "the door is placed at the door-side end of the compartment, as in the source side views"
    )
    notes.setdefault(
        "polygon", "flat floor, flat ceiling and arc side walls through the floor edge and the ceiling corner"
    )
    return HoldSpec(
        name=name,
        aircraft=aircraft,
        compartment=compartment,
        section_length=L,
        bay_length=bay,
        height=H,
        floor_width=F,
        top_width=D,
        wall_radius=R,
        polygon=poly,
        door_width=door_w,
        door_height=door_h,
        door_x=door_x,
        door_sill=door_sill,
        door_side=door_side,
        compartment_length=compartment_length,
        floor_load=floor_load,
        sources=tuple(sources),
        status=status,
        notes=notes,
    )


# ---------------------------------------------------------------------- A320
A320_AFT = _make(
    "a320_aft",
    "Airbus A320 (ceo and neo)",
    "aft cargo compartment (compartments 3 and 4), bulk loaded",
    F=1.43,
    D=3.10,
    H=1.24,
    R=1.57,
    L=6.55 - (0.15 + 1.82 + 0.10),
    door_w=1.82,
    door_h=1.23,
    door_sill=0.0,
    compartment_length=6.55,
    floor_load=(
        "JetBlue lists 138 lb/ft2 (674 kg/m2) for the forward and rear holds and 150 lb/ft2 for "
        "the bulk hold. Ural Airlines lists 600 kg/m2 and 2426 kg (compartment 3) and 2110 kg "
        "(compartment 4) as maximum payloads."
    ),
    sources=[URL_A320_AC, URL_ETIHAD, URL_URAL_A320, URL_JETBLUE],
    status={
        "compartment_length": "sourced",
        "height": "sourced",
        "floor_width": "read",
        "top_width": "estimated",
        "wall_radius": "estimated",
        "door_width": "sourced",
        "door_height": "sourced",
        "door_sill": "estimated",
        "section_length": "estimated",
    },
    notes={
        "compartment_length": "Etihad lists the A320 aft hold as 6.55 m long. The Airbus figure gives 9.8 m for "
        "the aft plus bulk compartments, and Etihad gives 3.24 m for the bulk one, which agrees.",
        "height": "Etihad lists 1.24 m. The Airbus aft door figure gives a 1.23 m door height.",
        "floor_width": "Etihad lists a hold width of 1.43 m, read here as the flat floor width.",
        "top_width": "The ceiling width is solved so that it gives the Airbus water volume of the aft compartment "
        "(20.77 m3) over 6.55 m, that is 3.17 m2 of cross-section, with the arc radius below.",
        "wall_radius": "Borrowed from the A220 figure (61.69 in), since no A320 value was found.",
        "door_width": "Airbus aft door figure: 1.82 m wide and 1.23 m high. Ural Airlines and Etihad agree.",
        "door_sill": "The door is as tall as the hold, so its sill is on the floor.",
        "section_length": "Compartment length minus the door bay.",
        "door_from_nose": "22.69 m from the nose (Airbus aft cargo door figure).",
    },
)

# ---------------------------------------------------------------------- 737
B737_AFT = _make(
    "b737_aft",
    "Boeing 737-800 / 737-8",
    "aft cargo compartment, bulk loaded",
    F=48 * INCH,
    D=(9 * 12 + 7) * INCH,
    H=(3 * 12 + 11) * INCH,
    R=1.57,
    L=7.0,
    door_w=48 * INCH,
    door_h=33 * INCH,
    door_sill=0.10,
    compartment_length=(35 * 12 + 9) * INCH,
    floor_load="No floor load limit is given in the Boeing airport planning documents that were used.",
    sources=[URL_B737MAX_AC, URL_B737NG_AC, URL_POLAR_737],
    status={
        "compartment_length": "sourced",
        "height": "read",
        "floor_width": "read",
        "top_width": "read",
        "wall_radius": "estimated",
        "door_width": "sourced",
        "door_height": "sourced",
        "door_sill": "estimated",
        "section_length": "estimated",
    },
    notes={
        "compartment_length": "Boeing 737 MAX document, section 2.6.1: aft compartment 35 ft 9 in (10.90 m) for the "
        "737-8, which has the 737-800 fuselage length.",
        "height": "Section 2.6.1, SECT A-A, aft compartment at its forward bulkhead: E = 3 ft 11 in (1.19 m). "
        "E is read as the height, D as the ceiling width and F as the floor width.",
        "floor_width": "SECT A-A: F = 4 ft 0 in (1.22 m), the same at both ends of both compartments.",
        "top_width": "SECT A-A: D = 9 ft 7 in (2.92 m) at the forward bulkhead of the aft compartment.",
        "wall_radius": "Borrowed from the A220 figure (61.69 in). Both fuselages are about 3.7 m wide.",
        "door_width": "Section 2.7.7: aft cargo door clear opening 33 x 48 in (0.84 x 1.22 m).",
        "door_sill": "Not given. The sill is set 0.10 m above the floor as a raised lip.",
        "section_length": "At the aft bulkhead the source gives E = 1 ft 11 in (0.59 m) and D = 6 ft 10 in "
        "(2.08 m), so the floor rises near the aft end. The usable volume (883 ft3, 25.0 m3) "
        "fits a constant section for about 8.5 m if usable volume is about 0.88 of the "
        "geometric volume, as for the A320. The model keeps 7.0 m behind the door bay.",
        "door_from_nose": "27.97 m from the nose for the 737-8 (section 2.7.1).",
    },
)

# ---------------------------------------------------------------------- A220
A220_AFT = _make(
    "a220_aft",
    "Airbus A220-300",
    "aft cargo compartment, bulk loaded",
    F=33.30 * INCH,
    D=88.17 * INCH,
    H=41.42 * INCH,
    R=61.69 * INCH,
    L=5.2,
    door_w=1.10,
    door_h=0.81,
    door_sill=0.10,
    compartment_length=329.48 * INCH,
    floor_load=(
        "Airbus A220-300 document, Table 8: aft compartment maximum load 5746 lb (2606 kg), "
        "both compartments together 11139 lb (5052 kg). The A220 ACP gives a floor rating of "
        "350 kg/m (235 lb/ft) as a running load."
    ),
    sources=[URL_A220_AC, URL_A220_ACP],
    status={
        "compartment_length": "sourced",
        "height": "read",
        "floor_width": "read",
        "top_width": "read",
        "wall_radius": "read",
        "door_width": "sourced",
        "door_height": "sourced",
        "door_sill": "estimated",
        "section_length": "estimated",
    },
    notes={
        "compartment_length": "Figure 8 sheet 1: FS995.47 to FS1324.95, 329.48 in (8.37 m).",
        "height": "Figure 8 sheet 3, section A-A: 41.42 in (1.05 m).",
        "floor_width": "Figure 8 sheet 3: 33.30 in (0.85 m), shown in both sections A-A and B-B. With this reading "
        "the section area (1.84 m2) times the length gives 15.4 m3, between the usable volume "
        "(14.81 m3) and the maximum wet volume (17.75 m3, A220 ACP).",
        "top_width": "Figure 8 sheet 3, section A-A: 88.17 in (2.24 m).",
        "wall_radius": "Figure 8 sheet 3, section A-A: radius 61.69 in (1.57 m).",
        "door_width": "Table 9: cargo doors 3 ft 8 in (1.1 m) wide and 2 ft 8 in (0.81 m) high.",
        "door_sill": "Not given above the floor. The sill is set 0.10 m above the floor as a raised lip.",
        "section_length": "Section B-B shows the aft end lower (29.03 in, 0.74 m) and narrower (78.22 in, 1.99 m). "
        "Matching the 14.81 m3 usable volume puts about 1.7 m of taper at the aft end, so the model keeps "
        "5.2 m behind the door bay.",
    },
)


# ---------------------------------------------------------------------- A321neo
# Airbus A321 Aircraft Characteristics, Airport and Maintenance Planning (AC),
# Rev Mar 01/22: 2-1-1 page 5 (aft compartment water volume 25.69 m3, forward
# 25.42 m3), 2-6-0 page 2 (forward compartment 8.15 m) and 2-7-0 pages 12 and
# 13 (aft cargo door clear opening 1.82 m wide and 1.23 m high). The A321 has
# the A320 fuselage and lower deck, so the cross-section is the A320 one.
URL_A321_AC = "https://aviation.hawaii.gov/wp-content/uploads/2025/06/Airbus-techdata-AC_A321_0322-2.pdf"

A321_WATER_VOLUME_AFT = 25.69  # m3, AC 2-1-1 page 5
A321_DOOR_W, A321_DOOR_H = 1.82, 1.23  # m, AC 2-7-0 page 12
# The A321 has the A320 fuselage and lower deck (same LD3-45 containers), so
# the cross-section is the A320 one (A320_AFT: floor 1.43 m, height
# 1.24 m, ceiling 3.10 m, wall radius 1.57 m, 3.175 m2). Check against the
# A321 forward compartment: 25.42 m3 / 8.15 m = 3.119 m2, 1.8 % below.
_F, _D, _H, _R = A320_AFT.floor_width, A320_AFT.top_width, A320_AFT.height, A320_AFT.wall_radius
A321_COMPARTMENT_LENGTH = round(A321_WATER_VOLUME_AFT / A320_AFT.area, 3)  # 8.09 m
_A321_BAY = 0.15 + A321_DOOR_W + 0.10

A321_AFT = _make(
    "a321_aft",
    "Airbus A321neo",
    "aft cargo compartment, bulk loaded",
    F=_F,
    D=_D,
    H=_H,
    R=_R,
    L=round(A321_COMPARTMENT_LENGTH - _A321_BAY, 3),
    door_w=A321_DOOR_W,
    door_h=A321_DOOR_H,
    door_sill=0.0,
    compartment_length=A321_COMPARTMENT_LENGTH,
    floor_load="Not used by the benchmark (bags only).",
    sources=[URL_A321_AC, URL_A320_AC, URL_ETIHAD],
    status={
        "compartment_length": "read",
        "height": "sourced",
        "floor_width": "read",
        "top_width": "estimated",
        "wall_radius": "estimated",
        "door_width": "sourced",
        "door_height": "sourced",
        "door_sill": "estimated",
        "section_length": "estimated",
    },
    notes={
        "cross_section": "A320 family fuselage: the cross-section of specs.A320_AFT (3.175 m2). The A321 forward "
        "compartment gives 25.42 m3 / 8.15 m = 3.119 m2 (1.8 % below), which supports it.",
        "compartment_length": "Water volume of the aft compartment (25.69 m3, AC 2-1-1 page 5) over the "
        "cross-section: 8.09 m. The AC figure 2-6-0-991-004 prints 11.4 m next to the aft "
        "compartment, but 25.69 m3 / 11.4 m = 2.25 m2 would not hold the LD3-45 containers "
        "of that compartment. With the bulk compartment added (33.45 m3 / 11.4 m = 2.93 m2) "
        "it is close, so 11.4 m is read as the aft plus bulk span.",
        "door_width": "AC 2-7-0 page 12, figure 2-7-0-991-038: aft cargo door 1.82 m wide, 1.23 m high.",
        "door_sill": "The door is as tall as the hold (as for the A320), so the sill is on the floor.",
        "section_length": "Compartment length minus the door bay (0.15 + 1.82 + 0.10 m).",
    },
)

HOLDS: dict[str, HoldSpec] = {h.name: h for h in (A320_AFT, B737_AFT, A220_AFT, A321_AFT)}
