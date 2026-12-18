#!/usr/bin/env python3
"""
Global Priority-Ordered Cross-Prop Spatial Deconfliction Engine.

Prevents sidewalk urban props synthesized by independent MapBuilder generators
(trees + granite tree pits, street lamps, fire hydrants, benches, trash bins,
planters, bus stops, traffic signs, traffic lights, and dead-end bollards) from
ever overlapping each other's physical 3D footprints.

Design:
  1. Seeds immovable road-safety infrastructure (traffic lights, traffic signs,
     dead-end bollards) into a 2D spatial hash with exact footprint radii.
  2. Processes all HISM prop placements in strict urban priority order:
       busstop -> tree -> lamp -> hydrant -> bench -> bin -> bush_pot -> other
  3. Whenever a lower-priority prop's horizontal footprint overlaps a placed
     higher-priority item (e.g. a bench colliding with a tree's 2.10 x 1.56 m
     granite tree pit, or a hydrant/bin colliding with a lamp pole), it first
     attempts a longitudinal sidewalk-tangent nudge (re-validated against
     roadways, intersections, buildings, water, and all placed props) so urban
     street furniture shifts naturally down the sidewalk rather than disappearing.
  4. Only if no clean nearby sidewalk position exists is the colliding prop dropped.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence


# Physical horizontal footprint clearance radius per category (meters).
# Two items A and B conflict iff hypot(xa - xb, ya - yb) < (radius[A] + radius[B]).
# Notably:
#   tree (1.30) + bench (1.05) = 2.35 m -> clears full 2.10 x 1.56 m granite tree pit!
#   lamp (0.55) + hydrant (0.50) = 1.05 m
#   lamp (0.55) + bin (0.50) = 1.05 m
#   traffic_sign (0.80) + lamp (0.55) = 1.35 m
#   traffic_light (0.85) + lamp (0.55) = 1.40 m
PROP_FOOTPRINT_RADII: dict[str, float] = {
    "traffic_light": 0.85,
    "traffic_sign":  0.80,
    "bollard":       0.50,
    "busstop":       1.85,
    "tree":          1.30,
    "lamp":          0.55,
    "hydrant":       0.50,
    "bench":         1.05,
    "bin":           0.50,
    "bush_pot":      0.70,
    "parked_car":    1.60,
    "other":         0.60,
}

# Strict resolution priority (lower integer = higher priority, stays fixed first).
PROP_PRIORITY: dict[str, int] = {
    "busstop":    1,
    "tree":       2,
    "lamp":       3,
    "hydrant":    4,
    "bench":      5,
    "bin":        6,
    "bush_pot":   7,
    "other":      8,
    "parked_car": 9,
}

# Candidate longitudinal nudge offsets (meters along local road tangent) per category.
NUDGE_OFFSETS_M: dict[str, tuple[float, ...]] = {
    "busstop":    (),
    "tree":       (),
    "lamp":       (2.5, -2.5, 4.5, -4.5, 6.5, -6.5),
    "hydrant":    (2.5, -2.5, 4.5, -4.5, 7.0, -7.0),
    "bench":      (3.5, -3.5, 5.5, -5.5, 8.0, -8.0),
    "bin":        (2.5, -2.5, 4.5, -4.5, 7.0, -7.0),
    "bush_pot":   (2.5, -2.5, 4.5, -4.5),
    "other":      (2.5, -2.5, 4.5, -4.5),
    "parked_car": (),
}

_CAR_HINTS = (
    "/vehicles/", "vehicle", "audi", "tesla", "mercedes", "nissan", "bmw",
    "mini", "jeep", "ford", "toyota", "volkswagen", "citroen", "seat",
    "lincoln", "chevrolet", "dodge", "mustang", "charger", "prius",
)


def classify_prop_asset(asset_path: str) -> str:
    """Classifies a CARLA static mesh asset path into a prop deconfliction category."""
    al = str(asset_path or "").lower()
    if "busstop" in al:
        return "busstop"
    if "streetlight" in al:
        return "lamp"
    if "hydrant" in al or "hdrant" in al:
        return "hydrant"
    if "bench" in al:
        return "bench"
    if "trash" in al or "wastebin" in al or "garbage" in al:
        return "bin"
    if "plantpot" in al or "shrub" in al or "bush" in al or "fern" in al or "flower" in al:
        return "bush_pot"
    if "/trees/" in al or "/vegetation/" in al:
        return "tree"
    if any(tok in al for tok in _CAR_HINTS):
        return "parked_car"
    return "other"


class _SpatialHash2D:
    def __init__(self, cell_size: float = 5.0):
        self.cell_size = float(cell_size)
        self._cells: dict[tuple[int, int], list[tuple[float, float, float, str]]] = {}

    def _cell(self, x: float, y: float) -> tuple[int, int]:
        return (int(math.floor(x / self.cell_size)), int(math.floor(y / self.cell_size)))

    def insert(self, x: float, y: float, radius: float, cat: str) -> None:
        self._cells.setdefault(self._cell(x, y), []).append((x, y, radius, cat))

    def has_conflict(self, x: float, y: float, radius: float, cat: str) -> bool:
        gx, gy = self._cell(x, y)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for ox, oy, orad, ocat in self._cells.get((gx + dx, gy + dy), ()):
                    # Allow dense tree groves / park pairs and parked car rows naturally
                    if cat == "tree" and ocat == "tree":
                        continue
                    if cat == "parked_car" and ocat == "parked_car":
                        continue
                    thresh = radius + orad
                    ddx = x - ox
                    ddy = y - oy
                    if ddx * ddx + ddy * ddy < thresh * thresh:
                        return True
        return False


def deconflict_prop_placements(
    prop_placements: list[dict[str, Any]],
    fixed_obstacles: Sequence[tuple[float, float, str]] = (),
    tangent_fn: Callable[[float, float], tuple[float, float] | None] | None = None,
    validate_nudge_fn: Callable[[float, float, float, float, str], tuple[bool, float | None]] | None = None,
    radii: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    Mutates `prop_placements` in-place so zero lower-priority HISM props overlap
    immovable road infrastructure or higher-priority props.

    Parameters
    ----------
    prop_placements : list of {"asset_path": str, "transforms": list[dict]}
        HISM placement groups already validated against roadways/bridges/buildings.
    fixed_obstacles : sequence of (x, y, category)
        Immovable infrastructure coordinates: e.g. traffic_light, traffic_sign, bollard.
    tangent_fn : (x, y) -> (tx, ty) | None
        Optional unit road/sidewalk longitudinal tangent vector for nudging.
    validate_nudge_fn : (orig_x, orig_y, cand_x, cand_y, asset_path) -> (ok, z_snap | None)
        Optional validator ensuring nudged coordinates remain on a legal sidewalk on the
        same corridor, clear of roadways, intersections, buildings, water, and viaducts.
    radii : optional override mapping category -> footprint radius in meters.

    Returns
    -------
    Summary metrics dict (`kept`, `nudged`, `dropped`, `by_category`).
    """
    rad_map = dict(PROP_FOOTPRINT_RADII)
    if radii:
        rad_map.update(radii)

    grid = _SpatialHash2D(cell_size=5.0)
    for fx, fy, fcat in fixed_obstacles:
        fr = float(rad_map.get(fcat, 0.60))
        grid.insert(float(fx), float(fy), fr, str(fcat))

    # Build group index ordered by priority tier (preserving relative order within same tier)
    indexed_groups: list[tuple[int, int, str, dict[str, Any]]] = []
    for g_idx, grp in enumerate(prop_placements):
        ap = str(grp.get("asset_path", ""))
        cat = classify_prop_asset(ap)
        prio = PROP_PRIORITY.get(cat, 8)
        indexed_groups.append((prio, g_idx, cat, grp))
    indexed_groups.sort(key=lambda item: (item[0], item[1]))

    total_kept = 0
    total_nudged = 0
    total_dropped = 0
    by_cat: dict[str, dict[str, int]] = {}

    for _, _, cat, grp in indexed_groups:
        ap = str(grp.get("asset_path", ""))
        r_prop = float(rad_map.get(cat, 0.60))
        nudge_steps = NUDGE_OFFSETS_M.get(cat, ())
        stats = by_cat.setdefault(cat, {"kept": 0, "nudged": 0, "dropped": 0})
        new_tfs: list[dict[str, Any]] = []

        for tf in grp.get("transforms", []):
            loc = tf.get("location")
            if not loc or len(loc) < 3:
                continue
            px, py, pz = float(loc[0]), float(loc[1]), float(loc[2])

            if not grid.has_conflict(px, py, r_prop, cat):
                grid.insert(px, py, r_prop, cat)
                new_tfs.append(tf)
                total_kept += 1
                stats["kept"] += 1
                continue

            # Try longitudinal sidewalk-tangent nudges before dropping
            placed_nudged = False
            if nudge_steps and tangent_fn is not None:
                tang = tangent_fn(px, py)
                if tang is not None:
                    tx, ty = float(tang[0]), float(tang[1])
                    tn = math.hypot(tx, ty)
                    if tn > 1e-6:
                        tx /= tn
                        ty /= tn
                        for off in nudge_steps:
                            nx = px + tx * off
                            ny = py + ty * off
                            if grid.has_conflict(nx, ny, r_prop, cat):
                                continue
                            z_new = pz
                            if validate_nudge_fn is not None:
                                ok, z_cand = validate_nudge_fn(px, py, nx, ny, ap)
                                if not ok:
                                    continue
                                if z_cand is not None:
                                    z_new = float(z_cand)
                            tf_copy = dict(tf)
                            tf_copy["location"] = [round(nx, 3), round(ny, 3), round(z_new, 3)]
                            grid.insert(nx, ny, r_prop, cat)
                            new_tfs.append(tf_copy)
                            total_nudged += 1
                            stats["nudged"] += 1
                            placed_nudged = True
                            break

            if not placed_nudged:
                total_dropped += 1
                stats["dropped"] += 1

        grp["transforms"] = new_tfs

    return {
        "kept": total_kept,
        "nudged": total_nudged,
        "dropped": total_dropped,
        "by_category": by_cat,
    }
