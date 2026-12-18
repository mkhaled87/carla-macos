#!/usr/bin/env python3
"""Offline unit tests for Util/MapBuilder/prop_deconflict.py."""

import math
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[3]
MAP_BUILDER_DIR = REPO_ROOT / "Util" / "MapBuilder"
if str(MAP_BUILDER_DIR) not in sys.path:
    sys.path.insert(0, str(MAP_BUILDER_DIR))

import prop_deconflict as pd  # noqa: E402


class TestPropDeconflict(unittest.TestCase):
    def test_bench_in_tree_pit_nudges_along_sidewalk_outside_pit(self):
        props = [
            {
                "asset_path": "/Game/Carla/Static/Vegetation/Trees/SM_Maple01_M_B.SM_Maple01_M_B",
                "transforms": [{"location": [559.57, 268.69, 0.15], "rotation": [0.0, 0.0, 0.0]}],
            },
            {
                "asset_path": "/Game/Carla/Static/StreetFurniture/SM_Bench01.SM_Bench01",
                "transforms": [{"location": [559.51, 268.55, 0.15], "rotation": [0.0, 20.0, 0.0]}],
            },
        ]
        res = pd.deconflict_prop_placements(
            props,
            tangent_fn=lambda x, y: (1.0, 0.0),
            validate_nudge_fn=lambda ox, oy, nx, ny, ap: (True, 0.152),
        )
        self.assertEqual(res["kept"], 1)
        self.assertEqual(res["nudged"], 1)
        self.assertEqual(res["dropped"], 0)
        tree_loc = props[0]["transforms"][0]["location"]
        bench_loc = props[1]["transforms"][0]["location"]
        # Tree must remain fixed at its original position
        self.assertAlmostEqual(tree_loc[0], 559.57, places=2)
        # Bench must be nudged clear of the full 2.10 x 1.56 m granite tree pit (>= 2.35 m)
        dist = math.hypot(bench_loc[0] - tree_loc[0], bench_loc[1] - tree_loc[1])
        self.assertGreaterEqual(dist, 2.35)

    def test_lamp_hydrant_bin_and_fixed_traffic_sign_all_deconflict_cleanly(self):
        props = [
            {
                "asset_path": "/Game/Carla/Static/StreetFurniture/SM_StreetLight01.SM_StreetLight01",
                "transforms": [{"location": [10.0, 0.0, 0.15], "rotation": [0.0, 0.0, 0.0]}],
            },
            {
                "asset_path": "/Game/Carla/Static/StreetFurniture/SM_FireHdrant.SM_FireHdrant",
                "transforms": [{"location": [10.05, 0.0, 0.15], "rotation": [0.0, 0.0, 0.0]}],
            },
            {
                "asset_path": "/Game/Carla/Static/StreetFurniture/SM_TrashCan01.SM_TrashCan01",
                "transforms": [{"location": [10.0, 0.05, 0.15], "rotation": [0.0, 0.0, 0.0]}],
            },
        ]
        fixed = [(10.0, 0.0, "traffic_sign")]
        res = pd.deconflict_prop_placements(
            props,
            fixed_obstacles=fixed,
            tangent_fn=lambda x, y: (1.0, 0.0),
            validate_nudge_fn=lambda ox, oy, nx, ny, ap: (True, 0.152),
        )
        self.assertEqual(res["dropped"], 0)
        # All 3 props should survive at distinct clear positions away from traffic sign at (10, 0)
        final_pts = []
        for g in props:
            self.assertEqual(len(g["transforms"]), 1)
            loc = g["transforms"][0]["location"]
            cat = pd.classify_prop_asset(g["asset_path"])
            r = pd.PROP_FOOTPRINT_RADII[cat]
            # Must clear fixed traffic sign
            self.assertGreaterEqual(math.hypot(loc[0] - 10.0, loc[1] - 0.0), r + pd.PROP_FOOTPRINT_RADII["traffic_sign"])
            final_pts.append((loc[0], loc[1], r))
        # Must clear each other
        for i in range(len(final_pts)):
            for j in range(i + 1, len(final_pts)):
                d = math.hypot(final_pts[i][0] - final_pts[j][0], final_pts[i][1] - final_pts[j][1])
                self.assertGreaterEqual(d, final_pts[i][2] + final_pts[j][2] - 1e-3)

    def test_blocked_nudge_falls_back_to_opposite_direction_or_drops(self):
        props = [
            {
                "asset_path": "/Game/Carla/Static/Vegetation/Trees/SM_Oak01_L_C.SM_Oak01_L_C",
                "transforms": [{"location": [0.0, 0.0, 0.15], "rotation": [0.0, 0.0, 0.0]}],
            },
            {
                "asset_path": "/Game/Carla/Static/StreetFurniture/SM_Bench02.SM_Bench02",
                "transforms": [
                    {"location": [0.1, 0.0, 0.15], "rotation": [0.0, 0.0, 0.0]},
                    {"location": [0.0, 0.1, 0.15], "rotation": [0.0, 0.0, 0.0]},
                ],
            },
        ]
        # Block all +X nudges (e.g. intersection ahead), allow only x in [-5.0, -2.5]
        def _val(ox, oy, nx, ny, ap):
            return (-5.0 <= nx <= -2.5, 0.152)

        res = pd.deconflict_prop_placements(
            props,
            tangent_fn=lambda x, y: (1.0, 0.0),
            validate_nudge_fn=_val,
        )
        # First bench nudges to -3.5m; second bench cannot fit anywhere in [-5.0, -2.5] without colliding -> dropped
        self.assertEqual(len(props[1]["transforms"]), 1)
        self.assertLess(props[1]["transforms"][0]["location"][0], -2.5)
        self.assertEqual(res["nudged"], 1)
        self.assertEqual(res["dropped"], 1)

    def test_tree_groves_preserved_while_planters_clear_trees(self):
        props = [
            {
                "asset_path": "/Game/Carla/Static/Vegetation/Trees/SM_Maple01_M_B.SM_Maple01_M_B",
                "transforms": [
                    {"location": [0.0, 0.0, 0.15], "rotation": [0.0, 0.0, 0.0]},
                    {"location": [1.8, 0.0, 0.15], "rotation": [0.0, 0.0, 0.0]},
                ],
            },
            {
                "asset_path": "/Game/Carla/Static/StreetFurniture/SM_PlantPot02.SM_PlantPot02",
                "transforms": [{"location": [0.2, 0.1, 0.15], "rotation": [0.0, 0.0, 0.0]}],
            },
        ]
        res = pd.deconflict_prop_placements(props)
        # Both trees kept; colliding planter dropped (no tangent_fn supplied)
        self.assertEqual(len(props[0]["transforms"]), 2)
        self.assertEqual(len(props[1]["transforms"]), 0)
        self.assertEqual(res["dropped"], 1)


if __name__ == "__main__":
    unittest.main()
