#!/usr/bin/env python3
"""Offline unit tests for Util/MapBuilder/osm_dead_ends.py and CLI flag wiring."""

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[3]
MAP_BUILDER_DIR = REPO_ROOT / "Util" / "MapBuilder"
if str(MAP_BUILDER_DIR) not in sys.path:
    sys.path.insert(0, str(MAP_BUILDER_DIR))

import osm_dead_ends as de  # noqa: E402


class _Vec:
    def __init__(self, x: float, y: float, z: float = 0.0):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)


class _Transform:
    def __init__(self, loc: _Vec, fwd: _Vec):
        self.location = loc
        self._fwd = fwd

    def get_forward_vector(self) -> _Vec:
        return self._fwd


class _MockWaypoint:
    def __init__(self, road_id: int, lane_id: int, lane_type: str, loc: tuple[float, float, float],
                 fwd: tuple[float, float, float], lane_width: float, is_junction: bool = False):
        self.road_id = road_id
        self.lane_id = lane_id
        self.lane_type = lane_type
        self.transform = _Transform(_Vec(*loc), _Vec(*fwd))
        self.lane_width = float(lane_width)
        self.is_junction = bool(is_junction)


class _MockMap:
    """
    Synthetic OpenDRIVE test world containing:
      - Road 10 (North-South dead-end, x in [-5.5, 5.5], y from 40 -> 10, facing -Y):
          lanes: left sidewalk (+2, w=2, x=-4.5), left drv (+1, w=3.5, x=-1.75),
                 right drv (-1, w=3.5, x=+1.75), right sidewalk (-2, w=2, x=+4.5)
      - Road 20 (East-West cross-street at y in [0, 7]):
          south sidewalk at y in [5.0, 7.0], driving lanes at y in [0.0, 5.0] -> 3.0 m gap from y=10 to y=7!
      - Road 30 (Collinear West-East dead-end ending at x=100, y=50, facing +X):
          faces Road 31 (collinear continuation starting at x=103, y=50, facing +X) -> MUST be rejected!
      - Road 40 (North-South dead-end at x=200, y from 40 -> 10, facing -Y):
          faces Road 41 (junction driving lane at y in [5, 7], is_junction=True) -> MUST be rejected!
    """

    def __init__(self):
        self._xodr_wps = {
            # Road 10 end (s=29.95 -> y=10.05, +s is -Y so right lane -1 has fwd=(0,-1), left lane +1 has fwd=(0,+1))
            (10, -2): _MockWaypoint(10, -2, "Sidewalk", (4.5, 10.05, 0.0), (0.0, -1.0, 0.0), 2.0),
            (10, -1): _MockWaypoint(10, -1, "Driving",  (1.75, 10.05, 0.0), (0.0, -1.0, 0.0), 3.5),
            (10,  1): _MockWaypoint(10,  1, "Driving",  (-1.75, 10.05, 0.0), (0.0,  1.0, 0.0), 3.5),
            (10,  2): _MockWaypoint(10,  2, "Sidewalk", (-4.5, 10.05, 0.0), (0.0,  1.0, 0.0), 2.0),
            # Road 30 end (s=29.95 -> x=99.95, y=50, +s is +X)
            (30, -1): _MockWaypoint(30, -1, "Driving", (99.95, 51.75, 0.0), (1.0, 0.0, 0.0), 3.5),
            (30,  1): _MockWaypoint(30,  1, "Driving", (99.95, 48.25, 0.0), (-1.0, 0.0, 0.0), 3.5),
            # Road 40 end (s=29.95 -> x=200, y=10.05, +s is -Y)
            (40, -1): _MockWaypoint(40, -1, "Driving", (201.75, 10.05, 0.0), (0.0, -1.0, 0.0), 3.5),
            (40,  1): _MockWaypoint(40,  1, "Driving", (198.25, 10.05, 0.0), (0.0,  1.0, 0.0), 3.5),
        }

    def get_waypoint_xodr(self, road_id: int, lane_id: int, s: float):
        return self._xodr_wps.get((road_id, lane_id))

    def get_waypoint(self, loc, project_to_road: bool = False, lane_type=None):
        if isinstance(loc, tuple):
            x, y, z = loc
        else:
            x, y, z = float(loc.x), float(loc.y), float(loc.z)
        # Road 20 cross-street (x in [-40, 40]): sidewalk y in [5, 7], driving y in [0, 5]
        if -40.0 <= x <= 40.0:
            if 5.0 <= y <= 7.0:
                return _MockWaypoint(20, -2, "Sidewalk", (x, 6.0, 0.0), (1.0, 0.0, 0.0), 2.0)
            if 0.0 <= y < 5.0:
                return _MockWaypoint(20, -1, "Driving", (x, 2.5, 0.0), (1.0, 0.0, 0.0), 5.0)
        # Simulate CARLA longitudinal tolerance snapping just past road 10 end (y in [9.2, 10.0])
        if -3.5 <= x <= 3.5 and 9.2 <= y <= 10.0:
            return _MockWaypoint(10, -1 if x >= 0 else 1, "Driving", (x, 10.0, 0.0), (0.0, -1.0, 0.0), 3.5)
        # Road 31 collinear continuation (x in [103, 140], y in [46, 54])
        if 103.0 <= x <= 140.0 and 46.0 <= y <= 54.0:
            return _MockWaypoint(31, -1, "Driving", (x, 51.75, 0.0), (1.0, 0.0, 0.0), 3.5)
        # Road 41 junction driving lane (x in [180, 220], y in [4, 7])
        if 180.0 <= x <= 220.0 and 4.0 <= y <= 7.0:
            return _MockWaypoint(41, -1, "Driving", (x, 5.5, 0.0), (1.0, 0.0, 0.0), 3.0, is_junction=True)
        return None


_SYNTHETIC_XODR = """<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <road name="Unterwasser_Test" length="30.0" id="10" junction="-1">
    <link><predecessor elementType="junction" elementId="1"/></link>
    <lanes><laneSection s="0.0">
      <left><lane id="2" type="sidewalk"/><lane id="1" type="driving"/></left>
      <right><lane id="-1" type="driving"/><lane id="-2" type="sidewalk"/></right>
    </laneSection></lanes>
  </road>
  <road name="Collinear_Splice_Test" length="30.0" id="30" junction="-1">
    <link><predecessor elementType="junction" elementId="2"/></link>
    <lanes><laneSection s="0.0">
      <left><lane id="1" type="driving"/></left>
      <right><lane id="-1" type="driving"/></right>
    </laneSection></lanes>
  </road>
  <road name="Junction_Gap_Test" length="30.0" id="40" junction="-1">
    <link><predecessor elementType="junction" elementId="3"/></link>
    <lanes><laneSection s="0.0">
      <left><lane id="1" type="driving"/></left>
      <right><lane id="-1" type="driving"/></right>
    </laneSection></lanes>
  </road>
</OpenDRIVE>
"""


class TestDeadEndBollards(unittest.TestCase):
    def test_detects_only_true_sidewalk_gap_and_builds_valid_meshes(self):
        mock_map = _MockMap()
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            res = de.generate_dead_end_aprons_and_bollards(
                carla_map=mock_map,
                xodr_xml_content=_SYNTHETIC_XODR,
                textures_dir=tdir / "Textures",
                output_dir=tdir / "Meshes",
                placements_dir=tdir / "Placements",
            )
            metrics = res["metrics"]
            # Only road 10 should match (road 30 collinear splice & road 40 junction driving are rejected)
            self.assertEqual(metrics["sites_detected"], 1)
            self.assertEqual(res["sites"][0].road_id, 10)
            self.assertEqual(res["sites"][0].target_road_id, 20)
            self.assertAlmostEqual(res["sites"][0].median_gap_m, 3.0, delta=0.3)

            # 7.0m carriageway -> should place 5-6 bollards spaced <= 1.55m (car-blocking), NOT skipped by road 10 snap
            bollards = res["bollard_positions"]
            self.assertGreaterEqual(len(bollards), 5)
            xs_sorted = sorted(b[0] for b in bollards)
            for a, b in zip(xs_sorted, xs_sorted[1:]):
                self.assertLessEqual(b - a, 1.56)
                self.assertGreaterEqual(b - a, 0.90)

            # Verify 4 output layers, files, textures, and manifest
            layer_names = {l["name"] for l in res["layers"]}
            self.assertEqual(
                layer_names,
                {"OSM_DeadEnd_Aprons", "OSM_DeadEnd_Curbs", "OSM_DeadEnd_Bollards_Body", "OSM_DeadEnd_Bollards_Band"},
            )
            self.assertTrue((tdir / "Textures" / "bollard_steel.png").is_file())
            self.assertTrue((tdir / "Textures" / "bollard_reflective.png").is_file())
            self.assertTrue((tdir / "Textures" / "curb_granite.png").is_file())
            manifest = json.loads((tdir / "Placements" / "dead_end_bollards.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["sites_count"], 1)
            self.assertEqual(manifest["bollards_count"], len(bollards))

            # Verify UE LHS CW winding on every single triangle across all 4 meshes
            for key, md in res["mesh_data"].items():
                verts, tris, norms = md["verts"], md["tris"], md["norms"]
                self.assertGreater(len(tris), 0, f"Empty mesh for {key}")
                for i0, i1, i2 in tris:
                    p0, p1, p2 = verts[i0], verts[i1], verts[i2]
                    n = norms[i0]
                    e1 = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
                    e2 = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
                    fx = e1[1] * e2[2] - e1[2] * e2[1]
                    fy = e1[2] * e2[0] - e1[0] * e2[2]
                    fz = e1[0] * e2[1] - e1[1] * e2[0]
                    self.assertGreaterEqual(fx * n[0] + fy * n[1] + fz * n[2], -1e-9, f"Inverted tri in {key}")

    def test_water_obstacle_rejects_site_and_disabled_flag_returns_empty(self):
        mock_map = _MockMap()
        # Canal blocking the gap between y=7 and y=10
        water_poly = [(-20.0, 7.5), (20.0, 7.5), (20.0, 9.5), (-20.0, 9.5)]
        res_w = de.generate_dead_end_aprons_and_bollards(
            carla_map=mock_map,
            xodr_xml_content=_SYNTHETIC_XODR,
            water_polygons=[water_poly],
        )
        self.assertEqual(res_w["metrics"]["sites_detected"], 0)
        self.assertEqual(res_w["layers"], [])

        # Disabled config flag returns empty immediately
        cfg_off = de.DeadEndBollardsConfig(enabled=False)
        res_off = de.generate_dead_end_aprons_and_bollards(
            carla_map=mock_map,
            xodr_xml_content=_SYNTHETIC_XODR,
            config=cfg_off,
        )
        self.assertFalse(res_off["metrics"]["enabled"])
        self.assertEqual(res_off["metrics"]["sites_detected"], 0)
        self.assertEqual(res_off["layers"], [])

    def test_building_clearance_clips_flanking_bollard(self):
        mock_map = _MockMap()
        # Building encroaching near x in [2.5, 10.0], y in [7.2, 9.9]
        bldg_poly = [(2.5, 7.2), (10.0, 7.2), (10.0, 9.9), (2.5, 9.9)]
        res = de.generate_dead_end_aprons_and_bollards(
            carla_map=mock_map,
            xodr_xml_content=_SYNTHETIC_XODR,
            building_polygons=[bldg_poly],
        )
        self.assertEqual(res["metrics"]["sites_detected"], 1)
        for bx, by, _ in res["bollard_positions"]:
            self.assertLess(bx, 2.5 - 0.10, "Bollard must not spawn inside or flush against building polygon")

    def test_cli_flag_default_on_and_toggleable(self):
        import subprocess
        script = str(MAP_BUILDER_DIR / "carla_map.py")
        out = subprocess.check_output([sys.executable, script, "build", "--help"], text=True)
        self.assertIn("--dead-end-bollards", out)
        self.assertIn("--no-dead-end-bollards", out)
        self.assertTrue(de.DeadEndBollardsConfig().enabled)


if __name__ == "__main__":
    unittest.main()
