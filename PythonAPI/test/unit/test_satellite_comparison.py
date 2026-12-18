#!/usr/bin/env python3
"""
Offline unit tests for Feature #2: Flag-Gated Satellite Image Comparison.

Tests all five opt-in satellite comparison refinements using deterministic
synthetic orthophoto patches (zero network calls):
  1. Default-OFF gating for all 5 flags (`--satellite-islands`, `--satellite-roofs`,
     `--satellite-setbacks`, `--satellite-road-surface`, `--satellite-markings`).
  2. Physical curbed traffic island (stone & planted) vs. painted diagonal-hatched
     gore classification + shadow guard + watertight 3D raised curbed island meshes.
  3. Building roof classification (`roofs_terracotta`, `roofs_pitched`, `roofs_flat`,
     `roofs_green`) and `build_osm_buildings_multislot_layers(..., roof_overrides=...)`.
  4. Building-setback green lawn vs. paved stone forecourt classification.
  5. Bike-lane surface color (`red`, `green`, `asphalt`) and crosswalk zebra vs.
     signalized dashed guide classification & mesh emission.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Util.MapBuilder.osm_satellite_compare import (
    SatelliteCompareConfig,
    SatelliteTileSampler,
    build_physical_traffic_islands_meshes,
    classify_bike_lane_surface_satellite,
    classify_building_roof_satellite,
    classify_crosswalk_marking_satellite,
    classify_gore_zone_satellite,
    classify_setback_polygon_satellite,
    verify_crosswalks_batch,
)
from Util.MapBuilder.osm_crosswalks import CrosswalkItem, generate_crosswalk_meshes
from Util.MapBuilder.osm_buildings import BuildingFootprint, build_osm_buildings_multislot_layers
from Util.MapBuilder.osm_road_markings import _cum_arc_lengths


class _LinearTestProjector:
    """Maps CARLA world (x, y) in [0, W_m] x [0, H_m] linearly to image pixels."""

    def __init__(self, px_per_m: float = 5.0):
        self.px_per_m = float(px_per_m)
        self.A_carla_to_px = np.array(
            [
                [self.px_per_m, 0.0],
                [0.0, self.px_per_m],
                [0.0, 0.0],
            ],
            dtype=np.float64,
        )

    def carla_to_pixel(self, x: float, y: float) -> tuple[float, float]:
        return x * self.px_per_m, y * self.px_per_m


class TestSatelliteComparison(unittest.TestCase):
    def test_all_five_flags_default_off(self):
        cfg = SatelliteCompareConfig()
        self.assertFalse(cfg.islands_enabled)
        self.assertFalse(cfg.roofs_enabled)
        self.assertFalse(cfg.setbacks_enabled)
        self.assertFalse(cfg.road_surface_enabled)
        self.assertFalse(cfg.markings_enabled)
        self.assertFalse(cfg.any_enabled())
        self.assertEqual(cfg.active_flags(), [])

        cfg_one = SatelliteCompareConfig(islands_enabled=True)
        self.assertTrue(cfg_one.any_enabled())
        self.assertEqual(cfg_one.active_flags(), ["islands"])

    def test_gore_vs_physical_island_classifier_and_3d_curbed_mesh(self):
        # 100m x 60m orthophoto at 0.20 m/px (5 px/m -> 500 x 300 px)
        ppm = 5.0
        img = Image.new("RGB", (500, 300), color=(72, 74, 78))
        draw = ImageDraw.Draw(img)

        # Zone A (x: 10..40m, y: 5..9m): Dark asphalt with 45-degree diagonal white hatch stripes
        arr = np.array(img, dtype=np.uint8)
        for py in range(int(5 * ppm), int(9 * ppm)):
            for px in range(int(10 * ppm), int(40 * ppm)):
                # Diagonal phase (px + py) with ~1.4m pitch (~7 px period, 3 px white bar)
                phase = (px + py) % 8
                if phase < 3:
                    arr[py, px] = [235, 236, 238]
                else:
                    arr[py, px] = [58, 60, 64]
        img = Image.fromarray(arr)
        draw = ImageDraw.Draw(img)

        # Zone B (x: 10..40m, y: 18..22m): Uniform light stone/concrete raised traffic island
        draw.rectangle([int(10 * ppm), int(18 * ppm), int(40 * ppm), int(22 * ppm)], fill=(176, 174, 168))

        # Zone C (x: 10..40m, y: 31..35m): Lush green vegetated/planted raised traffic island
        draw.rectangle([int(10 * ppm), int(31 * ppm), int(40 * ppm), int(35 * ppm)], fill=(48, 122, 46))

        # Zone D (x: 10..40m, y: 44..48m): Pitch-black building shadow (safety fallback -> painted_gore)
        draw.rectangle([int(10 * ppm), int(44 * ppm), int(40 * ppm), int(48 * ppm)], fill=(14, 15, 18))

        sampler = SatelliteTileSampler(
            local_image=img,
            local_projector=_LinearTestProjector(ppm),
            allow_online_fetch=False,
        )

        def _strip_bounds(y0: float, y1: float):
            bl = [(10.0, y0), (25.0, y0), (40.0, y0)]
            br = [(10.0, y1), (25.0, y1), (40.0, y1)]
            return bl, br, _cum_arc_lengths(bl), _cum_arc_lengths(br)

        res_a = classify_gore_zone_satellite(sampler, *_strip_bounds(5.0, 9.0), span=30.0, width_m=4.0)
        res_b = classify_gore_zone_satellite(sampler, *_strip_bounds(18.0, 22.0), span=30.0, width_m=4.0)
        res_c = classify_gore_zone_satellite(sampler, *_strip_bounds(31.0, 35.0), span=30.0, width_m=4.0)
        res_d = classify_gore_zone_satellite(sampler, *_strip_bounds(44.0, 48.0), span=30.0, width_m=4.0)

        self.assertEqual(res_a["classification"], "painted_gore", f"Expected painted_gore, got {res_a}")
        self.assertGreater(res_a["diag_coherence"], 0.45)
        self.assertEqual(res_b["classification"], "physical_stone", f"Expected physical_stone, got {res_b}")
        self.assertEqual(res_c["classification"], "physical_planted", f"Expected physical_planted, got {res_c}")
        self.assertEqual(res_d["classification"], "painted_gore", f"Expected shadow fallback, got {res_d}")
        self.assertEqual(res_d["reason"], "shadow_fallback")

        # Synthesize 3D curbed physical island meshes for Zone B (stone) and Zone C (planted)
        bl_b, br_b, cl_b, cr_b = _strip_bounds(18.0, 22.0)
        bl_c, br_c, cl_c, cr_c = _strip_bounds(31.0, 35.0)
        meshes = build_physical_traffic_islands_meshes(
            [
                {"bl": bl_b, "br": br_b, "cum_l": cl_b, "cum_r": cr_b, "span": 30.0, "z_hint": 0.0, "surface_class": "physical_stone"},
                {"bl": bl_c, "br": br_c, "cum_l": cl_c, "cum_r": cr_c, "span": 30.0, "z_hint": 0.0, "surface_class": "physical_planted"},
            ],
            carla_map=None,
        )
        self.assertEqual(meshes["metrics"]["total_islands"], 2)
        self.assertEqual(meshes["metrics"]["stone_islands"], 1)
        self.assertEqual(meshes["metrics"]["planted_islands"], 1)
        self.assertGreater(len(meshes["curb"]["vertices"]), 100)
        self.assertGreater(len(meshes["cap_stone"]["vertices"]), 20)
        self.assertGreater(len(meshes["cap_planted"]["vertices"]), 20)

        # Verify raised 15.2 cm deck elevation, submerged -8 cm skirt, and skyward UE CW winding on caps
        curb_zs = [v[2] for v in meshes["curb"]["vertices"]]
        self.assertAlmostEqual(max(curb_zs), 0.152, places=3)
        self.assertAlmostEqual(min(curb_zs), -0.08, places=3)
        for cap_name in ("cap_stone", "cap_planted"):
            verts = meshes[cap_name]["vertices"]
            for i0, i1, i2 in meshes[cap_name]["triangles"]:
                v0, v1, v2 = verts[i0], verts[i1], verts[i2]
                fz = (v2[0] - v0[0]) * (v1[1] - v0[1]) - (v2[1] - v0[1]) * (v1[0] - v0[0])
                self.assertGreaterEqual(fz, 0.0, f"{cap_name} triangle not skyward UE CW")

    def test_building_roof_classifier_and_multislot_routing(self):
        ppm = 2.0  # 0.5 m/px
        img = Image.new("RGB", (200, 200), color=(90, 90, 90))
        draw = ImageDraw.Draw(img)
        # Terracotta red clay tile roof
        draw.rectangle([10, 10, 50, 50], fill=(168, 86, 62))
        # Dark slate charcoal roof
        draw.rectangle([60, 10, 100, 50], fill=(64, 68, 76))
        # Light gravel flat roof
        draw.rectangle([110, 10, 150, 50], fill=(178, 180, 182))
        # Living green sedum roof
        draw.rectangle([10, 70, 50, 110], fill=(56, 134, 52))

        # Cool greenish-grey bitumen roof (ESRI white-balance cast, NOT real grass!)
        draw.rectangle([60, 70, 100, 110], fill=(115, 131, 119))

        sampler = SatelliteTileSampler(
            local_image=img,
            local_projector=_LinearTestProjector(ppm),
            allow_online_fetch=False,
        )

        def _rect(x0, y0, x1, y1):
            return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

        r_terra = classify_building_roof_satellite(sampler, _rect(5, 5, 25, 25))
        r_slate = classify_building_roof_satellite(sampler, _rect(30, 5, 50, 25))
        r_flat = classify_building_roof_satellite(sampler, _rect(55, 5, 75, 25))
        r_green = classify_building_roof_satellite(sampler, _rect(5, 35, 25, 55))
        r_cast = classify_building_roof_satellite(sampler, _rect(30, 35, 50, 55))

        self.assertEqual(r_terra["roof_key"], "roofs_terracotta")
        self.assertEqual(r_slate["roof_key"], "roofs_pitched")
        self.assertEqual(r_flat["roof_key"], "roofs_flat")
        self.assertEqual(r_green["roof_key"], "roofs_green")
        self.assertEqual(r_cast["roof_key"], "roofs_flat")

        # Verify build_osm_buildings_multislot_layers honors roof_overrides including roofs_green
        fps = [
            BuildingFootprint(osm_id="b_terra", nodes=_rect(5, 5, 25, 25), tags={"building": "yes", "height": "12"}),
            BuildingFootprint(osm_id="b_green", nodes=_rect(5, 35, 25, 55), tags={"building": "yes", "height": "12"}),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            layers = build_osm_buildings_multislot_layers(
                fps,
                project_coord_fn=lambda x, y: (x, y, 0.0),
                textures_dir=Path(tmpdir) / "Textures",
                roof_overrides={"b_terra": "roofs_terracotta", "b_green": "roofs_green"},
            )
            self.assertIn("roofs_terracotta", layers)
            self.assertIn("roofs_green", layers)
            self.assertGreater(len(layers["roofs_terracotta"]["vertices"]), 0)
            self.assertGreater(len(layers["roofs_green"]["vertices"]), 0)

    def test_setback_lawn_vs_paved_forecourt_classifier(self):
        ppm = 4.0
        img = Image.new("RGB", (240, 120), color=(90, 90, 90))
        draw = ImageDraw.Draw(img)
        # Green front-yard lawn
        draw.rectangle([10, 10, 100, 100], fill=(58, 128, 54))
        # Bright neutral stone forecourt / plaza
        draw.rectangle([130, 10, 220, 100], fill=(168, 166, 162))

        sampler = SatelliteTileSampler(
            local_image=img,
            local_projector=_LinearTestProjector(ppm),
            allow_online_fetch=False,
        )
        grass_poly = [(4.0, 4.0), (24.0, 4.0), (24.0, 24.0), (4.0, 24.0)]
        paved_poly = [(34.0, 4.0), (54.0, 4.0), (54.0, 24.0), (34.0, 24.0)]

        res_g = classify_setback_polygon_satellite(sampler, grass_poly)
        res_p = classify_setback_polygon_satellite(sampler, paved_poly)
        self.assertEqual(res_g["surface"], "grass")
        self.assertEqual(res_p["surface"], "paved")

    def test_bike_lane_colors_and_crosswalk_zebra_vs_signalized_guide(self):
        ppm = 5.0
        img = Image.new("RGB", (300, 250), color=(72, 74, 78))
        draw = ImageDraw.Draw(img)

        # Bike lanes (horizontal strips)
        draw.rectangle([10, 10, 250, 25], fill=(142, 62, 54))   # Oxide-red bike lane
        draw.rectangle([10, 40, 250, 55], fill=(50, 124, 72))   # Green bike lane
        draw.rectangle([10, 70, 250, 85], fill=(76, 78, 82))    # Plain asphalt bike lane
        draw.rectangle([10, 95, 250, 110], fill=(145, 155, 145))  # Olive-cast grey asphalt (must stay asphalt!)

        # Crosswalk 1 (x=15m, y=28m, heading=0° along X, stripes span Y from 24..32m, 1.0m pitch)
        for i in range(8):
            y_bar = 24.0 + i * 1.0
            draw.rectangle(
                [int(13.5 * ppm), int(y_bar * ppm), int(16.5 * ppm), int((y_bar + 0.5) * ppm)],
                fill=(235, 236, 238),
            )

        # Crosswalk 2 (x=35m, y=28m): Clean unmarked asphalt (no zebra bars!)
        # (Already filled with neutral dark asphalt 72,74,78)

        sampler = SatelliteTileSampler(
            local_image=img,
            local_projector=_LinearTestProjector(ppm),
            allow_online_fetch=False,
        )

        def _bike_stations(y_m: float):
            return [(float(x), y_m - 0.8, 0.0, float(x), y_m + 0.8, 0.0, float(x)) for x in range(4, 48, 2)]

        c_red = classify_bike_lane_surface_satellite(sampler, _bike_stations(3.5))
        c_grn = classify_bike_lane_surface_satellite(sampler, _bike_stations(9.5))
        c_asp = classify_bike_lane_surface_satellite(sampler, _bike_stations(15.5))
        c_cast = classify_bike_lane_surface_satellite(sampler, _bike_stations(20.5))
        self.assertEqual(c_red["color"], "red")
        self.assertEqual(c_grn["color"], "green")
        self.assertEqual(c_asp["color"], "asphalt")
        self.assertEqual(c_cast["color"], "asphalt")

        cw_zebra = CrosswalkItem(
            crosswalk_id="cw_1",
            location=(15.0, 28.0, 0.0),
            crossing_type="zebra",
            road_id=1,
            lane_ids=[-1, 1],
            heading_deg=0.0,
            carriageway_width=8.0,
            corridor_length=3.0,
            has_island=False,
            has_tactile=False,
            num_stripes=7,
        )
        cw_unmarked = CrosswalkItem(
            crosswalk_id="cw_2",
            location=(35.0, 28.0, 0.0),
            crossing_type="zebra",
            road_id=2,
            lane_ids=[-1, 1],
            heading_deg=0.0,
            carriageway_width=8.0,
            corridor_length=3.0,
            has_island=False,
            has_tactile=False,
            num_stripes=7,
        )

        r_z = classify_crosswalk_marking_satellite(sampler, cw_zebra)
        r_u = classify_crosswalk_marking_satellite(sampler, cw_unmarked)
        self.assertEqual(r_z["crossing_type"], "zebra", f"Expected zebra, got {r_z}")
        self.assertEqual(r_u["crossing_type"], "signalized_guide", f"Expected signalized_guide, got {r_u}")

        # Verify generate_crosswalk_meshes emits dashed edge guides for signalized_guide + walkable corridor
        cw_unmarked.crossing_type = "signalized_guide"
        meshes = generate_crosswalk_meshes([cw_zebra, cw_unmarked], carla_map=None)
        self.assertGreater(len(meshes["zebra_stripes"]["vertices"]), 0)
        self.assertEqual(len(meshes["walkable_corridors"]), 2)

    def test_stacked_building_parts_unify_facade_and_shadowed_crosswalk_inherits_guide(self):
        # 1. Stacked building:part pieces sharing parent here:id must share ONE wall layer
        rect = [(0.0, 0.0), (20.0, 0.0), (20.0, 15.0), (0.0, 15.0)]
        fps = [
            BuildingFootprint(
                osm_id="110773",
                nodes=rect,
                tags={
                    "building": "yes",
                    "building:part": "yes",
                    "building:colour": "#807D6E",
                    "height": "5.1",
                    "here:id": "here:ec:building:72589602_part_1",
                },
            ),
            BuildingFootprint(
                osm_id="110789",
                nodes=rect,
                tags={
                    "building": "yes",
                    "building:part": "yes",
                    "building:colour": "#807D6E",
                    "min_height": "5.1",
                    "height": "13.6",
                    "roof:shape": "hipped",
                    "here:id": "here:ec:building:72589602_part_3",
                },
            ),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            layers = build_osm_buildings_multislot_layers(
                fps,
                project_coord_fn=lambda x, y: (x, y, 0.0),
                textures_dir=Path(tmpdir) / "Textures",
                center_lat_lon=(52.517, 13.395),
            )
            wall_keys = [k for k in layers if not k.startswith("roofs") and k != "soffits"]
            self.assertEqual(len(wall_keys), 1, f"Stacked building parts split across multiple facades: {wall_keys}")

        # 2. Shadowed crossing at a signalized intersection inherits signalized_guide from sunlit siblings
        ppm = 5.0
        img = Image.new("RGB", (300, 200), color=(76, 78, 82))
        draw = ImageDraw.Draw(img)
        # Pitch-black shadow covering the second crossing at x=30m, y=20m
        draw.rectangle([int(24 * ppm), int(10 * ppm), int(38 * ppm), int(30 * ppm)], fill=(12, 13, 16))
        sampler = SatelliteTileSampler(
            local_image=img,
            local_projector=_LinearTestProjector(ppm),
            allow_online_fetch=False,
        )
        cw_sunlit = CrosswalkItem(
            crosswalk_id="cw_sun", location=(15.0, 20.0, 0.0), crossing_type="zebra",
            road_id=1, lane_ids=[-1, 1], heading_deg=0.0, carriageway_width=8.0,
            corridor_length=3.0, has_island=False, has_tactile=False, num_stripes=7,
        )
        cw_shadow = CrosswalkItem(
            crosswalk_id="cw_shd", location=(30.0, 20.0, 0.0), crossing_type="zebra",
            road_id=2, lane_ids=[-1, 1], heading_deg=90.0, carriageway_width=8.0,
            corridor_length=3.0, has_island=False, has_tactile=False, num_stripes=7,
        )
        recs, cnts = verify_crosswalks_batch(sampler, [cw_sunlit, cw_shadow])
        self.assertEqual(cw_sunlit.crossing_type, "signalized_guide")
        self.assertEqual(cw_shadow.crossing_type, "signalized_guide")
        self.assertEqual(cnts["shadow_inherited_guide"], 1)
        self.assertEqual(recs[1]["reason"], "shadow_inherited_intersection_guide")


if __name__ == "__main__":
    unittest.main()
