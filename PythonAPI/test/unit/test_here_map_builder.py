#!/usr/bin/env python3
"""Unit tests for Phase 1 (multi-layer OSM buildings & skybridges) and Phase 2
(OSM-referenced 3D GLB/glTF/OBJ landmarks with Draco, KTX2/BasisU, and manifest.json).
"""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MAPBUILDER_DIR = REPO_ROOT / "Util" / "MapBuilder"
if str(MAPBUILDER_DIR) not in sys.path:
    sys.path.insert(0, str(MAPBUILDER_DIR))

import osm_buildings
import mesh_importer
import osm_3d_models
import osm_terrain
import osm_hdlm_xodr
import osm_curbs


SAMPLE_OSM = Path("/Users/ra94giv/Downloads/map.osm")
SAMPLE_MODELS_DIR = Path("/Users/ra94giv/Downloads/models")
SAMPLE_GLB_WAY = SAMPLE_MODELS_DIR / "5944109624.glb"
SAMPLE_GLB_NODE = SAMPLE_MODELS_DIR / "5944109666.glb"
SAMPLE_MANIFEST = SAMPLE_MODELS_DIR / "manifest.json"


def _simple_local_projector(lat0: float = 52.517, lon0: float = 13.388):
    """Flat-earth ENU->CARLA projector (+X East, +Y South, +Z Up) around (lat0, lon0)."""
    m_per_deg_lat = 111320.0
    m_per_deg_lon = 111320.0 * math.cos(math.radians(lat0))

    def _proj(lat: float, lon: float):
        x = (lon - lon0) * m_per_deg_lon
        y = -(lat - lat0) * m_per_deg_lat  # CARLA +Y is South
        return (x, y, 0.0)

    return _proj


class TestPhase1MultiLayerBuildings(unittest.TestCase):
    """Phase 1: min_height, standalone building:part, soffits, and 2D mask filtering."""

    def test_parse_min_height_variants(self):
        self.assertAlmostEqual(osm_buildings.parse_building_min_height({"min_height": "12.7"}), 12.7)
        self.assertAlmostEqual(osm_buildings.parse_building_min_height({"min_height": "15.9 m"}), 15.9)
        self.assertAlmostEqual(osm_buildings.parse_building_min_height({"building:min_height": "540 cm"}), 5.4)
        self.assertAlmostEqual(osm_buildings.parse_building_min_height({"building:min_level": "3"}, level_height=3.5), 10.5)
        self.assertAlmostEqual(osm_buildings.parse_building_min_height({"min_height": "-2"}), 0.0)
        self.assertAlmostEqual(osm_buildings.parse_building_min_height({}), 0.0)

    def test_extract_building_and_building_part_and_exclusions(self):
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6">
  <node id="1" lat="52.5170" lon="13.3880"/>
  <node id="2" lat="52.5170" lon="13.3882"/>
  <node id="3" lat="52.5171" lon="13.3882"/>
  <node id="4" lat="52.5171" lon="13.3880"/>
  <way id="100">
    <nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
    <tag k="building" v="yes"/>
    <tag k="height" v="20"/>
  </way>
  <way id="101">
    <nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
    <tag k="building:part" v="yes"/>
    <tag k="min_height" v="12.7"/>
    <tag k="height" v="21.2"/>
  </way>
  <way id="102">
    <nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
    <tag k="building:part" v="no"/>
    <tag k="height" v="10"/>
  </way>
  <way id="103">
    <nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
    <tag k="building" v="yes"/>
    <tag k="height" v="18"/>
  </way>
</osm>"""
        fps = osm_buildings.extract_osm_building_footprints(xml, exclude_osm_ids={"103"})
        ids = {fp.osm_id for fp in fps}
        self.assertEqual(ids, {"100", "101"})

        by_id = {fp.osm_id: fp for fp in fps}
        self.assertFalse(by_id["100"].is_part)
        self.assertAlmostEqual(by_id["100"].min_height, 0.0)
        self.assertTrue(by_id["101"].is_part)
        self.assertAlmostEqual(by_id["101"].min_height, 12.7)
        self.assertAlmostEqual(osm_buildings.parse_building_height(by_id["101"].tags), 21.2)

        # Ground-level polygon filter excludes the skybridge (min_height=12.7 >= 2.5)
        proj = _simple_local_projector()
        ground_polys = osm_buildings.get_ground_level_building_polygons(fps, proj, clearance_m=2.5)
        self.assertEqual(len(ground_polys), 1)

    def test_skybridge_extrusion_bounds_soffit_and_uvs(self):
        # 10m x 6m rectangular bridge suspended from z=12.7m to z=21.2m
        poly = [(0.0, 0.0), (10.0, 0.0), (10.0, 6.0), (0.0, 6.0)]
        slots = osm_buildings.extrude_building_mesh_multislot(
            poly,
            height=21.2,
            base_z=0.0,
            min_height=12.7,
        )
        # Must emit walls, roofs, AND soffits
        self.assertIn("walls", slots)
        self.assertIn("roofs", slots)
        self.assertIn("soffits", slots)

        w_verts, _, _, w_uvs = slots["walls"]
        r_verts, r_tris, r_norms, _ = slots["roofs"]
        s_verts, s_tris, s_norms, _ = slots["soffits"]

        self.assertGreater(len(w_verts), 0)
        self.assertGreater(len(r_tris), 0)
        self.assertGreater(len(s_tris), 0)

        # No vertex below min_height (12.7) or above height (21.2)
        all_z = [v[2] for v in w_verts + r_verts + s_verts]
        self.assertAlmostEqual(min(all_z), 12.7, places=4)
        self.assertAlmostEqual(max(all_z), 21.2, places=4)

        # Roof normals +Z; Soffit normals -Z
        for n in r_norms:
            self.assertEqual(n, (0.0, 0.0, 1.0))
        for n in s_norms:
            self.assertEqual(n, (0.0, 0.0, -1.0))

        # Check UE CW winding on soffit triangles: Cross(V2 - V0, V1 - V0).z < 0 (pointing down)
        for i0, i1, i2 in s_tris:
            v0, v1, v2 = s_verts[i0], s_verts[i1], s_verts[i2]
            e1 = (v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2])
            e2 = (v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2])
            cz = e1[0] * e2[1] - e1[1] * e2[0]
            self.assertLess(cz, 0.0, "Soffit triangle winding must face downward (-Z) in UE")

        # Continuous vertical UV offset (negative V-up for upright UE facade textures)
        v_coords = [uv[1] for uv in w_uvs]
        self.assertAlmostEqual(min(v_coords), -21.2 / 3.5, places=3)
        self.assertAlmostEqual(max(v_coords), -12.7 / 3.5, places=3)

        # Grounded building (min_height=0) must NOT emit soffit geometry
        grounded_slots = osm_buildings.extrude_building_mesh_multislot(
            poly, height=15.0, base_z=0.0, min_height=0.0
        )
        self.assertEqual(len(grounded_slots["soffits"][0]), 0)
        self.assertEqual(len(grounded_slots["soffits"][1]), 0)

    def test_build_multislot_layers_emits_soffits_slot(self):
        fp_ground = osm_buildings.BuildingFootprint(
            osm_id="1",
            tags={"building": "yes", "height": "15"},
            nodes=[(52.5170, 13.3880), (52.5170, 13.3881), (52.5171, 13.3881), (52.5171, 13.3880)],
            min_height=0.0,
        )
        fp_bridge = osm_buildings.BuildingFootprint(
            osm_id="2",
            tags={"building:part": "yes", "height": "21.2", "min_height": "12.7"},
            nodes=[(52.5170, 13.3882), (52.5170, 13.3883), (52.5171, 13.3883), (52.5171, 13.3882)],
            min_height=12.7,
            is_part=True,
        )
        layers = osm_buildings.build_osm_buildings_multislot_layers(
            [fp_ground, fp_bridge],
            project_coord_fn=_simple_local_projector(),
        )
        self.assertIn("soffits", layers)
        self.assertEqual(layers["soffits"]["name"], "OSM_Buildings_Soffits")
        self.assertGreater(len(layers["soffits"]["triangles"]), 0)
        self.assertTrue(all(abs(v[2] - 12.7) < 1e-4 for v in layers["soffits"]["vertices"]))


class TestPhase2GltfAndOsm3DModels(unittest.TestCase):
    """Phase 2: Draco + KTX2 GLB parsing, node hierarchy, manifest.json placement, suppression."""

    @unittest.skipUnless(SAMPLE_GLB_WAY.is_file() and SAMPLE_GLB_NODE.is_file(), "Sample HERE GLB files not present")
    def test_parse_here_draco_ktx2_glb_files(self):
        # Single-mesh GLB (5944109624.glb)
        parts_way = mesh_importer.parse_gltf_file(SAMPLE_GLB_WAY, convert_yup_to_carla_zup=True)
        self.assertEqual(len(parts_way), 1)
        p0 = parts_way[0]
        self.assertEqual(len(p0.vertices), 1085)
        self.assertEqual(len(p0.triangles), 597)
        self.assertEqual(len(p0.normals), len(p0.vertices))
        self.assertEqual(len(p0.uvs), len(p0.vertices))
        self.assertIn("albedo", p0.extracted_textures)
        self.assertTrue(p0.extracted_textures["albedo"][1].startswith(b"\x89PNG"))

        # Check Z range matches height_above_ground (~16.5m half-height -> ~33m tall)
        zs = [v[2] for v in p0.vertices]
        self.assertAlmostEqual(min(zs), -16.5, delta=0.5)
        self.assertAlmostEqual(max(zs), 16.5, delta=0.5)

        # Verify outward normal agreement (>95% of triangles match UE CW winding)
        agree = 0
        total = 0
        for i0, i1, i2 in p0.triangles:
            v0, v1, v2 = p0.vertices[i0], p0.vertices[i1], p0.vertices[i2]
            e1 = (v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2])
            e2 = (v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2])
            cx = e1[1] * e2[2] - e1[2] * e2[1]
            cy = e1[2] * e2[0] - e1[0] * e2[2]
            cz = e1[0] * e2[1] - e1[1] * e2[0]
            clen = math.sqrt(cx * cx + cy * cy + cz * cz)
            if clen < 1e-9:
                continue
            n0 = p0.normals[i0]
            dot = (cx * n0[0] + cy * n0[1] + cz * n0[2]) / clen
            if dot > 0.0:
                agree += 1
            total += 1
        self.assertGreater(agree / max(total, 1), 0.95)

        # Multi-mesh GLB (5944109666.glb, 2 sub-meshes under root node transform)
        parts_node = mesh_importer.parse_gltf_file(SAMPLE_GLB_NODE, convert_yup_to_carla_zup=True)
        self.assertEqual(len(parts_node), 2)
        for p in parts_node:
            self.assertGreater(len(p.vertices), 500)
            self.assertGreater(len(p.triangles), 400)
            self.assertIn("albedo", p.extracted_textures)
            self.assertTrue(p.extracted_textures["albedo"][1].startswith(b"\x89PNG"))

    @unittest.skipUnless(
        SAMPLE_OSM.is_file() and SAMPLE_MANIFEST.is_file() and SAMPLE_GLB_WAY.is_file() and SAMPLE_GLB_NODE.is_file(),
        "Sample HERE map.osm and models not present",
    )
    def test_extract_and_pack_here_osm_3d_models(self):
        refs, found_manifest = osm_3d_models.extract_osm_3d_models(
            SAMPLE_OSM,
            models_dir=SAMPLE_MODELS_DIR,
        )
        self.assertEqual(found_manifest, SAMPLE_MANIFEST.resolve())
        self.assertEqual(len(refs), 22)

        resolved = [r for r in refs if r.resolved_path is not None]
        self.assertEqual(len(resolved), 2)
        self.assertEqual({r.resolved_path.stem for r in resolved}, {"5944109624", "5944109666"})

        proj = _simple_local_projector()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            res = osm_3d_models.import_and_pack_osm_3d_models(
                refs,
                project_coord_fn=proj,
                meshes_dir=tmp_path / "Meshes",
                textures_dir=tmp_path / "Textures",
            )
            self.assertEqual(len(res["records"]), 2)
            self.assertEqual(len(res["missing"]), 20)
            self.assertEqual(len(res["errors"]), 0)
            # 1 layer for 5944109624 + 2 layers for 5944109666
            self.assertEqual(len(res["layers"]), 3)
            # Way 104769 (5944109624) must be suppressed from procedural building extrusion
            self.assertEqual(res["loaded_way_ids"], {"104769"})

            # Verify all 3 layers have valid .cmesh, relative PNG albedo textures, and grounded transforms
            for layer in res["layers"]:
                self.assertTrue((tmp_path / layer["mesh_file"]).is_file())
                self.assertEqual(layer["material_preset"], "custom_pbr")
                tex_rel = layer["material_params"]["albedo_texture_path"]
                self.assertTrue(tex_rel.startswith("Textures/"))
                self.assertTrue((tmp_path / tex_rel).is_file())
                self.assertGreater(layer["transform"]["location"][2], 10.0)

            # Verify obstacle surfaces are grounded near z=0
            for verts, tris in res["obstacle_surfaces"]:
                self.assertGreater(len(tris), 0)
                min_z = min(v[2] for v in verts)
                max_z = max(v[2] for v in verts)
                self.assertGreaterEqual(min_z, -1.0)
                self.assertGreater(max_z, 25.0)

            # Verify manifest JSON persistence
            m_path = tmp_path / "Placements" / "osm_3d_models.json"
            osm_3d_models.save_osm_3d_models_manifest(res, m_path, source_manifest=found_manifest)
            saved = json.loads(m_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["counts"]["loaded_models"], 2)
            self.assertEqual(saved["counts"]["missing_models"], 20)
            self.assertEqual(saved["counts"]["suppressed_building_ways"], 1)

            # Verify spatial 2D triangle-coverage suppression catches node-referenced
            # landmarks (Rotes Rathaus 104410 + Nikolaikirche 111519) without suppressing
            # adjacent neighbors or courtyard buildings (110673).
            all_fps = osm_buildings.extract_osm_building_footprints(SAMPLE_OSM)
            spatial_ids = osm_3d_models.find_overlapping_building_way_ids(
                all_fps,
                res["obstacle_surfaces"],
                project_coord_fn=proj,
            )
            self.assertIn("104769", spatial_ids)  # Botschaft Russischen Föderation
            self.assertIn("104410", spatial_ids)  # Rotes Rathaus
            self.assertIn("111519", spatial_ids)  # Nikolaikirche
            self.assertNotIn("110673", spatial_ids)  # Courtyard building inside embassy block
            self.assertNotIn("107917", spatial_ids)  # Neighboring building next to Rotes Rathaus


class TestPedestrianWalkwayRibbons(unittest.TestCase):
    """Linear OSM footway / pedestrian walkway ribbon extraction & mesh extrusion."""

    def test_extract_and_extrude_walkways(self):
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6">
  <node id="1" lat="52.5180" lon="13.4050"/>
  <node id="2" lat="52.5180" lon="13.4055"/>
  <node id="3" lat="52.5183" lon="13.4055"/>
  <node id="4" lat="52.5183" lon="13.4050"/>
  <way id="200">
    <nd ref="1"/><nd ref="2"/><nd ref="3"/>
    <tag k="highway" v="footway"/>
  </way>
  <way id="201">
    <nd ref="1"/><nd ref="2"/>
    <tag k="highway" v="footway"/>
    <tag k="surface" v="unpaved"/>
  </way>
  <way id="202">
    <nd ref="1"/><nd ref="2"/>
    <tag k="highway" v="pedestrian"/>
  </way>
  <way id="203">
    <nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
    <tag k="highway" v="footway"/>
  </way>
  <way id="204">
    <nd ref="1"/><nd ref="2"/>
    <tag k="highway" v="footway"/>
    <tag k="footway" v="sidewalk"/>
  </way>
  <way id="205">
    <nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
    <tag k="highway" v="pedestrian"/>
    <tag k="area" v="yes"/>
  </way>
</osm>"""
        walkways = osm_terrain.extract_osm_pedestrian_walkways(xml)
        by_id = {w.osm_id: w for w in walkways}
        self.assertEqual(set(by_id.keys()), {"200", "201", "202", "203"})
        self.assertEqual(by_id["200"].category, "walkways")
        self.assertAlmostEqual(by_id["200"].width_m, 2.6)
        self.assertEqual(by_id["201"].category, "unpaved_walkways")
        self.assertAlmostEqual(by_id["202"].width_m, 4.5)
        self.assertTrue(by_id["203"].is_closed)

        layers = osm_terrain.build_osm_terrain_layers(
            [],
            project_coord_fn=_simple_local_projector(52.518, 13.405),
            include_subbase=False,
            walkways=walkways,
        )
        self.assertIn("walkways", layers)
        self.assertIn("unpaved_walkways", layers)
        self.assertEqual(layers["walkways"]["name"], "OSM_Terrain_Walkways")
        self.assertEqual(layers["walkways"]["semantic_label"], "Sidewalks")
        self.assertGreater(len(layers["walkways"]["triangles"]), 10)
        self.assertGreater(len(layers["unpaved_walkways"]["triangles"]), 2)

        # Verify all skyward top triangles in walkways use UE CW upward winding
        verts = layers["walkways"]["vertices"]
        norms = layers["walkways"]["normals"]
        for i0, i1, i2 in layers["walkways"]["triangles"]:
            if norms[i0] == (0.0, 0.0, 1.0):
                v0, v1, v2 = verts[i0], verts[i1], verts[i2]
                cross_z = (v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0])
                self.assertLess(cross_z, 0.0, "Walkway top triangle must face skyward (+Z) in UE CW winding")


SAMPLE_V3_OSM = Path("/Users/ra94giv/Downloads/carla1.0_map_v3/map.osm")


class TestPhase3HdlmOpenDrive(unittest.TestCase):
    """Phase 3: HERE HDLM highway=lane / lane_group -> OpenDRIVE + clipped SD fallback."""

    def test_synthetic_bidirectional_and_oneway_hdlm_to_xodr(self):
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6">
  <node id="1" lat="52.51800" lon="13.39000"/>
  <node id="2" lat="52.51800" lon="13.39100"/>
  <node id="3" lat="52.51803" lon="13.39000"/>
  <node id="4" lat="52.51803" lon="13.39100"/>
  <node id="5" lat="52.51797" lon="13.39000"/>
  <node id="6" lat="52.51797" lon="13.39100"/>
  <way id="10">
    <nd ref="1"/><nd ref="2"/>
    <tag k="highway" v="lane_group"/>
    <tag k="lane_group_id" v="LG1"/>
    <tag k="maxspeed" v="50"/>
  </way>
  <way id="11">
    <nd ref="4"/><nd ref="3"/>
    <tag k="highway" v="lane"/>
    <tag k="lane_group_id" v="LG1"/>
    <tag k="lane:index" v="1"/>
    <tag k="lane:type" v="driving"/>
    <tag k="here:direction" v="backward"/>
    <tag k="boundary:left" v="1"/>
    <tag k="boundary:right" v="2"/>
    <tag k="maxspeed" v="50"/>
  </way>
  <way id="12">
    <nd ref="5"/><nd ref="6"/>
    <tag k="highway" v="lane"/>
    <tag k="lane_group_id" v="LG1"/>
    <tag k="lane:index" v="2"/>
    <tag k="lane:type" v="driving"/>
    <tag k="here:direction" v="forward"/>
    <tag k="boundary:left" v="2"/>
    <tag k="boundary:right" v="3"/>
    <tag k="maxspeed" v="50"/>
  </way>
  <way id="21">
    <nd ref="3"/><nd ref="4"/>
    <tag k="barrier" v="lane_divider"/>
    <tag k="lane_group_id" v="LG1"/>
    <tag k="boundary:index" v="1"/>
    <tag k="road_marking" v="solid_line"/>
    <tag k="marking:colour" v="white"/>
  </way>
  <way id="22">
    <nd ref="1"/><nd ref="2"/>
    <tag k="barrier" v="lane_divider"/>
    <tag k="lane_group_id" v="LG1"/>
    <tag k="boundary:index" v="2"/>
    <tag k="road_marking" v="dashed_line"/>
    <tag k="marking:colour" v="white"/>
  </way>
  <way id="23">
    <nd ref="5"/><nd ref="6"/>
    <tag k="barrier" v="lane_divider"/>
    <tag k="lane_group_id" v="LG1"/>
    <tag k="boundary:index" v="3"/>
    <tag k="road_marking" v="solid_line"/>
    <tag k="marking:colour" v="white"/>
  </way>
</osm>"""
        self.assertTrue(osm_hdlm_xodr.has_hdlm_lanes(xml))
        xodr_xml, stats = osm_hdlm_xodr.convert_hdlm_osm_to_xodr(xml, include_sd_fallback=False)
        self.assertEqual(stats["hd_roads"], 1)
        self.assertEqual(stats["hd_lanes_mapped"], 2)
        self.assertIn('type="broken"', xodr_xml)
        self.assertIn('max="50"', xodr_xml)
        self.assertIn('id="1" type="driving"', xodr_xml)
        self.assertIn('id="-1" type="driving"', xodr_xml)
        # Verify 0.38m gutter shoulder buffer separates driving lane border mark from sidewalk
        self.assertIn('id="2" type="shoulder"', xodr_xml)
        self.assertIn('id="3" type="sidewalk"', xodr_xml)
        self.assertIn('id="-2" type="shoulder"', xodr_xml)
        self.assertIn('id="-3" type="sidewalk"', xodr_xml)

    @unittest.skipUnless(SAMPLE_V3_OSM.is_file(), "Sample v3 HERE map.osm not present")
    def test_v3_berlin_hdlm_full_compile_and_carla_validate(self):
        import carla
        xodr_xml, stats = osm_hdlm_xodr.convert_hdlm_osm_to_xodr(SAMPLE_V3_OSM, include_sd_fallback=True)
        self.assertGreater(stats["hd_roads"], 1800)
        self.assertGreater(stats["hd_junctions"], 200)
        self.assertGreater(stats["sd_dropped_covered"], 300)
        self.assertGreater(stats["sd_roads_merged"], 20)

        cmap = carla.Map("HereBerlinHDTest", xodr_xml)
        wps = cmap.generate_waypoints(2.0)
        self.assertGreater(len(wps), 65000)
        # Verify multi-lane roads exist (4+ driving lanes)
        lanes_per_road = {}
        for wp in wps:
            lanes_per_road.setdefault(wp.road_id, set()).add(wp.lane_id)
        multi_4plus = sum(1 for s in lanes_per_road.values() if len(s) >= 4)
        self.assertGreater(multi_4plus, 80)

        # Verify default synthesize_unmarked_dividers=True produces dashed ("broken") dividers
        # on junction connecting roads (never bogus solid lines unless HERE-observed)
        import xml.etree.ElementTree as ET
        xodr_root = ET.fromstring(xodr_xml)
        junc_marks_broken = 0
        junc_marks_total = 0
        for r in xodr_root.findall("road"):
            if r.get("junction", "-1") != "-1":
                for rm in r.findall(".//roadMark"):
                    mtype = rm.get("type")
                    self.assertIn(mtype, ("none", "broken", "solid"))
                    junc_marks_total += 1
                    if mtype == "broken":
                        junc_marks_broken += 1
        self.assertGreater(junc_marks_total, 0)
        self.assertGreater(junc_marks_broken / junc_marks_total, 0.55)

        # Verify opt-out synthesize_unmarked_dividers=False suppresses assumed junction dividers
        xodr_strict, _ = osm_hdlm_xodr.convert_hdlm_osm_to_xodr(
            SAMPLE_V3_OSM,
            include_sd_fallback=False,
            add_corridor_sidewalks=True,
            synthesize_unmarked_dividers=False,
        )
        strict_root = ET.fromstring(xodr_strict)
        strict_none = 0
        strict_total = 0
        for r in strict_root.findall("road"):
            if r.get("junction", "-1") != "-1":
                for rm in r.findall(".//roadMark"):
                    mtype = rm.get("type")
                    self.assertIn(mtype, ("none", "broken"))
                    strict_total += 1
                    if mtype == "none":
                        strict_none += 1
        self.assertGreater(strict_total, 0)
        self.assertGreater(strict_none / strict_total, 0.70)

        # Verify stop lines exclude here:stopping_location=crosswalk and junction-interior bars
        from osm_crosswalks import extract_osm_crosswalks, make_lat_lon_projector
        proj = make_lat_lon_projector(carla_map=cmap, xodr_xml=xodr_xml)
        _, _, _, _, sl_cnt = osm_hdlm_xodr.generate_hdlm_stop_line_meshes(
            SAMPLE_V3_OSM, project_coord_fn=proj, carla_map=cmap
        )
        self.assertGreater(sl_cnt, 150)
        self.assertLess(sl_cnt, 400)

        # Verify HDLM corridor crosswalks are extracted cleanly as zebra crosswalks
        cws = extract_osm_crosswalks(SAMPLE_V3_OSM, project_coord_fn=proj, carla_map=cmap)
        self.assertGreater(len(cws), 100)

        # Verify direction-aware traffic sign snapping: 0 signs placed on driving asphalt/junctions
        import osm_traffic_signs
        osm_signs = osm_traffic_signs.extract_osm_traffic_signs(
            SAMPLE_V3_OSM, project_coord_fn=proj, carla_map=cmap
        )
        self.assertGreater(len(osm_signs), 80)
        for s in osm_signs:
            wp_chk = cmap.get_waypoint(
                carla.Location(s.location[0], s.location[1], 0.0),
                project_to_road=True,
                lane_type=carla.LaneType.Driving,
            )
            if wp_chk is not None:
                d_drv = math.hypot(
                    s.location[0] - wp_chk.transform.location.x,
                    s.location[1] - wp_chk.transform.location.y,
                )
                self.assertGreaterEqual(
                    d_drv,
                    wp_chk.lane_width * 0.5 + 0.25,
                    f"Sign {s.sign_id} (osm={s.osm_id}) encroached on driving lane (d={d_drv:.2f}m)",
                )

        # Verify ZERO OpenDRIVE corridor-to-junction-end topology violations and
        # ZERO unreferenced junction connecting roads (LibCarla skips unreferenced junction roads)
        roads_xml = {}
        for r in xodr_root.findall("road"):
            rid = int(r.attrib["id"])
            pred = r.find("./link/predecessor")
            succ = r.find("./link/successor")
            roads_xml[rid] = (
                int(r.get("junction", "-1")),
                (pred.get("elementType"), int(pred.get("elementId")), pred.get("contactPoint")) if pred is not None else None,
                (succ.get("elementType"), int(succ.get("elementId")), succ.get("contactPoint")) if succ is not None else None,
            )
        for rid, (jid, pred, succ) in roads_xml.items():
            if rid >= 2500 or jid != -1:
                continue
            for link in (pred, succ):
                if link and link[0] == "road" and link[1] in roads_xml:
                    _, tpred, tsucc = roads_xml[link[1]]
                    tlink = tpred if link[2] == "start" else tsucc
                    self.assertFalse(
                        tlink is not None and tlink[0] == "junction",
                        f"Corridor road {rid} links to road {link[1]}.{link[2]} which already links to {tlink}",
                    )
        ref_conn_roads = {
            int(c.attrib["connectingRoad"])
            for j in xodr_root.findall("junction")
            for c in j.findall("connection")
        }
        unref_junc = [rid for rid, (jid, _, _) in roads_xml.items() if jid != -1 and rid not in ref_conn_roads]
        self.assertEqual(unref_junc, [], f"Unreferenced junction roads skipped by LibCarla: {unref_junc}")

        # Verify ZERO SD fallback roads encroach mid-road or cross onto HD driving asphalt
        # (collinear butt-joints at open HD coverage boundaries are allowed within <= 4.0 m of an SD endpoint)
        from collections import defaultdict
        hd_wps = [w for w in wps if w.road_id < 2500]
        sd_wps = [w for w in wps if w.road_id >= 2500]
        sd_road_s_bounds = {}
        for sw in sd_wps:
            lo, hi = sd_road_s_bounds.get(sw.road_id, (sw.s, sw.s))
            sd_road_s_bounds[sw.road_id] = (min(lo, sw.s), max(hi, sw.s))
        hd_grid = defaultdict(list)
        for w in hd_wps:
            hd_grid[(int(w.transform.location.x // 25), int(w.transform.location.y // 25))].append(w)
        sd_interior_hits = 0
        for sw in sd_wps:
            lo_s, hi_s = sd_road_s_bounds[sw.road_id]
            # Ignore the terminal butt-joint sample where a collinear SD road abuts an HD boundary
            if (sw.s - lo_s) <= 4.5 or (hi_s - sw.s) <= 4.5:
                continue
            lx, ly = sw.transform.location.x, sw.transform.location.y
            cx, cy = int(lx // 25), int(ly // 25)
            hit = False
            for gx in (cx - 1, cx, cx + 1):
                for gy in (cy - 1, cy, cy + 1):
                    for hw in hd_grid.get((gx, gy), ()):
                        if math.hypot(lx - hw.transform.location.x, ly - hw.transform.location.y) < hw.lane_width * 0.5 + 1.0:
                            sd_interior_hits += 1
                            hit = True
                            break
                    if hit:
                        break
                if hit:
                    break
        self.assertEqual(sd_interior_hits, 0, f"SD fallback roads encroached on HD road asphalt ({sd_interior_hits} interior waypoints)")


class TestSidewalkCurbWinding(unittest.TestCase):
    """Global curb mesh winding verification: 0 back-face-culled faces on left & right sidewalks."""

    def test_left_and_right_sidewalk_curbs_zero_inverted_faces(self):
        # Road running along +Y: left sidewalk has inner_u = (+1, 0), right sidewalk has inner_u = (-1, 0)
        left_run = [
            osm_curbs.CurbRunPoint(s=float(i), x=-5.0, y=float(i), z=0.0, lane_width=2.0, inner_ux=1.0, inner_uy=0.0)
            for i in range(6)
        ]
        right_run = [
            osm_curbs.CurbRunPoint(s=float(i), x=5.0, y=float(i), z=0.0, lane_width=2.0, inner_ux=-1.0, inner_uy=0.0)
            for i in range(6)
        ]
        mesh = osm_curbs.build_sidewalk_curbs_geometry([left_run, right_run])
        verts, tris, norms = mesh["vertices"], mesh["triangles"], mesh["normals"]
        self.assertGreaterEqual(len(tris), 24)

        culled = 0
        for i0, i1, i2 in tris:
            v0, v1, v2 = verts[i0], verts[i1], verts[i2]
            e1 = (v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2])
            e2 = (v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2])
            fx = e1[1] * e2[2] - e1[2] * e2[1]
            fy = e1[2] * e2[0] - e1[0] * e2[2]
            fz = e1[0] * e2[1] - e1[1] * e2[0]
            n = norms[i0]
            if fx * n[0] + fy * n[1] + fz * n[2] < 0.0:
                culled += 1
        self.assertEqual(culled, 0, "All curb triangles must be front-facing in UE left-handed CW winding")

    def test_oneway_road_left_sidewalk_id_plus_1_points_toward_asphalt(self):
        import carla

        # One-way Eastbound road: left sidewalk id=+1, driving lane id=-1, right sidewalk id=-2
        xodr = """<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="4" name="oneway_curb_test" version="1.0"/>
  <road name="OneWay" length="20.0" id="1" junction="-1" rule="RHT">
    <planView><geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="20.0"><line/></geometry></planView>
    <elevationProfile><elevation s="0" a="0" b="0" c="0" d="0"/></elevationProfile>
    <lanes>
      <laneSection s="0">
        <left><lane id="1" type="sidewalk"><width sOffset="0" a="2.0" b="0" c="0" d="0"/></lane></left>
        <center><lane id="0" type="none"/></center>
        <right>
          <lane id="-1" type="driving"><width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane>
          <lane id="-2" type="sidewalk"><width sOffset="0" a="2.0" b="0" c="0" d="0"/></lane>
        </right>
      </laneSection>
    </lanes>
  </road>
</OpenDRIVE>"""
        cmap = carla.Map("oneway_curb_test", xodr)
        runs = osm_curbs.extract_sidewalk_curb_runs(cmap, xodr, step=1.0)
        self.assertEqual(len(runs), 2)
        wp_drv = cmap.get_waypoint_xodr(1, -1, 10.0)
        for run in runs:
            mid = run[len(run) // 2]
            # Vector from sidewalk center to driving lane center must agree (+dot) with (inner_ux, inner_uy)
            dx = wp_drv.transform.location.x - mid.x
            dy = wp_drv.transform.location.y - mid.y
            dot = dx * mid.inner_ux + dy * mid.inner_uy
            self.assertGreater(dot, 0.0, f"Sidewalk inner_u must point toward driving lane (got dot={dot})")


class TestMapBuilderUpgradesAndRegressions(unittest.TestCase):
    """Regression tests for Groups 1-3 upgrades: HDLM widths/G1 seams, signal sanitizer,
    3D elevation road clamping, railways, 3D roofs, and sidewalk-joint deck/curb split."""

    def test_hdlm_lane_width_monotonic_tapers_and_widenings(self):
        # 1. 2-node monotonic driving widening (2.78m -> 4.80m, Wilhelmstrasse regression)
        bl = [(0.0, 0.0), (17.0, 0.0)]
        br = [(0.0, 2.78), (17.0, 4.80)]
        w0, w1 = osm_hdlm_xodr._measure_lane_widths(bl, br, "driving")
        self.assertAlmostEqual(w0, 2.78, delta=0.15)
        self.assertAlmostEqual(w1, 4.80, delta=0.15)

        # 2. Split multi-segment driving taper (0.00m -> 1.46m, Karl-Liebknecht-Strasse regression)
        bl2 = [(0.0, 0.0), (21.0, 0.0)]
        br2 = [(0.0, 0.0), (21.0, 1.46)]
        w0_s, w1_s = osm_hdlm_xodr._measure_lane_widths(bl2, br2, "driving")
        self.assertLess(w0_s, 0.25)
        self.assertAlmostEqual(w1_s, 1.46, delta=0.15)

        # 3. Tapered cycling approach wedge (1.11m -> 0.02m, Dorotheenstrasse regression)
        bl3 = [(0.0, 0.0), (9.8, 0.0)]
        br3 = [(0.0, 1.11), (9.8, 0.02)]
        w0_c, w1_c = osm_hdlm_xodr._measure_lane_widths(bl3, br3, "cycling")
        self.assertAlmostEqual(w0_c, 1.11, delta=0.15)
        self.assertLess(w1_c, 0.15)

    def test_g1_planview_preserves_small_pinned_seam_tangent(self):
        import xml.etree.ElementTree as ET
        # 0.5 degree pinned start tangent on a 2-node segment must emit paramPoly3, not <line/>
        ang = math.radians(0.5)
        length, geoms = osm_hdlm_xodr._fit_planview_xml(
            [(0.0, 0.0), (20.0, 0.0)],
            start_tangent=(math.cos(ang), math.sin(ang)),
        )
        self.assertGreater(length, 19.9)
        self.assertEqual(len(geoms), 1)
        g_el = ET.fromstring(geoms[0])
        self.assertIsNotNone(g_el.find("paramPoly3"), "Pinned 0.5 deg tangent must not be discarded to <line/>")
        self.assertAlmostEqual(float(g_el.attrib["hdg"]), ang, places=5)

    def test_opendrive_signal_sanitizer_clears_driving_lane_overlap(self):
        import carla
        import osm_traffic_signs

        # Place a traffic light and speed sign directly in the center of driving lane -1 (t=-1.75)
        xodr = """<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="4" name="sig_san_test" version="1.0"/>
  <road name="Main" length="40.0" id="1" junction="-1" rule="RHT">
    <planView><geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="40.0"><line/></geometry></planView>
    <elevationProfile><elevation s="0" a="0" b="0" c="0" d="0"/></elevationProfile>
    <lanes>
      <laneSection s="0">
        <center><lane id="0" type="none"/></center>
        <right>
          <lane id="-1" type="driving"><width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane>
          <lane id="-2" type="sidewalk"><width sOffset="0" a="2.0" b="0" c="0" d="0"/></lane>
        </right>
      </laneSection>
    </lanes>
    <signals>
      <signal s="15.0" t="-1.75" id="1001" name="Signal_1001" dynamic="yes" orientation="+" zOffset="0.0" country="DEU" type="1000001" subtype="-1" height="1.0" width="0.4"/>
      <signal s="25.0" t="-1.75" id="2001" name="Speed_50" dynamic="no" orientation="+" zOffset="2.2" country="DEU" type="274" subtype="50" value="50" unit="km/h" height="0.6" width="0.6"/>
    </signals>
  </road>
</OpenDRIVE>"""
        sanitized, stats = osm_traffic_signs.sanitize_opendrive_signals_off_driving_lanes(xodr)
        self.assertEqual(stats["remaining"], 0)
        self.assertEqual(stats["dropped"], 0)
        self.assertEqual(stats["nudged"], 2)

        cmap = carla.Map("sig_san_test", sanitized)
        for lm in cmap.get_all_landmarks():
            w = cmap.get_waypoint(lm.transform.location, project_to_road=False, lane_type=carla.LaneType.Driving)
            self.assertIsNone(w, f"Sanitized landmark {lm.id} still overlaps driving lane")

    def test_elevation_road_clearance_clamp_and_railway_exclusion(self):
        import carla
        import osm_elevation
        import osm_railways

        xodr = """<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="4" name="elev_test" version="1.0"/>
  <road name="R1" length="30.0" id="1" junction="-1" rule="RHT">
    <planView><geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="30.0"><line/></geometry></planView>
    <elevationProfile><elevation s="0" a="2.0" b="0" c="0" d="0"/></elevationProfile>
    <lanes>
      <laneSection s="0">
        <center><lane id="0" type="none"/></center>
        <right>
          <lane id="-1" type="driving"><width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane>
        </right>
      </laneSection>
    </lanes>
  </road>
</OpenDRIVE>"""
        cmap = carla.Map("elev_test", xodr)
        em = osm_elevation.ElevationModel()
        grid = em.build_road_clearance_grid(cmap)
        # Road is at z=2.0 along y=1.75; terrain vertex at z=2.5 must clamp strictly below road deck
        z_clamped = osm_elevation.ElevationModel.clamp_z_to_roads(15.0, 1.75, 2.5, grid, radius_pad=0.5)
        self.assertLessEqual(z_clamped, 1.90)

        corridors = [[(0.0, 0.0), (50.0, 0.0)]]
        self.assertTrue(osm_railways.point_under_elevated_railway(25.0, 2.0, corridors, half_width_m=3.6))
        self.assertFalse(osm_railways.point_under_elevated_railway(25.0, 10.0, corridors, half_width_m=3.6))

    def test_sidewalk_joint_deck_curb_split_geometry(self):
        import osm_sidewalk_joints as osj

        arc = osj.SidewalkJointArc(
            start_ep_id=0,
            end_ep_id=1,
            curb_pts=[(0.0, 0.0), (2.0, 0.0), (4.0, 0.0)],
            outer_pts=[(0.0, 2.0), (2.0, 2.0), (4.0, 2.0)],
            normals_in=[(0.0, -1.0), (0.0, -1.0), (0.0, -1.0)],
            z_vals=[0.0, 0.0, 0.0],
            length_m=4.0,
        )
        geom = osj.build_sidewalk_joints_geometry([arc], split_curbs=True)
        self.assertGreater(len(geom["vertices"]), 0)
        self.assertGreater(len(geom["triangles"]), 0)
        self.assertIn("curbs", geom)
        self.assertGreater(len(geom["curbs"]["vertices"]), 0)
        self.assertGreater(len(geom["curbs"]["triangles"]), 0)

    def test_junction_lane_markings_multi_road_and_single_road_skip(self):
        import carla
        import osm_road_markings as orm

        xodr = """<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="4" name="JuncMarkTest" version="1.0" date="2026-01-01" north="100" south="-100" east="100" west="-100"/>
  <road name="R10_EW" length="20.0" id="10" junction="100">
    <planView><geometry s="0.0" x="-10.0" y="0.0" hdg="0.0" length="20.0"><line/></geometry></planView>
    <lanes><laneSection s="0.0">
      <center><lane id="0" type="none" level="false"><roadMark sOffset="0.0" type="broken" color="white" width="0.12"/></lane></center>
      <right>
        <lane id="-1" type="driving" level="false"><width sOffset="0.0" a="3.5" b="0" c="0" d="0"/><roadMark sOffset="0.0" type="broken" color="white" width="0.12"/></lane>
        <lane id="-2" type="driving" level="false"><width sOffset="0.0" a="3.5" b="0" c="0" d="0"/><roadMark sOffset="0.0" type="solid" color="white" width="0.12"/></lane>
      </right>
    </laneSection></lanes>
  </road>
  <road name="R11_NS" length="20.0" id="11" junction="100">
    <planView><geometry s="0.0" x="0.0" y="-10.0" hdg="1.57079632679" length="20.0"><line/></geometry></planView>
    <lanes><laneSection s="0.0">
      <center><lane id="0" type="none" level="false"><roadMark sOffset="0.0" type="broken" color="white" width="0.12"/></lane></center>
      <right>
        <lane id="-1" type="driving" level="false"><width sOffset="0.0" a="3.5" b="0" c="0" d="0"/><roadMark sOffset="0.0" type="broken" color="white" width="0.12"/></lane>
      </right>
    </laneSection></lanes>
  </road>
  <road name="R12_EW_Overlap" length="20.0" id="12" junction="100">
    <planView><geometry s="0.0" x="-10.0" y="0.0" hdg="0.0" length="20.0"><line/></geometry></planView>
    <lanes><laneSection s="0.0">
      <center><lane id="0" type="none" level="false"><roadMark sOffset="0.0" type="broken" color="white" width="0.12"/></lane></center>
      <right>
        <lane id="-1" type="driving" level="false"><width sOffset="0.0" a="3.5" b="0" c="0" d="0"/><roadMark sOffset="0.0" type="broken" color="white" width="0.12"/></lane>
      </right>
    </laneSection></lanes>
  </road>
  <road name="R20_Single" length="20.0" id="20" junction="200">
    <planView><geometry s="0.0" x="50.0" y="0.0" hdg="0.0" length="20.0"><line/></geometry></planView>
    <lanes><laneSection s="0.0">
      <center><lane id="0" type="none" level="false"><roadMark sOffset="0.0" type="broken" color="white" width="0.12"/></lane></center>
      <right>
        <lane id="-1" type="driving" level="false"><width sOffset="0.0" a="3.5" b="0" c="0" d="0"/><roadMark sOffset="0.0" type="broken" color="white" width="0.12"/></lane>
      </right>
    </laneSection></lanes>
  </road>
  <junction id="100" name="MultiJunc">
    <connection id="0" incomingRoad="10" connectingRoad="10" contactPoint="start"><laneLink from="-1" to="-1"/></connection>
    <connection id="1" incomingRoad="11" connectingRoad="11" contactPoint="start"><laneLink from="-1" to="-1"/></connection>
    <connection id="2" incomingRoad="12" connectingRoad="12" contactPoint="start"><laneLink from="-1" to="-1"/></connection>
  </junction>
  <junction id="200" name="SingleJunc">
    <connection id="0" incomingRoad="20" connectingRoad="20" contactPoint="start"><laneLink from="-1" to="-1"/></connection>
  </junction>
</OpenDRIVE>
"""
        cmap = carla.Map("JuncMarkTest", xodr)
        res = orm.generate_junction_lane_markings_mesh(carla_map=cmap, xodr_xml=xodr)
        m = res["metrics"]
        self.assertEqual(m["junctions"], 1)  # Only multi-road J100; single-road J200 skipped
        self.assertEqual(m["roads"], 2)      # R10 + perpendicular R11; duplicate R12 deduped
        self.assertGreater(m["dashes"], 10)
        self.assertGreaterEqual(m["solid_segments"], 1)
        self.assertGreater(m["skipped_duplicates"], 5)

        verts = res["vertices"]
        tris = res["triangles"]
        self.assertGreater(len(verts), 0)
        self.assertGreater(len(tris), 0)
        # Ensure zero vertices belong to single-road junction J200 (at x >= 50)
        self.assertLess(max(v[0] for v in verts), 25.0)
        # Ensure all vertices sit cleanly above road asphalt and every triangle faces skyward
        self.assertGreaterEqual(min(v[2] for v in verts), 0.015)
        for i0, i1, i2 in tris:
            v0, v1, v2 = verts[i0], verts[i1], verts[i2]
            fz = (v2[0] - v0[0]) * (v1[1] - v0[1]) - (v2[1] - v0[1]) * (v1[0] - v0[0])
            self.assertGreaterEqual(fz, 0.0)

    def test_junction_pinched_merge_decomposed_and_zero_lateral_jump(self):
        import math
        import xml.etree.ElementTree as ET
        import carla
        import osm_hdlm_xodr

        # Compile v3 Berlin HDLM sample and verify zero pinched junction driving lanes
        # remain and every decomposed junction merge/split has smooth continuity.
        if not SAMPLE_V3_OSM.exists():
            self.skipTest("v3 Berlin HDLM sample not present")
        xodr_xml, stats = osm_hdlm_xodr.convert_hdlm_osm_to_xodr(
            SAMPLE_V3_OSM,
            include_sd_fallback=False,
            add_corridor_sidewalks=True,
            synthesize_unmarked_dividers=True,
        )
        self.assertGreater(stats.get("junc_pinched_decomposed", 0), 0)
        root = ET.fromstring(xodr_xml)
        # Road IDs and junction IDs must be strictly disjoint for LibCarla's MapBuilder::GetNextRoad
        road_ids = {r.get("id") for r in root.findall("road")}
        junc_ids = {j.get("id") for j in root.findall("junction")}
        self.assertEqual(len(road_ids & junc_ids), 0, "Road and junction IDs must not collide")
        cmap = carla.Map("PinchedMergeTest", xodr_xml)

        for r in root.findall("road"):
            if r.get("junction", "-1") == "-1":
                continue
            rid = int(r.get("id"))
            L = float(r.get("length", "0"))
            for ls in r.findall("./lanes/laneSection"):
                for grp in ("left", "right"):
                    for l in ls.findall(f"./{grp}/lane"):
                        if l.get("type") not in ("driving", "restricted"):
                            continue
                        w = l.find("width")
                        w0 = float(w.get("a"))
                        w1 = w0 + float(w.get("b", "0")) * L
                        # No junction driving lane should pinch below 0.80 m from a full lane
                        self.assertFalse(
                            min(w0, w1) < 0.80 and max(w0, w1) >= 1.50,
                            f"Pinched junction driving lane remaining: road={rid} lid={l.get('id')} w={w0:.2f}->{w1:.2f}",
                        )

        # Verify no corridor pinched tip produces >1.5 m waypoint lateral jumps
        for r in root.findall("road"):
            if r.get("junction", "-1") != "-1":
                continue
            rid = int(r.get("id"))
            L = float(r.get("length", "0"))
            for ls in r.findall("./lanes/laneSection"):
                for grp in ("left", "right"):
                    for l in ls.findall(f"./{grp}/lane"):
                        if l.get("type") not in ("driving", "restricted"):
                            continue
                        lid = int(l.get("id"))
                        w = l.find("width")
                        w0 = float(w.get("a"))
                        w1 = w0 + float(w.get("b", "0")) * L
                        if w1 < 0.80 and w0 >= 1.50:
                            wp_e = cmap.get_waypoint_xodr(rid, lid, max(0.05, L - 0.1))
                            if wp_e:
                                for nxt in wp_e.next(0.5):
                                    if nxt.road_id != rid:
                                        d = math.hypot(
                                            nxt.transform.location.x - wp_e.transform.location.x,
                                            nxt.transform.location.y - wp_e.transform.location.y,
                                        )
                                        self.assertLessEqual(d, 1.5)

    def test_stop_line_dedup_suppresses_shadowed_synthetic_bars(self):
        """Authentic HDLM stop lines take priority over shadowed synthetic full-carriageway bars."""
        from osm_hdlm_xodr import generate_hdlm_stop_line_meshes

        osm_xml = """<?xml version='1.0' encoding='UTF-8'?>
<osm version='0.6'>
  <node id='1' lat='0.00000' lon='0.00000'/>
  <node id='2' lat='0.00008' lon='0.00000'/>
  <node id='3' lat='0.00000' lon='-0.00005'/>
  <node id='4' lat='0.00010' lon='-0.00005'/>
  <node id='5' lat='0.00000' lon='0.00025'/>
  <node id='6' lat='0.00008' lon='0.00025'/>
  <way id='100'>
    <nd ref='1'/><nd ref='2'/>
    <tag k='road_marking' v='stop_line'/>
    <tag k='here:source' v='hdlm'/>
    <tag k='here:stopping_location' v='stop_line'/>
  </way>
  <way id='101'>
    <nd ref='3'/><nd ref='4'/>
    <tag k='road_marking' v='stop_line'/>
    <tag k='width' v='0.40'/>
  </way>
  <way id='102'>
    <nd ref='5'/><nd ref='6'/>
    <tag k='road_marking' v='stop_line'/>
    <tag k='width' v='0.40'/>
  </way>
</osm>"""
        # Flat equirectangular projector (~111 km/deg): way 101 is ~5.5m behind authentic HDLM way 100
        # (must be suppressed), while way 102 is ~27.8m away (must be preserved).
        proj = lambda lat, lon: (lon * 111000.0, -lat * 111000.0, 0.0)
        verts, tris, _norms, _uvs, count = generate_hdlm_stop_line_meshes(
            osm_xml, project_coord_fn=proj, carla_map=None
        )
        self.assertEqual(count, 2, "Shadowed synthetic bar within 10m of HDLM bar must be suppressed")
        self.assertGreater(len(verts), 0)
        self.assertGreater(len(tris), 0)

    def test_hdlm_backward_signal_and_junction_mouth_crosswalk(self):
        """Validates HERE backward-lane signal extraction and junction-mouth crosswalk recovery."""
        try:
            import carla
        except ImportError:
            self.skipTest("carla Python API not available")

        from osm_crosswalks import extract_osm_crosswalks
        from osm_traffic_lights import extract_osm_traffic_signals

        # Build a clean T/cross OpenDRIVE with corridor road 1 (x=0..40) entering junction 100001 (x=40..56)
        xodr_xml = """<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="4" name="SignalCwTest" version="1.0">
    <geoReference>+proj=tmerc +lat_0=52.5 +lon_0=13.4 +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs</geoReference>
  </header>
  <road name="WestArm" length="40.0" id="1" junction="-1" rule="RHT">
    <link><successor elementType="junction" elementId="100001"/></link>
    <planView><geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="40.0"><line/></geometry></planView>
    <elevationProfile><elevation s="0.0" a="0.0" b="0.0" c="0.0" d="0.0"/></elevationProfile>
    <lanes>
      <laneSection s="0.0">
        <left>
          <lane id="2" type="sidewalk" level="false"><width sOffset="0.0" a="2.5" b="0.0" c="0.0" d="0.0"/></lane>
          <lane id="1" type="driving" level="false"><link><successor id="1"/></link><width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/></lane>
        </left>
        <center><lane id="0" type="none" level="false"/></center>
        <right>
          <lane id="-1" type="driving" level="false"><link><successor id="-1"/></link><width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/></lane>
          <lane id="-2" type="sidewalk" level="false"><width sOffset="0.0" a="2.5" b="0.0" c="0.0" d="0.0"/></lane>
        </right>
      </laneSection>
    </lanes>
  </road>
  <road name="EastArm" length="40.0" id="2" junction="-1" rule="RHT">
    <link><predecessor elementType="junction" elementId="100001"/></link>
    <planView><geometry s="0.0" x="56.0" y="0.0" hdg="0.0" length="40.0"><line/></geometry></planView>
    <elevationProfile><elevation s="0.0" a="0.0" b="0.0" c="0.0" d="0.0"/></elevationProfile>
    <lanes>
      <laneSection s="0.0">
        <left>
          <lane id="2" type="sidewalk" level="false"><width sOffset="0.0" a="2.5" b="0.0" c="0.0" d="0.0"/></lane>
          <lane id="1" type="driving" level="false"><link><predecessor id="1"/></link><width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/></lane>
        </left>
        <center><lane id="0" type="none" level="false"/></center>
        <right>
          <lane id="-1" type="driving" level="false"><link><predecessor id="-1"/></link><width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/></lane>
          <lane id="-2" type="sidewalk" level="false"><width sOffset="0.0" a="2.5" b="0.0" c="0.0" d="0.0"/></lane>
        </right>
      </laneSection>
    </lanes>
  </road>
  <road name="JuncConn" length="16.0" id="10" junction="100001" rule="RHT">
    <link>
      <predecessor elementType="road" elementId="1" contactPoint="end"/>
      <successor elementType="road" elementId="2" contactPoint="start"/>
    </link>
    <planView><geometry s="0.0" x="40.0" y="0.0" hdg="0.0" length="16.0"><line/></geometry></planView>
    <elevationProfile><elevation s="0.0" a="0.0" b="0.0" c="0.0" d="0.0"/></elevationProfile>
    <lanes>
      <laneSection s="0.0">
        <left>
          <lane id="1" type="driving" level="false"><link><predecessor id="1"/><successor id="1"/></link><width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/></lane>
        </left>
        <center><lane id="0" type="none" level="false"/></center>
        <right>
          <lane id="-1" type="driving" level="false"><link><predecessor id="-1"/><successor id="-1"/></link><width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/></lane>
        </right>
      </laneSection>
    </lanes>
  </road>
  <junction id="100001" name="J1">
    <connection id="1" incomingRoad="1" connectingRoad="10" contactPoint="start"><laneLink from="-1" to="-1"/></connection>
    <connection id="2" incomingRoad="2" connectingRoad="10" contactPoint="end"><laneLink from="1" to="1"/></connection>
  </junction>
</OpenDRIVE>"""
        cmap = carla.Map("SignalCwTest", xodr_xml)

        # Direct linear projector where (lon, lat) encode CARLA (x, y) meters * 1e-4
        proj = lambda lat, lon: (lon * 1e4, lat * 1e4, 0.0)
        # OSM contains:
        #  - backward-labeled westbound lane on EastArm (x=96->56, y=-1.75) ALREADY in travel direction
        #  - traffic_signals node at junction center (x=48, y=0) facing West (compass 270 -> CARLA yaw 180)
        #  - junction-mouth HDLM crosswalk bar at x=42.5 (2.5m into junction from WestArm seam x=40)
        #  - deep junction-interior HDLM crosswalk bar at x=48.0 (8m from both seams -> must be rejected)
        osm_xml = """<?xml version='1.0' encoding='UTF-8'?>
<osm version='0.6'>
  <node id='1' lat='-0.000175' lon='0.0096'/>
  <node id='2' lat='-0.000175' lon='0.0056'/>
  <node id='3' lat='0.000000' lon='0.0048'>
    <tag k='highway' v='traffic_signals'/>
    <tag k='direction' v='270'/>
    <tag k='here:controls:lane_group_id' v='lg_east'/>
    <tag k='here:controls:direction' v='backward'/>
    <tag k='here:controls:lanes' v='lg_east_lane_1'/>
  </node>
  <node id='10' lat='-0.000300' lon='0.00425'/>
  <node id='11' lat='0.000300' lon='0.00425'/>
  <node id='12' lat='-0.000300' lon='0.00480'/>
  <node id='13' lat='0.000300' lon='0.00480'/>
  <way id='200'>
    <nd ref='1'/><nd ref='2'/>
    <tag k='highway' v='lane'/>
    <tag k='here:id' v='lg_east_lane_1'/>
    <tag k='here:direction' v='backward'/>
    <tag k='lane:type' v='driving'/>
  </way>
  <way id='300'>
    <nd ref='10'/><nd ref='11'/>
    <tag k='road_marking' v='stop_line'/>
    <tag k='here:source' v='hdlm'/>
    <tag k='here:stopping_location' v='crosswalk'/>
  </way>
  <way id='301'>
    <nd ref='12'/><nd ref='13'/>
    <tag k='road_marking' v='stop_line'/>
    <tag k='here:source' v='hdlm'/>
    <tag k='here:stopping_location' v='crosswalk'/>
  </way>
</osm>"""
        with tempfile.NamedTemporaryFile("w", suffix=".osm", delete=False) as tf:
            tf.write(osm_xml)
            osm_tmp = Path(tf.name)
        try:
            sigs = extract_osm_traffic_signals(osm_tmp, project_coord_fn=proj, carla_map=cmap)
            self.assertEqual(len(sigs), 1, "Backward travel-ordered lane signal must resolve cleanly")
            self.assertEqual(sigs[0].road_id, 2)
            self.assertEqual(sigs[0].lane_id, 1)

            cws = extract_osm_crosswalks(osm_tmp, project_coord_fn=proj, carla_map=cmap)
            self.assertEqual(len(cws), 1, "Junction-mouth HDLM crosswalk must be recovered and interior marker skipped")
            self.assertEqual(cws[0].road_id, 1)
            self.assertGreater(cws[0].location[0], 40.5, "Junction-mouth crosswalk must sit ahead of corridor seam")
            self.assertLess(cws[0].location[0], 45.0, "Junction-mouth crosswalk must stay at junction mouth")
        finally:
            osm_tmp.unlink(missing_ok=True)

    def test_sidewalk_apron_and_furniture_zoning_and_obstacles(self):
        """Validates building-clipped outer sidewalk aprons (A1), furniture zoning (B), and obstacle boxes (C)."""
        try:
            import carla
        except ImportError:
            self.skipTest("carla Python API not available")

        from osm_clutter import (
            ClutterItem,
            generate_clutter_obstacle_geometry,
            synthesize_procedural_sidewalk_clutter,
        )
        from osm_lighting import StreetLamp, generate_lighting_obstacle_geometry
        from osm_sidewalk_joints import SidewalkApronConfig, generate_sidewalk_apron_mesh
        from osm_traffic_lights import TrafficSignal, generate_traffic_light_obstacle_geometry

        # Straight 80m road with 3.5m driving lanes and 2.0m sidewalks on both sides (road y in [-5.5, +5.5])
        xodr_xml = """<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="4" name="ApronTest" version="1.0">
    <geoReference>+proj=tmerc +lat_0=52.5 +lon_0=13.4 +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs</geoReference>
  </header>
  <road name="Boulevard" length="80.0" id="1" junction="-1" rule="RHT">
    <planView><geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="80.0"><line/></geometry></planView>
    <elevationProfile><elevation s="0.0" a="0.0" b="0.0" c="0.0" d="0.0"/></elevationProfile>
    <lanes>
      <laneSection s="0.0">
        <left>
          <lane id="2" type="sidewalk" level="false"><width sOffset="0.0" a="2.0" b="0.0" c="0.0" d="0.0"/></lane>
          <lane id="1" type="driving" level="false"><width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/></lane>
        </left>
        <center><lane id="0" type="none" level="false"/></center>
        <right>
          <lane id="-1" type="driving" level="false"><width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/></lane>
          <lane id="-2" type="sidewalk" level="false"><width sOffset="0.0" a="2.0" b="0.0" c="0.0" d="0.0"/></lane>
        </right>
      </laneSection>
    </lanes>
  </road>
</OpenDRIVE>"""
        cmap = carla.Map("ApronTest", xodr_xml)

        # Place a building 3.6 m past the +Y right sidewalk outer edge (y=5.5 -> building starts at y=9.1)
        bldg = [(10.0, 9.1), (70.0, 9.1), (70.0, 20.0), (10.0, 20.0)]
        ap_res = generate_sidewalk_apron_mesh(
            carla_map=cmap,
            xodr_xml_content=xodr_xml,
            config=SidewalkApronConfig(base_width_m=2.5, building_snap_max_m=4.8),
            building_polygons=[bldg],
        )
        self.assertGreater(len(ap_res["vertices"]), 0)
        self.assertGreater(len(ap_res["deck_triangles"]), 0)
        self.assertGreater(ap_res["metrics"]["area_m2"], 250.0)

        # Verify zero deck vertices intrude into driving asphalt (|y| < 3.5 - 0.1) or building interior (y > 9.3, 12<x<68)
        deck_vids = {vi for tri in ap_res["deck_triangles"] for vi in tri}
        for vi in deck_vids:
            vx, vy, _vz = ap_res["vertices"][vi]
            self.assertGreaterEqual(abs(vy), 3.5, f"Apron vertex intruded onto driving lane at ({vx:.2f}, {vy:.2f})")
            if 12.0 <= vx <= 68.0:
                self.assertLessEqual(vy, 9.35, f"Apron vertex intruded into building at ({vx:.2f}, {vy:.2f})")

        # Verify furniture zoning: benches sit in outer zone (~curb+2.25 -> |y| >= 5.2), bins hug curb (~curb+0.45 -> |y| <= 4.3)
        synth = synthesize_procedural_sidewalk_clutter(
            cmap,
            building_polygons=[bldg],
            tree_interval=25.0,
            bench_interval=25.0,
            bin_interval=25.0,
            min_dist_to_existing=1.0,
        )
        benches = [c for c in synth if c.category == "bench"]
        bins = [c for c in synth if c.category == "waste_basket"]
        self.assertGreater(len(benches), 0)
        self.assertGreater(len(bins), 0)
        for b in benches:
            self.assertGreaterEqual(abs(b.location[1]), 5.2, "Bench must sit in outer furniture zone, not mid-sidewalk")
        for wb in bins:
            self.assertLessEqual(abs(wb.location[1]), 4.3, "Waste basket must hug the curb utility strip")

        # Verify Recast obstacle box generators emit watertight solid boxes for clutter, lamps, and traffic lights
        obs_c = generate_clutter_obstacle_geometry(synth)
        self.assertEqual(len(obs_c), len(synth))
        self.assertEqual(len(obs_c[0][0]), 8)
        self.assertEqual(len(obs_c[0][1]), 10)

        obs_l = generate_lighting_obstacle_geometry([
            StreetLamp(
                lamp_id="l1",
                model_type="urban_avenue",
                mesh_path="/Game/Lamp",
                location=(20.0, 4.0, 0.15),
                rotation=(0.0, 0.0, 0.0),
                height=6.0,
                arm_reach=1.5,
                lumens=4000.0,
                color_temp=3500,
                color_rgb=(255, 235, 205),
            )
        ])
        self.assertEqual(len(obs_l), 1)
        obs_t = generate_traffic_light_obstacle_geometry([
            TrafficSignal("t1", "1", 1, -1, -1, -1, 40.0, -4.0, (40.0, 4.0, 0.15), (0.0, 0.0, 0.0), "vertical_post", "/Game/TL")
        ])
        self.assertEqual(len(obs_t), 1)


class TestMapBuilderDependenciesAndSatelliteSafety(unittest.TestCase):
    """Tests for fail-fast dependency hints and satellite road/elevation carving safety."""

    def test_missing_dependencies_fail_fast_with_install_hints(self):
        from Util.MapBuilder.carla_map import (
            check_build_dependencies,
            detect_model_extensions,
            format_missing_dependencies_message,
        )

        # Simulate missing cv2, matplotlib, carla, and DracoPy
        def fake_finder(mod_name: str):
            return None if mod_name in ("carla", "cv2", "matplotlib", "DracoPy") else object()

        missing = check_build_dependencies(
            need_carla=True,
            need_build_extras=True,
            need_draco=True,
            module_finder=fake_finder,
        )
        missing_names = [m[0] for m in missing]
        self.assertEqual(missing_names, ["carla", "cv2", "matplotlib", "DracoPy"])

        msg = format_missing_dependencies_message(
            missing,
            context="carla-map build",
            python_exe="/usr/bin/python3.10",
            wheel_path=Path("/opt/carla/PythonAPI/carla/dist/carla-1.0-cp310-arm64.whl"),
        )
        self.assertIn("opencv-python", msg)
        self.assertIn("matplotlib", msg)
        self.assertIn("DracoPy", msg)
        self.assertIn("/usr/bin/python3.10 -m pip install /opt/carla/PythonAPI/carla/dist/carla-1.0-cp310-arm64.whl", msg)
        self.assertIn("/usr/bin/python3.10 -m pip install opencv-python matplotlib DracoPy", msg)

        # Verify Draco & KTX2 extension sniffing on a synthetic GLB header
        with tempfile.TemporaryDirectory() as td:
            glb = Path(td) / "landmark.glb"
            glb.write_bytes(b"glTF\x02\x00\x00\x00{\"extensionsUsed\":[\"KHR_draco_mesh_compression\",\"KHR_texture_basisu\"]}")
            uses_draco, uses_ktx2 = detect_model_extensions([glb])
            self.assertTrue(uses_draco)
            self.assertTrue(uses_ktx2)

    def test_terrain_carve_fails_loudly_without_cv2(self):
        from unittest import mock
        from Util.MapBuilder.osm_terrain import carve_and_triangulate_landuse_polygon

        poly = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)]
        with mock.patch.dict(sys.modules, {"cv2": None}):
            with self.assertRaises(RuntimeError) as ctx:
                carve_and_triangulate_landuse_polygon(poly)
        self.assertIn("opencv-python", str(ctx.exception))

    def test_satellite_no_munich_leak_and_marks_offline_synthetic(self):
        from unittest import mock
        from Util.MapBuilder.osm_satellite import fetch_or_load_satellite_imagery

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_osm = td_p / "berlin_test.osm"
            fake_osm.write_text("<osm version='0.6'/>", encoding="utf-8")
            cache_dir = td_p / "cache"

            with mock.patch("urllib.request.urlopen", side_effect=OSError("offline")):
                img, meta = fetch_or_load_satellite_imagery(
                    52.515, 13.385, 52.518, 13.392,
                    zoom=18,
                    cache_dir=cache_dir,
                    osm_path=fake_osm,
                )
            self.assertTrue(meta.is_synthetic)
            self.assertNotIn("munich", str(meta.image_path).lower())
            # Synthetic fallback must NOT be written into disk cache to poison future online runs
            self.assertFalse(meta.image_path.exists())
            self.assertGreater(img.width, 0)

    def test_satellite_green_parcel_carves_roads_and_drapes_3d_elevation(self):
        import carla
        from Util.MapBuilder.osm_satellite import (
            SatelliteGreenParcel,
            generate_satellite_green_mesh_and_foliage,
        )

        # Straight road along X at depressed 3D elevation z = -1.2 m (driving |y|<=3.5, sidewalks |y|<=5.5)
        xodr = """<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="4" name="SatTest" north="100" south="-100" east="100" west="-100"/>
  <road name="R1" length="80.0" id="1" junction="-1">
    <planView><geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="80.0"><line/></geometry></planView>
    <elevationProfile><elevation s="0.0" a="-1.2" b="0.0" c="0.0" d="0.0"/></elevationProfile>
    <lanes>
      <laneSection s="0.0">
        <left>
          <lane id="2" type="sidewalk" level="false"><width sOffset="0.0" a="2.0" b="0" c="0" d="0"/></lane>
          <lane id="1" type="driving" level="false"><width sOffset="0.0" a="3.5" b="0" c="0" d="0"/></lane>
        </left>
        <center><lane id="0" type="none" level="false"/></center>
        <right>
          <lane id="-1" type="driving" level="false"><width sOffset="0.0" a="3.5" b="0" c="0" d="0"/></lane>
          <lane id="-2" type="sidewalk" level="false"><width sOffset="0.0" a="2.0" b="0" c="0" d="0"/></lane>
        </right>
      </laneSection>
    </lanes>
  </road>
</OpenDRIVE>"""
        cmap = carla.Map("SatTest", xodr)

        # Giant green parcel spanning straight across the depressed road and sidewalks
        parcel = SatelliteGreenParcel(
            parcel_id="sat_green_001",
            polygon_carla=[(10.0, -20.0), (70.0, -20.0), (70.0, 20.0), (10.0, 20.0)],
            area_m2=2400.0,
            vegetation_fraction=0.75,
            center_carla=(40.0, 0.0),
        )
        mesh, hism, _obs, foliage = generate_satellite_green_mesh_and_foliage(
            [parcel],
            cmap,
            building_polygons=[],
            elevation_fn=lambda x, y: -1.2,
        )
        verts = mesh["vertices"]
        tris = mesh["triangles"]
        self.assertGreater(len(tris), 0, "Expected carved green grass regions on both sides of the road")

        # 1. Zero green top-deck triangles may sit over driving lanes or sidewalks (|y| < 5.4)
        for i0, i1, i2 in tris:
            v0, v1, v2 = verts[i0], verts[i1], verts[i2]
            # Check horizontal deck triangles (skip vertical skirt quads)
            if abs(v0[2] - v1[2]) < 0.05 and abs(v1[2] - v2[2]) < 0.05:
                cy = (v0[1] + v1[1] + v2[1]) / 3.0
                self.assertGreaterEqual(abs(cy), 5.4, f"Satellite grass covered road/sidewalk at y={cy:.2f}")
                self.assertLess(v0[2], -1.0, f"Satellite grass floated above 3D elevation at z={v0[2]:.2f}")

        # 2. Zero satellite trees may spawn on driving lanes or sidewalks, and all sit at 3D ground Z
        self.assertGreater(len(foliage), 0)
        for item in foliage:
            tx, ty, tz = item.location
            self.assertGreaterEqual(abs(ty), 5.6, f"Satellite tree spawned on road/sidewalk at ({tx:.2f}, {ty:.2f})")
            self.assertAlmostEqual(tz, -1.2 - 0.025 + 0.05, delta=0.1)

    def test_satellite_spectral_rejects_warm_sandstone_and_concrete(self):
        from PIL import Image
        from Util.MapBuilder.osm_satellite import compute_spectral_classification

        # Build a 3-band test image: warm sandstone (R=140,G=136,B=105), grey concrete (102,105,100), real grass (55,120,45)
        img = Image.new("RGB", (30, 10))
        for y in range(10):
            for x in range(10):
                img.putpixel((x, y), (140, 136, 105))
            for x in range(10, 20):
                img.putpixel((x, y), (102, 105, 100))
            for x in range(20, 30):
                img.putpixel((x, y), (55, 120, 45))

        cls = compute_spectral_classification(img)
        self.assertFalse(bool(cls.vegetation_mask[:, :10].any()), "Warm sandstone must not be classified as vegetation")
        self.assertFalse(bool(cls.vegetation_mask[:, 10:20].any()), "Grey concrete must not be classified as vegetation")
        self.assertTrue(bool(cls.vegetation_mask[:, 20:30].all()), "Real green grass must be classified as vegetation")

    def test_init_stages_companion_models_and_custom_subdirs(self):
        import argparse
        from Util.MapBuilder.carla_map import cmd_init
        from Util.MapBuilder.osm_3d_models import extract_osm_3d_models

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src_dir = td_p / "download"
            (src_dir / "models").mkdir(parents=True)
            (src_dir / "landmarks").mkdir(parents=True)
            (src_dir / "models" / "101.glb").write_bytes(b"glTF\x02\x00\x00\x00{}")
            (src_dir / "models" / "manifest.json").write_text('{"models": [{"id": "101", "file": "101.glb"}]}', encoding="utf-8")
            (src_dir / "landmarks" / "tower.glb").write_bytes(b"glTF\x02\x00\x00\x00{}")
            src_osm = src_dir / "map.osm"
            src_osm.write_text(
                """<?xml version='1.0' encoding='UTF-8'?>
<osm version="0.6">
  <node id="1" lat="52.516" lon="13.377">
    <tag k="3d:model" v="models/101.glb"/>
  </node>
  <node id="2" lat="52.517" lon="13.378">
    <tag k="3d:model" v="landmarks/tower.glb"/>
  </node>
</osm>
""",
                encoding="utf-8",
            )

            proj_dir = td_p / "MyCity"
            rc = cmd_init(argparse.Namespace(
                name=str(proj_dir),
                output=None,
                osm=str(src_osm),
                xodr=None,
                models_dir=None,
                force=True,
            ))
            self.assertEqual(rc, 0)
            self.assertTrue((proj_dir / "models" / "101.glb").is_file())
            self.assertTrue((proj_dir / "models" / "manifest.json").is_file())
            self.assertTrue((proj_dir / "landmarks" / "tower.glb").is_file())

            # Verify extract_osm_3d_models resolves ALL referenced models inside the initialized project
            refs, found_manifest = extract_osm_3d_models(
                proj_dir / "osm" / "map.osm",
                project_dir=proj_dir,
            )
            self.assertEqual(len(refs), 2)
            self.assertIsNotNone(found_manifest)
            self.assertTrue(all(r.resolved_path is not None and r.resolved_path.is_file() for r in refs))


class TestHdlmJunctionContinuityAndAntiFold(unittest.TestCase):
    """Regression tests for HERE HDLM junction G1 boundary continuity and fold prevention (Bug 6)."""

    @staticmethod
    def _eval_geom(g, ds):
        x0, y0 = float(g.get("x")), float(g.get("y"))
        hdg, L = float(g.get("hdg")), float(g.get("length"))
        ch = list(g)[0]
        if ch.tag == "line":
            return (x0 + ds * math.cos(hdg), y0 + ds * math.sin(hdg), hdg, 0.0)
        if ch.tag == "arc":
            curv = float(ch.get("curvature", "0"))
            if abs(curv) < 1e-12:
                return (x0 + ds * math.cos(hdg), y0 + ds * math.sin(hdg), hdg, 0.0)
            h1 = hdg + curv * ds
            return (
                x0 + (math.sin(h1) - math.sin(hdg)) / curv,
                y0 - (math.cos(h1) - math.cos(hdg)) / curv,
                h1,
                curv,
            )
        aU, bU, cU, dU = (float(ch.get(k, "0")) for k in ("aU", "bU", "cU", "dU"))
        aV, bV, cV, dV = (float(ch.get(k, "0")) for k in ("aV", "bV", "cV", "dV"))
        p = (ds / L) if (ch.get("pRange", "normalized") == "normalized" and L > 0) else ds
        u = aU + p * (bU + p * (cU + p * dU))
        v = aV + p * (bV + p * (cV + p * dV))
        du = bU + p * (2.0 * cU + 3.0 * dU * p)
        dv = bV + p * (2.0 * cV + 3.0 * dV * p)
        ddu = 2.0 * cU + 6.0 * dU * p
        ddv = 2.0 * cV + 6.0 * dV * p
        c0, s0 = math.cos(hdg), math.sin(hdg)
        spd = math.hypot(du, dv)
        kappa = (du * ddv - dv * ddu) / (spd ** 3) if spd > 1e-9 else 0.0
        return (x0 + u * c0 - v * s0, y0 + u * s0 + v * c0, hdg + math.atan2(dv, du), kappa)

    @classmethod
    def _eval_lane_bounds(cls, road, lid, s):
        geoms = road.findall("./planView/geometry")
        L = float(road.get("length"))
        s = max(0.0, min(L, s))
        g = geoms[0]
        for cand in geoms:
            if float(cand.get("s")) <= s + 1e-9:
                g = cand
        ds = max(0.0, min(float(g.get("length")), s - float(g.get("s"))))
        x, y, hdg, kappa = cls._eval_geom(g, ds)

        lss = road.findall("./lanes/laneSection")
        ls = lss[0]
        for cand in lss:
            if float(cand.get("s")) <= s + 1e-9:
                ls = cand
        s_local = max(0.0, s - float(ls.get("s")))
        side = "left" if lid > 0 else "right"
        lbi = {int(l.get("id")): l for l in ls.findall(f"./{side}/lane")}

        def _w(lane):
            ws = lane.findall("width")
            w = ws[0]
            for cand in ws:
                if float(cand.get("sOffset")) <= s_local + 1e-9:
                    w = cand
            dw = max(0.0, s_local - float(w.get("sOffset")))
            return (
                float(w.get("a", "0"))
                + dw * (float(w.get("b", "0")) + dw * (float(w.get("c", "0")) + dw * float(w.get("d", "0"))))
            )

        t_in = 0.0
        if lid > 0:
            for k in range(1, lid):
                t_in += _w(lbi[k])
            t_out = t_in + _w(lbi[lid])
            travel_hdg = hdg + math.pi
        else:
            for k in range(-1, lid, -1):
                t_in -= _w(lbi[k])
            t_out = t_in - _w(lbi[lid])
            travel_hdg = hdg
        nx, ny = -math.sin(hdg), math.cos(hdg)
        return (x + t_in * nx, y + t_in * ny), (x + t_out * nx, y + t_out * ny), travel_hdg, t_in, t_out, kappa

    def test_fit_planview_natural_tangents_and_sjog_antifold(self):
        import xml.etree.ElementTree as ET

        # 1. Tight left U-turn (mirroring Road 40): radius 1.5 m, 6 points along a 180 deg arc.
        #    With free endpoints, natural circumcircle reflection avoids negative initial curvature.
        r_arc = 1.5
        pts = [(r_arc * math.cos(math.radians(a)), r_arc * math.sin(math.radians(a))) for a in range(0, 181, 36)]
        # Pinned start tangent = (0, 1) (90 deg), matching incoming straight corridor
        total_len, pv = osm_hdlm_xodr._fit_planview_xml(
            pts, start_tangent=(0.0, 1.0), end_tangent=(0.0, -1.0), max_t_right=3.5
        )
        self.assertGreater(total_len, 4.0)
        t_st, t_en = osm_hdlm_xodr._planview_end_tangents(pv, pts)
        self.assertAlmostEqual(t_st[0], 0.0, places=5)
        self.assertAlmostEqual(t_st[1], 1.0, places=5)
        self.assertAlmostEqual(t_en[0], 0.0, places=5)
        self.assertAlmostEqual(t_en[1], -1.0, places=5)
        for g_str in pv:
            g_el = ET.fromstring(g_str)
            gl = float(g_el.get("length"))
            for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                _, _, _, k = self._eval_geom(g_el, frac * gl)
                self.assertGreater(k, 0.0, "Left U-turn must keep positive curvature (no backwards outer fold)")
                self.assertGreater(1.0 + 3.5 * k, 1.0)

        # 2. Short S-jog vertex right after a pinned seam tangent must relax without folding
        sjog_pts = [(0.0, 0.0), (1.0, -0.14), (2.8, 0.35), (4.5, 1.4), (6.0, 3.0)]
        _, pv_sjog = osm_hdlm_xodr._fit_planview_xml(
            sjog_pts, start_tangent=(1.0, 0.0), max_t_right=7.0
        )
        g0 = ET.fromstring(pv_sjog[0])
        _, _, _, k0 = self._eval_geom(g0, 0.0)
        self.assertGreater(1.0 + 7.0 * k0, 0.2, "Relaxed S-jog seam must not fold a 7 m right carriageway")

    def test_hdlm_junction_continuity_orientations_and_multilane(self):
        import xml.etree.ElementTree as ET
        import carla

        # Build a synthetic HERE HDLM OSM with:
        #  - Bidirectional corridor A (Southbound +1 and Northbound -1, width 3.2 m)
        #  - Tight curved left-turn junction connector B from A(-1 end -> B-1 start, 21 deg chord deflection)
        #  - Curved right-turn junction connector C from A(+1 start -> C-1 start, opposite road orientation)
        #  - Straight-through junction connector D from A(-1 end -> D-1 start) so A's end is a real junction
        #  - Outgoing narrow 2.0 m corridor E receiving B(-1 end -> E-1 start)
        lat0, lon0 = 52.5170, 13.3880
        m_lat = 111320.0
        m_lon = 111320.0 * math.cos(math.radians(lat0))

        nodes_xml = []
        nid_map = {}
        next_nid = 1

        def add_node(x, y):
            nonlocal next_nid
            key = (round(x, 4), round(y, 4))
            if key in nid_map:
                return nid_map[key]
            nid = next_nid
            next_nid += 1
            nid_map[key] = nid
            lat = lat0 + y / m_lat
            lon = lon0 + x / m_lon
            nodes_xml.append(f'  <node id="{nid}" lat="{lat:.8f}" lon="{lon:.8f}"/>')
            return nid

        ways_xml = []
        next_wid = 100

        def add_way(pts, tags):
            nonlocal next_wid
            wid = next_wid
            next_wid += 1
            nds = "".join(f'<nd ref="{add_node(x, y)}"/>' for x, y in pts)
            tgs = "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items())
            ways_xml.append(f'  <way id="{wid}">{nds}{tgs}</way>')
            return wid

        # Corridor A: y from 0 to 20 along +Y; ref = x=0; left (+1 bwd) x in [-3.2, 0]; right (-1 fwd) x in [0, 3.2]
        add_way([(-3.2, 0.0), (-3.2, 20.0)], {"barrier": "lane_divider", "lane_group_id": "100", "boundary:index": "1"})
        add_way([(0.0, 0.0), (0.0, 20.0)], {"barrier": "lane_divider", "lane_group_id": "100", "boundary:index": "2"})
        add_way([(3.2, 0.0), (3.2, 20.0)], {"barrier": "lane_divider", "lane_group_id": "100", "boundary:index": "3"})
        add_way([(0.0, 0.0), (0.0, 20.0)], {"highway": "lane_group", "lane_group_id": "100"})

        # Outgoing straight corridor F: y from 32 to 52, width 3.2 m (right lane x in [0, 3.2])
        add_way([(0.0, 32.0), (0.0, 52.0)], {"barrier": "lane_divider", "lane_group_id": "400", "boundary:index": "1"})
        add_way([(3.2, 32.0), (3.2, 52.0)], {"barrier": "lane_divider", "lane_group_id": "400", "boundary:index": "2"})
        add_way([(1.6, 32.0), (1.6, 52.0)], {"highway": "lane_group", "lane_group_id": "400"})
        w_f_l1 = add_way([(1.6, 32.0), (1.6, 52.0)], {
            "highway": "lane", "lane_group_id": "400", "lane:index": "1",
            "lane:type": "driving", "here:direction": "forward",
            "boundary:left": "1", "boundary:right": "2",
        })

        # Outgoing narrow Westbound corridor E (width 2.0 m): x from -6 to -26, ref y=26 -> lane y in [26, 28]
        # Heading West (-X): left is -Y (y=26), right is +Y (y=28)
        add_way([(-6.0, 26.0), (-26.0, 26.0)], {"barrier": "lane_divider", "lane_group_id": "500", "boundary:index": "1"})
        add_way([(-6.0, 28.0), (-26.0, 28.0)], {"barrier": "lane_divider", "lane_group_id": "500", "boundary:index": "2"})
        add_way([(-6.0, 27.0), (-26.0, 27.0)], {"highway": "lane_group", "lane_group_id": "500"})
        w_e_l1 = add_way([(-6.0, 27.0), (-26.0, 27.0)], {
            "highway": "lane", "lane_group_id": "500", "lane:index": "1",
            "lane:type": "driving", "here:direction": "forward",
            "boundary:left": "1", "boundary:right": "2",
        })

        # Tight left-turn connector B from A(-1 end, x=0..3.2, y=20) to E(-1 start, x=-6, y=26..28)
        # 3 coarse steps (30 deg each -> 15 deg first-chord deflection, matching Case 2's fold trigger!)
        b_ref = [(-6.0 + 6.0 * math.cos(math.radians(a)), 20.0 + 6.0 * math.sin(math.radians(a))) for a in (0, 30, 60, 90)]
        b_out = [
            (-6.0 + (6.0 + 3.2 - 1.2 * (k / 3.0)) * math.cos(math.radians(a)),
             20.0 + (6.0 + 3.2 - 1.2 * (k / 3.0)) * math.sin(math.radians(a)))
            for k, a in enumerate((0, 30, 60, 90))
        ]
        b_ctr = [(0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])) for p, q in zip(b_ref, b_out)]
        add_way(b_ref, {"barrier": "lane_divider", "lane_group_id": "200", "boundary:index": "1"})
        add_way(b_out, {"barrier": "lane_divider", "lane_group_id": "200", "boundary:index": "2"})
        add_way(b_ctr, {"highway": "lane_group", "lane_group_id": "200"})
        w_b_l1 = add_way(b_ctr, {
            "highway": "lane", "lane_group_id": "200", "lane:index": "1",
            "lane:type": "driving", "here:direction": "forward",
            "boundary:left": "1", "boundary:right": "2",
            "lane:successor": str(w_e_l1),
        })

        # Straight-through connector D from A(-1 end) to F(-1 start)
        add_way([(0.0, 20.0), (0.0, 32.0)], {"barrier": "lane_divider", "lane_group_id": "300", "boundary:index": "1"})
        add_way([(3.2, 20.0), (3.2, 32.0)], {"barrier": "lane_divider", "lane_group_id": "300", "boundary:index": "2"})
        add_way([(1.6, 20.0), (1.6, 32.0)], {"highway": "lane_group", "lane_group_id": "300"})
        w_d_l1 = add_way([(1.6, 20.0), (1.6, 32.0)], {
            "highway": "lane", "lane_group_id": "300", "lane:index": "1",
            "lane:type": "driving", "here:direction": "forward",
            "boundary:left": "1", "boundary:right": "2",
            "lane:successor": str(w_f_l1),
        })

        # Curved exit connector C leaving A(+1 start, travelling South -Y at x=0..-3.2, y=0) -> East (+X)
        c_ref = [(8.0 - 8.0 * math.cos(math.radians(a)), -8.0 * math.sin(math.radians(a))) for a in (0, 30, 60, 90)]
        c_out = [(8.0 - 11.2 * math.cos(math.radians(a)), -11.2 * math.sin(math.radians(a))) for a in (0, 30, 60, 90)]
        c_ctr = [(0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])) for p, q in zip(c_ref, c_out)]
        add_way(c_ref, {"barrier": "lane_divider", "lane_group_id": "600", "boundary:index": "1"})
        add_way(c_out, {"barrier": "lane_divider", "lane_group_id": "600", "boundary:index": "2"})
        add_way(c_ctr, {"highway": "lane_group", "lane_group_id": "600"})
        w_c_l1 = add_way(c_ctr, {
            "highway": "lane", "lane_group_id": "600", "lane:index": "1",
            "lane:type": "driving", "here:direction": "forward",
            "boundary:left": "1", "boundary:right": "2",
        })
        # Second branch leaving A(+1 start) straight South so A start is also a real junction!
        add_way([(0.0, 0.0), (0.0, -12.0)], {"barrier": "lane_divider", "lane_group_id": "700", "boundary:index": "1"})
        add_way([(-3.2, 0.0), (-3.2, -12.0)], {"barrier": "lane_divider", "lane_group_id": "700", "boundary:index": "2"})
        add_way([(-1.6, 0.0), (-1.6, -12.0)], {"highway": "lane_group", "lane_group_id": "700"})
        w_g_l1 = add_way([(-1.6, 0.0), (-1.6, -12.0)], {
            "highway": "lane", "lane_group_id": "700", "lane:index": "1",
            "lane:type": "driving", "here:direction": "forward",
            "boundary:left": "1", "boundary:right": "2",
        })

        # Now add Corridor A's lanes linking into both junctions!
        add_way([(-1.6, 0.0), (-1.6, 20.0)], {
            "highway": "lane", "lane_group_id": "100", "lane:index": "1",
            "lane:type": "driving", "here:direction": "backward",
            "boundary:left": "1", "boundary:right": "2",
            "lane:successor": f"{w_c_l1};{w_g_l1}",
        })
        add_way([(1.6, 0.0), (1.6, 20.0)], {
            "highway": "lane", "lane_group_id": "100", "lane:index": "2",
            "lane:type": "driving", "here:direction": "forward",
            "boundary:left": "2", "boundary:right": "3",
            "lane:successor": f"{w_b_l1};{w_d_l1}",
        })

        osm_xml = '<?xml version="1.0" encoding="UTF-8"?>\n<osm version="0.6">\n' + "\n".join(nodes_xml + ways_xml) + "\n</osm>\n"
        xodr_xml, stats = osm_hdlm_xodr.convert_hdlm_osm_to_xodr(osm_xml, include_sd_fallback=False)
        self.assertGreaterEqual(stats["hd_junctions"], 2)

        root = ET.fromstring(xodr_xml)
        roads = {int(r.get("id")): r for r in root.findall("road")}
        cmap = carla.Map("SynthJuncTest", xodr_xml)

        # Verify ALL junction incoming and outgoing seams have < 5 mm boundary gap, < 0.05 deg heading diff, and zero folds
        checked_seams = 0
        for j in root.findall("junction"):
            for conn in j.findall("connection"):
                inc, cr, cp = int(conn.get("incomingRoad")), int(conn.get("connectingRoad")), conn.get("contactPoint")
                if inc == cr:
                    continue
                ra, rb = roads[inc], roads[cr]
                for ll in conn.findall("laneLink"):
                    fl, tl = int(ll.get("from")), int(ll.get("to"))
                    inc_cp = "end" if fl < 0 else "start"
                    sa = 0.0 if inc_cp == "start" else float(ra.get("length"))
                    sb = 0.0 if cp == "start" else float(rb.get("length"))
                    ia, oa, ha, _, _, _ = self._eval_lane_bounds(ra, fl, sa)
                    ib, ob, hb, _, _, _ = self._eval_lane_bounds(rb, tl, sb)
                    d_in = math.hypot(ia[0] - ib[0], ia[1] - ib[1])
                    d_out = math.hypot(oa[0] - ob[0], oa[1] - ob[1])
                    dh = math.degrees(abs(osm_hdlm_xodr._wrap_angle(ha - hb)))
                    self.assertLess(d_in, 0.005, f"Inner gap {d_in:.4f}m on R{inc}({fl})->R{cr}({tl})")
                    self.assertLess(d_out, 0.005, f"Outer gap {d_out:.4f}m on R{inc}({fl})->R{cr}({tl})")
                    self.assertLess(dh, 0.05, f"Heading jump {dh:.3f}deg on R{inc}({fl})->R{cr}({tl})")

                    # Check zero fold along entire connecting road rb
                    Lb = float(rb.get("length"))
                    for k_s in range(21):
                        _, _, _, _, tob, kb = self._eval_lane_bounds(rb, tl, Lb * (k_s / 20.0))
                        self.assertGreater(1.0 - tob * kb, 0.1, f"Backwards fold on R{cr}({tl}) at frac={k_s/20.0}")

                    # Check carla.Map center continuity
                    La = float(ra.get("length"))
                    wa = cmap.get_waypoint_xodr(inc, fl, 0.01 if inc_cp == "start" else La - 0.01)
                    wb = cmap.get_waypoint_xodr(cr, tl, 0.01 if cp == "start" else Lb - 0.01)
                    self.assertIsNotNone(wa)
                    self.assertIsNotNone(wb)
                    self.assertLess(wa.transform.location.distance(wb.transform.location), 0.05)
                    checked_seams += 1

        self.assertGreaterEqual(checked_seams, 4)

    @staticmethod
    def _poly_is_simple(ring):
        """Exact O(N^2) self-intersection test for a closed polygon ring (no shapely dependency)."""
        def _ccw(p1, p2, p3):
            return (p3[1] - p1[1]) * (p2[0] - p1[0]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

        def _intersect(a, b, c, d):
            d1, d2 = _ccw(a, c, d), _ccw(b, c, d)
            d3, d4 = _ccw(a, b, c), _ccw(a, b, d)
            return (
                ((d1 > 1e-9 and d2 < -1e-9) or (d1 < -1e-9 and d2 > 1e-9))
                and ((d3 > 1e-9 and d4 < -1e-9) or (d3 < -1e-9 and d4 > 1e-9))
            )

        n = len(ring)
        if n < 4:
            return True
        for i in range(n):
            a, b = ring[i], ring[(i + 1) % n]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                if _intersect(a, b, ring[j], ring[(j + 1) % n]):
                    return False
        return True

    @classmethod
    def _carla_lane_poly_is_valid(cls, cmap, road_el, rid, lid, step=0.1):
        """Reproduces the follow-up report's CARLA waypoint polygon validity check."""
        length = float(road_el.get("length"))
        count = max(2, math.ceil(length / step))
        left, right = [], []
        for i in range(count + 1):
            s = 0.0001 + (length - 0.0002) * i / count
            wp = cmap.get_waypoint_xodr(rid, lid, s)
            if wp is None:
                return False
            loc = wp.transform.location
            hdg = math.radians(-wp.transform.rotation.yaw)
            dx = -math.sin(hdg) * wp.lane_width / 2.0
            dy = math.cos(hdg) * wp.lane_width / 2.0
            left.append((loc.x + dx, -loc.y + dy))
            right.append((loc.x - dx, -loc.y - dy))
        return cls._poly_is_simple(left + right[::-1])

    def test_fit_planview_tight_apex_relaxes_to_prevent_inner_lane_fold(self):
        import xml.etree.ElementTree as ET

        # Tight 95 deg left turn (~11.5 m long) whose raw interior vertices concentrate
        # curvature at the apex to k ≈ +0.38 /m (> 1/3.5 = 0.286 /m), mirroring Road 65.
        # Endpoints and tangents must stay exact while min(1 - 3.5*k) becomes strictly positive.
        pts = [
            (0.0, 0.0), (0.3, -1.8), (0.8, -3.5), (1.7, -4.9),
            (2.8, -5.8), (4.1, -6.2), (5.6, -6.1), (7.3, -5.8), (9.1, -5.3),
        ]
        st_t = (math.cos(math.radians(-84.0)), math.sin(math.radians(-84.0)))
        en_t = (math.cos(math.radians(16.0)), math.sin(math.radians(16.0)))
        L, pv = osm_hdlm_xodr._fit_planview_xml(
            pts, start_tangent=st_t, end_tangent=en_t, max_t_left=3.5, max_t_right=3.5
        )
        self.assertGreater(L, 9.0)
        # Endpoints and seam tangents remain exact
        t_st, t_en = osm_hdlm_xodr._planview_end_tangents(pv, pts)
        self.assertAlmostEqual(t_st[0], st_t[0], places=5)
        self.assertAlmostEqual(t_st[1], st_t[1], places=5)
        self.assertAlmostEqual(t_en[0], en_t[0], places=5)
        self.assertAlmostEqual(t_en[1], en_t[1], places=5)
        # No offset-curve fold on either left (+3.5 m) or right (-3.5 m) lanes
        for g_str in pv:
            g_el = ET.fromstring(g_str)
            gl = float(g_el.get("length"))
            for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                _, _, _, k = self._eval_geom(g_el, frac * gl)
                self.assertGreater(1.0 - 3.5 * k, 0.05, f"Left lane folded (k={k:.3f}/m)")
                self.assertGreater(1.0 + 3.5 * k, 0.05, f"Right lane folded (k={k:.3f}/m)")

    def test_bug6_here_berlin_regression_cases(self):
        import xml.etree.ElementTree as ET
        import carla

        bug6_osm = REPO_ROOT / ".idea" / "bug6" / "map.osm"
        if not bug6_osm.is_file():
            self.skipTest("Bug 6 HereBerlin map.osm fixture not present")

        xodr_xml, _ = osm_hdlm_xodr.convert_hdlm_osm_to_xodr(bug6_osm)
        root = ET.fromstring(xodr_xml)
        roads = {int(r.get("id")): r for r in root.findall("road")}
        cmap = carla.Map("Bug6Berlin", xodr_xml)

        # Original Bug 6 Case 1 & Case 2: junction seam continuity & no backwards fold
        for label, (r1, l1, c1), (r2, l2, c2) in [
            ("Case 1", (1, 1, "start"), (63, -1, "start")),
            ("Case 2", (4, -1, "end"), (40, -1, "start")),
        ]:
            ra, rb = roads[r1], roads[r2]
            La, Lb = float(ra.get("length")), float(rb.get("length"))
            sa = 0.0 if c1 == "start" else La
            sb = 0.0 if c2 == "start" else Lb
            ia, oa, ha, _, _, _ = self._eval_lane_bounds(ra, l1, sa)
            ib, ob, hb, _, tob, kb = self._eval_lane_bounds(rb, l2, sb)
            self.assertLess(math.hypot(ia[0] - ib[0], ia[1] - ib[1]), 0.005, f"{label} inner gap")
            self.assertLess(math.hypot(oa[0] - ob[0], oa[1] - ob[1]), 0.005, f"{label} outer gap")
            self.assertLess(math.degrees(abs(osm_hdlm_xodr._wrap_angle(ha - hb))), 0.05, f"{label} heading")
            for k_s in range(41):
                _, _, _, _, to_s, k_s_val = self._eval_lane_bounds(rb, l2, Lb * (k_s / 40.0))
                self.assertGreater(1.0 - to_s * k_s_val, 0.1, f"{label} fold on R{r2} at s={Lb*k_s/40.0:.2f}")
            w1 = cmap.get_waypoint_xodr(r1, l1, 0.01 if c1 == "start" else La - 0.01)
            w2 = cmap.get_waypoint_xodr(r2, l2, 0.01 if c2 == "start" else Lb - 0.01)
            self.assertLess(w1.transform.location.distance(w2.transform.location), 0.05, f"{label} carla center gap")

        # Bug 6 Follow-up: Road 65 (+1, junction connector) and Road 102 (+1, corridor)
        # must stay fold-free (1 - t*k > 0.05) and produce valid non-self-intersecting
        # lane polygons in both analytic OpenDRIVE and CARLA 0.1 m waypoint sampling.
        for rid, lid in ((65, 1), (102, 1)):
            r = roads[rid]
            L = float(r.get("length"))
            cnt = max(2, math.ceil(L / 0.1))
            a_in, a_out = [], []
            for k_s in range(cnt + 1):
                pin, pout, _, _, to_s, k_val = self._eval_lane_bounds(r, lid, L * (k_s / cnt))
                self.assertGreater(
                    1.0 - to_s * k_val,
                    0.05,
                    f"Road {rid} lane {lid:+d} folded at s={L*k_s/cnt:.2f} (1-t*k={1.0 - to_s*k_val:.3f})",
                )
                a_in.append(pin)
                a_out.append(pout)
            self.assertTrue(
                self._poly_is_simple(a_in + a_out[::-1]),
                f"Road {rid} lane {lid:+d} analytic polygon self-intersects",
            )
            self.assertTrue(
                self._carla_lane_poly_is_valid(cmap, r, rid, lid, step=0.1),
                f"Road {rid} lane {lid:+d} CARLA waypoint polygon self-intersects",
            )

    def test_minimax_biarc_no_opposite_sign_micro_arc(self) -> None:
        """One-way roads (max_t_left == 0) must not emit sharp opposite-sign micro-arcs."""
        # Pinched ~88 deg right turn with asymmetric tangent angles
        res = osm_hdlm_xodr._solve_minimax_biarc(
            0.0,
            0.0,
            math.radians(6.37),
            6.687,
            -5.842,
            math.radians(-82.34),
            max_t_left=0.0,
            max_t_right=3.50,
            req_r_pos=2.75,
            req_r_neg=6.25,
        )
        self.assertIsNotNone(res)
        min_ff, _min_df, elems = res
        self.assertGreater(min_ff, 0.12)
        for _sx, _sy, _sh, elen, curv in elems:
            if curv is not None:
                self.assertFalse(
                    elen < 0.25 and abs(curv) > 0.5,
                    f"Degenerate sharp micro-arc emitted: L={elen:.4f}m, k={curv:+.4f}/m",
                )
                if curv < 0.0:
                    # Lane-centre radius (R_ref - 1.75) must exceed passenger-car limit (4.11 m)
                    self.assertGreater((1.0 / abs(curv)) - 1.75, 4.15)

    def test_drivability_smoothing_lifts_tight_right_turn_within_dev_cap(self) -> None:
        """Pinched right-turn polyline with pinned seams achieves R_lc >= 4.15 m within deviation cap."""
        # 8-point pinched outer left boundary matching Berlin HD_82199514851 geometry
        pts = [
            (0.0000, 0.0000),
            (1.4860, 0.0950),
            (2.7420, -0.0560),
            (3.8160, -0.3710),
            (4.7160, -0.8480),
            (5.5240, -1.5640),
            (6.1400, -2.6200),
            (6.6870, -5.8417),
        ]
        st_t = (math.cos(math.radians(6.37)), math.sin(math.radians(6.37)))
        en_t = (math.cos(math.radians(-82.34)), math.sin(math.radians(-82.34)))
        tot_len, pv_xml = osm_hdlm_xodr._fit_planview_xml(
            pts,
            start_tangent=st_t,
            end_tangent=en_t,
            max_t_left=0.0,
            max_t_right=3.50,
            req_r_pos=2.75,
            req_r_neg=6.25,
            max_drivability_dev=0.60,
        )
        self.assertGreater(tot_len, 9.0)
        self.assertTrue(pv_xml)
        import xml.etree.ElementTree as ET
        for g_str in pv_xml:
            g = ET.fromstring(g_str.strip())
            gL = float(g.get("length", "0"))
            ch = list(g)[0]
            if ch.tag == "arc":
                k = float(ch.get("curvature", "0"))
                self.assertFalse(gL < 0.25 and abs(k) > 0.5, f"Micro-arc found: L={gL}, k={k}")
                if k < 0.0:
                    self.assertGreater((1.0 / abs(k)) - 1.75, 4.15)
            elif ch.tag == "paramPoly3":
                bU, cU, dU = float(ch.get("bU")), float(ch.get("cU")), float(ch.get("dU"))
                bV, cV, dV = float(ch.get("bV")), float(ch.get("cV")), float(ch.get("dV"))
                for p in (0.0, 0.25, 0.5, 0.75, 1.0):
                    du = bU + 2.0 * cU * p + 3.0 * dU * p * p
                    dv = bV + 2.0 * cV * p + 3.0 * dV * p * p
                    ddu = 2.0 * cU + 6.0 * dU * p
                    ddv = 2.0 * cV + 6.0 * dV * p
                    spd = math.hypot(du, dv)
                    k = (du * ddv - dv * ddu) / (spd ** 3)
                    if k < -1e-6:
                        self.assertGreater((1.0 / abs(k)) - 1.75, 4.15)

    def test_validate_xodr_drivability_reports_hd_sd_provenance_and_seams(self) -> None:
        """Offline drivability validator reports HD/SD tight turns, folds, and seam gaps with provenance."""
        try:
            import carla
        except ImportError:
            self.skipTest("carla package not installed")

        # Road 1 (HD, tight arc R_ref=4.0m -> R_lc=2.25m < 4.1m, HERE_LG=82199514851, OSM_way=165908)
        # Road 2 (HD, straight successor with intentional 0.25m gap & 5 deg heading jump)
        # Road 3 (SD, tight arc R_ref=3.0m -> folded on w=3.5m right lane!)
        xodr = """<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="4" name="DrivabilityUnitTest" version="1.0" />
  <road name="HD_82199514851" length="4.0" id="1" junction="-1">
    <link><successor elementType="road" elementId="2" contactPoint="start" /></link>
    <planView>
      <geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="4.0"><arc curvature="-0.25" /></geometry>
    </planView>
    <lanes>
      <laneSection s="0.0">
        <center><lane id="0" type="none" level="false" /></center>
        <right>
          <lane id="-1" type="driving" level="false">
            <link><successor id="-1" /></link>
            <width sOffset="0" a="3.5" b="0" c="0" d="0" />
            <userData><carlaLaneSource osmWayId="165908" /></userData>
          </lane>
        </right>
      </laneSection>
    </lanes>
    <userData><carlaSource source="hdlm" hereLaneGroup="82199514851" /></userData>
  </road>
  <road name="HD_NextRoad" length="10.0" id="2" junction="-1">
    <link><predecessor elementType="road" elementId="1" contactPoint="end" /></link>
    <planView>
      <geometry s="0.0" x="3.60" y="-1.90" hdg="-0.91" length="10.0"><line /></geometry>
    </planView>
    <lanes>
      <laneSection s="0.0">
        <center><lane id="0" type="none" level="false" /></center>
        <right>
          <lane id="-1" type="driving" level="false">
            <link><predecessor id="-1" /></link>
            <width sOffset="0" a="3.5" b="0" c="0" d="0" />
          </lane>
        </right>
      </laneSection>
    </lanes>
    <userData><carlaSource source="hdlm" hereLaneGroup="9990001" /></userData>
  </road>
  <road name="SD_TightCorner" length="4.0" id="3" junction="-1">
    <planView>
      <geometry s="0.0" x="50.0" y="0.0" hdg="0.0" length="4.0"><arc curvature="-0.35" /></geometry>
    </planView>
    <lanes>
      <laneSection s="0.0">
        <center><lane id="0" type="none" level="false" /></center>
        <right>
          <lane id="-1" type="driving" level="false">
            <width sOffset="0" a="3.5" b="0" c="0" d="0" />
          </lane>
        </right>
      </laneSection>
    </lanes>
  </road>
</OpenDRIVE>"""
        cmap = carla.Map("drv_unit", xodr)
        report = osm_hdlm_xodr.validate_xodr_drivability(xodr, carla_map=cmap, min_turn_radius=4.1)
        self.assertTrue(report["has_hd_issues"])
        self.assertEqual(report["counts"]["hd_tight_lanes"], 1)
        self.assertEqual(report["counts"]["sd_tight_lanes"], 1)
        self.assertEqual(report["counts"]["sd_folded_roads"], 1)
        self.assertEqual(report["counts"]["hd_seam_defects"], 1)
        hd_item = [x for x in report["tight_lanes"] if x["source"] == "HD"][0]
        self.assertEqual(hd_item["here_lane_group"], "82199514851")
        self.assertEqual(hd_item["osm_way_id"], "165908")
        self.assertLess(hd_item["min_radius_m"], 2.5)
        lines = "\n".join(osm_hdlm_xodr.format_drivability_report(report))
        self.assertIn("HERE_LG=82199514851", lines)
        self.assertIn("OSM_way=165908", lines)
        self.assertIn("SD_TightCorner", lines)

    def test_bug7_berlin_connector_hd_82199514851_drivability_and_seams(self) -> None:
        """Regression for Bug 7: Berlin HD_82199514851 must be drivable (R_lc >= 4.15 m),
        seam-continuous, provenance-tagged, and free of sharp micro-arcs map-wide."""
        repo_root = Path(__file__).resolve().parents[3]
        bug7_osm = repo_root / ".idea" / "bug7" / "map.osm"
        if not bug7_osm.is_file():
            bug7_osm = repo_root / ".idea" / "bug6" / "map.osm"
        if not bug7_osm.is_file():
            self.skipTest("Berlin HDLM map.osm fixture not present")
        try:
            import carla
        except ImportError:
            self.skipTest("carla package not installed")

        import xml.etree.ElementTree as ET
        xodr_xml, _ = osm_hdlm_xodr.convert_hdlm_osm_to_xodr(bug7_osm)
        root = ET.fromstring(xodr_xml)
        cmap = carla.Map("bug7_berlin_test", xodr_xml)

        road = root.find("road[@name='HD_82199514851']")
        self.assertIsNotNone(road, "Expected connector HD_82199514851 not found")
        rid = int(road.get("id"))
        rlen = float(road.get("length"))

        # Provenance tags preserved
        src_el = road.find("userData/carlaSource")
        self.assertIsNotNone(src_el)
        self.assertEqual(src_el.get("hereLaneGroup"), "82199514851")
        lane_src = road.find("lanes/laneSection/right/lane[@id='-1']/userData/carlaLaneSource")
        self.assertIsNotNone(lane_src)
        self.assertEqual(lane_src.get("osmWayId"), "165908")

        # Native carla.Map 0.25 m 3-point turning radius must exceed 4.15 m (car limit 4.106 m)
        samples = []
        for i in range(int(rlen / 0.25) + 1):
            wp = cmap.get_waypoint_xodr(rid, -1, min(i * 0.25, rlen - 1e-4))
            self.assertIsNotNone(wp)
            p = wp.transform.location
            samples.append((p.x, p.y))
        radii = []
        for a, b, c in zip(samples, samples[1:], samples[2:]):
            cross = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
            if cross > 1e-9:
                radii.append(
                    math.dist(a, b) * math.dist(b, c) * math.dist(a, c) / (2.0 * cross)
                )
        self.assertTrue(radii)
        self.assertGreater(min(radii), 4.15, f"HD_82199514851 too tight: min R_lc={min(radii):.4f} m")

        # Both junction seams must be continuous (< 1 cm gap, < 0.5 deg heading jump)
        pred = road.find("link/predecessor")
        succ = road.find("link/successor")
        pid, pcp = int(pred.get("elementId")), pred.get("contactPoint")
        sid, scp = int(succ.get("elementId")), succ.get("contactPoint")
        plen = float(root.find(f"road[@id='{pid}']").get("length"))
        slen = float(root.find(f"road[@id='{sid}']").get("length"))
        wp_c0 = cmap.get_waypoint_xodr(rid, -1, 1e-4)
        wp_c1 = cmap.get_waypoint_xodr(rid, -1, rlen - 1e-4)
        wp_p = cmap.get_waypoint_xodr(pid, -1, (plen - 1e-4) if pcp == "end" else 1e-4)
        wp_s = cmap.get_waypoint_xodr(sid, -1, 1e-4 if scp == "start" else (slen - 1e-4))
        for label, wa, wb in (("entry", wp_c0, wp_p), ("exit", wp_c1, wp_s)):
            gap = math.hypot(
                wa.transform.location.x - wb.transform.location.x,
                wa.transform.location.y - wb.transform.location.y,
            )
            d_yaw = abs((wa.transform.rotation.yaw - wb.transform.rotation.yaw + 180.0) % 360.0 - 180.0)
            self.assertLess(gap, 0.01, f"HD_82199514851 {label} seam gap={gap:.4f} m")
            self.assertLess(d_yaw, 0.5, f"HD_82199514851 {label} seam d_yaw={d_yaw:.3f} deg")

        # Offline validator: 0 sharp micro-arcs map-wide, and HD_82199514851 must not be flagged
        report = osm_hdlm_xodr.validate_xodr_drivability(xodr_xml, carla_map=cmap, min_turn_radius=4.1)
        self.assertEqual(report["counts"]["micro_arcs"], 0, f"Micro-arcs remain: {report['micro_arcs'][:5]}")
        flagged_lgs = {x["here_lane_group"] for x in report["tight_lanes"]}
        self.assertNotIn("82199514851", flagged_lgs)

        # Bare lane_group recovery: Niederwallstraße (28783363932) must now connect via
        # recovered bare connectors 49044714997 and 49062217097 (no mid-air pred=None hole!)
        roads_by_lg = {}
        for r in root.findall("road"):
            ud = r.find("userData/carlaSource")
            if ud is not None and ud.get("hereLaneGroup"):
                roads_by_lg[ud.get("hereLaneGroup")] = r
        self.assertIn("28783363932", roads_by_lg)
        self.assertIn("49044714997", roads_by_lg)
        self.assertIn("49062217097", roads_by_lg)
        nieder_link = roads_by_lg["28783363932"].find("link/predecessor")
        self.assertIsNotNone(nieder_link, "Niederwallstraße predecessor still disconnected!")

    def test_procedural_storm_drains_and_manholes_skyward_winding_and_textures(self) -> None:
        """Procedural curb-side rain/storm drains and random manholes generate UE skyward-wound meshes & textures."""
        try:
            import carla
        except ImportError:
            self.skipTest("carla package not installed")
        import tempfile
        from Util.MapBuilder import osm_utilities

        xodr = """<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="4" name="RoadDetailTest" version="1.0" />
  <road name="MainSt" length="160.0" id="1" junction="-1">
    <planView>
      <geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="160.0"><line /></geometry>
    </planView>
    <lanes>
      <laneSection s="0.0">
        <center><lane id="0" type="none" level="false" /></center>
        <right>
          <lane id="-1" type="driving" level="false"><width sOffset="0" a="3.5" b="0" c="0" d="0" /></lane>
          <lane id="-2" type="shoulder" level="false"><width sOffset="0" a="0.38" b="0" c="0" d="0" /></lane>
          <lane id="-3" type="sidewalk" level="false"><width sOffset="0" a="2.0" b="0" c="0" d="0" /></lane>
        </right>
      </laneSection>
    </lanes>
  </road>
</OpenDRIVE>"""
        cmap = carla.Map("road_detail_test", xodr)
        items = osm_utilities.synthesize_procedural_road_details(cmap)
        drains = [u for u in items if u.category == "storm_drain"]
        manholes = [u for u in items if u.category == "manhole_cover"]
        self.assertGreaterEqual(len(drains), 4)
        self.assertGreaterEqual(len(manholes), 2)

        def _assert_top_tris_skyward(verts, tris, label: str) -> None:
            top_checked = 0
            for i0, i1, i2 in tris:
                v0, v1, v2 = verts[i0], verts[i1], verts[i2]
                if abs(v0[2] - v1[2]) < 1e-4 and abs(v0[2] - v2[2]) < 1e-4:
                    # UE skyward CW front-face normal: Cross(v2 - v0, v1 - v0).z > 0
                    fz = (v2[0] - v0[0]) * (v1[1] - v0[1]) - (v2[1] - v0[1]) * (v1[0] - v0[0])
                    self.assertGreater(fz, 0.0, f"{label} has inverted downward-facing top triangle!")
                    top_checked += 1
            self.assertGreater(top_checked, 0)

        cover_mesh = osm_utilities.generate_utility_mesh_layers(items)
        self.assertEqual(cover_mesh["num_circular_manholes"], len(manholes))
        _assert_top_tris_skyward(cover_mesh["vertices"], cover_mesh["triangles"], "OSM_Utility_Covers")

        drain_mesh = osm_utilities.generate_storm_drain_mesh_layer(items)
        self.assertEqual(drain_mesh["count"], len(drains))
        _assert_top_tris_skyward(drain_mesh["vertices"], drain_mesh["triangles"], "OSM_Storm_Drains")

        with tempfile.TemporaryDirectory() as td:
            tex = osm_utilities.generate_road_detail_textures(Path(td))
            for k in ("storm_drain", "manhole"):
                self.assertIn(k, tex)
                self.assertTrue((Path(td) / Path(tex[k]).name).is_file())

    def test_excluded_plant_pots_not_in_catalogs(self):
        """Excluded planters SM_PlantPot04 and SM_PlantPot06 must not appear in clutter or vegetation catalogs."""
        from Util.MapBuilder import osm_clutter, osm_vegetation

        all_clutter_assets = [a for assets in osm_clutter.CLUTTER_HISM_CATALOG.values() for a in assets]
        for excluded in ("SM_PlantPot04", "SM_PlantPot06"):
            self.assertFalse(any(excluded in a for a in all_clutter_assets), f"{excluded} still in CLUTTER_HISM_CATALOG")
            self.assertFalse(any(excluded in a for a in osm_vegetation.CARLA_PLAZA_PLANTERS), f"{excluded} still in CARLA_PLAZA_PLANTERS")

    def test_bus_stop_oriented_parallel_to_sidewalk_facing_road(self):
        """OSM bus_stop shelters must align parallel to the sidewalk with open front (local -X) facing the road."""
        try:
            import carla
        except ImportError:
            self.skipTest("carla package not installed")
        from Util.MapBuilder import osm_clutter

        # Road along +X (hdg=0.0, wp_yaw=0.0) with driving lanes on both sides and sidewalks beyond them
        xodr = """<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="4" name="BusStopTest" version="1.0" />
  <road name="MainSt" length="120.0" id="1" junction="-1">
    <planView>
      <geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="120.0"><line /></geometry>
    </planView>
    <lanes>
      <laneSection s="0.0">
        <left>
          <lane id="2" type="sidewalk" level="false"><width sOffset="0" a="3.0" b="0" c="0" d="0" /></lane>
          <lane id="1" type="driving" level="false"><width sOffset="0" a="3.5" b="0" c="0" d="0" /></lane>
        </left>
        <center><lane id="0" type="none" level="false" /></center>
        <right>
          <lane id="-1" type="driving" level="false"><width sOffset="0" a="3.5" b="0" c="0" d="0" /></lane>
          <lane id="-2" type="sidewalk" level="false"><width sOffset="0" a="3.0" b="0" c="0" d="0" /></lane>
        </right>
      </laneSection>
    </lanes>
  </road>
</OpenDRIVE>"""
        cmap = carla.Map("bus_stop_test", xodr)
        # Node 1 on +Y sidewalk (x=50, y=+5.5), Node 2 on -Y sidewalk (x=60, y=-5.5)
        osm_xml = """<osm version="0.6">
  <node id="1" lat="1.0" lon="1.0"><tag k="highway" v="bus_stop"/></node>
  <node id="2" lat="2.0" lon="2.0"><tag k="highway" v="bus_stop"/><tag k="direction" v="0"/></node>
</osm>"""
        coords = {
            (1.0, 1.0): (50.0, 5.5, 0.0),
            (2.0, 2.0): (60.0, -5.5, 0.0),
        }
        items = osm_clutter.extract_osm_clutter(
            osm_xml,
            project_coord_fn=lambda lat, lon: coords[(lat, lon)],
            carla_map=cmap,
        )
        self.assertEqual(len(items), 2)
        by_id = {it.osm_id: it for it in items}
        # For +Y sidewalk (y=+5.5), road is in -Y (270 deg), so open front (-X = yaw+180) must be 270 -> yaw = 90 deg
        self.assertAlmostEqual(by_id["1"].rotation[1], 90.0, delta=1.0)
        # For -Y sidewalk (y=-5.5), road is in +Y (90 deg), so open front (-X = yaw+180) must be 90 -> yaw = 270 deg
        self.assertAlmostEqual(by_id["2"].rotation[1], 270.0, delta=1.0)

    def test_granite_curb_textures_and_procedural_sidewalk_tree_pits(self) -> None:
        """Procedural cut-granite curbstone PBR and sidewalk tree pits emit valid 3D meshes and skip parks."""
        from PIL import Image
        from Util.MapBuilder import osm_curbs, osm_tree_pits

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            tex_dir = tmp / "Textures"
            mesh_dir = tmp / "Meshes"

            alb, nrm = osm_curbs.generate_granite_curb_textures(
                tex_dir / "curb_granite.png",
                tex_dir / "curb_granite_normal.png",
            )
            self.assertTrue(alb.is_file() and nrm.is_file())
            self.assertEqual(Image.open(alb).size, (512, 512))
            self.assertEqual(Image.open(nrm).size, (512, 512))

            # One tree on a paved sidewalk and one tree inside an OSM park grass polygon
            trees = [(10.0, 5.0, 0.15), (50.0, 50.0, 0.0)]
            park_poly = [(40.0, 40.0), (60.0, 40.0), (60.0, 60.0), (40.0, 60.0)]
            res = osm_tree_pits.generate_sidewalk_tree_pits(
                tree_locations=trees,
                carla_map=None,
                grass_polygons=[park_poly],
                textures_dir=tex_dir,
                output_dir=mesh_dir,
            )
            m = res["metrics"]
            self.assertEqual(m["pits_generated"], 1)
            self.assertEqual(m["skipped_park"], 1)
            self.assertEqual(len(res["layers"]), 3)
            layer_names = [lyr["name"] for lyr in res["layers"]]
            self.assertEqual(
                layer_names,
                ["OSM_Tree_Pits_Border", "OSM_Tree_Pits_Soil", "OSM_Tree_Pits_Grass"],
            )
            self.assertGreater(len(res["border"]["vertices"]), 40)
            self.assertGreater(len(res["soil"]["vertices"]), 8)
            self.assertGreater(len(res["grass"]["vertices"]), 200)
            for fname in ("osm_tree_pits_border.cmesh", "osm_tree_pits_soil.cmesh", "osm_tree_pits_grass.cmesh"):
                self.assertTrue((mesh_dir / fname).is_file(), f"Missing {fname}")
            # Soil top triangles must face skyward (+Z) under UE CW winding: Cross(v2-v0, v1-v0).z > 0
            sv, st = res["soil"]["vertices"], res["soil"]["triangles"]
            for i0, i1, i2 in st:
                a, b, c = sv[i0], sv[i1], sv[i2]
                fz = (c[0] - a[0]) * (b[1] - a[1]) - (c[1] - a[1]) * (b[0] - a[0])
                self.assertGreater(fz, 0.0, "Soil bed triangle is inverted (must face +Z)")

    def test_setback_grass_width_gating_and_skyward_winding(self) -> None:
        """OSM_Setback_Grass fills wide sidewalk-to-building setbacks (>=2m) and skips narrow gaps (<2m)."""
        try:
            import carla
        except ImportError:
            self.skipTest("carla package not installed")
        from Util.MapBuilder import osm_sidewalk_joints

        xodr = """<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="4" name="SetbackGrassTest" version="1.0" />
  <road name="MainSt" length="80.0" id="1" junction="-1">
    <planView>
      <geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="80.0"><line /></geometry>
    </planView>
    <lanes>
      <laneSection s="0.0">
        <left>
          <lane id="2" type="sidewalk" level="false"><width sOffset="0" a="2.0" b="0" c="0" d="0" /></lane>
          <lane id="1" type="driving" level="false"><width sOffset="0" a="3.5" b="0" c="0" d="0" /></lane>
        </left>
        <center><lane id="0" type="none" level="false" /></center>
        <right>
          <lane id="-1" type="driving" level="false"><width sOffset="0" a="3.5" b="0" c="0" d="0" /></lane>
          <lane id="-2" type="sidewalk" level="false"><width sOffset="0" a="2.0" b="0" c="0" d="0" /></lane>
        </right>
      </laneSection>
    </lanes>
  </road>
</OpenDRIVE>"""
        cmap = carla.Map("setback_grass_test", xodr)
        # Sidewalk outer edges sit at y = +/- 5.5 m.
        # Building A on +Y at y in [11.5, 22.0] -> 6.0 m wide setback (MUST get grass)
        # Building B on -Y at y in [-16.0, -6.5] -> 1.0 m narrow gap (MUST NOT get grass)
        bldg_wide = [(10.0, 11.5), (70.0, 11.5), (70.0, 22.0), (10.0, 22.0)]
        bldg_narrow = [(10.0, -16.0), (70.0, -16.0), (70.0, -6.5), (10.0, -6.5)]
        res = osm_sidewalk_joints.generate_setback_grass_mesh(
            carla_map=cmap,
            xodr_xml_content=xodr,
            building_polygons=[bldg_wide, bldg_narrow],
            config=osm_sidewalk_joints.SetbackGrassConfig(min_width_m=2.0, min_area_m2=6.0),
        )
        self.assertGreater(res["metrics"]["polygons"], 0)
        self.assertGreater(res["metrics"]["area_m2"], 100.0)
        # Every top lawn vertex must lie on the +Y wide setback side (y > 4.5), NOT on the -Y narrow side
        top_ys = [v[1] for v, n in zip(res["vertices"], res["normals"]) if n[2] > 0.5]
        self.assertTrue(top_ys and all(y > 4.5 for y in top_ys), f"Unexpected grass on narrow side: min_y={min(top_ys):.2f}")
        # Verify skyward winding on top triangles
        verts, norms = res["vertices"], res["normals"]
        for i0, i1, i2 in res["triangles"]:
            if norms[i0][2] > 0.5 and norms[i1][2] > 0.5 and norms[i2][2] > 0.5:
                a, b, c = verts[i0], verts[i1], verts[i2]
                fz = (c[0] - a[0]) * (b[1] - a[1]) - (c[1] - a[1]) * (b[0] - a[0])
                self.assertGreater(fz, 0.0, "Setback grass top triangle is inverted")

    def test_street_lamps_never_extrapolate_into_junctions(self):
        """Procedural street lamps & hydrants must not extrapolate past a corridor end into a junction."""
        import carla
        from Util.MapBuilder import osm_lighting, osm_utilities

        # 40 m corridor road (id=1) connected into a 20 m junction connecting road (id=2, junction=10)
        xodr = """<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="4" name="lamp_junc_test" version="1.0" north="50" south="-50" east="100" west="-10"/>
  <road name="corridor" length="40.0" id="1" junction="-1">
    <link><successor elementType="junction" elementId="10"/></link>
    <planView><geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="40.0"><line/></geometry></planView>
    <lanes>
      <laneSection s="0.0">
        <center><lane id="0" type="none" level="false"/></center>
        <right>
          <lane id="-1" type="driving" level="false"><width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/></lane>
          <lane id="-2" type="sidewalk" level="false"><width sOffset="0.0" a="2.0" b="0.0" c="0.0" d="0.0"/></lane>
        </right>
      </laneSection>
    </lanes>
  </road>
  <road name="junc_conn" length="20.0" id="2" junction="10">
    <link><predecessor elementType="road" elementId="1" contactPoint="end"/></link>
    <planView><geometry s="0.0" x="40.0" y="0.0" hdg="0.0" length="20.0"><line/></geometry></planView>
    <lanes>
      <laneSection s="0.0">
        <center><lane id="0" type="none" level="false"/></center>
        <right>
          <lane id="-1" type="driving" level="false"><width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/></lane>
        </right>
      </laneSection>
    </lanes>
  </road>
  <junction id="10" name="J10">
    <connection id="0" incomingRoad="1" connectingRoad="2" contactPoint="start">
      <laneLink from="-1" to="-1"/>
    </connection>
  </junction>
</OpenDRIVE>"""
        cmap = carla.Map("lamp_junc_test", xodr)
        lamps = osm_lighting.synthesize_procedural_street_lamps(cmap, existing_lamps=[], spacing=10.0, min_dist_existing=5.0)
        self.assertGreater(len(lamps), 0)
        for l in lamps:
            self.assertLessEqual(
                l.location[0], 40.05,
                f"Street lamp extrapolated past corridor end into junction at x={l.location[0]:.2f}",
            )
        hyds = osm_utilities.synthesize_procedural_fire_hydrants(cmap, existing_hydrants=[], spacing=10.0, min_dist_existing=5.0)
        for h in hyds:
            self.assertLessEqual(
                h.location[0], 40.05,
                f"Fire hydrant extrapolated past corridor end into junction at x={h.location[0]:.2f}",
            )

    def test_tapered_turn_lane_preserves_sidewalk_and_complementary_shoulder(self):
        """Regression for Leipziger Strasse road 398 -> 376 -> 375 (Bugs A & B):
        When a corridor road's outer lane tapers open from a pinch right after a wide curbside
        parking shoulder, it must keep its sidewalk and emit a complementary tapering shoulder."""
        import xml.etree.ElementTree as ET
        from Util.MapBuilder import osm_hdlm_xodr as hx

        # Build minimal synthetic HERE HDLM OSM XML (3 sequential lane groups heading East):
        # LG 100 (x=0..40m): lane 1 driving (3.5m) + lane 2 non_driving parking shoulder (4.0m)
        # LG 200 (x=40..52m): lane 1 driving (3.5m) + lane 2 driving tapering open (0.05m -> 4.0m)
        # LG 300 (x=52..80m): lane 1 driving (3.5m) + lane 2 driving (4.0m)
        lat0, lon0 = 52.51, 13.39
        m_per_lon = 111320.0 * math.cos(math.radians(lat0))
        m_per_lat = 111280.0
        nid = [1000]
        nodes_xml = []

        def _nd(x: float, y: float) -> int:
            nid[0] += 1
            la = lat0 + y / m_per_lat
            lo = lon0 + x / m_per_lon
            nodes_xml.append(f'  <node id="{nid[0]}" lat="{la:.8f}" lon="{lo:.8f}"/>')
            return nid[0]

        def _way(wid: int, pts: list[tuple[float, float]], tags: dict[str, str]) -> str:
            nds = "".join(f'<nd ref="{_nd(x, y)}"/>' for x, y in pts)
            tgs = "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items())
            return f'  <way id="{wid}">{nds}{tgs}</way>'

        ways_xml = [
            # LG 100: x=0..40, ref at y=0, lane 1 at y=-1.75 (drv 3.5m), lane 2 at y=-5.5 (non_driving 4.0m)
            _way(100, [(0, 0), (40, 0)], {"highway": "lane_group", "lane_group_id": "100"}),
            _way(101, [(0, -1.75), (40, -1.75)], {"highway": "lane", "lane_group_id": "100", "lane:index": "1", "lane:type": "driving", "here:direction": "forward", "lane:successor": "201;202", "boundary:left": "1", "boundary:right": "2"}),
            _way(102, [(0, -5.5), (40, -5.5)], {"highway": "lane", "lane_group_id": "100", "lane:index": "2", "lane:type": "non_driving", "boundary:left": "2", "boundary:right": "3"}),
            _way(103, [(0, 0), (40, 0)], {"barrier": "lane_divider", "lane_group_id": "100", "boundary:index": "1"}),
            _way(104, [(0, -3.5), (40, -3.5)], {"barrier": "lane_divider", "lane_group_id": "100", "boundary:index": "2"}),
            _way(105, [(0, -7.5), (40, -7.5)], {"barrier": "lane_divider", "lane_group_id": "100", "boundary:index": "3"}),
            # LG 200: x=40..52, lane 1 at y=-1.75 (3.5m), lane 2 tapers from y=-3.5 (w=0) to y=-5.5 (w=4.0m)
            _way(200, [(40, 0), (52, 0)], {"highway": "lane_group", "lane_group_id": "200"}),
            _way(201, [(40, -1.75), (52, -1.75)], {"highway": "lane", "lane_group_id": "200", "lane:index": "1", "lane:type": "driving", "here:direction": "forward", "lane:successor": "301", "boundary:left": "1", "boundary:right": "2"}),
            _way(202, [(40, -3.5), (52, -5.5)], {"highway": "lane", "lane_group_id": "200", "lane:index": "2", "lane:type": "driving", "here:direction": "forward", "lane:successor": "302", "boundary:left": "2", "boundary:right": "3"}),
            _way(203, [(40, 0), (52, 0)], {"barrier": "lane_divider", "lane_group_id": "200", "boundary:index": "1"}),
            _way(204, [(40, -3.5), (52, -3.5)], {"barrier": "lane_divider", "lane_group_id": "200", "boundary:index": "2"}),
            _way(205, [(40, -3.5), (52, -7.5)], {"barrier": "lane_divider", "lane_group_id": "200", "boundary:index": "3"}),
            # LG 300: x=52..80, lane 1 (3.5m), lane 2 (4.0m)
            _way(300, [(52, 0), (80, 0)], {"highway": "lane_group", "lane_group_id": "300"}),
            _way(301, [(52, -1.75), (80, -1.75)], {"highway": "lane", "lane_group_id": "300", "lane:index": "1", "lane:type": "driving", "here:direction": "forward", "boundary:left": "1", "boundary:right": "2"}),
            _way(302, [(52, -5.5), (80, -5.5)], {"highway": "lane", "lane_group_id": "300", "lane:index": "2", "lane:type": "driving", "here:direction": "forward", "boundary:left": "2", "boundary:right": "3"}),
            _way(303, [(52, 0), (80, 0)], {"barrier": "lane_divider", "lane_group_id": "300", "boundary:index": "1"}),
            _way(304, [(52, -3.5), (80, -3.5)], {"barrier": "lane_divider", "lane_group_id": "300", "boundary:index": "2"}),
            _way(305, [(52, -7.5), (80, -7.5)], {"barrier": "lane_divider", "lane_group_id": "300", "boundary:index": "3"}),
        ]
        osm_str = (
            '<?xml version="1.0" encoding="UTF-8"?><osm version="0.6">\n'
            + "\n".join(nodes_xml)
            + "\n"
            + "\n".join(ways_xml)
            + "\n</osm>"
        )
        with tempfile.TemporaryDirectory() as tmp:
            osm_p = Path(tmp) / "taper_test.osm"
            osm_p.write_text(osm_str, encoding="utf-8")
            xodr_xml, _ = hx.convert_hdlm_osm_to_xodr(osm_p)

        root = ET.fromstring(xodr_xml)
        taper_roads = []
        for r in root.findall("road"):
            rlen = float(r.attrib["length"])
            if 10.0 <= rlen <= 14.0:
                taper_roads.append(r)
        self.assertEqual(len(taper_roads), 1, "Expected exactly 1 tapered middle corridor road")
        tr = taper_roads[0]
        rlen = float(tr.attrib["length"])
        right_lanes = tr.findall("lanes/laneSection/right/lane")
        types = [ln.attrib["type"] for ln in right_lanes]
        # Bug A: right sidewalk MUST NOT be suppressed on the tapered road!
        self.assertIn("sidewalk", types, f"Tapered road lost its right sidewalk! lanes={types}")
        # Bug B: complementary outer shoulder MUST taper from ~4.0 m down to ~0.38 m!
        shoulders = [ln for ln in right_lanes if ln.attrib["type"] == "shoulder"]
        self.assertEqual(len(shoulders), 1)
        w = shoulders[0].find("width")
        w_start = float(w.attrib["a"])
        w_end = w_start + float(w.attrib.get("b", "0")) * rlen
        self.assertGreater(w_start, 3.0, f"Expected complementary wide shoulder at pinched start, got {w_start:.2f}m")
        self.assertLess(w_end, 0.8, f"Expected gutter-width shoulder at flared end, got {w_end:.2f}m")


if __name__ == "__main__":
    unittest.main()
