#!/usr/bin/env python3
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import generate_pointcloud_map as generator  # noqa: E402


class Location:
    def __init__(self, x=0, y=0, z=0):
        self.x, self.y, self.z = x, y, z


class Rotation:
    roll = pitch = yaw = 0.0


class Transform:
    def __init__(self, location, rotation):
        self.location, self.rotation = location, rotation

    def get_matrix(self):
        return [[1, 0, 0, self.location.x], [0, 1, 0, self.location.y],
                [0, 0, 1, self.location.z], [0, 0, 0, 1]]


class FakeMap:
    name = "HereBerlin"

    def __init__(self):
        self.poses = [Transform(Location(x, 0, 0), Rotation()) for x in (0, 20, 40)]
        self.xodr = "map"

    def generate_waypoints(self, step):
        return [SimpleNamespace(transform=pose) for pose in self.poses]

    def to_opendrive(self):
        return self.xodr


class FakeWorld:
    def __init__(self, fail_at=None):
        self.map = FakeMap()
        self.settings = SimpleNamespace(synchronous_mode=False, fixed_delta_seconds=None)
        self.fail_at = fail_at
        self.visited = []
        self.sensor = None

    def get_map(self):
        return self.map

    def get_settings(self):
        return self.settings

    def spawn_actor(self, blueprint, transform):
        self.sensor = FakeSensor(self)
        return self.sensor


class FakeSensor:
    def __init__(self, world):
        self.world = world
        self.callback = None
        self.transform = None
        self.destroyed = False

    def listen(self, callback):
        self.callback = callback

    def set_transform(self, transform):
        self.transform = transform
        self.world.visited.append(transform.location.x)

    def stop(self):
        pass

    def destroy(self):
        self.destroyed = True


class FakePolicy:
    def __init__(self, world, allow_tick):
        self.world = world

    def advance(self):
        sensor = self.world.sensor
        if sensor.transform.location.x == self.world.fail_at:
            raise RuntimeError("simulated server failure")
        raw = np.array([[0, 0, 0, 0.5]], dtype=np.float32).tobytes()
        sensor.callback(SimpleNamespace(raw_data=raw, transform=sensor.transform))


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = os.path.join(self.directory.name, "checkpoint.npz")
        self.args = generator.parse_args([
            "--checkpoint", self.path, "--out", os.path.join(self.directory.name, "out.pcd"),
            "--capture-spacing", "10", "--settle-frames", "0", "--scans-per-pose", "1",
        ])
        carla = SimpleNamespace(Location=Location, Rotation=Rotation, Transform=Transform)
        for name, value in (("import_carla", lambda: carla), ("TickPolicy", FakePolicy),
                            ("make_lidar_blueprint", lambda world, args: None),
                            ("RAW_CHUNK_LIMIT", 1)):
            patcher = patch.object(generator, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_interrupted_scan_resumes_and_completed_checkpoint_replays(self):
        world = FakeWorld(fail_at=20)
        with self.assertRaisesRegex(RuntimeError, "simulated server failure"):
            generator.build_pointcloud(world, self.args)
        self.assertTrue(world.sensor.destroyed)
        self.assertEqual(world.visited, [0, 20])

        world = FakeWorld()
        cloud = generator.build_pointcloud(world, self.args)
        self.assertEqual(world.visited, [20, 40])
        self.assertEqual(sorted(cloud[:, 0].tolist()), [0.0, 20.0, 40.0])

        world = FakeWorld()
        replay = generator.build_pointcloud(world, self.args)
        self.assertIsNone(world.sensor)
        np.testing.assert_array_equal(replay, cloud)

    def test_rejects_changed_map_or_scan_settings(self):
        world = FakeWorld(fail_at=20)
        with self.assertRaises(RuntimeError):
            generator.build_pointcloud(world, self.args)
        changed = FakeWorld()
        changed.map.xodr = "different map"
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            generator.build_pointcloud(changed, self.args)
        self.args.lidar_height += 1
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            generator.build_pointcloud(FakeWorld(), self.args)

    def test_point_budget_can_be_increased_to_resume(self):
        self.args.max_points = 1
        with self.assertRaisesRegex(RuntimeError, "increase it"):
            generator.build_pointcloud(FakeWorld(), self.args)
        self.args.max_points = 3
        world = FakeWorld()
        cloud = generator.build_pointcloud(world, self.args)
        self.assertEqual(world.visited, [40])
        self.assertEqual(len(cloud), 3)

    def test_failed_checkpoint_replace_preserves_previous_progress(self):
        cloud = np.array([[1, 2, 3, 0.5]], dtype=np.float32)
        generator.save_checkpoint(self.path, "metadata", 1, cloud)
        with patch.object(generator.os, "replace", side_effect=OSError("disk error")):
            with self.assertRaisesRegex(OSError, "disk error"):
                generator.save_checkpoint(self.path, "metadata", 2, cloud)
        next_index, restored = generator.load_checkpoint(self.path, "metadata", 3)
        self.assertEqual(next_index, 1)
        np.testing.assert_array_equal(restored, cloud)
        self.assertEqual(os.listdir(self.directory.name), ["checkpoint.npz"])


if __name__ == "__main__":
    unittest.main()
