import hashlib
import json
import unittest
from xml.etree import ElementTree

import mujoco
import numpy as np

from simulation.robot import ASSET_DIR, G1Robot, SCENE


class G1ModelTests(unittest.TestCase):
    def test_upstream_files_match_manifest_and_scene_dependencies(self):
        manifest = json.loads((ASSET_DIR / "SOURCE.json").read_text())
        self.assertEqual(manifest["revision"], "98a70c569c4c1b6da467a20012f766ee1f8dc521")
        self.assertEqual(manifest["license"], "BSD-3-Clause")
        self.assertIn("Unitree Robotics", (ASSET_DIR / "LICENSE").read_text())
        self.assertEqual(ElementTree.parse(SCENE).find("include").get("file"), "g1.xml")
        robot = ElementTree.parse(ASSET_DIR / "g1.xml")
        directory = robot.find("compiler").get("meshdir")
        meshes = {f"{directory}/{m.attrib['file']}" for m in robot.findall("asset/mesh")}
        self.assertEqual(len(meshes), 35)
        self.assertEqual(set(manifest["sha256"]), meshes | {"LICENSE", "README.md", "g1.xml", "scene.xml"})
        for rel, expected in manifest["sha256"].items():
            with self.subTest(file=rel), (ASSET_DIR / rel).open("rb") as stream:
                self.assertEqual(hashlib.file_digest(stream, "sha256").hexdigest(), expected)

    def test_named_joint_maps_and_raw_sensors(self):
        m = mujoco.MjModel.from_xml_path(str(SCENE))
        robot = G1Robot(m)
        self.assertEqual((m.nq, m.nv, m.nu, m.njnt), (36, 35, 29, 30))
        self.assertEqual((m.nsensor, m.nsensordata), (4, 12))
        self.assertEqual(len(set(robot.qpos_indices)), 29)
        self.assertEqual(len(set(robot.dof_indices)), 29)
        for a, info in enumerate(robot.joints):
            j = m.joint(info["name"]).id
            self.assertEqual(m.actuator_trnid[a, 0], j)
            self.assertEqual(info["qpos_index"], m.jnt_qposadr[j])
            self.assertEqual(info["qvel_index"], m.jnt_dofadr[j])
            self.assertLess(*info["range_rad"])
        for site in ("pelvis", "torso"):
            for suffix, kind in (("angular-velocity", mujoco.mjtSensor.mjSENS_GYRO),
                                 ("linear-acceleration", mujoco.mjtSensor.mjSENS_ACCELEROMETER)):
                sensor = m.sensor(f"imu-{site}-{suffix}").id
                self.assertEqual(m.sensor_type[sensor], kind)
                self.assertEqual(m.sensor_dim[sensor], 3)
                self.assertEqual(m.sensor_objid[sensor], m.site(f"imu_in_{site}").id)
        np.testing.assert_array_equal(m.opt.gravity, [0, 0, -9.81])
