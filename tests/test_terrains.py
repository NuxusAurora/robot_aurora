import unittest
import numpy as np
from simulation.terrains.catalog import Terrain,TerrainSpec
from simulation.motion_env import MotionEnv
from pydantic import ValidationError

class TerrainTests(unittest.TestCase):
    def test_slope_pose_and_normal(self):
        for angle in (5.,10.,15.):
            env=MotionEnv('slope',TerrainSpec(kind='slope',slope_deg=angle))
            normal=np.array(env.last_verified_sample.state.terrain_normal)
            self.assertAlmostEqual(normal[0],-np.sin(np.radians(angle)))
            self.assertEqual(env.guardian.timestep,.002)
            self.assertEqual(env.model.nu,29)

    def test_rough_reproducible_and_stairs_height(self):
        a=Terrain(TerrainSpec(kind='rough',seed=17))
        self.assertEqual(a.boxes,Terrain(TerrainSpec(kind='rough',seed=17)).boxes)
        self.assertNotEqual(a.boxes,Terrain(TerrainSpec(kind='rough',seed=18)).boxes)
        self.assertEqual(Terrain(TerrainSpec(kind='stairs')).height(.5,0),.02)
        env=MotionEnv('stairs',TerrainSpec(kind='stairs'))
        self.assertEqual(len(env.ground),6)
        self.assertGreater(env.last_verified_sample.foot_normal_force_n.left,0)

    def test_slope_reset_composes_local_perturbation(self):
        env=MotionEnv('slope-reset',TerrainSpec(kind='slope',slope_deg=10.))
        env.reset(roll_rad=.001,pitch_rad=.002)
        pitch=.002-np.radians(10.)
        cr,sr=np.cos(.001/2),np.sin(.001/2)
        cp,sp=np.cos(pitch/2),np.sin(pitch/2)
        np.testing.assert_allclose(env.data.qpos[3:7],(cp*cr,cp*sr,sp*cr,-sp*sr),atol=1e-12)
        np.testing.assert_allclose(env.last_verified_sample.state.orientation,env.data.qpos[3:7])
        env.reset()
        np.testing.assert_allclose(env.data.qpos[3:7],env.model.key_qpos[env.robot.stand_key,3:7])
        key_quat=env.model.key_qpos[env.robot.stand_key,3:7].copy()
        env.reset(pitch_rad=np.radians(10.))
        np.testing.assert_allclose(env.data.qpos[3:7],(1.,0.,0.,0.),atol=1e-12)
        np.testing.assert_array_equal(env.model.key_qpos[env.robot.stand_key,3:7],key_quat)

    def test_invalid_terrain_parameters(self):
        for kwargs in ({'slope_deg':16.},{'friction':0.},{'height_m':float('nan')},{'seed':-1}):
            with self.assertRaises(ValidationError):TerrainSpec(**kwargs)

    def test_actual_contact_friction_and_box_support(self):
        env=MotionEnv('low-friction',TerrainSpec(friction=.25))
        self.assertGreater(len(env.data.contact),0)
        for contact in env.data.contact:
            if env.robot.floor in contact.geom:self.assertAlmostEqual(contact.friction[0],.25)
        env=MotionEnv('box-support',TerrainSpec(kind='stairs'))
        key=env.robot.stand_key
        env.model.key_qpos[key,0]=.5
        env.model.key_qpos[key,2]+=.02
        env.reset()
        sample=env.last_verified_sample
        self.assertTrue(sample.state.foot_contact.left)
        self.assertTrue(sample.state.foot_contact.right)
        self.assertGreater(sample.foot_normal_force_n.left,0.)
