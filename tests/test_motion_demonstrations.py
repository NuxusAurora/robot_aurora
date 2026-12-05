import tempfile,unittest
from pathlib import Path
import numpy as np
from scripts.distill_motion_demonstrations import load_demonstration

class DemonstrationTests(unittest.TestCase):
    def test_shapes_bounds_and_finite_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'demo.npz'
            x=np.zeros((3,125),np.float32);y=np.zeros((3,12),np.float32)
            np.savez(path,observations=x,actions=y)
            a,b=load_demonstration(path)
            np.testing.assert_array_equal(a,x);np.testing.assert_array_equal(b,y)
            for bad_x,bad_y in ((x[:,:124],y),(x,np.ones((3,12))*1.1),(x,np.full((3,12),np.nan))):
                np.savez(path,observations=bad_x,actions=bad_y)
                with self.assertRaises(ValueError):load_demonstration(path)
