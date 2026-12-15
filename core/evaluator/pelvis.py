"""Orientation excursion of the simulated pelvis over every active walking tick."""
import numpy as np


class PelvisTrace:
    """Rows contain the physics tick, pelvis quaternion (wxyz) and world Y in metres."""
    def __init__(self):
        self.rows = []

    def observe(self, env):
        if env.spinal.action == 'walk_forward':
            self.rows.append((env.steps, *env.last_verified_sample.state.orientation, float(env.data.qpos[1])))

    def array(self):
        return np.asarray(self.rows, dtype=np.float64).reshape(-1, 6)


def pelvis_motion(trace):
    trace = np.asarray(trace)
    if trace.ndim != 2 or trace.shape[1:] != (6,) or not len(trace) or not np.isfinite(trace).all():
        raise ValueError('invalid pelvis trace')
    if not np.all(np.diff(trace[:, 0]) == 1):
        raise ValueError('missing or duplicate pelvis physics tick')
    q = trace[:, 1:5]
    if not np.allclose(np.linalg.norm(q, axis=1), 1., rtol=0., atol=1e-6):
        raise ValueError('invalid pelvis quaternion')
    w,x,y,z = q.T
    roll = np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y))
    pitch = np.arcsin(np.clip(2*(w*y-z*x), -1., 1.))
    yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    angle = np.rad2deg(np.unwrap(np.stack((roll,pitch,yaw)),axis=1))
    return dict(roll_range_deg=float(np.ptp(angle[0])), pitch_range_deg=float(np.ptp(angle[1])),
                yaw_range_deg=float(np.ptp(angle[2])), lateral_range_m=float(np.ptp(trace[:,5])),
                ticks=len(trace), first_tick=int(trace[0,0]), last_tick=int(trace[-1,0]))
