"""Resolve the pinned G1's coordinates, actuators and collision geometry by name."""

from pathlib import Path

import mujoco
import numpy as np

ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "robots" / "unitree_g1"
SCENE = ASSET_DIR / "scene.xml"


class G1Robot:
    def __init__(self, model: mujoco.MjModel):
        self.pelvis = model.body("pelvis").id
        self.floor = model.geom("floor").id
        self.stand_key = model.key("stand").id
        base = model.joint("floating_base_joint").id
        if model.jnt_type[base] != mujoco.mjtJoint.mjJNT_FREE or model.jnt_bodyid[base] != self.pelvis:
            raise ValueError("expected a free pelvis")
        self.base_qpos = int(model.jnt_qposadr[base])

        joint_ids = model.actuator_trnid[:, 0].copy()
        if (model.nu != 29 or len(set(joint_ids)) != model.nu
                or not np.all(model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
                or not np.all(model.jnt_type[joint_ids] == mujoco.mjtJoint.mjJNT_HINGE)):
            raise ValueError("expected 29 independently actuated hinge joints")
        self.qpos_indices = model.jnt_qposadr[joint_ids].copy()
        self.dof_indices = model.jnt_dofadr[joint_ids].copy()
        self.joints = [
            {"name": model.joint(j).name, "actuator": model.actuator(a).name,
             "qpos_index": int(model.jnt_qposadr[j]), "qvel_index": int(model.jnt_dofadr[j]),
             "range_rad": model.jnt_range[j].tolist()}
            for a, j in enumerate(joint_ids)
        ]

        if model.geom_type[self.floor] != mujoco.mjtGeom.mjGEOM_PLANE:
            raise ValueError("expected the standard scene's floor plane")
        self.foot_geoms = {}
        for side in ("left", "right"):
            body = model.body(f"{side}_ankle_roll_link").id
            ids = np.flatnonzero(
                (model.geom_bodyid == body) & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
                & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
            )
            if len(ids) != 4:
                raise ValueError(f"expected four {side} sole collision spheres")
            self.foot_geoms.update({int(geom): side for geom in ids})
