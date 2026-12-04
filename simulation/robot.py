"""Resolve the pinned G1's coordinates, actuators and collision geometry by name."""

from pathlib import Path

import mujoco
import numpy as np

from core.guardian.safety import JointLimits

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
        # The Guardian's unclamped torque calculation is specific to these servos.
        if not (np.all(model.jnt_limited[joint_ids]) and np.all(model.actuator_ctrllimited)
                and np.all(model.actuator_forcelimited)
                and np.all(model.actuator_gear == [1, 0, 0, 0, 0, 0])
                and np.all(model.actuator_dyntype == mujoco.mjtDyn.mjDYN_NONE)
                and np.all(model.actuator_gaintype == mujoco.mjtGain.mjGAIN_FIXED)
                and np.all(model.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE)
                and np.all(model.actuator_biasprm[:, 0] == 0)
                and np.all(model.actuator_biasprm[:, 1] == -model.actuator_gainprm[:, 0])):
            raise ValueError("expected limited unit-gear G1 position servos")
        self.limits = tuple(
            JointLimits(name=model.joint(j).name, position_rad=tuple(model.jnt_range[j]),
                        target_rad=(max(model.jnt_range[j, 0], model.actuator_ctrlrange[a, 0]),
                                    min(model.jnt_range[j, 1], model.actuator_ctrlrange[a, 1])),
                        torque_nm=tuple(model.actuator_forcerange[a]), stiffness=model.actuator_gainprm[a, 0],
                        damping=-model.actuator_biasprm[a, 2])
            for a, j in enumerate(joint_ids)
        )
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
