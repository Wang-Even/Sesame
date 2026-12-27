"""Sesame URDF import; joint gains/limits inherited from the Isaac experiment."""
from __future__ import annotations
import math

from sesame_deploy.mujoco_model import URDF as URDF
from sesame_deploy.mujoco_model import get_spec

SOURCE_JOINTS = ["R1", "R2", "L1", "L2", "R4", "R3", "L3", "L4"]


def robot_cfg():
    from mjlab.actuator import DcMotorActuatorCfg
    from mjlab.entity import EntityCfg, EntityArticulationInfoCfg

    positions = dict(zip(SOURCE_JOINTS, [v * math.pi / 180 for v in (135,45,45,135,0,180,0,180)]))
    return EntityCfg(
        spec_fn=get_spec,
        init_state=EntityCfg.InitialStateCfg(pos=(0,0,.10), joint_pos=positions),
        articulation=EntityArticulationInfoCfg(
            actuators=(DcMotorActuatorCfg(target_names_expr=(".*",), stiffness=5., damping=.0025,
                                         effort_limit=.18, saturation_effort=.18,
                                         velocity_limit=10.471975512),),
            soft_joint_pos_limit_factor=.95,
        ),
    )
