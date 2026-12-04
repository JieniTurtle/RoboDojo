"""Save/restore the hang_mugs first-stage state so the next stage can resume.

The mug stays a dynamic rigid body: the state stores the articulation joint states,
every mug pose/velocity and the rack pose, and restoring replays them and then checks
that the grasp is still stable.
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

VERSION = 1
LAYOUT = "hang_mugs/arx_x5/0"
STAGE = "preinsert_hold"
MUG_LABELS = ("mug0", "mug1", "mug2")


def _array(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float)


def _tensor(values, shape, device):
    value = torch.as_tensor(values, dtype=torch.float32, device=device)
    if tuple(value.shape) != tuple(shape) or not torch.isfinite(value).all():
        raise ValueError("Invalid state tensor")
    return value


def _arms(env):
    manager = env.robot_manager
    return {name: manager.robot_key[manager.robot_list.index(manager.get_robot_by_arm_name(name))]
            for name in ("left_arm", "right_arm")}


def _mugs(env):
    layout = env.scene_manager.layout_manager
    result = {}
    for label in MUG_LABELS:
        name = layout.get_instance_name(0, label)
        obj = layout.get_scene_object(0, name)
        translation, orientation = obj.get_local_pose()
        result[label] = {
            "name": name,
            "translation": _array(translation).reshape(3).tolist(),
            "orientation": _array(orientation).reshape(4).tolist(),
            "linear_velocity": _array(obj.get_linear_velocity()).reshape(3).tolist(),
            "angular_velocity": _array(obj.get_angular_velocity()).reshape(3).tolist(),
        }
    return result


def save_state(path, env, controller, mug_label, measurement, plan):
    path = Path(path)
    arms = {}
    for name, arm in _arms(env).items():
        arms[name] = {"joint_names": list(arm.joint_names), **{
            field: _array(getattr(arm.data, field)).tolist() for field in
            ("joint_pos", "joint_vel", "joint_pos_target", "joint_vel_target", "joint_effort_target")}}
    rack_name = env.scene_manager.layout_manager.get_instance_name(0, "cup_holder")
    rack_position, rack_orientation = env.scene_manager.layout_manager.get_instance_pose(
        0, inst_name=rack_name, relative=False)
    state = {
        "version": VERSION,
        "layout": LAYOUT,
        "stage": STAGE,
        "holding_arm": controller.robot.arm_name,
        "mug": mug_label,
        "arms": arms,
        "mugs": _mugs(env),
        "rack": {"name": rack_name,
                 "translation": _array(rack_position).reshape(3).tolist(),
                 "orientation": _array(rack_orientation).reshape(4).tolist()},
        "gripper_joint_position": _array(
            controller.arm.data.joint_pos[0, controller.gripper_ids]).tolist(),
        "measurement": measurement,
        "plan": {key: plan[key] for key in
                 ("approach", "grasp_tip_world_m", "grasp_contact_points_world_m",
                  "support_index", "preinsert_offset_m", "seed") if key in plan},
        "note": "Stage 1 stops before insertion; keep at least min offset from the branch.",
    }
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2, allow_nan=False))
    temporary.replace(path)
    return state


def restore_state(path, env, tip_pose, tolerance_m=0.006, tolerance_rad=np.deg2rad(8),
                  gripper_margin=0.002):
    state = json.loads(Path(path).read_text())
    if (state.get("version"), state.get("layout"), state.get("stage")) != (VERSION, LAYOUT, STAGE):
        raise ValueError("Unsupported hang_mugs state version, layout or stage")
    arm_name = state["holding_arm"]
    if arm_name not in ("left_arm", "right_arm"):
        raise ValueError("State has an invalid holding arm")
    arms = _arms(env)
    for name, saved in state["arms"].items():
        arm = arms[name]
        if list(arm.joint_names) != saved["joint_names"]:
            raise ValueError(f"Joint names do not match {name}")
        shape = arm.data.joint_pos.shape
        arm.write_joint_state_to_sim(_tensor(saved["joint_pos"], shape, env.device),
                                     _tensor(saved["joint_vel"], shape, env.device))
        target = np.asarray(saved["joint_pos_target"], dtype=float).copy()
        # The saved gripper command is far beyond what the blocked fingers reached, so
        # replaying it re-applies a huge squeeze and ejects the mug. Press from the
        # measured contact instead: achieved position minus a small margin.
        for index, joint_name in enumerate(saved["joint_names"]):
            if name == arm_name and joint_name in ("joint7", "joint8"):
                target[..., index] = np.asarray(saved["joint_pos"])[..., index] - gripper_margin
        arm.set_joint_position_target(_tensor(target.tolist(), shape, env.device))
        arm.set_joint_velocity_target(_tensor(saved["joint_vel_target"], shape, env.device))
        arm.set_joint_effort_target(_tensor(saved["joint_effort_target"], shape, env.device))
    layout = env.scene_manager.layout_manager
    objects = {}
    for label, saved in state["mugs"].items():
        name = layout.get_instance_name(0, label)
        if name != saved["name"]:
            raise ValueError(f"Instance mismatch for {label}")
        obj = layout.get_scene_object(0, name)
        obj.set_local_pose(translation=_tensor(saved["translation"], (3,), env.device),
                           orientation=_tensor(saved["orientation"], (4,), env.device))
        obj.set_linear_velocity(_tensor(saved["linear_velocity"], (3,), env.device))
        obj.set_angular_velocity(_tensor(saved["angular_velocity"], (3,), env.device))
        objects[label] = obj
    if tip_pose is None:
        for _ in range(30):
            env.sim_step(render=False)
        return state, {"holding_arm": arm_name, "live_pose_check": False}
    robot = env.robot_manager.get_robot_by_arm_name(arm_name)
    reference = None
    for _ in range(30):
        env.sim_step(render=False)
        position, quaternion = layout.get_instance_pose(0, label=state["mug"], relative=False)
        tool, rotation = tip_pose(robot)
        offset = rotation.T @ (_array(position).reshape(3) - tool)
        if reference is None:
            reference = offset
        elif np.linalg.norm(offset - reference) > tolerance_m:
            raise RuntimeError("Restored grasp is not stable; resume cancelled")
    position, quaternion = layout.get_instance_pose(0, label=state["mug"], relative=False)
    tool, rotation = tip_pose(robot)
    saved_rotation = Rotation.from_quat(
        np.r_[np.asarray(state["mugs"][state["mug"]]["orientation"])[1:],
              np.asarray(state["mugs"][state["mug"]]["orientation"])[0]]).as_matrix()
    quaternion = _array(quaternion).reshape(4)
    live_rotation = Rotation.from_quat(
        np.r_[quaternion[1:], quaternion[0]]).as_matrix()
    summary = {
        "mug": state["mug"],
        "holding_arm": arm_name,
        "mug_in_tip_m": (rotation.T @ (_array(position).reshape(3) - tool)).tolist(),
        "grasp_drift_m": float(np.linalg.norm((rotation.T @ (_array(position).reshape(3) - tool)) - reference))
        if reference is not None else 0.0,
        "mug_rotation_drift_rad": float(Rotation.from_matrix(live_rotation.T @ saved_rotation).magnitude()),
    }
    return state, summary
