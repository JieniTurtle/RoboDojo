"""Save and restore the contact state between stages of the insert-key experiment."""

import json

import numpy as np
import torch
from scipy.spatial.transform import Rotation


HOLDING_ARM = {'left_lifted': 'left_arm', 'right_transferred': 'right_arm',
               'standoff': 'right_arm', 'rotation_review': 'right_arm',
               'pre_descent': 'right_arm'}


def _array(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float)


def _objects(env):
    layout = env.scene_manager.layout_manager
    key_name, slot_name = (layout.get_instance_name(0, label) for label in ('key', 'slot'))
    key = layout.get_scene_object(0, key_name)
    slot = layout.get_scene_object(0, slot_name)
    return key_name, slot_name, key, _array(slot.get_state(is_relative=False)['root_pose'])


def _arms(env):
    manager = env.robot_manager
    return {name: manager.robot_key[manager.robot_list.index(manager.get_robot_by_arm_name(name))]
            for name in ('left_arm', 'right_arm')}


def _grasp(env, tip_pose, arm_name):
    layout = env.scene_manager.layout_manager
    position, quaternion = layout.get_instance_pose(0, label='key', relative=False)
    robot = env.robot_manager.get_robot_by_arm_name(arm_name)
    tool, rotation = tip_pose(robot)
    key = _array(position).reshape(3)
    key_rotation = Rotation.from_quat(_array(quaternion).reshape(4)[[1, 2, 3, 0]]).as_matrix()
    return key, rotation.T @ (key - tool), rotation.T @ key_rotation


def save_checkpoint(path, env, tip_pose, stage, view=None, annotation=None, *, lift_reference=None,
                    rotation_decision=None):
    key_name, slot_name, key, slot_pose = _objects(env)
    translation, orientation = key.get_local_pose()
    arm_name = HOLDING_ARM[stage]
    world, offset, rotation = _grasp(env, tip_pose, arm_name)
    arms = {}
    for name, arm in _arms(env).items():
        arms[name] = {'joint_names': list(arm.joint_names), **{
            field: _array(getattr(arm.data, field)).tolist() for field in
            ('joint_pos', 'joint_vel', 'joint_pos_target', 'joint_vel_target', 'joint_effort_target')
        }}
    state = {
        'version': 1, 'layout': 'insert_key/arx_x5/0', 'stage': stage, 'arms': arms,
        'holding_arm': arm_name,
        'key': {'name': key_name, 'translation': _array(translation).tolist(),
                'orientation': _array(orientation).tolist(),
                'linear_velocity': _array(key.get_linear_velocity()).tolist(),
                'angular_velocity': _array(key.get_angular_velocity()).tolist(),
                'world': world.tolist(), 'grip_offset': offset.tolist(), 'grip_rotation': rotation.tolist()},
        'slot': {'name': slot_name, 'pose': slot_pose.tolist()},
        'view': view, 'annotation': annotation, 'lift_reference': lift_reference,
        'rotation': rotation_decision,
    }
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, indent=2, allow_nan=False))
    temporary.replace(path)


def restore_checkpoint(path, env, tip_pose):
    state = json.loads(path.read_text())
    if (state.get('version'), state.get('layout')) != (1, 'insert_key/arx_x5/0'):
        raise ValueError('Unsupported insertion checkpoint version or layout')
    if state.get('stage') not in HOLDING_ARM:
        raise ValueError('Unsupported checkpoint stage')
    arm_name = HOLDING_ARM[state['stage']]
    if state.get('holding_arm', arm_name) != arm_name:
        raise ValueError('Checkpoint holding arm does not match the stage')
    if state['stage'] == 'left_lifted':
        reference = state.get('lift_reference') or {}
        for field in ('initial_key', 'initial_relative'):
            value = _array(reference.get(field))
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError('Left-lift checkpoint lacks a valid lift reference')
    if state['stage'] == 'pre_descent' and (state.get('annotation') or {}).get('action') != 'keep':
        raise ValueError('Pre-descent checkpoint lacks a verified annotation')
    if state['stage'] == 'rotation_review':
        decision = state.get('rotation') or {}
        yaw = _array(decision.get('yaw_deg'))
        if (decision.get('action') not in ('align', 'flip') or yaw.shape != () or
                not np.isfinite(yaw)):
            raise ValueError('Rotation-review checkpoint lacks the initial rotation decision')
    key_name, slot_name, key, slot_pose = _objects(env)
    saved_key, saved_slot = state['key'], state['slot']
    if (key_name != saved_key['name'] or slot_name != saved_slot['name'] or
            not np.allclose(slot_pose, saved_slot['pose'], atol=1e-4, rtol=0)):
        raise ValueError('Checkpoint assets or slot pose do not match the loaded layout')

    def tensor(values, shape):
        value = torch.as_tensor(values, dtype=torch.float32, device=env.device)
        if value.shape != shape or not torch.isfinite(value).all():
            raise ValueError('Invalid checkpoint tensor')
        return value

    for name, arm in _arms(env).items():
        saved = state['arms'][name]
        if list(arm.joint_names) != saved['joint_names']:
            raise ValueError(f'Checkpoint joint names do not match {name}')
        shape = arm.data.joint_pos.shape
        arm.write_joint_state_to_sim(tensor(saved['joint_pos'], shape), tensor(saved['joint_vel'], shape))
        arm.set_joint_position_target(tensor(saved['joint_pos_target'], shape))
        arm.set_joint_velocity_target(tensor(saved['joint_vel_target'], shape))
        arm.set_joint_effort_target(tensor(saved['joint_effort_target'], shape))
    key.set_local_pose(translation=tensor(saved_key['translation'], (3,)),
                       orientation=tensor(saved_key['orientation'], (4,)))
    key.set_linear_velocity(tensor(saved_key['linear_velocity'], (3,)))
    key.set_angular_velocity(tensor(saved_key['angular_velocity'], (3,)))
    for _ in range(25):
        env.sim_step(render=False)
        world, offset, rotation = _grasp(env, tip_pose, arm_name)
        twist = Rotation.from_matrix(np.asarray(saved_key['grip_rotation']).T @ rotation).magnitude()
        if (np.linalg.norm(world - saved_key['world']) > .003 or
                np.linalg.norm(offset - saved_key['grip_offset']) > .0025 or twist > np.deg2rad(6)):
            raise RuntimeError(f'Restored grasp was not stable ({arm_name}); resume cancelled')
    return state
