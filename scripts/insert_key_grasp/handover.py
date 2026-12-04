"""Lift and stage the handover before switching to calibrated RGB servoing."""
import json

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from env.camera_manager.capture.render_sync import wait_for_latest_cameras


HANDOVER_Z_RAISE_M = 0.05
HANDOVER_APPROACH_STEP_M = 0.01
RIGHT_KEY_CLEARANCE_M = 0.05


def wrist_aim_orientation(receiver_tip, donor_tip, reference_r, camera_in_tool):
    """Aim the mounted camera's optical axis at the donor tool reference.

    The receiver rotates about its tool reference, not the camera centre.
    Account for that lever arm before choosing the smallest reference rotation.
    Camera coordinates use USD/OpenGL's -Z viewing direction.
    """
    direction = np.asarray(donor_tip)-np.asarray(receiver_tip)
    distance = np.linalg.norm(direction)
    if distance < .09:
        raise RuntimeError('Insufficient tool clearance for wrist aiming')
    offset = camera_in_tool[:3, 3]
    optical_axis = -camera_in_tool[:3, 2]
    along_axis = float(offset @ optical_axis)
    discriminant = along_axis**2 + distance**2 - float(offset @ offset)
    if discriminant <= 0:
        raise RuntimeError('Donor tool is too close for wrist camera aiming')
    depth = -along_axis + np.sqrt(discriminant)
    if depth <= .01:
        raise RuntimeError('Donor tool is behind the aimed wrist camera')
    reference_direction = reference_r @ (offset + depth*optical_axis)
    correction, _ = Rotation.align_vectors(
        (direction/distance)[None], (reference_direction/distance)[None])
    return correction.as_matrix() @ reference_r


def _key_pose(layout):
    position, quaternion = layout.get_instance_pose(0, label='key', relative=False)

    def array(value):
        if hasattr(value, 'detach'):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=float).reshape(-1)

    quaternion = array(quaternion)
    return array(position), Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()


def _handover_observer(env, out, tip_pose, reference, frame_index, records):
    rm = env.robot_manager
    left = rm.get_robot_by_arm_name('left_arm')
    right = rm.get_robot_by_arm_name('right_arm')
    layout = env.scene_manager.layout_manager

    def holding_check():
        initial_key = np.asarray(reference['initial_key'])
        initial_relative = np.asarray(reference['initial_relative'])
        point, rotation = tip_pose(left)
        key, _ = _key_pose(layout)
        drift = float(np.linalg.norm(rotation.T @ (key-point)-initial_relative))
        rise = float(key[2]-initial_key[2])
        return {'key_world': key.tolist(), 'key_rise_m': rise,
                'key_to_left_tool_drift_m': drift,
                'holding': rise >= .06 and drift <= .015}

    def capture(label):
        nonlocal frame_index
        recorder=getattr(env,'execution_recorder',None)
        if recorder is not None: recorder.capture(label)
        folder = out/f'{frame_index:03d}_{label}'
        frame_index += 1
        folder.mkdir()
        wait_for_latest_cameras(env, min_passes=5, max_passes=32)
        images = env.capture_manager.step(env_ids=[0])
        cm = env.camera_manager
        for i, name in enumerate(cm.camera_names[0]):
            Image.fromarray(images[i]['rgb'][0]['data'][:, :, :3]).save(folder/f'{name}.png')
        record = {'phase': label, **(holding_check() if reference is not None else {}),
                  'left_tip': tip_pose(left)[0].tolist(),
                  'right_tip': tip_pose(right)[0].tolist()}
        (folder/'observation.json').write_text(json.dumps(record, indent=2))
        records.append(record)
        (out/'handover_observations.json').write_text(json.dumps(records, indent=2))
        print('HANDOVER', label, record, flush=True)
        return folder, images, record

    return holding_check, capture


def lift_key(env, out, tip_pose, move_tip, frame_index):
    left = env.robot_manager.get_robot_by_arm_name('left_arm')
    initial_key, _ = _key_pose(env.scene_manager.layout_manager)
    initial_tip, initial_orientation = tip_pose(left)
    reference = {'initial_key': initial_key.tolist(),
                 'initial_relative': (initial_orientation.T @ (initial_key - initial_tip)).tolist()}
    _, capture = _handover_observer(env, out, tip_pose, reference, frame_index, [])
    target = initial_tip.copy()
    target[2] += .15
    move_tip(target, initial_orientation)
    for _ in range(150):
        env.sim_step(render=False)
    _, _, lifted = capture('lifted')
    (out/'lift_check.json').write_text(json.dumps(lifted, indent=2))
    if not lifted['holding']:
        raise RuntimeError('Lift failed: key did not follow the left gripper; handover cancelled')
    return reference, lifted


def prepare_handover(env, out, tip_pose, move_tip, frame_index, track_masks=None, *,
                     left_hover, lifted=None, prompts_path=None):
    rm = env.robot_manager
    left = rm.get_robot_by_arm_name('left_arm')
    right = rm.get_robot_by_arm_name('right_arm')
    right_arm = rm.robot_key[rm.robot_list.index(right)]
    _, capture = _handover_observer(
        env, out, tip_pose, None, frame_index, [] if lifted is None else [lifted])

    def rotate_and_observe(target, orientation, label):
        try:
            move_tip(target, orientation)
        except RuntimeError:
            # Preserve the motion error even if rendering the failure also fails.
            try:
                capture(label + '_failed')
            except Exception as capture_error:
                print('FAILURE_CAPTURE_ERROR', str(capture_error), flush=True)
            raise
        capture(label)

    # Keep the raised tool inside the workspace before translating and tilting.
    right_wait_q = rm.get_joint(right)[0].copy()
    after_lift = tip_pose(left)
    lifted_tip = after_lift[0].copy()
    lifted_tip[1] = -.20  # World Y: retract toward the bases at Y=-0.45 m.
    lifted_tip[2] += HANDOVER_Z_RAISE_M
    move_tip(lifted_tip, tip_pose(left)[1])
    capture('left_retracted')

    # Then translate right and apply the requested yaw/tilt, with right waiting.
    before_translate = tip_pose(left)
    lifted_tip[0] = -.015
    move_tip(lifted_tip, tip_pose(left)[1])
    capture('left_moved_right')
    before_turn = tip_pose(left)
    donor_r = Rotation.from_euler('z', 90, degrees=True).as_matrix() @ before_turn[1]
    rotate_and_observe(lifted_tip, donor_r, 'left_rotated_ccw90')

    rotation_check = {'source': 'donor tool pose', 'yaw_degrees': 90,
                      'tilt_world_x_degrees': 0, 'separate_rotation_moves': True,
                      'yaw_axis': 'world +Z; counterclockwise viewed from above',
                      'right_arm_wait_joint_drift_rad': float(np.max(abs(rm.get_joint(right)[0]-right_wait_q)))}
    (out/'left_rotation_check.json').write_text(json.dumps(rotation_check, indent=2))
    import torch
    right_arm.set_joint_position_target(
        torch.full_like(right_arm.data.joint_pos[:, right.gripper_joint_indices], .044),
        joint_ids=right.gripper_joint_indices)
    # Columns are the gripper's local X/Y/Z axes in world coordinates.
    # Local +X points from wrist to fingertips: world -X faces left.
    receiver_r = np.column_stack([[-1., 0., 0.], [0., 1., 0.], [0., 0., -1.]])
    from pxr import UsdGeom
    cm = env.camera_manager
    idx = cm.camera_names[0].index('cam_right_wrist')
    cache = UsdGeom.XformCache()
    camera_prim = env.stage.GetPrimAtPath(cm.cameras[0][idx].prim_path)
    link_prim = env.stage.GetPrimAtPath('/World/envs/env_0/robot1/link6')
    usd_camera = np.asarray(cache.GetLocalToWorldTransform(camera_prim)).T
    usd_link = np.asarray(cache.GetLocalToWorldTransform(link_prim)).T
    camera_in_link = np.linalg.inv(usd_link) @ usd_camera
    camera_in_tool = camera_in_link.copy()
    camera_in_tool[0, 3] -= right.gripper_bias
    aim_records = []

    def aim_and_move(target, label, continuous_aim=False):
        donor_tip = tip_pose(left)[0]
        orientation = wrist_aim_orientation(target, donor_tip, receiver_r, camera_in_tool)
        aim_record = {'phase': label, 'donor_tip_world': donor_tip.tolist(),
                      'right_target_world': target.tolist(),
                      'target_orientation': orientation.tolist()}
        aim_records.append(aim_record)
        aim_path = out/'right_wrist_aim_check.json'
        aim_path.write_text(json.dumps(aim_records, indent=2))
        motion_options = {}
        if continuous_aim:
            motion_options = {
                'orientation_at': lambda point: wrist_aim_orientation(
                    point, donor_tip, receiver_r, camera_in_tool),
                'maximum_path_step': HANDOVER_APPROACH_STEP_M}
        try:
            move_tip(target, orientation, right, strict=True, **motion_options)
        except RuntimeError as error:
            aim_record.update(status='failed', error=str(error))
            aim_path.write_text(json.dumps(aim_records, indent=2))
            capture(label + '_failed')
            raise
        actual_tip, actual_r = tip_pose(right)
        camera_origin = actual_tip + actual_r @ camera_in_tool[:3, 3]
        camera_direction = actual_r @ -camera_in_tool[:3, 2]
        target_direction = tip_pose(left)[0]-camera_origin
        angle = np.arccos(np.clip(camera_direction @ target_direction /
                                 np.linalg.norm(target_direction), -1., 1.))
        aim_record.update(status='reached', actual_tip_world=actual_tip.tolist(),
                          optical_axis_error_degrees=float(np.degrees(angle)))
        aim_path.write_text(json.dumps(aim_records, indent=2))
        capture(label)

    donor_tip = tip_pose(left)[0]
    receiver_target = donor_tip + np.array([.147, -.009, -.020])
    if np.linalg.norm(receiver_target-donor_tip) < .09:
        raise RuntimeError('Insufficient tool clearance at handover target')
    # Avoid the near-180-degree direct orientation interpolation from the
    # initial pose: its shortest rotation branch can give an unreachable path.
    staging = np.array([.22, -.20, 1.00 + HANDOVER_Z_RAISE_M])
    receiver_down_r = np.column_stack([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
    try:
        move_tip(staging, receiver_down_r, right, strict=True)
    except RuntimeError:
        capture('right_staging_down_failed')
        raise
    capture('right_staging_down')
    approach_start = tip_pose(right)[0].copy()
    aim_and_move(approach_start, 'right_wrist_aimed')
    aim_and_move(receiver_target, 'right_approached', continuous_aim=True)
    folder, _, _ = capture('handover_ready')
    if track_masks is not None:
        from scripts.insert_key_grasp.transfer import transfer_key

        result = transfer_key(env, out, tip_pose, move_tip, capture, track_masks, folder,
                              prompts_path=prompts_path)
        # The donor fingers are still open around the shaft. Pull the held key
        # toward the receiver side before the donor retracts through the
        # handover volume; otherwise the return rotation drags against the key.
        clearance_tip, clearance_orientation = tip_pose(right)
        try:
            move_tip(clearance_tip + np.array([RIGHT_KEY_CLEARANCE_M, 0., 0.]),
                     clearance_orientation, right, minimum_tool_clearance=.05,
                     strict=True, settle_steps=80)
        except RuntimeError:
            capture('right_key_clearance_failed')
            raise
        capture('right_key_cleared')
        result.update(right_key_clearance_m=RIGHT_KEY_CLEARANCE_M,
                      right_clearance_tip=tip_pose(right)[0].tolist())
        for label, (target, orientation) in (
            ('left_unturned', before_turn),
            ('left_back_from_handover', before_translate),
            ('left_back_above_grasp', after_lift),
            ('left_returned_to_hover', left_hover),
        ):
            try:
                move_tip(target, orientation, left, strict=True, settle_steps=80)
            except RuntimeError:
                capture(label + '_failed')
                raise
            folder, _, _ = capture(label)
        result.update(left_returned_to_hover=True, final_tip=tip_pose(left)[0].tolist(),
                      right_final_tip=tip_pose(right)[0].tolist(),
                      frames=int(folder.name.split('_')[0])+1)
        (out/'transfer_result.json').write_text(json.dumps(result, indent=2))
        return result
    return {'status': 'lifted_and_handover_ready', 'lift_test_performed': True,
            'lift_verified': True,
            'final_tip': tip_pose(left)[0].tolist(), 'right_final_tip': tip_pose(right)[0].tolist(),
            'frames': int(folder.name.split('_')[0]) + 1,
            'note': 'Left holds the key; right remains open at pregrasp. Transfer not executed.'}
