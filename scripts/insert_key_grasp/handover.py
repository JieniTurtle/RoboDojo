"""Lift and stage a physical two-arm handover, without releasing the left hand.

The user-authorized post-grasp stage uses the key's true pose. The key asset's
origin is the round bow centre and local +Z points from the shaft toward it.
The right arm waits until left translation and a +90 degree world-Z yaw finish.
"""
import json

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from env.camera_manager.capture.render_sync import wait_for_latest_cameras


HANDOVER_Z_RAISE_M = 0.05
HANDOVER_APPROACH_STEP_M = 0.01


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


def prepare_handover(env, out, tip_pose, move_tip, receiver_local, frame_index, track_masks=None):
    rm = env.robot_manager
    left = rm.get_robot_by_arm_name('left_arm')
    right = rm.get_robot_by_arm_name('right_arm')
    right_arm = rm.robot_key[rm.robot_list.index(right)]
    layout = env.scene_manager.layout_manager
    key_name = layout.get_instance_name(0, 'key')
    records = []

    def key_pose():
        position, quaternion = layout.get_instance_pose(0, label='key', relative=False)
        def array(value):
            if hasattr(value, 'detach'):
                value=value.detach().cpu().numpy()
            return np.asarray(value,dtype=float).reshape(-1)
        quaternion=array(quaternion)
        return array(position), Rotation.from_quat(quaternion[[1,2,3,0]]).as_matrix()

    def key_position():
        return key_pose()[0]

    initial_key = key_position()
    initial_tip, initial_r = tip_pose(left)
    initial_relative = initial_r.T @ (initial_key - initial_tip)

    def holding_check():
        point, rotation = tip_pose(left)
        key = key_position()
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
        record = {'phase': label, **holding_check(),
                  'left_tip': tip_pose(left)[0].tolist(),
                  'right_tip': tip_pose(right)[0].tolist()}
        (folder/'observation.json').write_text(json.dumps(record, indent=2))
        records.append(record)
        (out/'handover_observations.json').write_text(json.dumps(records, indent=2))
        print('HANDOVER', label, record, flush=True)
        return folder, images, record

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
        _, _, record = capture(label)
        if not record['holding']:
            raise RuntimeError(f'Key slipped during {label}; receiver approach cancelled')
        return record

    # Lift under joint drives and contact forces, with no object attachment.
    target = initial_tip.copy()
    target[2] += .15
    move_tip(target, initial_r)
    for _ in range(150):
        env.sim_step(render=False)
    _, _, lifted = capture('lifted')
    (out/'lift_check.json').write_text(json.dumps(lifted, indent=2))
    if not lifted['holding']:
        raise RuntimeError('Lift failed: key did not follow the left gripper; handover cancelled')

    # Keep the raised tool inside the workspace before translating and tilting.
    right_wait_q = rm.get_joint(right)[0].copy()
    lifted_tip = tip_pose(left)[0]
    lifted_tip[1] = -.20  # World Y: retract toward the bases at Y=-0.45 m.
    lifted_tip[2] += HANDOVER_Z_RAISE_M
    move_tip(lifted_tip, tip_pose(left)[1])
    _, _, retracted = capture('left_retracted')
    if not retracted['holding']:
        raise RuntimeError('Key slipped during left retraction')

    # Then translate right and apply the requested yaw/tilt, with right waiting.
    lifted_tip[0] = -.015
    move_tip(lifted_tip, tip_pose(left)[1])
    _, _, translated = capture('left_moved_right')
    if not translated['holding']:
        raise RuntimeError('Key slipped during left translation')
    before_rotation = tip_pose(left)[1]
    donor_r = Rotation.from_euler('z', 90, degrees=True).as_matrix() @ before_rotation
    rotate_and_observe(lifted_tip, donor_r, 'left_rotated_ccw90')

    bow, key_r = key_pose()
    bow_direction = key_r[:, 2]
    facing_right = bool(bow_direction[0] > .85 and bow[0]-tip_pose(left)[0][0] > .015)
    rotation_check = {'source': 'key ground-truth pose', 'yaw_degrees': 90,
                      'tilt_world_x_degrees': 0, 'separate_rotation_moves': True,
                      'yaw_axis': 'world +Z; counterclockwise viewed from above',
                      'bow_world': bow.tolist(), 'shaft_to_bow_direction': bow_direction.tolist(),
                      'bow_facing_right': facing_right,
                      'right_arm_wait_joint_drift_rad': float(np.max(abs(rm.get_joint(right)[0]-right_wait_q)))}
    (out/'left_rotation_check.json').write_text(json.dumps(rotation_check, indent=2))
    if not facing_right:
        raise RuntimeError('The key bow is not facing right after the 90 degree turn')

    # Only now move the receiver. Use the true bow centre, keeping wrist bodies apart.
    import torch
    right_arm.set_joint_position_target(
        torch.full_like(right_arm.data.joint_pos[:, right.gripper_joint_indices], .044),
        joint_ids=right.gripper_joint_indices)
    receiver_world = bow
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
        _, _, record = capture(label)
        if not record['holding']:
            raise RuntimeError(f'Key slipped during {label}; receiver approach cancelled')

    receiver_offset = np.array([.11, 0., 0.])
    receiver_target = receiver_world + receiver_offset
    donor_tip = tip_pose(left)[0]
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
    folder, images, final = capture('handover_ready')
    receiver_world = key_position()

    # Validate actual visible key pixels, including occlusion, in the right RGB view.
    segmentation = images[idx]['instance_id_segmentation_fast'][0]
    labels = segmentation['info'].get('idToLabels', {})
    ids = [int(ident) for ident, path in labels.items()
           if key_name in str(path).split('/')]
    data = np.asarray(segmentation['data']).squeeze()
    np.save(folder/'right_instance_ids.npy', data)
    mask = np.isin(data, ids)
    Image.fromarray(mask.astype('uint8')*255).save(folder/'right_key_visibility_mask.png')
    (folder/'instance_labels.json').write_text(json.dumps(labels, indent=2))
    yy, xx = np.nonzero(mask)
    bbox = [int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())] if len(xx) else None

    # Project the intended receive point using the live physics wrist pose.
    pose = rm.get_real_endpose(right, is_relative=False)[0]
    live_link = np.eye(4)
    live_link[:3, :3] = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
    live_link[:3, 3] = pose[:3]
    camera_world = live_link @ camera_in_link
    camera_point = (np.linalg.inv(camera_world) @ np.r_[receiver_world, 1.])[:3] * [1., -1., -1.]
    projected = np.asarray(cm.get_camera_intrinsics(idx, 0)) @ camera_point
    pixel = projected[:2]/projected[2]
    h, w = mask.shape
    in_frame = bool(camera_point[2] > 0 and 24 < pixel[0] < w-24 and 24 < pixel[1] < h-24)
    near_receive = False
    if in_frame:
        px, py = np.rint(pixel).astype(int)
        near_receive = bool(mask[py-12:py+13, px-12:px+13].any())
    visible = bool(mask.sum() >= 80 and in_frame and near_receive)
    overlay = Image.open(folder/'cam_right_wrist.png').convert('RGB')
    draw = ImageDraw.Draw(overlay)
    if bbox:
        draw.rectangle(bbox, outline='yellow', width=2)
    if in_frame:
        x, y = pixel
        draw.ellipse((x-5, y-5, x+5, y+5), outline='red', width=2)
    overlay.save(folder/'right_handover_annotation.png')
    validation = {'source': 'ground-truth bow target; renderer instance mask and live camera visibility validation',
                  'key_instance': key_name, 'visible_key_pixels': int(mask.sum()),
                  'right_key_bbox': bbox, 'receiver_point_world': receiver_world.tolist(),
                  'receiver_point_right_pixel': pixel.tolist(), 'receiver_point_in_frame': in_frame,
                  'key_pixels_near_receiver_point': near_receive, 'visible': visible,
                  'right_pregrasp_offset_world_m': receiver_offset.tolist(),
                  'right_gripper_joints': right_arm.data.joint_pos[:, right.gripper_joint_indices].cpu().tolist(),
                  **final}
    (out/'handover_check.json').write_text(json.dumps(validation, indent=2))
    if not final['holding']:
        raise RuntimeError('Handover validation failed: left gripper no longer holds the key')
    if not visible:
        raise RuntimeError('Handover validation failed: right-camera key visibility insufficient '
                           f'(pixels={int(mask.sum())}, in_frame={in_frame}, '
                           f'near_receive={near_receive}); see handover_check.json')
    if track_masks is not None:
        from scripts.insert_key_grasp.transfer import transfer_key
        return transfer_key(env, out, tip_pose, move_tip, capture, key_pose,
                            holding_check, track_masks, folder)
    return {'status': 'lifted_and_handover_ready', 'lift_test_performed': True,
            'lift_verified': True, 'right_camera_key_visible': True,
            'final_tip': tip_pose(left)[0].tolist(), 'right_final_tip': tip_pose(right)[0].tolist(),
            'frames': frame_index, 'note': 'Left holds the key; right remains open at pregrasp. Transfer not executed.'}
