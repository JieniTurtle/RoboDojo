"""Two-view SAM2 servo for the fixed-layout, physical right-hand transfer.

RGB prompts identify the same point in two views. A 3D anchor in the donor tool
frame keeps that point fixed on the bow as the receiver camera moves.
"""
import json
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation


CAMERAS = ('cam_head', 'cam_right_wrist')
# Gap from the physical fingertip midpoint to the key before the local-X roll.
PRE_ROLL_KEY_CLEARANCE_M = .035
PRE_ROLL_TRANSLATION_STEP_M = .008
WRIST_CENTER_TOLERANCE_PX = 8.
WRIST_CENTER_GAIN = .65
ROLL_LIMIT_MARGIN_RAD = .05


def wrist_centered_translation(position, orientation, key, view):
    """Correct the measured wrist pixel error before advancing toward the key.

    For a camera attached to the translating wrist, pixel-error derivative is
    -J. The third constraint controls tool-axis progress independently of the
    two image coordinates. No tool-axis advance is allowed outside the gate.
    """
    K,T = np.asarray(view['camera_K']),np.asarray(view['camera_to_world'])
    center = np.asarray(view['midpoint'],float)
    error = np.asarray(view['grasp'],float)-center
    centered = np.linalg.norm(error)<=WRIST_CENTER_TOLERANCE_PX
    forward = orientation[:,0]
    cap = position+orientation @ np.array([.0125700023,0.,-.0001401])
    gap = float((key-cap)@forward)
    distance_error = gap-PRE_ROLL_KEY_CLEARANCE_M
    reached = bool(centered and abs(distance_error)<=.002)
    advance = float(np.clip(distance_error,-PRE_ROLL_TRANSLATION_STEP_M,
                           PRE_ROLL_TRANSLATION_STEP_M)) if centered else 0.
    J = projection_jacobian(key,K,T)
    constraints = np.vstack([J,forward])
    if np.linalg.cond(constraints)>1e5:
        raise RuntimeError('Wrist centering and approach constraints are ill-conditioned')
    delta = np.linalg.solve(constraints,np.r_[WRIST_CENTER_GAIN*error,advance])
    if reached:
        delta[:] = 0.
    delta *= min(1.,PRE_ROLL_TRANSLATION_STEP_M/max(np.linalg.norm(delta),1e-9))
    return delta,{'wrist_target_xy':center.tolist(),'key_pixel':view['grasp'],
        'wrist_center_error_xy':error.tolist(),'wrist_center_error_px':float(np.linalg.norm(error)),
        'centered':bool(centered),'reached':reached,'axial_key_gap_m':gap,
        'approach_enabled':bool(centered and not reached),
        'advance_m':float(delta@forward),'delta_world_m':delta.tolist()}


def project(point, K, T):
    camera = T[:3, :3].T @ (np.asarray(point)-T[:3, 3]) * [1., -1., -1.]
    if camera[2] <= .01:
        raise RuntimeError('Transfer target behind camera or too close to it')
    pixel = K @ camera
    return pixel[:2]/pixel[2]


def require_mask_support(point, mask, radius=5.):
    rows, columns = np.nonzero(mask)
    height, width = mask.shape
    if len(rows) < 25:
        raise RuntimeError('SAM2 key mask lost')
    if (not np.all(np.isfinite(point)) or not (0 <= point[0] < width and 0 <= point[1] < height)
            or np.min(np.linalg.norm(np.column_stack([columns, rows])-point, axis=1)) > radius):
        raise RuntimeError('Bow anchor is outside the visible key region')


class BowAnchor:
    def __init__(self, observations, donor_tip, donor_rotation):
        world = triangulate(observations)
        for view in observations.values():
            predicted = project(world, np.asarray(view['camera_K']), np.asarray(view['camera_to_world']))
            if np.linalg.norm(predicted - view['grasp']) > 8.:
                raise RuntimeError('Initial bow annotations have inconsistent reprojections')
        self.local = donor_rotation.T @ (world - donor_tip)

    def world(self, donor_tip, donor_rotation):
        return donor_tip + donor_rotation @ self.local


def projected_grasp_center(cap_centers, intrinsics, camera_to_link):
    """Project the physical midpoint in the wrist link frame."""
    return project(np.mean(cap_centers,axis=0),intrinsics,camera_to_link)


def select_roll_angles(joint_angle, lower_limit, upper_limit):
    """Choose a quarter turn that fits the X5 tool-axis wrist joint."""
    required = np.pi/2 + ROLL_LIMIT_MARGIN_RAD
    if upper_limit-joint_angle >= required:
        return range(10,91,10)
    if joint_angle-lower_limit >= required:
        return range(-10,-91,-10)
    raise RuntimeError(f'Neither 90-degree roll fits joint6 at {joint_angle:.3f} rad '
                       f'within [{lower_limit:.3f}, {upper_limit:.3f}] rad')


def projection_jacobian(point, K, T):
    rotation = np.diag([1., -1., -1.]) @ T[:3, :3].T
    x, y, z = rotation @ (point-T[:3, 3])
    if z <= .01:
        raise RuntimeError('Invalid camera depth for visual servo')
    return np.array([[K[0,0]/z, 0., -K[0,0]*x/z**2],
                     [0., K[1,1]/z, -K[1,1]*y/z**2]]) @ rotation


def triangulate(observations):
    matrix, rhs, rays = np.zeros((3,3)), np.zeros(3), []
    for obs in observations.values():
        K, T = np.array(obs['camera_K']), np.array(obs['camera_to_world'])
        ray = T[:3,:3] @ (np.linalg.solve(K, np.r_[obs['grasp'],1.])*[1.,-1.,-1.])
        ray /= np.linalg.norm(ray)
        plane = np.eye(3)-np.outer(ray,ray)
        matrix += plane
        rhs += plane @ T[:3,3]
        rays.append((T[:3,3],ray))
    if np.linalg.cond(matrix) > 1000:
        raise RuntimeError('Camera rays too parallel to triangulate the key')
    point = np.linalg.solve(matrix,rhs)
    for origin, ray in rays:
        if (point-origin)@ray <= 0 or np.linalg.norm(np.cross(point-origin,ray)) > .008:
            raise RuntimeError('SAM2 key targets disagree between cameras')
    return point


def leftmost_mask_pixel(mask):
    """Return the middle foreground pixel in the leftmost occupied column."""
    columns = np.flatnonzero(mask.any(axis=0))
    if not len(columns):
        raise RuntimeError('SAM2 finger mask is empty')
    left = columns[0]
    rows = np.flatnonzero(mask[:,left])
    return np.array([left,rows[len(rows)//2]],dtype=float)


class KeyPoint:
    """Track nearby RGB features for the fixed head-camera hold test."""
    def __init__(self, point):
        self.point = np.asarray(point,float)
        self.gray = self.mask = None

    def update(self, rgb, mask):
        gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        y,x = np.nonzero(mask)
        if len(x) < 25:
            raise RuntimeError('SAM2 key mask lost')
        method = 'model_selected_point'
        if self.gray is not None:
            rows, columns = np.ogrid[:gray.shape[0], :gray.shape[1]]
            local = (columns-self.point[0])**2 + (rows-self.point[1])**2 <= 14**2
            previous = cv2.goodFeaturesToTrack(self.gray,40,.01,2,
                mask=((cv2.dilate(self.mask.astype('uint8'),np.ones((5,5),np.uint8)) > 0) & local).astype('uint8')*255)
            valid = None
            if previous is not None and len(previous) >= 3:
                following,status,_ = cv2.calcOpticalFlowPyrLK(self.gray,gray,previous,None,
                    winSize=(21,21),maxLevel=3)
                if following is not None and status is not None:
                    backwards,back_status,_ = cv2.calcOpticalFlowPyrLK(gray,self.gray,following,None,
                        winSize=(21,21),maxLevel=3)
                    if backwards is not None and back_status is not None:
                        valid = ((status.ravel()>0)&(back_status.ravel()>0)
                                 &(np.linalg.norm(backwards-previous,axis=2).ravel()<1.5))
            if valid is not None and valid.sum() >= 3:
                a,b = previous[valid,0],following[valid,0]
                affine, inliers = cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=2.)
                if affine is not None and inliers is not None and inliers.sum() >= 3:
                    self.point = affine @ np.r_[self.point,1.]
                    method = 'rgb_flow_affine_with_sam2_support'
                else:
                    self.point += np.median(b-a,axis=0)
                    method = 'rgb_flow_translation_with_sam2_support'
            else:
                raise RuntimeError('Local bow features lost; refusing a whole-key centroid fallback')
        require_mask_support(self.point, mask)
        self.gray,self.mask = gray,mask.copy()
        return self.point.copy(),method


def transfer_key(env, out, tip_pose, move_tip, capture, track_masks, initial_folder, *, prompts_path=None):
    from pxr import UsdGeom

    rm,cm = env.robot_manager,env.camera_manager
    left,right = (rm.get_robot_by_arm_name(name) for name in ('left_arm','right_arm'))
    left_arm,right_arm = (rm.robot_key[rm.robot_list.index(robot)] for robot in (left,right))
    prompt = json.loads((prompts_path or Path(__file__).with_name('transfer_prompts.json')).read_text())
    (out/'transfer_prompts.json').write_text(json.dumps(prompt,indent=2))
    prompt_paths = {}
    for name in CAMERAS:
        prompt_paths[name] = out/f'transfer_{name}_prompts.json'
        stream_prompt = prompt[name]
        if name == 'cam_right_wrist':
            stream_prompt = {**stream_prompt,'objects':[
                obj for obj in stream_prompt['objects'] if obj['id']==1]}
        prompt_paths[name].write_text(json.dumps(stream_prompt,indent=2))
    # Static camera mounting transform composed with the live physics link.
    cache = UsdGeom.XformCache()
    calibration = {}
    for name in CAMERAS:
        index = cm.camera_names[0].index(name)
        camera = env.stage.GetPrimAtPath(cm.cameras[0][index].prim_path)
        world = np.asarray(cache.GetLocalToWorldTransform(camera)).T
        if name == 'cam_right_wrist':
            link = env.stage.GetPrimAtPath('/World/envs/env_0/robot1/link6')
            world = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(link)).T) @ world
        calibration[name] = (np.asarray(cm.get_camera_intrinsics(index,0)),world)
    # Physical cap centres/edges from the actual finger meshes (local link6).
    xml = ET.parse('Assets/Robots/x5/X5A.urdf').getroot()
    caps = []
    for number in (7,8):
        data = Path(f'Assets/Robots/x5/meshes/link{number}.STL').read_bytes()
        vertices = np.array([struct.unpack_from('<3f',data,84+i*50+12+j*12)
            for i in range(struct.unpack_from('<I',data,80)[0]) for j in range(3)])
        cap = vertices[vertices[:,0] >= vertices[:,0].max()-.0002]
        lo,hi = cap.min(0),cap.max(0)
        center = (lo+hi)/2
        a,b = center.copy(),center.copy()
        a[2],b[2] = lo[2],hi[2]
        joint = xml.find(f"joint[@name='joint{number}']")
        origin = np.fromstring(joint.find('origin').get('xyz'),sep=' ')
        axis = np.fromstring(joint.find('axis').get('xyz'),sep=' ')
        caps.append((np.array([center,a,b])+origin,axis))
    observations = []
    estimated_key = anchor = None

    def camera_pose(name):
        K,T = calibration[name]
        if name == 'cam_right_wrist':
            tip,R = tip_pose(right)
            link = np.eye(4)
            link[:3,:3],link[:3,3] = R,tip-R[:,0]*right.gripper_bias
            T = link @ T
        return K,T

    def observe(label, folder=None):
        nonlocal estimated_key, anchor
        if folder is None:
            folder,_,_ = capture(label)
        tip,_ = tip_pose(right)
        donor_tip, donor_rotation = tip_pose(left)
        if anchor is not None:
            estimated_key = anchor.world(donor_tip, donor_rotation)
        q = right_arm.data.joint_pos[0,right.gripper_joint_indices].cpu().numpy()
        cap_local = [local+axis*joint for (local,axis),joint in zip(caps,q)]
        views = {}
        for name in CAMERAS:
            output = folder/name
            track_masks(folder/f'{name}.png',prompt_paths[name],output,'transfer_'+name)
            rgb = np.asarray(Image.open(folder/f'{name}.png').convert('RGB'))
            K,T = camera_pose(name)
            is_wrist = name == 'cam_right_wrist'
            mask_ids = (1,) if is_wrist else (1,2,3)
            masks = {i:np.array(Image.open(output/f'mask_{i}.png'))>0 for i in mask_ids}
            if is_wrist:
                camera_to_link = calibration[name][1]
                projected = [np.array([project(p,K,camera_to_link) for p in cap])
                             for cap in cap_local]
                tips = [cap[0] for cap in projected]
                midpoint = projected_grasp_center([cap[0] for cap in cap_local],K,camera_to_link)
                tip_source = 'wrist_mount_and_finger_geometry'
            else:
                projected = []
                tips = []
                for ident in (2,3):
                    try:
                        tips.append(leftmost_mask_pixel(masks[ident]))
                    except RuntimeError as error:
                        raise RuntimeError(f'{name}: finger {ident}: {error}') from error
                midpoint = np.mean(tips,axis=0)
                tip_source = 'sam2_leftmost_mask_pixel'
            if anchor is None:
                if list(rgb.shape[1::-1]) != prompt[name]['image_size']:
                    raise RuntimeError(f'{name}: transfer annotation resolution does not match camera')
                grasp = np.asarray(prompt[name]['grasp_point_xy'], dtype=float)
                method = 'annotated_bow_seed'
            else:
                grasp = project(estimated_key, K, T)
                method = 'donor_frame_bow_reprojection'
            require_mask_support(grasp, masks[1])
            line = tips[1]-tips[0]
            if np.linalg.norm(line)<3:
                raise RuntimeError('Fingertip line is too short to observe')
            error = grasp-midpoint
            image_center = np.array([rgb.shape[1]/2.,rgb.shape[0]/2.])
            fraction = (grasp-tips[0])@line/(line@line)
            line_distance = abs(line[0]*error[1]-line[1]*error[0])/np.linalg.norm(line)
            view = {'grasp':grasp.tolist(),'tip_points':[p.tolist() for p in tips],
                'midpoint':midpoint.tolist(),'error':error.tolist(),
                'midpoint_error_px':float(np.linalg.norm(error)),
                'image_center_xy':image_center.tolist(),
                'image_center_error_px':float(np.linalg.norm(grasp-image_center)),
                'line_distance_px':float(line_distance),'segment_fraction':float(fraction),
                'key_point_method':method,'camera_K':K.tolist(),'camera_to_world':T.tolist(),
                'predicted_caps':[p.tolist() for p in projected],
                'tip_source':tip_source,
                'areas':{str(i):int(m.sum()) for i,m in masks.items()}}
            image = Image.open(output/'masks_overlay.png').convert('RGB')
            draw = ImageDraw.Draw(image)
            draw.line([tuple(tips[0]),tuple(tips[1])],fill='cyan',width=2)
            if is_wrist:
                cx,cy = midpoint
                draw.line([(cx-8,cy),(cx+8,cy)],fill='white',width=1)
                draw.line([(cx,cy-8),(cx,cy+8)],fill='white',width=1)
                draw.ellipse((cx-WRIST_CENTER_TOLERANCE_PX,cy-WRIST_CENTER_TOLERANCE_PX,
                              cx+WRIST_CENTER_TOLERANCE_PX,cy+WRIST_CENTER_TOLERANCE_PX),outline='white')
                draw.text((8,24),f"wrist grasp-center error {np.linalg.norm(error):.1f}px",fill='white')
            for point,color in [(grasp,'red'),(midpoint,'magenta')]+[(p,'lime') for p in tips]:
                x,y = point
                draw.ellipse((x-3,y-3,x+3,y+3),outline=color,width=2)
            draw.text((8,8),f"{label} | center {np.linalg.norm(error):.1f}px",fill='white')
            image.save(output/'overlay.png')
            (output/'geometry.json').write_text(json.dumps(view,indent=2))
            views[name] = view
        if anchor is None:
            anchor = BowAnchor(views, donor_tip, donor_rotation)
            estimated_key = anchor.world(donor_tip, donor_rotation)
            if not (.015 < estimated_key[0]-donor_tip[0] < .075):
                raise RuntimeError('Visual bow seed is not on the receiver side of the donor')
        record = {'phase':label,'folder':str(folder),'views':views,
                  'key_from_rgb_world':estimated_key.tolist(),'bow_in_donor_tool':anchor.local.tolist(),
                  'right_tip_world':tip.tolist()}
        observations.append(record)
        (out/'transfer_observations.json').write_text(json.dumps(observations,indent=2))
        print('TRANSFER',label,{name:round(v['midpoint_error_px'],2) for name,v in views.items()},flush=True)
        return views

    def move(target,orientation,label):
        try:
            move_tip(target,orientation,right,minimum_tool_clearance=.025)
        except Exception:
            capture(label+'_failed')
            raise

    views = observe('transfer_initialized',initial_folder)
    translation_start,initial_r = tip_pose(right)
    # First align the key to the projected wrist grasp center; then approach while compensating
    # its measured pixel drift, holding the original finger orientation.
    translated = False
    translation_steps = []
    for iteration in range(60):
        position,_ = tip_pose(right)
        delta,step = wrist_centered_translation(position,initial_r,estimated_key,
                                               views['cam_right_wrist'])
        step.update(iteration=iteration,position_world=position.tolist())
        translation_steps.append(step)
        (out/'right_translation_steps.json').write_text(json.dumps(translation_steps,indent=2))
        if step['reached']:
            translated = True
            break
        if np.linalg.norm(position+delta-translation_start)>.13:
            raise RuntimeError('Pre-roll visual translation target exceeds 13 cm')
        if np.linalg.norm(delta)<.0001:
            raise RuntimeError('Wrist-centered translation stalled before reaching its gates')
        move(position+delta,initial_r,f'right_translate_before_roll_{iteration:02d}')
        views = observe(f'right_translate_before_roll_{iteration:02d}')
    translation_check = {
        'sequence':'translate, then local-X roll, then dual-camera fine alignment',
        'reached':translated,'key_clearance_m':PRE_ROLL_KEY_CLEARANCE_M,
        'max_step_m':PRE_ROLL_TRANSLATION_STEP_M,
        'wrist_center_tolerance_px':WRIST_CENTER_TOLERANCE_PX,
        'wrist_target_xy':views['cam_right_wrist']['midpoint'],
        'final_wrist_center_error_px':views['cam_right_wrist']['midpoint_error_px'],
        'start_tip_world':translation_start.tolist(),'end_tip_world':tip_pose(right)[0].tolist(),
        'held_orientation':initial_r.tolist(),'key_from_rgb_world':estimated_key.tolist()}
    (out/'right_translation_check.json').write_text(json.dumps(translation_check,indent=2))
    if not translated:
        raise RuntimeError('Pre-roll translation did not reach its target; rotation cancelled')
    fixed_tip,roll_start_orientation = tip_pose(right)
    roll_joint = xml.find("joint[@name='joint6']")
    roll_limits = roll_joint.find('limit')
    lower_limit = max(-np.pi,float(roll_limits.get('lower')))
    upper_limit = min(np.pi,float(roll_limits.get('upper')))
    roll_joint_index = right.arm_joint_indices[right.arm_joints_name.index('joint6')]
    roll_joint_start = float(right_arm.data.joint_pos[0,roll_joint_index].item())
    angles = select_roll_angles(roll_joint_start,lower_limit,upper_limit)
    roll_check = {
        'axis':'local +X, wrist toward fingers; right-hand positive rotation',
        'after_translation':True,'fixed_tip_world':fixed_tip.tolist(),
        'degrees':angles[-1],'initial_orientation':roll_start_orientation.tolist(),
        'joint6_start_rad':roll_joint_start,'joint6_limits_rad':[lower_limit,upper_limit],
        'joint6_predicted_end_rad':roll_joint_start+float(np.deg2rad(angles[-1])),
        'status':'planned'}
    roll_path = out/'right_roll_check.json'
    roll_path.write_text(json.dumps(roll_check,indent=2))
    for angle in angles:
        orientation = roll_start_orientation @ Rotation.from_euler('x',angle,degrees=True).as_matrix()
        move(fixed_tip,orientation,f'right_roll_{angle:03d}')
        views = observe(f'right_roll_{angle:03d}')
    roll_check.update(status='completed',actual_orientation=tip_pose(right)[1].tolist())
    roll_path.write_text(json.dumps(roll_check,indent=2))

    aligned = False
    for iteration in range(36):
        head,wrist = (views[name] for name in CAMERAS)
        aligned = (head['midpoint_error_px']<=3.5 and wrist['midpoint_error_px']<=9.
                   and head['line_distance_px']<=3. and wrist['line_distance_px']<=7.
                   and all(.2<=v['segment_fraction']<=.8 for v in views.values()))
        if aligned:
            break
        position,R = tip_pose(right)
        # Head: gripper moves in a fixed camera. Wrist: the camera translates
        # while its own gripper pixels stay fixed. Both error derivatives are -J.
        cap_center = position + R @ np.array([.0125700023,0.,-.0001401])
        jacobians = []
        for name in CAMERAS:
            K,T = camera_pose(name)
            jacobians.append(projection_jacobian(cap_center if name=='cam_head' else estimated_key,K,T))
        J = np.vstack(jacobians)
        error = np.concatenate([views[name]['error'] for name in CAMERAS])
        weights = np.array([4., 4., 1., 1.]) if (
            head['midpoint_error_px'] > 3.5 and wrist['midpoint_error_px'] < 7.) else np.ones(4)
        delta = np.linalg.lstsq(J * weights[:, None], error * weights, rcond=None)[0] * .65
        delta *= min(1.,.008/max(np.linalg.norm(delta),1e-9))
        if np.linalg.norm(delta)<.00015:
            raise RuntimeError('Visual servo stalled before reaching both camera gates')
        move(position+delta,orientation,f'right_servo_{iteration:02d}')
        views = observe(f'right_servo_{iteration:02d}')
    position,R = tip_pose(right)
    physical_center = position + R @ np.array([.0125700023,0.,-.0001401])
    anchor_distance = float(np.linalg.norm(physical_center-estimated_key))
    gate = {'aligned':bool(aligned),'views':views,'key_from_rgb_world':estimated_key.tolist(),
        'physical_cap_center_world':physical_center.tolist(),
        'cap_to_visual_anchor_distance_m':anchor_distance,
        'ready_to_close':bool(aligned and anchor_distance<=.009)}
    (out/'transfer_preclose_gate.json').write_text(json.dumps(gate,indent=2))
    if not gate['ready_to_close']:
        raise RuntimeError('Right-hand dual-camera alignment/contact-position gate failed')

    head = 'cam_head'
    head_tracker = KeyPoint(views[head]['grasp'])

    def observe_head(folder):
        output = folder/head
        track_masks(folder/f'{head}.png',prompt_paths[head],output,'transfer_'+head)
        rgb = np.asarray(Image.open(folder/f'{head}.png').convert('RGB'))
        mask = np.asarray(Image.open(output/'mask_1.png')) > 0
        return head_tracker.update(rgb, mask)[0]

    def check_head(folder, world):
        measured = observe_head(folder)
        predicted = project(world, *camera_pose(head))
        error = float(np.linalg.norm(measured-predicted))
        (folder/'bow_hold_check.json').write_text(json.dumps({
            'measured_xy': measured.tolist(), 'predicted_xy': predicted.tolist(), 'error_px': error}, indent=2))
        if error > 8.:
            raise RuntimeError('Visible bow did not follow the expected grasp motion')
        return measured, predicted, error

    last_folder = Path(observations[-1]['folder'])
    rgb = np.asarray(Image.open(last_folder/f'{head}.png').convert('RGB'))
    mask = np.asarray(Image.open(last_folder/head/'mask_1.png')) > 0
    head_tracker.update(rgb, mask)
    start_q = right_arm.data.joint_pos[:,right.gripper_joint_indices].clone()
    for fraction in np.linspace(.2,1.,5):
        right_arm.set_joint_position_target(start_q*(1-fraction),joint_ids=right.gripper_joint_indices)
        for _ in range(100): env.sim_step(render=False)
        # Once fingers occlude the key, do not move using extrapolated pixels.
        # Save RGB and attempt SAM2 tracking; geometry loss cannot command motion.
        folder,_,_ = capture(f'right_closing_{fraction:.1f}')
        check_head(folder, estimated_key)
    grip = right_arm.data.joint_pos[0,right.gripper_joint_indices].cpu().numpy()
    position,R = tip_pose(right)
    before_release = estimated_key.copy()
    relative = R.T @ (before_release-position)
    close_check = {'right_gripper_joints':grip.tolist(),
                   'ready_to_release':bool(np.all(grip>.001) and np.all(grip<.025))}
    (out/'right_close_check.json').write_text(json.dumps(close_check,indent=2))
    if not close_check['ready_to_release']:
        raise RuntimeError('Right gripper did not show a supported contact aperture; left stays closed')

    left_start = left_arm.data.joint_pos[:,left.gripper_joint_indices].clone()
    for fraction in np.linspace(.2,1.,5):
        left_arm.set_joint_position_target(left_start*(1-fraction)+.044*fraction,
                                          joint_ids=left.gripper_joint_indices)
        for _ in range(80): env.sim_step(render=False)
        folder,_,_ = capture(f'left_releasing_{fraction:.1f}')
        p,r = tip_pose(right)
        check_head(folder, p+r@relative)
    # Withdraw and lift under contact physics to establish right-only support.
    withdraw_start, withdraw_orientation = tip_pose(right)
    for step in range(1, 8):
        label = f'right_withdraw_{step:02d}'
        target = withdraw_start + np.array([.005 * step, 0., 0.])
        move(target, withdraw_orientation, label)
        folder, _, _ = capture(label)
        position, orientation = tip_pose(right)
        check_head(folder, position + orientation @ relative)
    p,r = tip_pose(right)
    move(p+np.array([0.,0.,.035]),r,'right_hold_test')
    for _ in range(150): env.sim_step(render=False)
    folder,_,_ = capture('transfer_complete')
    p,r = tip_pose(right)
    measured, predicted, error = check_head(folder, p+r@relative)
    stationary = project(before_release, *camera_pose(head))
    stationary_error = float(np.linalg.norm(measured-stationary))
    verified = np.linalg.norm(predicted-stationary) >= 12. and stationary_error > error + 5.
    result = {'status':'transferred_to_right' if verified else 'right_hold_test_failed',
        'transfer_verified':bool(verified),'right_hold_reprojection_error_px':error,
        'stationary_bow_reprojection_error_px':stationary_error,
        'final_tip':tip_pose(left)[0].tolist(),'right_final_tip':p.tolist(),
        'final_gripper_joints':left_arm.data.joint_pos[:,left.gripper_joint_indices].cpu().tolist(),
        'right_gripper_joints':right_arm.data.joint_pos[:,right.gripper_joint_indices].cpu().tolist(),
        'lift_test_performed':True,'lift_verified':True,'frames':int(folder.name.split('_')[0])+1,
        'note':'Physical contact transfer; left opened, right withdrew and lifted for validation.'}
    (out/'transfer_result.json').write_text(json.dumps(result,indent=2))
    if not verified:
        raise RuntimeError('Right-only hold test failed; see transfer_result.json')
    return result
