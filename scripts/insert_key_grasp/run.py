import argparse
from pathlib import Path
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
parser.add_argument('--output-dir', default='outputs/insert_key_grasp/run')
parser.add_argument('--sam2-device', choices=('cuda:0', 'cpu'), default='cuda:0',
                    help='SAM2 inference device in its isolated worker (default: cuda:0)')
parser.add_argument('--stop-after-close', action='store_true', help='Skip lift and handover preparation')
parser.add_argument('--stop-after-lift', action='store_true', help='Save the verified left grasp and stop before handover')
parser.add_argument('--stop-at-handover-ready', action='store_true', help='Stop before the right-hand visual transfer')
parser.add_argument('--transfer-prompts', type=Path, help='Override the two-view RGB bow annotations')
parser.add_argument('--insert', action='store_true', help='Continue verified transfer into visual insertion')
parser.add_argument('--stop-after-insert-rotation', action='store_true',
                    help='Stop after rotation, before the rotation-review VLM call')
parser.add_argument('--insert-offset-first', action='store_true',
                    help='Deprecated: offsetting before the annotation is now the default')
parser.add_argument('--insert-annotate-first', action='store_true',
                    help='Annotate on the wide standoff and offset afterwards instead')
parser.add_argument('--insert-simple', action='store_true',
                    help='Descend on the mask tops only; no orientation or housing checks')
parser.add_argument('--insert-mask-source', type=Path,
                    help='Reuse saved SAM2 masks from this frame or run instead of the VLM')
parser.add_argument('--insert-flip', action='store_true',
                    help='Force the 180 degree end swap instead of deciding it from the masks')
parser.add_argument('--insert-top-margin', type=float, default=4.,
                    help='Aim this many pixels below the opening top in simple mode (default: 4)')
parser.add_argument('--insert-target', choices=('mixed', 'center', 'top'), default='mixed',
                    help='Simple-mode aim: mixed (round end x, top y; default), centre, or top edge')
parser.add_argument('--capture-insert-pose', action='store_true', help='Stage and save insertion observations without descending')
parser.add_argument('--insert-seed', type=Path, help='Reuse annotations from a previous insertion output directory')
parser.add_argument('--insert-annotation', type=Path,
                    help='Reuse a saved insertion annotation file or frame folder for the standoff')
parser.add_argument('--insert-vlm-command', help='Override the default DeepSeek-V4.1-Flash vision command')
parser.add_argument('--resume-checkpoint', type=Path, help='Restore a saved stage checkpoint')
parser.add_argument('--no-video', action='store_true', help='Disable continuous execution recording')
parser.add_argument('--video-fps', type=int, choices=(10,25,50), default=25,
                    help='Simulation-time video sample rate (default: 25)')
args = parser.parse_args()
if (args.insert or args.capture_insert_pose) and (
        args.stop_after_close or args.stop_after_lift or args.stop_at_handover_ready):
    parser.error('Insertion staging cannot be combined with early-stop flags')
if args.insert and args.capture_insert_pose:
    parser.error('Choose either --insert or --capture-insert-pose')
if args.insert_seed and not args.insert:
    parser.error('--insert-seed requires --insert')
if args.insert_annotation and not (args.insert or args.capture_insert_pose):
    parser.error('--insert-annotation requires an insertion stage')
if args.insert_annotation and not args.insert_annotation.exists():
    parser.error('--insert-annotation requires an existing file or folder')
if args.stop_after_insert_rotation and not args.insert:
    parser.error('--stop-after-insert-rotation requires --insert')
if args.insert_offset_first and not (args.insert or args.capture_insert_pose):
    parser.error('--insert-offset-first requires an insertion stage')
if args.insert_simple and not args.insert:
    parser.error('--insert-simple requires --insert')
if args.insert_mask_source and not args.insert_mask_source.exists():
    parser.error('--insert-mask-source requires an existing frame folder or run')
if args.insert_mask_source and not args.insert:
    parser.error('--insert-mask-source requires --insert')
if args.insert_flip and not args.insert:
    parser.error('--insert-flip requires --insert')
if args.insert_top_margin < 0:
    parser.error('--insert-top-margin must not be negative')
if args.resume_checkpoint and not args.resume_checkpoint.is_file():
    parser.error('--resume-checkpoint requires an existing checkpoint file')
if args.transfer_prompts and not args.transfer_prompts.is_file():
    parser.error('--transfer-prompts requires an existing annotation file')
if args.resume_checkpoint and (args.stop_after_close or args.stop_after_lift):
    parser.error('Cannot stop before a restored stage')
if args.stop_after_lift and (args.stop_after_close or args.stop_at_handover_ready):
    parser.error('Choose one early-stop flag')
if args.insert_vlm_command and not (args.insert or args.capture_insert_pose):
    parser.error('--insert-vlm-command requires an insertion stage')
from env.camera_manager.capture.render_sync import add_zero_delay_kit_args
add_zero_delay_kit_args(args)
app = AppLauncher(args).app
import faulthandler
# A single dump is enough to locate a hang. Repeating it every 90 s has
# segfaulted the native process while PhysX was in a contact step, so keep
# this watchdog one-shot.
faulthandler.dump_traceback_later(90, repeat=False)
worker = None
recorder = None
try:
    from omegaconf import OmegaConf
    from PIL import Image
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization
    from task.RoboDojo.tasks.insert_key import insert_key
    from env.camera_manager.capture.render_sync import wait_for_latest_cameras
    base = Path.cwd()
    eval_cfg = load_yaml(str(base / 'env_cfg/arx_x5.yml'))
    cfg = OmegaConf.create({k: load_yaml(str(base / 'env_cfg' / k / (eval_cfg['config'][k] + '.yml'))) for k in ('sim','scene','robot','camera')})
    cfg.task_env = load_yaml(str(base / 'task/RoboDojo/config/insert_key.yml'))
    cfg.eval_cfg = eval_cfg
    cfg = process_randomization(cfg)
    cfg, _ = process_config(cfg, 'insert_key')
    cfg.sim.scene.num_envs = 1
    cfg.sim.seed = [0]
    cfg.sim.device = 'cuda:0'
    cfg.camera.default_frequency = eval_cfg['observation']['collect_freq']
    for robot in cfg.robot.robots:
        robot.need_planner = False
    env = insert_key(cfg, app)
    from env.seed_manager.seed_manager import SeedManager
    seed_manager = SeedManager({'num_envs': 1, 'task_name': 'insert_key', 'config_name': 'arx_x5', 'seed': 0})
    seed_manager.init_eval()
    env.scene_manager.layout_manager.set_saved_layout(0, seed_manager.get_seed_scene_info(0))
    env.reset(seed=[0])
    env.scene_manager.apply_saved_poses(env_idx_list=[0])
    env.success = [True]
    env.end_flag = [False]
    env.scene_manager.layout_manager.check_layout_stability(env)
    print('SCENE_READY', flush=True)
    env.robot_manager.set_origin_endpose()
    env.robot_manager.set_robot_init_state()
    
    import json
    import numpy as np
    import torch
    import xml.etree.ElementTree as ET
    from scipy.spatial.transform import Rotation, Slerp
    from scipy.optimize import least_squares
    rm = env.robot_manager
    robot = rm.get_robot_by_arm_name('left_arm')
    arm = rm.robot_key[rm.robot_list.index(robot)]
    joint_ids = robot.arm_joint_indices
    q0 = rm.get_joint(robot)[0].astype(float)
    root = arm.data.root_pose_w[0].cpu().numpy()
    root_matrix = np.eye(4)
    root_matrix[:3, :3] = Rotation.from_quat(root[[4,5,6,3]]).as_matrix()
    root_matrix[:3, 3] = root[:3]
    xml = ET.parse(base / 'Assets/Robots/x5/X5A.urdf').getroot()
    joints = [xml.find(f"joint[@name='{name}']") for name in robot.arm_joints_name]
    origins, axes, low, high = [], [], [], []
    for j in joints:
        origin = j.find('origin')
        mat = np.eye(4)
        mat[:3,3] = np.fromstring(origin.get('xyz'), sep=' ')
        mat[:3,:3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy'), sep=' ')).as_matrix()
        origins.append(mat)
        axes.append(np.fromstring(j.find('axis').get('xyz'), sep=' '))
        low.append(float(j.find('limit').get('lower')))
        high.append(float(j.find('limit').get('upper')))
    def fk(q, root_frame=None):
        mat = (root_matrix if root_frame is None else root_frame).copy()
        for origin, axis, angle in zip(origins, axes, q):
            rotation = np.eye(4)
            rotation[:3,:3] = Rotation.from_rotvec(axis * angle).as_matrix()
            mat = mat @ origin @ rotation
        return mat
    actual = rm.get_real_endpose(robot, is_relative=False)[0]
    print('FK_CHECK', fk(q0)[:3,3], actual[:3], flush=True)
    assert np.linalg.norm(fk(q0)[:3,3]-actual[:3]) < .003, 'URDF and simulation FK disagree'
    import os
    import subprocess
    import selectors
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    table_z = float(cfg.scene.Table.default_pos[2] + cfg.scene.Table.scale[2]/2)
    # URDF joint7 x offset + fingertip mesh maximum x gives physical end cap.
    # gripper_bias is only a control reference and is 12.57 mm shorter here.
    import struct
    mesh=(base/'Assets/Robots/x5/meshes/link7.STL').read_bytes()
    triangles=struct.unpack_from('<I',mesh,80)[0]
    tip_mesh_x=max(struct.unpack_from('<f',mesh,84+i*50+12+j*12)[0]
                   for i in range(triangles) for j in range(3))
    finger_joint=xml.find("joint[@name='joint7']")
    finger_origin_x=float(finger_joint.find('origin').get('xyz').split()[0])
    fingertip_offset=finger_origin_x+tip_mesh_x-robot.gripper_bias
    grasp_plane_z=table_z+.004
    floor_z=grasp_plane_z+fingertip_offset
    low=np.maximum(low,-np.pi); high=np.minimum(high,np.pi)
    def tip_pose(which=None):
        which=robot if which is None else which
        p=rm.get_real_endpose(which,is_relative=False)[0]
        r=Rotation.from_quat(p[[4,5,6,3]]).as_matrix()
        return p[:3]+r[:,0]*which.gripper_bias,r
    from scripts.insert_key_grasp.checkpoint import HOLDING_ARM, restore_checkpoint, save_checkpoint

    checkpoint = None
    initial_phase = 'initial_hover'
    if args.resume_checkpoint:
        checkpoint = restore_checkpoint(args.resume_checkpoint, env, tip_pose)
        if checkpoint['stage'] != 'left_lifted' and not (args.insert or args.capture_insert_pose):
            raise ValueError('A right-hand checkpoint requires --insert or --capture-insert-pose')
        if checkpoint['stage'] in ('standoff', 'rotation_review', 'pre_descent') and not args.insert:
            raise ValueError('Resuming an insertion-stage checkpoint requires --insert')
        if checkpoint['stage'] == 'rotation_review' and args.stop_after_insert_rotation:
            raise ValueError('This checkpoint is already at the pre-review boundary')
        saved = str(args.resume_checkpoint.resolve())
        initial_phase = 'restored_' + checkpoint['stage']
        start_tip, _ = tip_pose(rm.get_robot_by_arm_name(HOLDING_ARM[checkpoint['stage']]))
    else:
        saved = json.loads((base/'outputs/insert_key_left_above/state.json').read_text())
        q_saved = torch.tensor([saved['left_joint_positions']], device=env.device,dtype=torch.float32)
        arm.write_joint_state_to_sim(q_saved, torch.zeros_like(q_saved), joint_ids=joint_ids)
        arm.set_joint_position_target(q_saved,joint_ids=joint_ids)
        arm.set_joint_velocity_target(torch.zeros_like(q_saved),joint_ids=joint_ids)
        for _ in range(100): env.sim_step(render=False)
        start_tip,_=tip_pose()
        assert np.linalg.norm(start_tip-saved['actual_tip'])<.002, 'Hover restore mismatch'
    (out/'initial_state.json').write_text(json.dumps({'tip':start_tip.tolist(),'table_z':table_z,'fingertip_offset_m':fingertip_offset,'source':saved,'phase':initial_phase},indent=2))
    prompts_path=out/'prompts.json'
    prompts_path.write_text((base/'scripts/insert_key_grasp/prompts.json').read_text())
    if not args.no_video:
        from scripts.insert_key_grasp.recording import ExecutionRecorder
        recorder=ExecutionRecorder(env,out,float(cfg.sim.dt)*int(cfg.sim.decimation),args.video_fps)
        env.execution_recorder=recorder
        recorder.capture(initial_phase)
    worker_env=os.environ.copy()
    worker_env['SAM2_DEVICE']=args.sam2_device
    if args.sam2_device == 'cpu':
        worker_env['CUDA_VISIBLE_DEVICES']=''
    for name in ('LD_LIBRARY_PATH','PYTHONPATH','PYTHONHOME'): worker_env.pop(name,None)
    tracker_log=(out/'sam2.log').open('w')
    worker=subprocess.Popen(['/home/squirtle/Desktop/graduation_project/tracker/.venv-sam2/bin/python',
        '-u',str(base/'scripts/insert_key_grasp/tracker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
        stderr=tracker_log,text=True,env=worker_env)
    selector=selectors.DefaultSelector(); selector.register(worker.stdout,selectors.EVENT_READ)
    frames=[]
    commands=[]
    def observe(label):
        if recorder is not None: recorder.capture(label)
        folder=out/f'{len(frames):03d}_{label}'; folder.mkdir()
        wait_for_latest_cameras(env,capture_manager=env.capture_manager,min_passes=5,max_passes=32)
        images=env.capture_manager.step(env_ids=[0]); cm=env.camera_manager
        for i,name in enumerate(cm.camera_names[0]):
            Image.fromarray(images[i]['rgb'][0]['data'][:,:,:3]).save(folder/f'{name}.png')
        idx=cm.camera_names[0].index('cam_left_wrist')
        K=cm.get_camera_intrinsics(idx,0)
        # Fabric physics updates rendered rigid poses without updating USD world
        # transforms. Compose the static camera-to-link transform with live link6.
        from pxr import UsdGeom
        cache=UsdGeom.XformCache()
        camera_prim=env.stage.GetPrimAtPath(cm.cameras[0][idx].prim_path)
        link_prim=env.stage.GetPrimAtPath('/World/envs/env_0/robot0/link6')
        usd_camera=np.asarray(cache.GetLocalToWorldTransform(camera_prim)).T
        usd_link=np.asarray(cache.GetLocalToWorldTransform(link_prim)).T
        pose=rm.get_real_endpose(robot,is_relative=False)[0]
        live_link=np.eye(4);live_link[:3,3]=pose[:3]
        live_link[:3,:3]=Rotation.from_quat(pose[[4,5,6,3]]).as_matrix()
        T=live_link@np.linalg.inv(usd_link)@usd_camera
        worker.stdin.write(json.dumps({'image':str(folder/'cam_left_wrist.png'),
            'prompts':str(prompts_path),'output':str(folder)})+'\n'); worker.stdin.flush()
        if not selector.select(timeout=150): raise TimeoutError('SAM2 inference timeout; gripper stays open')
        line=worker.stdout.readline()
        response=json.loads(line)
        if not response['ok']: raise RuntimeError(response['error'])
        result=response['result']; result['camera_K']=K.tolist();result['camera_to_world']=T.tolist()
        result['tip_world']=tip_pose()[0].tolist();result['phase']=label
        (folder/'observation.json').write_text(json.dumps(result,indent=2))
        frames.append(result)
        (out/'observations.json').write_text(json.dumps(frames,indent=2))
        print('OBS',label,'tip',result['tip_world'],'line_px',result['line_distance_px'],
              'center_px',result['midpoint_error_px'],flush=True)
        return result
    def ray_plane(pixel,obs,z):
        K=np.array(obs['camera_K']); T=np.array(obs['camera_to_world'])
        ray=np.linalg.solve(K,np.r_[pixel,1.])
        # Camera prim is USD/OpenGL: +X right, +Y up, optical axis -Z.
        ray=T[:3,:3]@(ray*np.array([1.,-1.,-1.]))
        distance=(z-T[2,3])/ray[2]
        if distance<=0: raise ValueError('Table is behind the camera')
        return T[:3,3]+distance*ray
    def move_tip(target,orientation,which=None,*,minimum_tool_clearance=.08,strict=False,
                 orientation_at=None,maximum_path_step=.01,tracking_tolerance=.006,settle_steps=0):
        which=robot if which is None else which
        if recorder is not None:
            recorder.set_phase(f'{which.arm_name} move {len(commands):02d}',target)
        moving_arm=rm.robot_key[rm.robot_list.index(which)]
        moving_ids=which.arm_joint_indices
        moving_root=moving_arm.data.root_pose_w[0].cpu().numpy()
        root_frame=np.eye(4)
        root_frame[:3,:3]=Rotation.from_quat(moving_root[[4,5,6,3]]).as_matrix()
        root_frame[:3,3]=moving_root[:3]
        before,r0=tip_pose(which); q0=rm.get_joint(which)[0].astype(float)
        assert np.linalg.norm(fk(q0,root_frame)[:3,3]-(before-r0[:,0]*which.gripper_bias))<.003, 'Moving-arm FK mismatch'
        other=rm.get_robot_by_arm_name('right_arm' if which.arm_name=='left_arm' else 'left_arm')
        other_tip=tip_pose(other)[0]
        if target[2]<floor_z-1e-6: raise ValueError('Target below allowed contact plane')
        slerp=Slerp([0,1],Rotation.from_matrix(np.stack([r0,orientation])))
        qs=[q0]
        # Preflight the complete short Cartesian segment before applying it.
        path_steps=max(15,int(np.ceil(np.linalg.norm(target-before)/maximum_path_step)))
        for alpha in np.linspace(0,1,path_steps+1)[1:]:
            point=before*(1-alpha)+target*alpha
            r=slerp(alpha).as_matrix() if orientation_at is None else orientation_at(point)
            if np.linalg.norm(point-other_tip)<minimum_tool_clearance:
                raise RuntimeError(f'Cartesian path violates {minimum_tool_clearance:.3f} m tool-reference clearance')
            wrist=point-r[:,0]*which.gripper_bias
            def residual(q):
                mat=fk(q,root_frame)
                return np.r_[mat[:3,3]-wrist,.2*Rotation.from_matrix(r@mat[:3,:3].T).as_rotvec()]
            # Tiny physics noise around an all-zero pose gives SciPy's trust
            # region a near-zero initial radius. Round only the IK seed.
            seed=np.where(np.abs(qs[-1])<1e-8,0.,qs[-1])
            sol=least_squares(residual,seed,bounds=(low,high),max_nfev=200)
            if np.linalg.norm(residual(sol.x))>.0015:
                # Near the straight initial pose, perturb the bend seed to avoid
                # a singular local minimum. Prefer a continuous valid solution.
                candidates=[]
                for bend in (.05,-.05,.2,-.2,.5,-.5):
                    seed=np.clip(qs[-1]+bend*np.array([0,1,1,-1,0,0]),low+1e-6,high-1e-6)
                    trial=least_squares(residual,seed,bounds=(low,high),max_nfev=200)
                    if np.linalg.norm(residual(trial.x))<=.0015:
                        candidates.append(trial)
                if candidates:
                    sol=min(candidates,key=lambda trial:np.linalg.norm(trial.x-qs[-1]))
                else:
                    (out/'ik_failure.json').write_text(json.dumps({'arm':which.arm_name,
                        'start_q':q0.tolist(),'previous_q':qs[-1].tolist(),'root':root_frame.tolist(),
                        'start_tip':before.tolist(),'start_orientation':r0.tolist(),
                        'target':target.tolist(),'orientation':orientation.tolist(),
                        'alpha':float(alpha),'residual':residual(sol.x).tolist()},indent=2))
                    raise RuntimeError('Cartesian path unreachable; see ik_failure.json')
            qs.append(sol.x)
        for a,b in zip(qs,qs[1:]):
            n=max(12,int(np.max(abs(b-a))/.002))
            for t in np.linspace(0,1,n)[1:]:
                q=torch.tensor(((1-t)*a+t*b)[None],device=env.device,dtype=torch.float32)
                moving_arm.set_joint_position_target(q,joint_ids=moving_ids)
                moving_arm.set_joint_velocity_target(torch.zeros_like(q),joint_ids=moving_ids)
                env.sim_step(render=False)
        for _ in range(settle_steps):
            env.sim_step(render=False)
        actual,actual_r=tip_pose(which)
        error=float(np.linalg.norm(actual-target))
        orientation_error=float(Rotation.from_matrix(orientation@actual_r.T).magnitude())
        actual_q=rm.get_joint(which)[0].astype(float)
        joint_error=actual_q-qs[-1]
        commands.append({'arm':which.arm_name,'target':target.tolist(),'actual':actual.tolist(),'error_m':error,
                         'orientation':orientation.tolist(),'actual_orientation':actual_r.tolist(),
                         'orientation_error_rad':orientation_error,
                         'target_joints_rad':qs[-1].tolist(),'actual_joints_rad':actual_q.tolist(),
                         'joint_error_rad':joint_error.tolist(),
                         'max_abs_joint_error_rad':float(np.max(np.abs(joint_error)))})
        (out/'motions.json').write_text(json.dumps(commands,indent=2))
        # if error>.006: raise RuntimeError(f'Motion tracking error {error:.4f} m')
        # if orientation_error>.05: raise RuntimeError(f'Motion orientation error {orientation_error:.4f} rad')
        if strict and (error>tracking_tolerance or orientation_error>.05):
            raise RuntimeError(f'Motion tracking error: {error:.4f} m, {orientation_error:.4f} rad')
    def transfer_masks(image, prompts, output, stream):
        worker.stdin.write(json.dumps({'image':str(image),'prompts':str(prompts),
            'output':str(output),'stream':stream,'mode':'masks'})+'\n')
        worker.stdin.flush()
        if not selector.select(timeout=150):
            raise TimeoutError(f'SAM2 inference timeout for {stream}')
        line=worker.stdout.readline()
        if not line: raise RuntimeError('SAM2 worker exited; see sam2.log')
        response=json.loads(line)
        if not response['ok']: raise RuntimeError(response['error'])
        return response['result']
    def grasp_left():
        first=observe('hover')
        grasp_world=ray_plane(first['grasp'],first,grasp_plane_z)
        shaft=np.array(json.loads((base/'scripts/insert_key_grasp/prompts.json').read_text())['shaft_points_xy'])
        axis=ray_plane(shaft[1],first,grasp_plane_z)-ray_plane(shaft[0],first,grasp_plane_z)
        axis[2]=0;axis/=np.linalg.norm(axis)
        opening=np.cross([0,0,-1],axis);opening/=np.linalg.norm(opening)
        down=np.array([0.,0.,-1.]); current_r=tip_pose()[1]
        options=[np.column_stack([down,y,np.cross(down,y)]) for y in (opening,-opening)]
        goal_r=min(options,key=lambda r:Rotation.from_matrix(r@current_r.T).magnitude())
        (out/'visual_plan.json').write_text(json.dumps({'table_z':table_z,'contact_plane_z':grasp_plane_z,'control_reference_final_z':floor_z,
            'grasp_world_from_rgb_and_table_plane':grasp_world.tolist(),'closing_axis_world':goal_r[:,1].tolist()},indent=2))
        if np.linalg.norm(grasp_world[:2]-start_tip[:2])>.08:
            raise RuntimeError('Visual grasp projection inconsistent with hover; check calibration')
        move_tip(np.r_[grasp_world[:2],start_tip[2]],goal_r)
        obs=observe('rotated')
        # Frequent observations preserve temporal mask association as the wrist approaches.
        for z in np.linspace(start_tip[2],floor_z,10)[1:]:
            grasp_world=ray_plane(obs['grasp'],obs,grasp_plane_z)
            target=np.r_[grasp_world[:2],z]
            if np.linalg.norm(target[:2]-tip_pose()[0][:2])>.035:
                raise RuntimeError('Tracked key jumped; refuse descent')
            move_tip(target,goal_r)
            obs=observe('descending')
        aligned=False
        for attempt in range(6):
            # Line incidence alone is insufficient: point must be between both tips,
            # and the midpoint must approach the selected grasp point.
            aligned=(obs['line_distance_px']<=6 and .15<=obs['segment_fraction']<=.85
                     and obs['midpoint_error_px']<=12)
            if aligned: break
            grasp_world=ray_plane(obs['grasp'],obs,grasp_plane_z)
            center_world=ray_plane(obs['midpoint'],obs,grasp_plane_z)
            correction=grasp_world[:2]-center_world[:2]
            if np.linalg.norm(correction)>.025: raise RuntimeError('Visual alignment correction too large')
            correction*=min(1.,.006/max(np.linalg.norm(correction),1e-9))
            target=tip_pose()[0];target[:2]+=correction;target[2]=floor_z
            move_tip(target,goal_r)
            obs=observe('aligning')
        if not aligned: raise RuntimeError('Alignment gate failed; gripper stays open')
        (out/'preclose_gate.json').write_text(json.dumps(obs,indent=2))
        gripper_start=arm.data.joint_pos[:,robot.gripper_joint_indices].clone()
        # Incremental closure; keep both the source images and temporal SAM2 masks.
        for close_fraction in np.linspace(.2,1.,5):
            if recorder is not None: recorder.set_phase(f'closing {close_fraction:.0%}')
            target=gripper_start*(1-close_fraction)
            arm.set_joint_position_target(target,joint_ids=robot.gripper_joint_indices)
            for _ in range(100): env.sim_step(render=False)
            obs=observe('closing')
        result={'status':'closed_after_visual_alignment','lift_test_performed':False,
            'final_tip':tip_pose()[0].tolist(),'final_gripper_joints':arm.data.joint_pos[:,robot.gripper_joint_indices].cpu().tolist(),
            'frames':len(frames),'note':'Closure alone is not proof of a stable grasp.'}
        return result

    lift_reference = lifted = None
    handover_frame = 0
    if checkpoint is None:
        hover_tip, hover_orientation = tip_pose(robot)
        result = grasp_left()
        if not args.stop_after_close:
            from scripts.insert_key_grasp.handover import lift_key

            lift_reference, lifted = lift_key(env, out, tip_pose, move_tip, len(frames))
            lift_reference.update(left_hover_tip=hover_tip.tolist(),
                                  left_hover_orientation=hover_orientation.tolist())
            save_checkpoint(out/'left_lifted_checkpoint.json', env, tip_pose, 'left_lifted',
                            lift_reference=lift_reference)
            handover_frame = len(frames) + 1
            result.update(status='left_lifted', lift_test_performed=True, lift_verified=True,
                          final_tip=lifted['left_tip'], frames=handover_frame)
    else:
        result = {'status': initial_phase, 'resumed_from': saved}
        if checkpoint['stage'] == 'left_lifted':
            lift_reference = checkpoint['lift_reference']
            result.update(lift_test_performed=True, lift_verified=True)
        else:
            result['transfer_verified'] = True

    if lift_reference is not None and not args.stop_after_lift:
        from scripts.insert_key_grasp.handover import prepare_handover

        left_hover = None
        if not args.stop_at_handover_ready:
            if 'left_hover_tip' in lift_reference and 'left_hover_orientation' in lift_reference:
                left_hover = tuple(np.asarray(lift_reference[field])
                                   for field in ('left_hover_tip', 'left_hover_orientation'))
            else:
                hover_state = json.loads((base/'outputs/insert_key_left_above/state.json').read_text())
                hover_wrist = fk(hover_state['left_joint_positions'])
                left_hover = (hover_wrist[:3, 3] + hover_wrist[:3, 0]*robot.gripper_bias,
                              hover_wrist[:3, :3])
        result.update(prepare_handover(env, out, tip_pose, move_tip, handover_frame,
                      track_masks=None if args.stop_at_handover_ready else transfer_masks,
                      lifted=lifted, prompts_path=args.transfer_prompts, left_hover=left_hover))
        if result.get('transfer_verified'):
            save_checkpoint(out/'right_transferred_checkpoint.json', env, tip_pose, 'right_transferred')

    if args.insert or args.capture_insert_pose:
        from scripts.insert_key_grasp.insertion import insert_from_right

        if not result.get('transfer_verified'):
            raise RuntimeError('Insertion requires a verified right-only grasp')
        insertion_checkpoint = (checkpoint if checkpoint and checkpoint['stage'] in
                                ('standoff', 'rotation_review', 'pre_descent') else None)
        result.update(insert_from_right(env, out, tip_pose, move_tip, transfer_masks,
                                      args.insert_vlm_command, capture_only=args.capture_insert_pose,
                                      seed=args.insert_seed, checkpoint=insertion_checkpoint,
                                      stop_after_rotation=args.stop_after_insert_rotation,
                                      annotation_path=args.insert_annotation,
                                      offset_first=not args.insert_annotate_first,
                                      simple=args.insert_simple,
                                      mask_source=args.insert_mask_source,
                                      force_flip=args.insert_flip,
                                      top_margin_px=args.insert_top_margin,
                                      target_mode=args.insert_target))
    (out/'result.json').write_text(json.dumps(result,indent=2))
    print('GRASP_FLOW_COMPLETE',result,flush=True)
    if recorder is not None: recorder.close('completed')
    env.close()
except BaseException:
    import traceback
    traceback.print_exc()
    if 'out' in locals() and out.exists():
        (out/'failure.txt').write_text(traceback.format_exc())
    if recorder is not None:
        try:
            recorder.close('failed')
        except Exception as video_error:
            print('VIDEO_ERROR',str(video_error),flush=True)
    if worker is not None:
        worker.terminate()
        worker.wait(timeout=10)
    import os,sys
    sys.stdout.flush();sys.stderr.flush()
    os._exit(1)
finally:
    if worker is not None and worker.poll() is None:
        worker.terminate();worker.wait(timeout=10)
    app.close()
