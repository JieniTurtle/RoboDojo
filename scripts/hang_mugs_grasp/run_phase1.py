"""Run vision-grounded, physical first-stage rim grasp for RoboDojo hang_mugs."""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--output-dir", type=Path, default=Path("outputs/hang_mugs_phase1/seed0"))
parser.add_argument("--observe-only", action="store_true", help="Annotate and plan without moving an arm")
parser.add_argument("--annotation", type=Path, help="Reuse a saved DeepSeek annotation for this seed/image")
parser.add_argument("--refine-annotation", action="store_true", help="Re-annotate a 4x crop of --annotation with DeepSeek v4.1")
parser.add_argument("--camera-intrinsics", choices=("config", "native"), default="config")
parser.add_argument("--no-vlm", action="store_true", help="Capture and calibrate only")
parser.add_argument("--no-video", action="store_true", help="Disable the three-view execution recording")
parser.add_argument("--video-fps", type=int, choices=(10, 25, 50), default=25)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.no_vlm and not args.observe_only:
    parser.error("--no-vlm requires --observe-only")
if args.annotation and not args.annotation.is_file():
    parser.error("--annotation must be an existing JSON file")
if args.observe_only and args.annotation:
    parser.error("Do not combine --observe-only with --annotation; planning only must not imply execution")
if args.refine_annotation and not args.annotation:
    parser.error("--refine-annotation requires --annotation")

from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

add_zero_delay_kit_args(args)
app = AppLauncher(args).app
recorder = None

try:
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from PIL import Image

    from env.camera_manager.capture.render_sync import wait_for_latest_cameras
    from env.seed_manager.seed_manager import SeedManager
    from scipy.spatial.transform import Rotation

    from scripts.hang_mugs_grasp.perception import (
        annotate,
        measure_table_far_edge,
        project_point,
        reconstruct,
        refine_from_crop,
        save_overlay,
    )
    from scripts.hang_mugs_grasp.control import grasp_orientation
    from task.RoboDojo.tasks.hang_mugs import hang_mugs
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    out = args.output_dir.resolve()
    if out.exists():
        # Never abort a run on a leftover directory: pick the next free suffix instead.
        index = 2
        while (out.parent / f"{out.name}_run{index}").exists():
            index += 1
        out = out.parent / f"{out.name}_run{index}"
        print("OUTPUT_DIR_REUSED_SUFFIX", out, flush=True)
    out.mkdir(parents=True, exist_ok=False)
    print("OUTPUT_DIR", out, flush=True)
    eval_cfg = load_yaml(str(REPO / "env_cfg/arx_x5.yml"))
    cfg = OmegaConf.create({
        key: load_yaml(str(REPO / "env_cfg" / key / (eval_cfg["config"][key] + ".yml")))
        for key in ("sim", "scene", "robot", "camera")
    })
    cfg.task_env = load_yaml(str(REPO / "task/RoboDojo/config/hang_mugs.yml"))
    cfg.eval_cfg = eval_cfg
    cfg = process_randomization(cfg)
    cfg, _ = process_config(cfg, "hang_mugs")
    cfg.sim.scene.num_envs = 1
    cfg.sim.seed = [args.seed]
    cfg.sim.device = "cuda:0"
    cfg.camera.default_frequency = 25
    for robot_cfg in cfg.robot.robots:
        robot_cfg.need_planner = False

    env = hang_mugs(cfg, app)
    seeds = SeedManager({"num_envs": 1, "task_name": "hang_mugs", "config_name": "arx_x5", "seed": args.seed})
    seeds.init_eval()
    env.scene_manager.layout_manager.set_saved_layout(0, seeds.get_seed_scene_info(args.seed))
    env.reset(seed=[args.seed])
    env.scene_manager.apply_saved_poses(env_idx_list=[0])
    env.success = [True]
    env.end_flag = [False]
    env.scene_manager.layout_manager.check_layout_stability(env)
    env.robot_manager.set_origin_endpose()
    env.robot_manager.set_robot_init_state()

    table_z = float(cfg.scene.Table.default_pos[2] + cfg.scene.Table.scale[2] / 2)
    table_lm_z = float(env.scene_manager.layout_manager.table_info[0]["height"])
    if abs(table_z - table_lm_z) > 1e-5 or env.scene_manager.env_origins[0][2] != 0:
        raise RuntimeError("Head-camera stage requires the fixed, level table at world height table_z")

    for _ in range(20):
        env.render()
    wait_for_latest_cameras(env, capture_manager=env.capture_manager, min_passes=10, max_passes=32)
    batch = env.capture_manager.step(env_ids=[0])
    cm = env.camera_manager
    camera_id = cm.camera_names[0].index("cam_head")
    rgb = batch[camera_id]["rgb"][0]["data"][:, :, :3]
    head_path = out / "head_initial.png"
    Image.fromarray(rgb).save(head_path)
    K = np.asarray(cm.get_camera_intrinsics(camera_id, 0), dtype=float)
    sensor = cm.cameras[0][camera_id]

    def camera_array(value):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=float)

    K_native = camera_array(sensor.get_intrinsics_matrix())
    manager_T = np.asarray(cm.get_camera_extrinsics(camera_id, 0), dtype=float)
    sensor_position, sensor_quaternion = sensor.get_world_pose(camera_axes="usd")
    sensor_position = camera_array(sensor_position)
    sensor_quaternion = camera_array(sensor_quaternion)
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(np.r_[sensor_quaternion[1:], sensor_quaternion[0]]).as_matrix()
    T[:3, 3] = sensor_position
    view_matrix = camera_array(sensor.get_view_matrix_ros())
    K_selected = K_native if args.camera_intrinsics == "native" else K
    extrinsic_difference = float(np.max(np.abs(T - manager_T)))
    # Target-independent calibration: the far edge of the wooden table top is a
    # fixed scene feature, so its measured row discriminates between intrinsic
    # sets without touching any object pose used for the grasp.
    table_cfg = cfg.scene.Table
    far_edge = np.array([0.0, float(table_cfg.default_pos[1] + table_cfg.scale[1] / 2), table_z])
    predicted_rows = {}
    for name, matrix in (("config", K), ("native", K_native)):
        pixel = project_point(far_edge, matrix, T)
        predicted_rows[name] = None if pixel is None else float(pixel[1])
    measured_row = measure_table_far_edge(rgb)
    selected_row = predicted_rows[args.camera_intrinsics]
    edge_error = None if (measured_row is None or selected_row is None) else abs(measured_row - selected_row)
    calibration = {
        "image_size_wh": [int(rgb.shape[1]), int(rgb.shape[0])],
        "camera_K": K_selected.tolist(),
        "camera_config_K": K.tolist(),
        "native_camera_K": K_native.tolist(),
        "camera_to_world": T.tolist(),
        "manager_camera_to_world": manager_T.tolist(),
        "sensor_view_matrix_ros": view_matrix.tolist(),
        "camera_pose_difference_manager_vs_sensor": extrinsic_difference,
        "table_far_edge_measured_row_px": measured_row,
        "table_far_edge_predicted_row_px": predicted_rows,
        "table_far_edge_error_px": edge_error,
        "table_z_m": table_z,
        "pixel_convention": "zero-based x right, y down; USD camera +X right +Y up -Z forward",
        "seed": args.seed,
    }
    (out / "observation.json").write_text(json.dumps(calibration, indent=2))
    print("HEAD_CAPTURE", head_path, flush=True)
    print("TABLE_Z", table_z, flush=True)
    print("INTRINSICS_CONFIG", K.tolist(), flush=True)
    print("INTRINSICS_NATIVE", K_native.tolist(), flush=True)
    print("CAMERA_SENSOR_VS_MANAGER", extrinsic_difference, flush=True)
    print("TABLE_EDGE_CHECK", json.dumps({
        "measured_row_px": measured_row, "predicted_rows_px": predicted_rows,
        "selected": args.camera_intrinsics, "error_px": edge_error}), flush=True)
    if extrinsic_difference > 1e-3:
        raise RuntimeError("Head sensor transform disagrees with camera manager; arm motion is blocked")
    if edge_error is None:
        print("TABLE_EDGE_CHECK unavailable; continuing without intrinsic discrimination", flush=True)
    elif edge_error > 3.0:
        raise RuntimeError(
            f"Selected {args.camera_intrinsics} intrinsics miss the table far edge by "
            f"{edge_error:.1f}px (measured {measured_row:.1f}, predicted {selected_row:.1f}); "
            f"arm motion is blocked")
    if args.no_vlm:
        result = {"status": "observation_only", "arm_motion": False, "grasp_attempted": False}
        (out / "stage1_result.json").write_text(json.dumps(result, indent=2))
    else:
        annotation_path = args.annotation or out / "deepseek_annotation.json"
        if args.annotation:
            annotation = json.loads(annotation_path.read_text())
            if args.refine_annotation:
                annotation = refine_from_crop(head_path, annotation, out)
                (out / "deepseek_refined_annotation.json").write_text(json.dumps(annotation, indent=2))
        else:
            annotation = annotate(head_path)
            annotation_path.write_text(json.dumps(annotation, indent=2))
        plan = reconstruct(annotation, K, T, table_z)
        # The wrist of this arm cannot reach a straight-down grasp without sitting on
        # joint-5's +/-pi singularity, so the executed grasp approaches horizontally
        # from the side opposite the handle and closes across the handle diameter.
        plan["grasp_orientation"] = grasp_orientation(plan["grasp_radial_world_xy"]).tolist()
        plan["approach"] = "vertical from above; jaws close across the diameter perpendicular to the handle"
        plan.update(calibration)
        plan["model"] = "DeepSeek-V4.1-Flash"
        plan["target"] = annotation["target"]
        (out / "visual_plan.json").write_text(json.dumps(plan, indent=2))
        save_overlay(head_path, annotation, plan, out / "head_plan_overlay.png")
        print("VISUAL_PLAN", json.dumps(plan, ensure_ascii=False), flush=True)
        if args.observe_only:
            result = {"status": "visual_plan_validated", "arm_motion": False, "grasp_attempted": False}
            (out / "stage1_result.json").write_text(json.dumps(result, indent=2))
        else:
            from scripts.hang_mugs_grasp.control import X5TipController

            # Object poses below are a hold-out success oracle, never inputs to the plan
            # or controller. The physical mug remains dynamic throughout the grasp.
            def cup_pose(label):
                lm = env.scene_manager.layout_manager
                instance = lm.get_instance_name(label=label, env_idx=0)
                position, quaternion = lm.get_instance_pose(inst_name=instance, env_idx=0)
                if hasattr(position, "detach"):
                    position = position.detach().cpu().numpy()
                    quaternion = quaternion.detach().cpu().numpy()
                return np.asarray(position).reshape(-1)[:3], np.asarray(quaternion).reshape(-1)[:4]

            initial_cups = {label: cup_pose(label) for label in ("mug0", "mug1", "mug2")}
            target_label = min(initial_cups, key=lambda label: np.linalg.norm(
                initial_cups[label][0][:2] - np.asarray(plan["base_center_world_m"][:2])))
            oracle = {
                "label": target_label,
                "role": "success verification only; excluded from visual planning and control",
                "initial_position_error_to_perceived_base_m": float(np.linalg.norm(
                    initial_cups[target_label][0][:2] - np.asarray(plan["base_center_world_m"][:2]))),
                "initial_position_world_m": initial_cups[target_label][0].tolist(),
                "initial_quaternion_wxyz": initial_cups[target_label][1].tolist(),
            }
            (out / "success_oracle_initial.json").write_text(json.dumps(oracle, indent=2))
            if not args.no_video:
                from scripts.insert_key_grasp.recording import ExecutionRecorder

                recorder = ExecutionRecorder(
                    env, out, float(cfg.sim.dt) * int(cfg.sim.decimation), args.video_fps)
                env.execution_recorder = recorder
                recorder.capture("initial")
                print("VIDEO", out / "execution.mp4", flush=True)
            controller = X5TipController(env, "left_arm", out)
            initial_tip, initial_rotation = controller.tip_pose()
            oracle["initial_cup_in_tip_m"] = (initial_rotation.T @ (
                initial_cups[target_label][0] - initial_tip)).tolist()
            grasp_tip = np.asarray(plan["grasp_tip_world_m"])
            orientation = np.asarray(plan["grasp_orientation"])
            oracle["grasp_contact_points_world_m"] = plan["grasp_contact_points_world_m"]
            oracle["grasp_tip_world_m"] = grasp_tip.tolist()
            # This mug sits near the workspace boundary: a straight-up hover above
            # ~0.08 m and a vertical 0.12 m lift are both unreachable, so the
            # approach is short and the lift retracts toward the arm base as it rises.
            hover = grasp_tip + [0, 0, 0.07]
            if recorder is not None:
                recorder.set_phase("open gripper hover", hover)
            controller.move_tip(hover, orientation, "open_gripper_hover")
            if recorder is not None:
                recorder.set_phase("descend around mug body", grasp_tip)
            controller.move_tip(grasp_tip, orientation, "descend_around_mug_body")
            if recorder is not None:
                recorder.set_phase("close until contact")
            closure = controller.close_until_contact()
            oracle["closure"] = closure
            closed_tip, closed_rotation = controller.tip_pose()
            oracle["closed_cup_in_tip_m"] = (closed_rotation.T @ (
                cup_pose(target_label)[0] - closed_tip)).tolist()
            grip = closure["commanded_finger_position_m"]
            to_base = np.asarray([-0.3, -0.45]) - grasp_tip[:2]
            to_base = to_base / np.linalg.norm(to_base)
            lift = grasp_tip.copy()
            lift[:2] += to_base * 0.08
            lift[2] += 0.12
            if recorder is not None:
                recorder.set_phase("physical lift", lift)
            controller.move_tip(lift, orientation, "physical_lift_12cm", gripper=grip)
            controller.step(env.robot_manager.get_joint(controller.robot)[0], grip, count=150)
            final_cup_position, final_cup_quaternion = cup_pose(target_label)
            final_tip, final_rotation = controller.tip_pose()
            final_cup_in_tip = final_rotation.T @ (final_cup_position - final_tip)
            lift_delta = float(final_cup_position[2] - initial_cups[target_label][0][2])
            relative_error = float(np.linalg.norm(final_cup_in_tip - oracle["initial_cup_in_tip_m"]))
            stable_grasp = bool(lift_delta >= 0.06 and relative_error <= 0.025)
            wait_for_latest_cameras(env, capture_manager=env.capture_manager, min_passes=8, max_passes=32)
            images = env.capture_manager.step(env_ids=[0])
            for camera_index, camera_name in enumerate(cm.camera_names[0]):
                Image.fromarray(images[camera_index]["rgb"][0]["data"][:, :, :3]).save(
                    out / f"lifted_{camera_name}.png")
            result = {
                "status": "stable_physical_body_grasp" if stable_grasp else "grasp_not_verified",
                "success": stable_grasp,
                "arm_motion": True,
                "grasp_attempted": True,
                "mug_pose_teleport_or_attachment_used": False,
                "lift_delta_m": lift_delta,
                "cup_in_tip_relative_error_m": relative_error,
                "final_cup_position_world_m": final_cup_position.tolist(),
                "final_cup_quaternion_wxyz": final_cup_quaternion.tolist(),
                "final_tip_world_m": final_tip.tolist(),
                "final_cup_in_tip_m": final_cup_in_tip.tolist(),
                "arm_joints_rad": env.robot_manager.get_joint(controller.robot)[0].tolist(),
                "gripper_joints_rad": controller.arm.data.joint_pos[
                    0, controller.gripper_ids].detach().cpu().numpy().tolist(),
                "success_oracle": oracle,
                "motion_commands": controller.commands,
                "next_stage": "hold this pose; use the matching left wrist image for handle visual servoing",
            }
            (out / "stage1_result.json").write_text(json.dumps(result, indent=2))
            print("STAGE1_RESULT", json.dumps(result, ensure_ascii=False), flush=True)
            if recorder is not None:
                recorder.close("stable_grasp" if stable_grasp else "grasp_not_verified")
                print("VIDEO_SAVED", out / "execution.mp4", flush=True)
                recorder = None
            if not stable_grasp:
                raise RuntimeError("Physical lift verification failed; see stage1_result.json")
    env.close()
except BaseException:
    import os
    import traceback
    if recorder is not None:
        try:
            recorder.close("failed")
        except Exception:
            traceback.print_exc()
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
finally:
    print("CLOSING_APP", flush=True)
    app.close()
