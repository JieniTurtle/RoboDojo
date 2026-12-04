"""Truth-based first stage of hang_mugs: rim grasp, carry, stop beside a rack branch.

This stage is allowed to read ground-truth object poses. It grasps a mug across the
body diameter at rim height (the jaw axis stays perpendicular to the handle), lifts
it, and parks it in front of a rack branch with the handle facing the branch, ready
for the insertion stage. The mug stays a dynamic rigid body: nothing is attached,
teleported or frozen.
"""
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
parser.add_argument("--output-dir", type=Path, default=Path("outputs/hang_mugs_truth/seed0"))
parser.add_argument("--arm", default="auto", choices=("auto", "left_arm", "right_arm"))
parser.add_argument("--no-video", action="store_true")
parser.add_argument("--video-fps", type=int, choices=(10, 25, 50), default=25)
parser.add_argument("--restore", type=Path, help="Restore a saved final_state.json and hold")
parser.add_argument("--min-preinsert-offset", type=float, default=0.10,
                    help="Stay at least this far from the branch; never insert")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

add_zero_delay_kit_args(args)
app = AppLauncher(args).app
recorder = None


class RestoreComplete(Exception):
    """Raised when a --restore run has finished holding the saved pose."""

try:
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from PIL import Image
    from scipy.spatial.transform import Rotation

    from env.camera_manager.capture.render_sync import wait_for_latest_cameras
    from env.seed_manager.seed_manager import SeedManager
    from scripts.hang_mugs_grasp.control import X5TipController, grasp_orientation
    from scripts.hang_mugs_grasp.perception import fit_cylinder_from_points, hang_pose_from_support
    from task.RoboDojo.tasks.hang_mugs import hang_mugs
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    out = args.output_dir.resolve()
    if out.exists():
        index = 2
        while (out.parent / f"{out.name}_run{index}").exists():
            index += 1
        out = out.parent / f"{out.name}_run{index}"
        print("OUTPUT_DIR_REUSED_SUFFIX", out, flush=True)
    out.mkdir(parents=True, exist_ok=False)
    print("OUTPUT_DIR", out, flush=True)

    restore_payload = None
    if args.restore:
        if not args.restore.is_file():
            raise FileNotFoundError(f"--restore needs an existing state file: {args.restore}")
        restore_payload = json.loads(args.restore.read_text())
        restored_seed = int(restore_payload.get("plan", {}).get("seed", args.seed))
        if restored_seed != args.seed:
            print("RESTORE_SEED_OVERRIDE", restored_seed, "was", args.seed, flush=True)
            args.seed = restored_seed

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
    lm = env.scene_manager.layout_manager
    lm.set_saved_layout(0, seeds.get_seed_scene_info(args.seed))
    env.reset(seed=[args.seed])
    env.scene_manager.apply_saved_poses(env_idx_list=[0])
    env.success = [True]
    env.end_flag = [False]
    lm.check_layout_stability(env)
    env.robot_manager.set_origin_endpose()
    env.robot_manager.set_robot_init_state()
    for _ in range(30):
        env.sim_step(render=False)
    table_z = float(cfg.scene.Table.default_pos[2] + cfg.scene.Table.scale[2] / 2)

    def pose_to_mat(position, quaternion_wxyz):
        mat = np.eye(4)
        mat[:3, :3] = Rotation.from_quat(np.r_[quaternion_wxyz[1:], quaternion_wxyz[0]]).as_matrix()
        mat[:3, 3] = position
        return mat

    def instance_pose(label):
        name = lm.get_instance_name(env_idx=0, label=label)
        position, quaternion = lm.get_instance_pose(env_idx=0, inst_name=name)
        if hasattr(position, "detach"):
            position = position.detach().cpu().numpy()
            quaternion = quaternion.detach().cpu().numpy()
        return np.asarray(position, float).reshape(-1)[:3], np.asarray(quaternion, float).reshape(-1)[:4]

    def body_geometry(label):
        """Body circle/height of one mug from its own mesh, independent of the rigid origin."""
        name = lm.get_instance_name(env_idx=0, label=label)
        obj = lm.get_scene_object(env_idx=0, inst_name=name)
        points, _, _, _ = obj.sample_mesh_vertices()
        points = np.asarray(points, float).copy()
        origin = env.scene_manager.env_origins[0]
        if hasattr(origin, "detach"):
            origin = origin.detach().cpu().numpy()
        points[:, :3] -= np.asarray(origin, float).reshape(-1)[:3]
        geometry = fit_cylinder_from_points(points)
        # The jaws contact the wall close to the rim, where mugs often flare, so the
        # closing width is taken from a narrow band just under the top.
        near_top = fit_cylinder_from_points(points, 0.72, 0.92)
        geometry["radius_top"] = near_top["radius"]
        return geometry

    def handle_direction(label):
        name = lm.get_instance_name(env_idx=0, label=label)
        metadata = lm.get_instance_metadata(env_idx=0, inst_name=name)
        points = lm.get_functional_points(tag="handle", type="active", config=metadata, ret="list",
                                          obj_name=name, env_idx=0)
        position, _ = instance_pose(label)
        if not points:
            return None, None
        handle = np.asarray(points[0][:3], float)
        direction = handle[:2] - position[:2]
        norm = np.linalg.norm(direction)
        if norm < 0.005:
            return handle, None
        return handle, direction / norm

    # ---------------------------------------------------------------- restore mode
    if restore_payload is not None:
        from scripts.hang_mugs_grasp.stage_state import restore_state

        arm_name = restore_payload["holding_arm"]
        controller = X5TipController(env, arm_name, out)
        state, summary = restore_state(args.restore, env, lambda robot: controller.tip_pose())
        print("RESTORED", json.dumps(summary), flush=True)
        if not args.no_video:
            from scripts.insert_key_grasp.recording import ExecutionRecorder

            recorder = ExecutionRecorder(env, out, float(cfg.sim.dt) * int(cfg.sim.decimation),
                                         args.video_fps)
            env.execution_recorder = recorder
            recorder.capture("restored hold")
        grip_hold = float(np.max(controller.finger_positions()))
        for _ in range(200):
            controller.step(env.robot_manager.get_joint(controller.robot)[0], grip_hold, count=1)
        wait_for_latest_cameras(env, capture_manager=env.capture_manager, min_passes=8, max_passes=32)
        images = env.capture_manager.step(env_ids=[0])
        frames = {}
        for camera_index, camera_name in enumerate(env.camera_manager.camera_names[0]):
            frame = Image.fromarray(np.asarray(images[camera_index]["rgb"][0]["data"][:, :, :3]).copy())
            frame.save(out / f"restored_{camera_name}.png")
            frames[camera_name] = frame
        if frames:
            width, height = next(iter(frames.values())).size
            canvas = Image.new("RGB", (width * len(frames), height + 26), (20, 20, 20))
            from PIL import ImageDraw

            draw = ImageDraw.Draw(canvas)
            for panel, (name, frame) in enumerate(frames.items()):
                canvas.paste(frame, (panel * width, 26))
                draw.text((panel * width + 8, 6), name, fill="white")
            canvas.save(out / "restored_view.png")
        if recorder is not None:
            recorder.close("restored_hold")
            print("VIDEO_SAVED", out / "execution.mp4", flush=True)
            recorder = None
        (out / "restore_result.json").write_text(json.dumps({
            "status": "restored_hold", "source_state": str(args.restore), **summary}, indent=2))
        print("RESTORE_RESULT", json.dumps(summary), flush=True)
        raise RestoreComplete()

    # ------------------------------------------------- rack branches (needed early)
    rack_name = lm.get_instance_name(env_idx=0, label="cup_holder")
    # Geometry.get_state mixes a CPU pose tensor with the object's env_origin, which
    # lives on the GPU. Convert it to numpy so the relative subtraction stays on CPU.
    rack_object = lm.get_scene_object(env_idx=0, inst_name=rack_name)
    if hasattr(rack_object, "env_origin") and hasattr(rack_object.env_origin, "detach"):
        rack_object.env_origin = rack_object.env_origin.detach().cpu().numpy()
    rack_metadata = lm.get_instance_metadata(env_idx=0, inst_name=rack_name)
    supports = lm.get_functional_points(tag="handle_support_point", type="passive", config=rack_metadata,
                                        ret="list", obj_name=rack_name, env_idx=0)
    print("SUPPORTS", len(supports), flush=True)
    if not supports:
        raise RuntimeError("Rack exposes no handle_support_point; cannot build a pre-insert pose")
    loop_in_mug = np.array([0.059, 0.0, 0.0145])

    # ------------------------------------------- choose arm, mug and pre-insert pose
    rack_position = np.asarray(supports[0][:3], float)
    arm_bases = {"left_arm": np.array([-0.3, -0.45]), "right_arm": np.array([0.3, -0.45])}
    by_proximity = sorted(arm_bases, key=lambda a: float(np.linalg.norm(arm_bases[a] - rack_position[:2])))
    arm_order = (by_proximity if args.arm == "auto"
                 else [args.arm] + [a for a in by_proximity if a != args.arm])
    print("ARM_ORDER", arm_order, flush=True)
    selection = None
    controller = None
    for arm_name in arm_order:
        candidate_controller = X5TipController(env, arm_name, out)
        base_position = candidate_controller.root_pose()[:3]
        print("ARM_BASE", arm_name, np.round(base_position, 4).tolist(), flush=True)
        options = []
        for label in ("mug0", "mug1", "mug2"):
            geometry = body_geometry(label)
            position, quaternion = instance_pose(label)
            _, handle_xy = handle_direction(label)
            if handle_xy is None:
                yaw = Rotation.from_quat(np.r_[quaternion[1:], quaternion[0]]).as_euler("xyz")[2]
                handle_xy = np.array([np.cos(yaw), np.sin(yaw)])
            radial = np.array([-handle_xy[1], handle_xy[0]])
            centre = np.r_[geometry["centre_xy"], 0.0]
            tip = np.r_[centre[:2], geometry["top_z"] - 0.020]
            orientation = grasp_orientation(radial)
            residual, _ = candidate_controller.can_reach(tip, orientation, trials=80)
            distance = float(np.linalg.norm(centre[:2] - base_position[:2]))
            print("CANDIDATE", arm_name, label, "distance", round(distance, 3),
                  "radius", round(geometry["radius"], 4), "top", round(geometry["top_z"], 4),
                  "ik_residual", round(residual, 5), flush=True)
            if residual >= 1e-3:
                continue
            # Estimate the mug-in-gripper transform from truth before touching anything,
            # so the pre-insert pose can be validated in advance.
            grasp_matrix = np.eye(4)
            grasp_matrix[:3, :3] = orientation
            grasp_matrix[:3, 3] = tip
            mug_in_tip_guess = np.linalg.inv(grasp_matrix) @ pose_to_mat(position, quaternion)
            placements_try = []
            for index, support in enumerate(supports):
                support_matrix = pose_to_mat(np.asarray(support[:3], float), np.asarray(support[3:], float))
                hang = hang_pose_from_support(support_matrix, loop_in_mug)
                directions = [support_matrix[:3, 2], -support_matrix[:3, 2],
                              support_matrix[:3, 0], -support_matrix[:3, 0]]
                for offset in (0.12, 0.10):
                    if offset < args.min_preinsert_offset:
                        continue
                    for direction in directions:
                        mug_target = hang_pose_from_support(support_matrix, loop_in_mug, direction, offset)
                        tip_target = mug_target @ np.linalg.inv(mug_in_tip_guess)
                        place_residual, _ = candidate_controller.can_reach(
                            tip_target[:3, 3], tip_target[:3, :3], trials=30)
                        placements_try.append({"support": index, "offset": offset,
                                               "direction": direction.tolist(),
                                               "residual": place_residual,
                                               "mug_target": mug_target.tolist(),
                                               "tip": tip_target[:3, 3].tolist(),
                                               "orientation": tip_target[:3, :3].tolist()})
            feasible = [item for item in placements_try if item["residual"] < 1e-3]
            print("PLACEMENT_OPTIONS", arm_name, label, "feasible", len(feasible),
                  "best", round(min([i["residual"] for i in placements_try], default=9), 5), flush=True)
            if feasible:
                options.append({"label": label, "geometry": geometry, "tip": tip,
                                "orientation": orientation, "radial": radial,
                                "distance": distance, "placements": feasible})
        if options:
            chosen_option = min(options, key=lambda item: item["distance"])
            selection = chosen_option
            controller = candidate_controller
            print("SELECTED_ARM", arm_name, "MUG", chosen_option["label"], flush=True)
            break
        print("ARM_REJECTED", arm_name, "no mug with a feasible grasp and pre-insert pose", flush=True)

    if selection is None or controller is None:
        raise RuntimeError("No arm/mug/pre-insert combination is reachable")
    target = selection
    label = target["label"]
    base_position = controller.root_pose()[:3]

    # ---------------------------------------------------------------- recording
    if not args.no_video:
        from scripts.insert_key_grasp.recording import ExecutionRecorder

        recorder = ExecutionRecorder(env, out, float(cfg.sim.dt) * int(cfg.sim.decimation), args.video_fps)
        env.execution_recorder = recorder
        recorder.capture("initial")
        print("VIDEO", out / "execution.mp4", flush=True)

    # ---------------------------------------------------------------- grasp
    tip = target["tip"]
    orientation = target["orientation"]
    hover_offsets = [0.08, 0.06, 0.05, 0.04]
    hover = None
    for offset in hover_offsets:
        candidate = tip + [0, 0, offset]
        if controller.can_reach(candidate, orientation, trials=40)[0] < 1e-3:
            hover = candidate
            print("HOVER_OFFSET", offset, flush=True)
            break
    if hover is None:
        hover = tip + [0, 0, 0.04]
        print("HOVER_OFFSET fallback 0.04 (not verified)", flush=True)

    if recorder is not None:
        recorder.set_phase("hover above mug", hover)
    controller.move_tip(hover, orientation, "open_gripper_hover")
    if recorder is not None:
        recorder.set_phase("descend to rim", tip)
    controller.move_tip(tip, orientation, "descend_to_rim")
    if recorder is not None:
        recorder.set_phase("close on rim edge")
    # Close to a width derived from the measured mug radius: the finger inner faces
    # sit at +/- (0.0253 + q), so touching a mug of radius r happens at q = r - 0.0253.
    # Inferring "contact" from a stalling finger joint proved unreliable (it fired at
    # a 12 cm gap, so the mug was never held).
    grasp_radius = float(target["geometry"].get("radius_top", target["geometry"]["radius"]))
    contact_finger_position = grasp_radius - 0.0253
    print("GRASP_WIDTH", round(grasp_radius, 4), "contact_q", round(contact_finger_position, 4), flush=True)
    if contact_finger_position > 0.040:
        raise RuntimeError(f"Mug radius {grasp_radius:.3f} m is wider than the gripper can open")
    closure = controller.close_to_width(contact_finger_position, squeeze=0.003)
    grip = closure["commanded_finger_position_m"]
    mug_position, mug_quaternion = instance_pose(label)
    tip_now, rotation_now = controller.tip_pose()
    mug_in_tip = pose_to_mat(mug_position, mug_quaternion)
    mug_in_tip = np.linalg.inv(pose_to_mat(tip_now, Rotation.from_matrix(rotation_now).as_quat()[[3, 0, 1, 2]])) @ mug_in_tip
    print("CLOSURE", json.dumps(closure), flush=True)

    # Lift first so the grasp is proven before the long traverse.
    to_base = base_position[:2] - tip[:2]
    to_base = to_base / np.linalg.norm(to_base)
    lift = None
    for pull, rise in ((0.08, 0.12), (0.06, 0.10), (0.04, 0.08), (0.0, 0.06)):
        candidate = tip.copy()
        candidate[:2] += to_base * pull
        candidate[2] += rise
        if controller.can_reach(candidate, orientation, trials=40)[0] < 1e-3:
            lift = candidate
            print("LIFT", pull, rise, flush=True)
            break
    if lift is None:
        raise RuntimeError("No reachable lift pose above the mug")
    if recorder is not None:
        recorder.set_phase("lift", lift)
    controller.move_tip(lift, orientation, "physical_lift", gripper=grip)
    controller.step(env.robot_manager.get_joint(controller.robot)[0], grip, count=120)
    lifted_position, _ = instance_pose(label)
    rise = float(lifted_position[2] - mug_position[2])
    print("LIFT_RISE", round(rise, 4), flush=True)
    if rise < 0.06:
        raise RuntimeError(f"Mug did not follow the gripper (rise {rise:.3f} m)")

    # ---------------------------------------------------------------- carry to rack
    placements = []
    for index, support in enumerate(supports):
        support_matrix = pose_to_mat(np.asarray(support[:3], float), np.asarray(support[3:], float))
        hang = hang_pose_from_support(support_matrix, loop_in_mug)
        directions = [support_matrix[:3, 2], -support_matrix[:3, 2],
                      support_matrix[:3, 0], -support_matrix[:3, 0]]
        for offset in (0.12, 0.10):
            if offset < args.min_preinsert_offset:
                continue
            for direction in directions:
                mug_target = hang_pose_from_support(support_matrix, loop_in_mug, direction, offset)
                tip_target = mug_target @ np.linalg.inv(mug_in_tip)
                residual, _ = controller.can_reach(tip_target[:3, 3], tip_target[:3, :3], trials=60)
                path_ok, path_worst = False, np.inf
                if residual < 1e-3:
                    path_ok, path_worst, _ = controller.preflight_path(
                        lift, tip_target[:3, 3], orientation, tip_target[:3, :3], spacing=0.04)
                placements.append({"support": index, "offset": offset,
                                   "direction": direction.tolist(), "residual": residual,
                                   "path_ok": bool(path_ok), "path_worst_residual": float(path_worst),
                                   "mug_target": mug_target.tolist(), "tip": tip_target[:3, 3].tolist(),
                                   "orientation": tip_target[:3, :3].tolist()})
    placements.sort(key=lambda item: (not item["path_ok"], item["residual"]))
    print("PLACEMENT_CANDIDATES", json.dumps([
        {"support": item["support"], "residual": round(item["residual"], 5),
         "path_ok": item["path_ok"], "path_worst": round(item["path_worst_residual"], 5)}
        for item in placements[:6]]), flush=True)
    if not placements or placements[0]["residual"] > 1e-3:
        raise RuntimeError("No reachable pre-insert pose beside the rack")
    chosen = placements[0]

    if recorder is not None:
        recorder.set_phase("carry to rack", chosen["tip"])
    transit = np.asarray(chosen["tip"], float) + [0, 0, 0.10]
    if controller.can_reach(transit, np.asarray(chosen["orientation"]), trials=40)[0] < 1e-3:
        controller.move_tip(transit, np.asarray(chosen["orientation"]), "carry_transit", gripper=grip)
    controller.move_tip(np.asarray(chosen["tip"]), np.asarray(chosen["orientation"]),
                        "carry_to_preinsert", gripper=grip)
    controller.step(env.robot_manager.get_joint(controller.robot)[0], grip, count=120)

    final_position, final_quaternion = instance_pose(label)
    final_tip, final_rotation = controller.tip_pose()
    lift_delta = float(final_position[2] - mug_position[2])
    held = bool(lift_delta > 0.10)
    support_position = np.asarray(supports[chosen["support"]][:3], float)
    distance_to_branch = float(np.linalg.norm(final_position - support_position))
    standoff_ok = bool(distance_to_branch >= args.min_preinsert_offset - 0.03)
    if distance_to_branch < 0.02:
        raise RuntimeError(
            f"Mug ended {distance_to_branch:.3f} m from the branch and is effectively "
            f"inserted; stage 1 must stop with a stand-off")
    target_rotation = np.asarray(chosen["mug_target"], float)[:3, :3]
    actual_rotation = Rotation.from_quat(np.r_[final_quaternion[1:], final_quaternion[0]]).as_matrix()
    hang_rotation_error = float(Rotation.from_matrix(target_rotation @ actual_rotation.T).magnitude())
    ready = bool(held and distance_to_branch <= 0.20 and hang_rotation_error <= 0.45 and standoff_ok)
    wait_for_latest_cameras(env, capture_manager=env.capture_manager, min_passes=8, max_passes=32)
    images = env.capture_manager.step(env_ids=[0])
    frames = {}
    for camera_index, camera_name in enumerate(env.camera_manager.camera_names[0]):
        frame = Image.fromarray(np.asarray(images[camera_index]["rgb"][0]["data"][:, :, :3]).copy())
        frame.save(out / f"preinsert_{camera_name}.png")
        frames[camera_name] = frame
    if frames:
        width, height = next(iter(frames.values())).size
        canvas = Image.new("RGB", (width * len(frames), height + 26), (20, 20, 20))
        from PIL import ImageDraw

        draw = ImageDraw.Draw(canvas)
        for panel, (name, frame) in enumerate(frames.items()):
            canvas.paste(frame, (panel * width, 26))
            draw.text((panel * width + 8, 6), name, fill="white")
        canvas.save(out / "final_view.png")

    from scripts.hang_mugs_grasp.stage_state import save_state

    measurement = {
        "held": held,
        "mug_rise_since_grasp_m": lift_delta,
        "distance_to_branch_m": distance_to_branch,
        "hang_rotation_error_rad": hang_rotation_error,
        "ready_to_insert": ready,
        "standoff_ok": standoff_ok,
        "min_preinsert_offset_m": args.min_preinsert_offset,
        "insertion_performed": False,
    }
    radial = np.asarray(target["radial"], float)
    plan_snapshot = {
        "approach": "vertical rim grasp; jaws close across the diameter perpendicular to the handle",
        "grasp_tip_world_m": np.asarray(tip, float).tolist(),
        "grasp_contact_points_world_m": [
            (np.asarray(tip, float) + np.r_[radial, 0.0] * grasp_radius).tolist(),
            (np.asarray(tip, float) - np.r_[radial, 0.0] * grasp_radius).tolist()],
        "support_index": chosen["support"],
        "preinsert_offset_m": chosen["offset"],
        "seed": args.seed,
    }
    state = save_state(out / "final_state.json", env, controller, label, measurement, plan_snapshot)
    print("FINAL_STATE", out / "final_state.json", flush=True)

    result = {
        "status": ("ready_to_insert" if ready else
                   ("held_but_misaligned" if held else "mug_dropped")),
        "success": ready,
        "insertion_performed": False,
        "saved_state": str(out / "final_state.json"),
        "final_images": [str(out / f"preinsert_{n}.png") for n in frames] + [str(out / "final_view.png")],
        "video": str(out / "execution.mp4"),
        "restore_hint": "from scripts.hang_mugs_grasp.stage_state import restore_state",
        "truth_poses_used": True,
        "mug_pose_teleport_or_attachment_used": False,
        "arm": args.arm,
        "target_mug": label,
        "grasp_tip_world_m": tip.tolist(),
        "grasp_radius_m": target["geometry"]["radius"],
        "grasp_top_z_m": target["geometry"]["top_z"],
        "closure": closure,
        "mug_in_tip": mug_in_tip.tolist(),
        "support_index": chosen["support"],
        "support_position_world_m": support_position.tolist(),
        "preinsert_offset_m": chosen["offset"],
        "final_mug_position_world_m": final_position.tolist(),
        "final_mug_quaternion_wxyz": final_quaternion.tolist(),
        "distance_to_branch_m": distance_to_branch,
        "hang_rotation_error_rad": hang_rotation_error,
        "ready_criteria": {"held": held, "distance_to_branch_m_max": 0.20,
                           "hang_rotation_error_rad_max": 0.45},
        "mug_rise_since_grasp_m": lift_delta,
        "final_tip_world_m": final_tip.tolist(),
        "gripper_joints_rad": controller.arm.data.joint_pos[
            0, controller.gripper_ids].detach().cpu().numpy().tolist(),
        "motion_commands": controller.commands,
        "next_stage": "insert: push the handle loop over the branch, then open the gripper",
    }
    (out / "stage1_result.json").write_text(json.dumps(result, indent=2))
    print("STAGE1_RESULT", json.dumps(result, ensure_ascii=False), flush=True)
    if recorder is not None:
        recorder.close(result["status"])
        print("VIDEO_SAVED", out / "execution.mp4", flush=True)
        recorder = None
    env.close()
except RestoreComplete:
    env.close()
    print("RESTORE_COMPLETE", flush=True)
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
