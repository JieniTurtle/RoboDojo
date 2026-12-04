"""Vision-only insertion stage: resume run4's hold state and push the handle over a branch.

No object ground truth is used for control. The head view steers the bottom of the
handle towards the branch, while the left wrist view aligns the branch tip with the
midpoint of the handle mask's y range. The checkpoint is only used to restore the scene.
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--state", type=Path, required=True, help="final_state.json from the grasp stage")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--output-dir", type=Path, default=Path("outputs/hang_mugs_insert/seed0"))
parser.add_argument("--approach-step", type=float, default=0.02)
parser.add_argument("--approach-target", type=float, default=0.032, help="estimated gap (m) at which the head approach stops")
parser.add_argument("--max-approach-iters", type=int, default=6)
parser.add_argument("--insert-step", type=float, default=0.01)
parser.add_argument("--max-insert-iters", type=int, default=8)
parser.add_argument("--wrist-tolerance-px", type=float, default=6.0)
parser.add_argument("--max-wrist-iters", type=int, default=10)
parser.add_argument("--extra-squeeze", type=float, default=0.002,
                    help="Press this far past the measured contact when restoring the hold")
parser.add_argument("--sam2-device", choices=("cuda:0", "cpu"), default="cuda:0")
parser.add_argument("--review-boxes", action="store_true", help="Wait for RGB-only box annotations in the output directory")
parser.add_argument("--review-timeout", type=float, default=180, help="Seconds to wait for each reviewed box")
parser.add_argument("--video-fps", type=int, choices=(10, 25, 50), default=25)
parser.add_argument("--no-video", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

add_zero_delay_kit_args(args)
app = AppLauncher(args).app
recorder = None


try:
    import numpy as np
    from omegaconf import OmegaConf
    from PIL import Image, ImageDraw

    from env.camera_manager.capture.render_sync import wait_for_latest_cameras
    from env.seed_manager.seed_manager import SeedManager
    from scripts.hang_mugs_grasp.control import X5TipController
    from scripts.hang_mugs_grasp.insert_vision import (
        backproject, branch_end, mask_bottom_point, mask_centroid, mask_y_range)
    from scripts.hang_mugs_grasp.sam2_client import Sam2Worker
    from scripts.hang_mugs_grasp.stage_state import restore_state
    from scripts.hang_mugs_grasp.vlm_bbox import (
        request_boxes, sam2_prompts, validate_boxes)
    from task.RoboDojo.tasks.hang_mugs import hang_mugs
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    state_payload = json.loads(args.state.read_text())
    saved_seed = int(state_payload.get("plan", {}).get("seed", args.seed))
    if saved_seed != args.seed:
        print("RESTORE_SEED_OVERRIDE", saved_seed, "was", args.seed, flush=True)
        args.seed = saved_seed

    out = args.output_dir.resolve()
    if out.exists():
        index = 2
        while (out.parent / f"{out.name}_run{index}").exists():
            index += 1
        out = out.parent / f"{out.name}_run{index}"
        print("OUTPUT_DIR_REUSED_SUFFIX", out, flush=True)
    out.mkdir(parents=True, exist_ok=False)
    frames_dir = out / "frames"
    frames_dir.mkdir()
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
    lm = env.scene_manager.layout_manager
    lm.set_saved_layout(0, seeds.get_seed_scene_info(args.seed))
    env.reset(seed=[args.seed])
    env.scene_manager.apply_saved_poses(env_idx_list=[0])
    env.success = [True]
    env.end_flag = [False]
    env.robot_manager.set_origin_endpose()
    env.robot_manager.set_robot_init_state()
    for _ in range(30):
        env.sim_step(render=False)
    if state_payload["holding_arm"] != "left_arm":
        raise ValueError("The left wrist insertion requires a saved left-arm grasp")
    controller = X5TipController(env, "left_arm", out)
    # The saved gripper command was far past the blocked finger position, so replaying
    # it re-applies a very large squeeze and ejects the mug. Restore presses only
    # ``--extra-squeeze`` beyond the measured contact instead.
    controller.arm.write_joint_stiffness_to_sim(3000.0, joint_ids=controller.gripper_ids)
    controller.arm.write_joint_damping_to_sim(250.0, joint_ids=controller.gripper_ids)
    state, summary = restore_state(args.state, env, tip_pose=None,
                                   gripper_margin=float(args.extra_squeeze))
    saved_fingers = np.asarray(state["gripper_joint_position"], dtype=float)
    grip = float(np.min(saved_fingers)) - float(args.extra_squeeze)
    if np.any(controller.finger_positions() < saved_fingers - 0.75 * args.extra_squeeze):
        raise RuntimeError("Left fingers lost contact while restoring the grasp")
    print("RESTORED", json.dumps(summary), flush=True)
    print("GRIP_PRESSURE", json.dumps({"achieved": float(np.max(controller.finger_positions())),
                                       "commanded": grip,
                                       "margin": float(args.extra_squeeze)}), flush=True)

    if not args.no_video:
        from scripts.insert_key_grasp.recording import ExecutionRecorder

        recorder = ExecutionRecorder(env, out, float(cfg.sim.dt) * int(cfg.sim.decimation), args.video_fps)
        env.execution_recorder = recorder
        recorder.capture("resumed hold")

    cm = env.camera_manager
    names = cm.camera_names[0]
    head_id = names.index("cam_head")
    head_K = np.asarray(cm.get_camera_intrinsics(head_id, 0), dtype=float)
    head_T = np.asarray(cm.get_camera_extrinsics(head_id, 0), dtype=float)

    frame_index = {"value": 0}

    def move_holding(target, rotation, label):
        controller.move_tip(target, rotation, label, gripper=grip)
        if np.any(controller.finger_positions() <= grip + 0.25 * args.extra_squeeze):
            raise RuntimeError(f"{label}: left fingers lost grasp contact")

    def capture(view, camera_name):
        wait_for_latest_cameras(env, capture_manager=env.capture_manager, min_passes=6, max_passes=32)
        batch = env.capture_manager.step(env_ids=[0])
        index = names.index(camera_name)
        pixels = np.asarray(batch[index]["rgb"][0]["data"][:, :, :3]).copy()
        frame_index["value"] += 1
        path = frames_dir / f"{frame_index['value']:03d}_{view}.png"
        Image.fromarray(pixels).save(path)
        return path

    # ------------------------------------------------------------ VLM + SAM2 per frame
    # Tracking across arm motion lost the small handle mask, so every step re-detects
    # with the vision model and seeds a fresh SAM2 stream. Slower, but each measurement
    # is independent of the previous one.
    worker = Sam2Worker(device=args.sam2_device, timeout=900)
    stream_counter = {"n": 0}

    def segment(view, image_path, boxes, object_names):
        prompts = sam2_prompts({k: boxes[k] for k in object_names}, list(Image.open(image_path).size), object_names)
        stream_counter["n"] += 1
        stream = f"{view}_{stream_counter['n']}"
        folder = out / f"sam2_{stream}"
        result = worker.segment(image_path, prompts, folder, stream=stream, mode="masks")
        masks = {}
        for ident, name in enumerate(object_names, start=1):
            path = folder / f"mask_{ident}.png"
            if path.is_file():
                masks[name] = np.asarray(Image.open(path)) > 127
        print("MASKS", view, {k: int(v.sum()) for k, v in masks.items()},
              json.dumps(result.get("areas", {})), flush=True)
        return masks, folder, result

    def detect(view_kind, image_path, object_names, minimum):
        if args.review_boxes:
            annotation = out / f"review_{image_path.stem}.json"
            print("AWAITING_BOXES", image_path, annotation, flush=True)
            deadline = time.monotonic() + args.review_timeout
            while not annotation.is_file():
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"No RGB annotation received for {image_path}")
                time.sleep(0.25)
            answer = json.loads(annotation.read_text())
            with Image.open(image_path) as image:
                answer.update(image_size=list(image.size), view=view_kind)
        else:
            answer = request_boxes(view_kind, image_path)
        (out / f"boxes_{view_kind}_{frame_index['value']:03d}.json").write_text(json.dumps(answer, indent=2))
        boxes = validate_boxes(answer, allow_invisible=True)
        missing = [name for name in object_names if name not in boxes]
        if missing:
            raise RuntimeError(f"{view_kind}: vision model returned no box for {missing}")
        masks, folder, _ = segment(view_kind, image_path, boxes, object_names)
        thin = {name: int(masks[name].sum()) if name in masks else 0 for name in object_names
                if name not in masks or masks[name].sum() < minimum}
        if thin:
            raise RuntimeError(f"{view_kind}: mask too small {thin}")
        return masks, boxes, folder

    def save_overlay(image_path, masks, path, *, alignment=None):
        image = Image.open(image_path).convert("RGB")
        overlay = np.asarray(image).astype(float)
        colours = {"mug": [255, 190, 0], "mug_handle": [0, 230, 100], "branch": [50, 140, 255]}
        drawn = False
        for name, mask in masks.items():
            if mask is None or not mask.any():
                continue
            drawn = True
            colour = np.array(colours.get(name, [255, 255, 255]))
            overlay[mask] = overlay[mask] * 0.55 + colour * 0.45
        rendered = Image.fromarray(overlay.astype("uint8"))
        draw = ImageDraw.Draw(rendered)
        for name, mask in masks.items():
            if mask is None or not mask.any():
                continue
            ys, xs = np.nonzero(mask)
            draw.rectangle((xs.min(), ys.min(), xs.max(), ys.max()), outline=(255, 255, 255), width=1)
            draw.text((xs.min() + 2, max(0, ys.min() - 11)), name, fill=(255, 255, 0))
        if alignment is not None:
            target_y, branch_tip = alignment
            draw.line((0, target_y, image.width - 1, target_y), fill=(0, 230, 100), width=2)
            tip_x, tip_y = branch_tip
            draw.ellipse((tip_x - 4, tip_y - 4, tip_x + 4, tip_y + 4), fill=(50, 140, 255))
        if drawn or path.exists():
            rendered.save(path)

    # ------------------------------------------------------------ head approach
    head_image = capture("head_approach", "cam_head")
    masks, _, _ = detect("head_hold", head_image, ("mug", "mug_handle", "branch"), minimum=40)
    approach_log = []
    for iteration in range(args.max_approach_iters + 1):
        handle_px = mask_bottom_point(masks["mug_handle"])
        branch_px = branch_end(masks["branch"], handle_px)
        save_overlay(head_image, masks, out / f"head_approach_masks_{iteration:02d}.png",
                     alignment=(handle_px[1], branch_px))
        tip, rotation = controller.tip_pose()
        handle_world = backproject(handle_px, head_K, head_T, float(tip[2]))
        branch_world = backproject(branch_px, head_K, head_T, float(tip[2]))
        delta = branch_world[:2] - handle_world[:2]
        gap = float(np.linalg.norm(delta))
        entry = {"iteration": iteration, "gap_world_m": gap,
                 "handle_bottom_px": handle_px.tolist(), "branch_tip_px": branch_px.tolist(),
                 "tip": tip.tolist()}
        print("APPROACH", json.dumps(entry), flush=True)
        approach_log.append(entry)
        if gap <= args.approach_target:
            print("APPROACH_DONE", round(gap, 4), flush=True)
            break
        if iteration == args.max_approach_iters:
            raise RuntimeError("Head-camera approach did not converge")
        direction = delta / max(gap, 1e-6)
        step = direction * min(args.approach_step, 0.5 * gap)
        target = tip.copy()
        target[:2] += step
        move_holding(target, rotation, f"approach_{iteration}")
        head_image = capture("head_approach", "cam_head")
        masks, _, _ = detect("head_hold", head_image, ("mug", "mug_handle", "branch"), minimum=40)

    # ------------------------------------------------------------ wrist alignment
    wrist_log = []
    slope = None
    last_sample = None
    for iteration in range(args.max_wrist_iters + 1):
        image = capture("wrist_align", "cam_left_wrist")
        wrist_masks, _, _ = detect("left_wrist_insert", image, ("mug_handle", "branch"), minimum=20)
        handle_y0, handle_y1 = mask_y_range(wrist_masks["mug_handle"])
        handle_center_y = 0.5 * (handle_y0 + handle_y1)
        branch_tip = branch_end(wrist_masks["branch"], mask_centroid(wrist_masks["mug_handle"]))
        error = float(branch_tip[1] - handle_center_y)
        save_overlay(image, wrist_masks, out / f"wrist_align_masks_{iteration:02d}.png",
                     alignment=(handle_center_y, branch_tip))
        entry = {"iteration": iteration, "branch_tip_px": branch_tip.tolist(),
                 "handle_y_range_px": [handle_y0, handle_y1],
                 "handle_y_center_px": handle_center_y, "error_px": error}
        print("WRIST_ALIGN", json.dumps(entry), flush=True)
        wrist_log.append(entry)
        if handle_y0 <= branch_tip[1] <= handle_y1 and abs(error) <= args.wrist_tolerance_px:
            print("WRIST_ALIGN_DONE", flush=True)
            break
        if iteration == args.max_wrist_iters:
            raise RuntimeError("Branch tip did not converge to the handle mask's y centre")
        tip, rotation = controller.tip_pose()
        if last_sample is not None:
            last_z, last_error = last_sample
            measured_z = tip[2] - last_z
            if abs(measured_z) >= 0.001 and abs(error - last_error) >= 2.0:
                slope = (error - last_error) / measured_z
        if iteration and slope is None:
            raise RuntimeError("Wrist pixel error did not respond to the height probe")
        last_sample = (tip[2], error)
        target = tip.copy()
        correction = 0.006 if slope is None else -0.8 * error / slope
        target[2] += float(np.copysign(np.clip(abs(correction), 0.003, 0.012), correction))
        move_holding(target, rotation, f"wrist_align_{iteration}")

    # ------------------------------------------------------------ insert
    insert_log = []
    for iteration in range(args.max_insert_iters + 1):
        image = capture("insert", "cam_head")
        masks, _, _ = detect("head_hold", image, ("mug", "mug_handle", "branch"), minimum=40)
        handle_px = mask_bottom_point(masks["mug_handle"])
        branch_px = mask_centroid(masks["branch"])
        save_overlay(image, masks, out / f"insert_masks_{iteration:02d}.png",
                     alignment=(handle_px[1], branch_px))
        tip, rotation = controller.tip_pose()
        handle_world = backproject(handle_px, head_K, head_T, float(tip[2]))
        branch_world = backproject(branch_px, head_K, head_T, float(tip[2]))
        delta = branch_world[:2] - handle_world[:2]
        gap = float(np.linalg.norm(delta))
        gap_px = float(np.linalg.norm(branch_px - handle_px))
        entry = {"iteration": iteration, "gap_world_m": gap, "gap_px": gap_px,
                 "handle_bottom_px": handle_px.tolist(), "branch_target_px": branch_px.tolist(),
                 "tip": tip.tolist()}
        print("INSERT", json.dumps(entry), flush=True)
        insert_log.append(entry)
        if gap_px <= 12 or gap <= 0.008:
            if not iteration:
                raise RuntimeError("Head masks overlap before insertion; no insertion confirmed")
            print("INSERT_REACHED", json.dumps({"gap_px": gap_px, "gap_world_m": gap}), flush=True)
            break
        if iteration == args.max_insert_iters:
            raise RuntimeError("Insertion did not reach the head-camera target")
        if iteration >= 2 and gap_px >= min(sample["gap_px"] for sample in insert_log[-3:-1]) - 1:
            raise RuntimeError("Head-camera insertion gap stalled; stopping without releasing the mug")
        target = tip.copy()
        target[:2] += (delta / max(gap, 1e-6)) * min(args.insert_step, gap)
        move_holding(target, rotation, f"insert_{iteration}")

    final_image = capture("final", "cam_head")
    final_wrist = capture("final", "cam_left_wrist")
    if recorder is not None:
        recorder.capture("insert done")
        recorder.close("insert_done")
        print("VIDEO_SAVED", out / "execution.mp4", flush=True)
        recorder = None

    result = {
        "status": "vision_target_reached_holding",
        "truth_used_for_control": False,
        "state_source": str(args.state),
        "restore": summary,
        "approach": approach_log,
        "wrist_alignment": wrist_log,
        "insert": insert_log,
        "gripper_released": False,
        "final_images": [str(final_image), str(final_wrist)],
        "video": str(out / "execution.mp4"),
    }
    (out / "insert_result.json").write_text(json.dumps(result, indent=2))
    print("INSERT_RESULT", json.dumps({k: result[k] for k in ("status", "truth_used_for_control")}), flush=True)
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
