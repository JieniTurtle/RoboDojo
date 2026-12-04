"""Bounding boxes (DeepSeek-V4.1-Flash) + SAM2 masks for the mug handle and rack branch.

Perception only: this script captures the three cameras, asks the vision model for the
handle/branch boxes, validates them, then runs the isolated SAM2 worker to segment each
box. No arm motion happens here.

Usage:
    python scripts/hang_mugs_grasp/run_bbox_sam2.py --headless --enable_cameras \
        --kit_args '--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera' \
        --seed 0 --output-dir outputs/hang_mugs_bbox/seed0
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
parser.add_argument("--output-dir", type=Path, default=Path("outputs/hang_mugs_bbox/seed0"))
parser.add_argument("--sam2-device", choices=("cuda:0", "cpu"), default="cuda:0")
parser.add_argument("--views", default="head,left_wrist,right_wrist")
parser.add_argument("--no-sam2", action="store_true", help="Stop after the bounding boxes")
parser.add_argument("--endpoint", default=None, help="Override the VLM endpoint")
parser.add_argument("--model", default=None, help="Override the VLM model id")
parser.add_argument("--api-key-env", default=None, help="Credential ref, e.g. DEEPSEEK_API_KEY")
parser.add_argument("--boxes", type=Path,
                    help="JSON {view: {mug,mug_handle,branch}} to skip the vision model")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

add_zero_delay_kit_args(args)
app = AppLauncher(args).app

try:
    import numpy as np
    from omegaconf import OmegaConf
    from PIL import Image, ImageDraw

    from env.camera_manager.capture.render_sync import wait_for_latest_cameras
    from env.seed_manager.seed_manager import SeedManager
    from scripts.hang_mugs_grasp.sam2_client import Sam2Worker
    from scripts.hang_mugs_grasp.vlm_bbox import REQUIRED, request_boxes, sam2_prompts, validate_boxes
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
    for _ in range(30):
        env.sim_step(render=False)

    wait_for_latest_cameras(env, capture_manager=env.capture_manager, min_passes=10, max_passes=32)
    batch = env.capture_manager.step(env_ids=[0])
    names = env.camera_manager.camera_names[0]
    images = {}
    for index, name in enumerate(names):
        pixels = np.asarray(batch[index]["rgb"][0]["data"][:, :, :3]).copy()
        path = out / f"{name}.png"
        Image.fromarray(pixels).save(path)
        images[name] = path
    print("CAPTURED", {name: str(path) for name, path in images.items()}, flush=True)

    view_to_camera = {"head": "cam_head", "left_wrist": "cam_left_wrist", "right_wrist": "cam_right_wrist"}
    supplied = json.loads(args.boxes.read_text()) if args.boxes else {}
    vlm_options = {key: value for key, value in
                   (("endpoint", args.endpoint), ("model", args.model), ("key_env", args.api_key_env))
                   if value}
    results = {}
    for view in args.views.split(","):
        view = view.strip()
        if view not in view_to_camera:
            raise ValueError(f"Unknown view {view}")
        image_path = images[view_to_camera[view]]
        if view in supplied:
            width, height = Image.open(image_path).size
            answer = {"view": view, "image_size": [width, height], "source": "supplied",
                      **supplied[view]}
        else:
            answer = request_boxes(view, image_path, **vlm_options)
        (out / f"bbox_{view}.json").write_text(json.dumps(answer, indent=2))
        boxes = validate_boxes(answer)
        print("BBOX", view, json.dumps(boxes), flush=True)
        results[view] = {"image": str(image_path), "answer": answer, "boxes": boxes}

    if not args.no_sam2:
        worker = Sam2Worker(device=args.sam2_device)
        try:
            for view, entry in results.items():
                camera = view_to_camera[view]
                folder = out / f"sam2_{view}"
                prompts = sam2_prompts(entry["boxes"], entry["answer"]["image_size"], REQUIRED[view])
                try:
                    summary = worker.segment(entry["image"], prompts, folder, stream=camera, mode="masks")
                except Exception as error:  # keep the boxes even if segmentation fails
                    print("SAM2_FAILED", view, error, flush=True)
                    entry["sam2_error"] = str(error)
                    continue
                entry["sam2"] = summary
                entry["sam2_dir"] = str(folder)
                masks_path = folder / "masks_overlay.png"
                if masks_path.is_file():
                    annotated = Image.open(masks_path).convert("RGB")
                    draw = ImageDraw.Draw(annotated)
                    for key, (x1, y1, x2, y2) in entry["boxes"].items():
                        draw.rectangle((x1, y1, x2, y2), outline=(255, 255, 255), width=1)
                        draw.text((x1 + 2, max(0, y1 - 12)), key, fill=(255, 255, 0))
                    annotated.save(out / f"annotated_{view}.png")
                print("SAM2", view, json.dumps(summary), flush=True)
        finally:
            worker.close()

    (out / "bbox_result.json").write_text(json.dumps(results, indent=2))
    print("BBOX_RESULT", out / "bbox_result.json", flush=True)
    env.close()
except BaseException:
    import os
    import traceback
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
finally:
    print("CLOSING_APP", flush=True)
    app.close()
