"""Annotate a head-camera image with manually adjusted boxes (and optionally segment them).

Usage:
    python scripts/hang_mugs_grasp/annotate_head_boxes.py \
        --image outputs/hang_mugs_truth/seed0_run4/preinsert_cam_head.png \
        --boxes outputs/hang_mugs_truth/bbox_run4/user_head_boxes.json \
        --output-dir outputs/hang_mugs_truth/bbox_user

The boxes file is a flat JSON object, for example:
    {"mug": [277, 84, 327, 136], "mug_handle": [307, 93, 328, 124], "branch": [352, 117, 414, 141]}
Only the keys present are drawn/segmented. Add --grid to render a coordinate grid.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--image", type=Path, required=True)
parser.add_argument("--boxes", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--grid", action="store_true", help="Render a labelled coordinate grid")
parser.add_argument("--sam2", action="store_true", help="Also segment the boxes with SAM2")
parser.add_argument("--sam2-device", choices=("cuda:0", "cpu"), default="cpu")
parser.add_argument("--sam2-python", default="/home/squirtle/Desktop/graduation_project/tracker/.venv-sam2/bin/python")
args = parser.parse_args()

from PIL import Image, ImageDraw

from scripts.hang_mugs_grasp.vlm_bbox import sam2_prompts, validate_boxes

COLOURS = {"mug": (0, 255, 255), "mug_handle": (255, 0, 255), "branch": (0, 255, 0)}
IMAGE_NAMES = {"head": "head", "head_hold": "head", "left_wrist": "left_wrist", "right_wrist": "right_wrist"}

image = Image.open(args.image).convert("RGB")
width, height = image.size
raw = json.loads(args.boxes.read_text())
if not isinstance(raw, dict) or not raw:
    raise SystemExit("boxes file must be a non-empty object of name -> [x1,y1,x2,y2]")

boxes = {}
for name, value in raw.items():
    if name not in COLOURS:
        print(f"SKIP unknown box {name}", flush=True)
        continue
    x1, y1, x2, y2 = (float(v) for v in value)
    x1, x2 = sorted((max(0.0, x1), min(width - 1.0, x2)))
    y1, y2 = sorted((max(0.0, y1), min(height - 1.0, y2)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        raise SystemExit(f"box {name} is empty after clipping: {value}")
    boxes[name] = [x1, y1, x2, y2]

args.output_dir.mkdir(parents=True, exist_ok=True)
annotated = image.copy()
draw = ImageDraw.Draw(annotated)
for name, (x1, y1, x2, y2) in boxes.items():
    colour = COLOURS[name]
    draw.rectangle((x1, y1, x2, y2), outline=colour, width=2)
    draw.text((x1 + 2, max(0, y1 - 11)), name, fill=colour)
if args.grid:
    for x in range(0, width, 40):
        draw.line((x, 0, x, height), fill=(255, 255, 255, 40) if x % 200 else (255, 255, 255), width=1)
        if x % 100 == 0:
            draw.text((x + 2, 2), str(x), fill=(255, 255, 0))
    for y in range(0, height, 40):
        draw.line((0, y, width, y), fill=(255, 255, 255, 40) if y % 200 else (255, 255, 255), width=1)
        if y % 100 == 0:
            draw.text((2, y + 1), str(y), fill=(255, 255, 0))
annotated_path = args.output_dir / "annotated_head.png"
annotated.save(annotated_path)
print("ANNOTATED", annotated_path, json.dumps(boxes), flush=True)

summary = {"image": str(args.image), "boxes": boxes, "annotated": str(annotated_path)}
if args.sam2:
    from scripts.hang_mugs_grasp.sam2_client import Sam2Worker

    names = [name for name in ("mug", "mug_handle", "branch") if name in boxes]
    prompts = sam2_prompts({name: boxes[name] for name in names}, [width, height], names)
    folder = args.output_dir / "sam2_head"
    worker = Sam2Worker(python=args.sam2_python, device=args.sam2_device, timeout=900)
    try:
        result = worker.segment(args.image, prompts, folder, stream="head", mode="masks")
    finally:
        worker.close()
    summary["sam2"] = result
    overlay_path = folder / "masks_overlay.png"
    if overlay_path.is_file():
        overlay = Image.open(overlay_path).convert("RGB")
        draw = ImageDraw.Draw(overlay)
        for name, (x1, y1, x2, y2) in boxes.items():
            draw.rectangle((x1, y1, x2, y2), outline=(255, 255, 255), width=1)
            draw.text((x1 + 2, max(0, y1 - 11)), name, fill=(255, 255, 0))
        overlay.save(args.output_dir / "annotated_head_masks.png")
        summary["annotated_masks"] = str(args.output_dir / "annotated_head_masks.png")
    print("SAM2", json.dumps(result), flush=True)

(args.output_dir / "annotation.json").write_text(json.dumps(summary, indent=2))
print("SUMMARY", args.output_dir / "annotation.json", flush=True)
