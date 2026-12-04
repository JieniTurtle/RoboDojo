"""DeepSeek head-camera annotation and table-plane geometry for mug rim grasps."""
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from scripts.insert_key_grasp.insertion_vlm_deepseek import (
    DEFAULT_ENDPOINT,
    DEFAULT_MODEL,
    message_text,
    parse_json,
    resolve_api_key,
)

# Tool reference height above the table. The X5 fingertips reach 12.6 mm below
# the reference, so this leaves the finger tips 17 mm clear of the table while
# they cover the upper two thirds of the mug wall.
GRASP_TIP_HEIGHT = 0.030

INSTRUCTION = """You are the vision module for a robot's first hanging-mugs stage.
Inspect the native {width} x {height} head RGB image. Select the leftmost complete
standing mug on the table, not the mug rack. Use zero-based (x,y) pixels, x right,
y down. Return ONLY one JSON object with this exact shape:
{{
  "target": "leftmost standing mug",
  "rim_ellipse_xy": [[x,y], ... 12 points clockwise around the visible top rim],
  "left_wall": {{"rim_xy": [x,y], "base_xy": [x,y]}},
  "right_wall": {{"rim_xy": [x,y], "base_xy": [x,y]}},
  "handle_center_xy": [x,y],
  "confidence": 0.0
}}
left_wall/right_wall must be the two outer cylindrical silhouettes, roughly opposite
sides of the body. In each pair rim_xy is the top lip at that silhouette and base_xy
is the corresponding point where that SAME vertical wall generator meets the table.
Do not choose the handle as a wall. Both wall arrows point top-to-base in the image.
The rim points and handle loop centre must be actual measured pixels, not normalized.
 confidence must be between 0 and 1. No Markdown or extra keys.
"""


def annotate(image_path, *, endpoint=DEFAULT_ENDPOINT, model=DEFAULT_MODEL, timeout=300, instruction=None):
    from PIL import Image

    with Image.open(image_path) as image:
        width, height = image.size
    encoded = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": instruction or INSTRUCTION.format(width=width, height=height)},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
            ],
        }],
    }
    request = Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + resolve_api_key()},
    )
    with urlopen(request, timeout=timeout) as response:
        return parse_json(message_text(json.loads(response.read())))


def refine_from_crop(image_path, initial, output_dir):
    """Obtain independent fine points from a 4x crop, then restore original pixel units."""
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    rough = np.asarray(initial["rim_ellipse_xy"], dtype=float)
    centre = np.mean(rough, axis=0)
    left = max(0, int(np.floor(centre[0] - 65)))
    right = min(image.width, int(np.ceil(centre[0] + 85)))
    top = max(0, int(np.floor(rough[:, 1].min() - 35)))
    bottom = min(image.height, int(np.ceil(max(p["base_xy"][1] for p in
                  (initial["left_wall"], initial["right_wall"])) + 25)))
    if right - left < 100 or bottom - top < 75:
        raise ValueError("Initial mug crop is too small or outside the image")
    crop = image.crop((left, top, right, bottom)).resize(
        (4 * (right - left), 4 * (bottom - top)), Image.Resampling.LANCZOS)
    crop_path = Path(output_dir) / "deepseek_refinement_crop.png"
    crop.save(crop_path)
    instruction = INSTRUCTION + """
This is the 4x enlarged crop of ONE mug from the original head camera. Identify
that mug (not a wall, table, or gripper), and give coordinates on THIS enlarged
crop of size {width} x {height}, not the original image. Re-measure every point
independently. The cup base is where body contacts table, not the hanging handle.
The two base points should straddle the true cylindrical body centre; do not put
both on one side of that body. Use the thin visible rim outlines, not an imagined
larger cup. The previous whole-image annotation is only a cropping aid, not a
coordinate reference.
"""
    result = annotate(crop_path, instruction=instruction.format(width=crop.width, height=crop.height))

    def restore(point):
        _point(point, crop.width, crop.height)
        return [float(point[0] / 4 + left), float(point[1] / 4 + top)]

    original = {"target": result["target"], "confidence": float(result["confidence"]),
                "rim_ellipse_xy": [restore(p) for p in result["rim_ellipse_xy"]]}
    for name in ("left_wall", "right_wall"):
        original[name] = {kind: restore(result[name][kind]) for kind in ("rim_xy", "base_xy")}
    original["handle_center_xy"] = restore(result["handle_center_xy"])
    original["crop_origin_xy"] = [left, top]
    original["crop_scale"] = 4
    return original


def pixel_ray(pixel, intrinsics, camera_to_world):
    """USD camera: right +X, up +Y, forward -Z; pixels use an OpenCV image frame."""
    ray = np.linalg.solve(np.asarray(intrinsics, float), np.r_[pixel, 1.0])
    camera = np.asarray(camera_to_world, float)
    return camera[:3, :3] @ (ray * np.array([1.0, -1.0, -1.0]))


def project_point(point, intrinsics, camera_to_world):
    """World point -> pixel, inverse of :func:`pixel_ray` (USD camera axes)."""
    camera = np.asarray(camera_to_world, float)
    local = camera[:3, :3].T @ (np.asarray(point, float) - camera[:3, 3])
    if local[2] >= -1e-9:
        return None
    pixel = np.asarray(intrinsics, float) @ np.array([local[0], -local[1], -local[2]])
    return pixel[:2] / pixel[2]


def measure_table_far_edge(rgb, score_threshold=35.0, columns=range(120, 520)):
    """Row where the wooden table top begins, using the target-independent table colour."""
    score = rgb[:, :, 0].astype(float) - rgb[:, :, 2].astype(float)
    rows = []
    for column in columns:
        line = score[:, column]
        for row in range(20, line.size - 3):
            if line[row] > score_threshold and line[row + 1] > score_threshold and line[row + 2] > score_threshold:
                rows.append(row)
                break
    if len(rows) < 100:
        return None
    return float(np.median(rows))


def fit_cylinder_from_points(points, low_fraction=0.35, high_fraction=0.65, iterations=3):
    """Robust body circle of a mug mesh; the handle is rejected as an outlier.

    Returns the body centre in xy plus the radius and the mesh top/bottom heights.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] < 3 or len(points) < 30:
        raise ValueError("Not enough mesh points to fit the mug body")
    bottom, top = float(points[:, 2].min()), float(points[:, 2].max())
    height = top - bottom
    band = points[(points[:, 2] > bottom + low_fraction * height)
                  & (points[:, 2] < bottom + high_fraction * height)]
    xy = band[:, :2]

    def algebraic_fit(sample):
        design = np.column_stack([2 * sample[:, 0], 2 * sample[:, 1], np.ones(len(sample))])
        target = (sample ** 2).sum(axis=1)
        solution, *_ = np.linalg.lstsq(design, target, rcond=None)
        centre = solution[:2]
        return centre, float(np.sqrt(solution[2] + centre @ centre))

    centre, radius = algebraic_fit(xy)
    keep = np.ones(len(xy), dtype=bool)
    for _ in range(iterations):
        distance = np.abs(np.linalg.norm(xy - centre, axis=1) - radius)
        updated = distance < max(0.004, 2.5 * np.median(distance))
        if updated.sum() < 20:
            break
        keep = updated
        centre, radius = algebraic_fit(xy[keep])
    return {"centre_xy": centre, "radius": radius, "top_z": top, "bottom_z": bottom,
            "inlier_fraction": float(keep.mean())}


def hang_pose_from_support(support_matrix, loop_in_mug, direction=None, offset=0.0):
    """Mug pose that puts its handle loop on the branch, optionally offset for pre-insert."""
    support_matrix = np.asarray(support_matrix, dtype=float)
    rotation = np.column_stack([
        support_matrix[:3, 2], support_matrix[:3, 0], support_matrix[:3, 1]])
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = support_matrix[:3, 3] - rotation @ np.asarray(loop_in_mug, dtype=float)
    if direction is not None and offset:
        pose = pose.copy()
        pose[:3, 3] = pose[:3, 3] + np.asarray(direction, dtype=float) * offset
    return pose


def ray_on_z(pixel, intrinsics, camera_to_world, z):
    camera = np.asarray(camera_to_world, float)
    ray = pixel_ray(pixel, intrinsics, camera)
    if abs(ray[2]) < 1e-8:
        raise ValueError("Pixel ray is parallel to the table")
    distance = (z - camera[2, 3]) / ray[2]
    if distance <= 0:
        raise ValueError("Table plane is behind the camera")
    return camera[:3, 3] + distance * ray


def _point(value, width=640, height=480):
    point = np.asarray(value, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError(f"Invalid image point: {value}")
    if not (0 <= point[0] < width and 0 <= point[1] < height):
        raise ValueError(f"Annotation outside image: {value}")
    return point


def _endpoints(annotation, name):
    wall = annotation[name]
    return _point(wall["rim_xy"]), _point(wall["base_xy"])


def reconstruct(annotation, intrinsics, camera_to_world, table_z):
    """Recover two vertical generators, then infer the rim without a known cup height."""
    rim_zs, bases, wall_lengths = [], [], []
    camera = np.asarray(camera_to_world, float)
    for name in ("left_wall", "right_wall"):
        rim, base = _endpoints(annotation, name)
        if np.linalg.norm(base - rim) < 3:
            raise ValueError(f"{name} has no measurable wall direction")
        bottom = ray_on_z(base, intrinsics, camera, table_z)
        ray = pixel_ray(rim, intrinsics, camera)
        # Closest point on the pixel ray to the vertical line through the table contact.
        distance = np.dot(bottom[:2] - camera[:2, 3], ray[:2]) / np.dot(ray[:2], ray[:2])
        if distance <= 0:
            raise ValueError(f"{name} top rim is behind the camera")
        rim_world = camera[:3, 3] + distance * ray
        if not table_z + 0.035 <= rim_world[2] <= table_z + 0.18:
            raise ValueError(f"Implausible reconstructed mug height: {rim_world[2] - table_z:.3f} m")
        bottom[2] = table_z
        bases.append(bottom)
        rim_zs.append(rim_world[2])
        wall_lengths.append(float(np.linalg.norm(base - rim)))
    radius = np.linalg.norm(bases[1] - bases[0]) / 2
    if not 0.018 <= radius <= 0.065:
        raise ValueError(f"Implausible mug radius: {radius:.3f} m")
    center = (bases[0] + bases[1]) / 2
    top = center.copy()
    top[2] = float(np.mean(rim_zs))
    handle = ray_on_z(_point(annotation["handle_center_xy"]), intrinsics, camera, top[2])
    handle_direction = handle[:2] - center[:2]
    if np.linalg.norm(handle_direction) < 0.01:
        raise ValueError("Handle annotation is too close to the cup centre")
    handle_direction /= np.linalg.norm(handle_direction)
    # The jaw-closing diameter is exactly perpendicular to the handle diameter, so
    # the fingers approach the body from the two sides that leave the handle free.
    candidates = [np.array([-handle_direction[1], handle_direction[0]]),
                  np.array([handle_direction[1], -handle_direction[0]])]
    # Both signs are valid geometrically; the near-camera side avoids the far arm/rack.
    grasp_direction = min(candidates, key=lambda direction: direction[1])
    # The X5 fingers are 37 mm thick and 86 mm long, so they cannot straddle a
    # 3 mm wall from above. They must close across the body diameter instead:
    # the tool axis sits on the mug axis and each finger meets the wall at the
    # diameter end points below.
    tip = center.copy()
    tip[2] = float(table_z + GRASP_TIP_HEIGHT)
    contacts = [np.r_[center[:2] + sign * radius * grasp_direction, tip[2]].tolist()
                for sign in (1, -1)]
    angle = np.degrees(np.arccos(np.clip(np.dot(handle_direction, grasp_direction), -1, 1)))
    return {
        "table_z_m": float(table_z),
        "base_center_world_m": center.tolist(),
        "rim_center_world_m": top.tolist(),
        "reconstructed_height_m": float(top[2] - table_z),
        "radius_m": float(radius),
        "base_left_world_m": bases[0].tolist(),
        "base_right_world_m": bases[1].tolist(),
        "handle_center_at_rim_plane_m": handle.tolist(),
        "handle_radial_world_xy": handle_direction.tolist(),
        "grasp_radial_world_xy": grasp_direction.tolist(),
        "handle_grasp_angle_deg": float(angle),
        "grasp_tip_world_m": tip.tolist(),
        "grasp_contact_points_world_m": contacts,
        "grasp_tip_height_above_table_m": float(GRASP_TIP_HEIGHT),
        "wall_pixel_lengths": wall_lengths,
        "method": "matched wall bases on table + corresponding rim rays on vertical generators; "
                  "top-down jaw closure across the body diameter",
    }


def save_overlay(image_path, annotation, plan, output_path):
    from PIL import Image, ImageDraw

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    rim = [_point(p) for p in annotation["rim_ellipse_xy"]]
    if len(rim) < 5:
        raise ValueError("At least five rim points are required")
    draw.line([tuple(p) for p in rim + [rim[0]]], fill=(0, 255, 255), width=2)
    for index, name in enumerate(("left_wall", "right_wall")):
        top, base = _endpoints(annotation, name)
        draw.line([tuple(top), tuple(base)], fill=(255, 80, 255), width=3)
        draw.ellipse((base[0]-3, base[1]-3, base[0]+3, base[1]+3), fill=(255, 0, 255))
        draw.text(tuple(base + [3, 3]), f"wall {index+1}", fill=(255, 255, 255))
    handle = _point(annotation["handle_center_xy"])
    draw.ellipse((handle[0]-4, handle[1]-4, handle[0]+4, handle[1]+4), outline=(255, 80, 0), width=2)
    # Metric values live in visual_plan.json; this is only a visual cross-check.
    camera = np.asarray(plan["camera_to_world"])
    for point, colour in [(plan["grasp_tip_world_m"], (0, 255, 0))] + [
            (point, (0, 200, 0)) for point in plan["grasp_contact_points_world_m"]]:
        local = np.linalg.inv(camera) @ np.r_[np.asarray(point), 1.0]
        pixel = np.asarray(plan["camera_K"]) @ np.array([local[0], -local[1], -local[2]])
        pixel = pixel[:2] / pixel[2]
        draw.ellipse((pixel[0] - 5, pixel[1] - 5, pixel[0] + 5, pixel[1] + 5), outline=colour, width=2)
    draw.line([tuple(handle), tuple(np.mean(rim, axis=0))], fill=(255, 255, 0), width=1)
    image.save(output_path)
