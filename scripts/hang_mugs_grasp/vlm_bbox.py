"""DeepSeek-V4.1-Flash bounding boxes for the mug handle and the rack branch.

The boxes are only candidates: :func:`validate_boxes` rejects them before they reach
SAM2, so a malformed answer can never produce a silently wrong mask.
"""
import base64
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from scripts.insert_key_grasp.insertion_vlm_deepseek import (
    message_text,
    parse_json,
    stored_credential,
)

# Official DeepSeek API. The gateway used by other scripts is reachable through the
# same OpenAI-compatible interface by overriding endpoint/model/key_env.
DEFAULT_ENDPOINT = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_KEY_ENV = "DEEPSEEK_API_KEY"

HEAD_INSTRUCTION = """You are the perception module of a robot that hangs mugs on a rack.
Image size: {width} x {height}. Use zero-based pixels, origin top-left, x right, y down.
Pick the upright mug nearest the image centre that stands on the table (never the rack,
never a mug already lifted by the gripper). Return ONLY one JSON object:
{{
  "mug": [x1, y1, x2, y2],
  "mug_handle": [x1, y1, x2, y2],
  "branch": [x1, y1, x2, y2],
  "description": "colour/appearance of the chosen mug"
}}
"mug" bounds the whole mug including its handle. "mug_handle" bounds only the handle
loop (the part a gripper or a peg would hold), not the body. "branch" bounds the single
rack peg (one horizontal branch arm) closest to that mug's handle, including its free tip.
Each box must tightly contain the object, be at least 6 px wide and tall, and lie inside
the image. No Markdown, no extra keys.
"""

HEAD_HOLD_INSTRUCTION = """You are the perception module of a robot holding a mug beside a rack.
Image size: {width} x {height}. Use zero-based pixels, origin top-left, x right, y down.
The robot arm is in the picture and it is holding ONE mug up in the air. Return ONLY one
JSON object:
{{
  "visible": true,
  "mug": [x1, y1, x2, y2],
  "mug_handle": [x1, y1, x2, y2],
  "branch": [x1, y1, x2, y2],
  "description": "colour of the held mug and which side its handle faces"
}}
"mug" bounds the mug that the gripper is holding, not any mug resting on the table.
"mug_handle" bounds only the held mug's handle loop. "branch" bounds the single rack peg
closest to that handle, including its free tip. If the held mug is not visible, return
{{"visible": false, "description": "why"}} and omit the boxes; never guess.
No Markdown, no extra keys.
"""

WRIST_INSERT_INSTRUCTION = """You are the perception module of a robot holding a mug next to a rack peg.
This is the wrist camera view. Image size: {width} x {height}. Zero-based pixels, origin
top-left, x right, y down. Return ONLY one JSON object:
{{
  "visible": true,
  "mug_handle": [x1, y1, x2, y2],
  "branch": [x1, y1, x2, y2],
  "handle_tip_xy": [x, y],
  "branch_tip_xy": [x, y],
  "description": "which side each object is on"
}}
"mug_handle" bounds the handle loop of the mug the robot holds. "branch" bounds the rack
peg visible in this view (clipped by the border if needed). "handle_tip_xy" is the point
of the handle loop closest to the branch; "branch_tip_xy" is the free tip of the branch
closest to the handle. If either object is not visible, return
{{"visible": false, "description": "why"}} and omit the boxes. Never guess.
No Markdown, no extra keys.
"""

WRIST_INSTRUCTION = """You are the perception module of a robot that has just grasped a mug.
This is a wrist camera view of the mug. Image size: {width} x {height}. Use zero-based
pixels, origin top-left, x right, y down. Return ONLY one JSON object:
{{
  "visible": true,
  "mug": [x1, y1, x2, y2],
  "mug_handle": [x1, y1, x2, y2],
  "description": "what is visible of the mug"
}}
"mug" bounds the visible mug body, clipped by the image border if needed. "mug_handle"
bounds only the handle loop, clipped by the border as well. Each box must be at least
6 px wide and tall. No Markdown, no extra keys.
If no mug or no handle is actually visible (for example the camera looks at the table
or the rack only), return {{"visible": false, "description": "why it is not visible"}}
and omit the boxes. Never guess boxes for an object you cannot see.
"""

REQUIRED = {
    "head": ("mug", "mug_handle", "branch"),
    "head_hold": ("mug", "mug_handle", "branch"),
    "left_wrist_insert": ("mug_handle", "branch"),
    "left_wrist": ("mug", "mug_handle"),
    "right_wrist": ("mug", "mug_handle"),
}


def _encode(image_path):
    return base64.b64encode(Path(image_path).read_bytes()).decode("ascii")


def resolve_key(name=DEFAULT_KEY_ENV):
    import os

    value = os.environ.get(name) or stored_credential(name)
    if not value:
        raise RuntimeError(f"Credential {name} is not set in the environment or the harness store")
    return value


def request_boxes(view, image_path, *, endpoint=DEFAULT_ENDPOINT, model=DEFAULT_MODEL,
                  key_env=DEFAULT_KEY_ENV, timeout=300):
    """Ask the vision model for the handle/branch boxes of one camera view."""
    from PIL import Image

    with Image.open(image_path) as image:
        width, height = image.size
    template = {"head": HEAD_INSTRUCTION, "head_hold": HEAD_HOLD_INSTRUCTION,
                "left_wrist_insert": WRIST_INSERT_INSTRUCTION}.get(view, WRIST_INSTRUCTION)
    instruction = template.format(width=width, height=height)
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": instruction},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_encode(image_path)}"}},
            ],
        }],
    }
    request = Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + resolve_key(key_env)},
    )
    body = None
    for attempt in range(4):
        try:
            with urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read())
            break
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            delay = 5 * (2 ** attempt)
            print(f"VLM_HTTP_{error.code}_RETRY_IN_{delay}s", flush=True)
            time.sleep(delay)
    answer = parse_json(message_text(body))
    answer["image_size"] = [width, height]
    answer["view"] = view
    return answer


def validate_boxes(answer, min_side=6, allow_invisible=False):
    """Return only well-formed, in-frame boxes; raise if a required one is missing."""
    width, height = answer["image_size"]
    view = answer["view"]
    if allow_invisible and answer.get("visible") is False:
        return {}
    boxes = {}
    for key in REQUIRED[view]:
        value = answer.get(key)
        if not isinstance(value, (list, tuple)) or len(value) != 4:
            raise ValueError(f"{view}: missing box {key}")
        x1, y1, x2, y2 = (float(v) for v in value)
        if not all(map(lambda v: v == v, (x1, y1, x2, y2))):
            raise ValueError(f"{view}: non-finite box {key}")
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        x1, x2 = max(0.0, x1), min(width - 1.0, x2)
        y1, y2 = max(0.0, y1), min(height - 1.0, y2)
        if x2 - x1 < min_side or y2 - y1 < min_side:
            raise ValueError(f"{view}: box {key} is too small: {value}")
        boxes[key] = [x1, y1, x2, y2]
    return boxes


def sam2_prompts(boxes, image_size, names):
    """Build the worker request: one SAM2 object per box, seeded with its centre point."""
    objects = []
    for ident, (key, box) in enumerate(zip(names, (boxes[name] for name in names)), start=1):
        x1, y1, x2, y2 = box
        objects.append({
            "id": ident,
            "name": key,
            "box": [x1, y1, x2, y2],
            "points": [[(x1 + x2) / 2.0, (y1 + y2) / 2.0]],
            "labels": [1],
        })
    return {"image_size": list(image_size), "objects": objects}
