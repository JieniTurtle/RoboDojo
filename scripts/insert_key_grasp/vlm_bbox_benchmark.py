"""Benchmark the Tongji vision models on the initial-bbox stages of insert_key_grasp.

The model list is read from the DeepSeek Harness profile patch that configures the
``tongji`` provider, so the benchmark follows the harness configuration instead of
duplicating model ids.  Each stage sends the same saved image and instruction to
every model, records the parsed bboxes, the raw reply, token usage and wall-clock
time, and writes per-call overlays plus a JSON/CSV/Markdown summary.

Stages currently covered (all of them produce first-frame SAM2 boxes):

* ``grasp_initial``          left wrist, initial grasp view (key + two fingers)
* ``handover_head``          head camera at handover-ready (key + two right fingers)
* ``handover_right_wrist``   right wrist at handover-ready (key + two right fingers)
* ``insertion_standoff``     right wrist, standoff (key + hole + base)
* ``insertion_rotation_review`` right wrist, post-rotation review (same schema)

The reference boxes are the existing saved annotations, not independent ground
truth.  The grasp/handover stages normally reuse those saved prompts; this script
asks each model to regenerate the boxes so the models can be compared.
"""
import argparse
import base64
import csv
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.insert_key_grasp.insertion import VLM_INSTRUCTION, validate_annotation
from scripts.insert_key_grasp.insertion_vlm_deepseek import resolve_api_key


GRASP_INSTRUCTION = '''Use the original pixels of the left wrist image (x right, y down). This is the
initial grasp view above the table: a white key lies on the table between the open jaws of the
left gripper. Return only JSON, with this geometry:
{"key_box":[x0,y0,x1,y1], "finger_boxes":[[x0,y0,x1,y1],[x0,y0,x1,y1]]}.
The boxes use exclusive upper bounds. key_box covers the entire white key, including the round
bow and the toothed end. finger_boxes cover the two visible black gripper fingers, one per jaw.
Do not include table texture, the key, or shadows in a finger box.'''

HANDOVER_HEAD_INSTRUCTION = '''Use the original pixels of the head camera image (x right, y down). This is the
handover-ready view: the left gripper holds the key out toward the right gripper, whose two black
fingers are open around it. Return only JSON, with this geometry:
{"key_box":[x0,y0,x1,y1], "finger_boxes":[[x0,y0,x1,y1],[x0,y0,x1,y1]]}.
The boxes use exclusive upper bounds. key_box covers the visible white key bow and shaft, not the
left gripper or the round brown base on the table. finger_boxes cover the two visible black fingers
of the right gripper. Do not include the gripper wrist or the table in a finger box.'''

HANDOVER_WRIST_INSTRUCTION = '''Use the original pixels of the right wrist image (x right, y down). This is the
handover-ready close-up: the key bow is viewed edge-on and in shadow between the two black fingers
of the right gripper. The key bow is the small dark rectangular part near the image centre. Return
only JSON, with this geometry:
{"key_box":[x0,y0,x1,y1], "finger_boxes":[[x0,y0,x1,y1],[x0,y0,x1,y1]]}.
The boxes use exclusive upper bounds. key_box covers the visible key bow only. finger_boxes cover
the two visible black gripper fingers, one per jaw. Do not include the gripper wrist, the white
background, or shadows in a finger box.'''


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def load_tongji_config(path):
    """Return (base_url, api_key_env, model_ids) from the DSH profile patch."""
    data = yaml.safe_load(Path(path).expanduser().read_text())
    for entry in data or []:
        if not isinstance(entry, dict):
            continue
        providers = (entry.get('config') or {}).get('providers') or {}
        if 'tongji' not in providers:
            continue
        provider = providers['tongji']
        models = [model['id'] for model in provider.get('models') or [] if model.get('id')]
        if not models:
            raise RuntimeError(f'No model ids under providers.tongji in {path}')
        return provider['baseURL'], provider.get('apiKeyEnv', 'TONGJI_API_KEY'), models
    raise RuntimeError(f'No providers.tongji entry in {path}')


def default_config_path():
    profile = os.environ.get('DSH_PROFILE_DIR')
    if profile:
        return Path(profile) / 'cordis.patch.yml'
    return Path.home() / '.dsh/profiles/web/cordis.patch.yml'


def find_json(text):
    """Extract the first decodable JSON object from prose or a fenced block."""
    text = text.strip()
    if text.startswith('```'):
        body = text.split('\n', 1)[1] if '\n' in text else ''
        if body.rstrip().endswith('```'):
            body = body.rstrip()[:-3]
        text = body.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for start, char in enumerate(text):
        if char != '{':
            continue
        depth, in_string, escaped = 0, False, False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == '\\':
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == '{':
                depth += 1
            elif char == '}':
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:index + 1])
                    except json.JSONDecodeError:
                        break
    raise ValueError('reply does not contain a decodable JSON object')


def iou(first, second):
    if not first or not second:
        return 0.
    x0, y0 = max(first[0], second[0]), max(first[1], second[1])
    x1, y1 = min(first[2], second[2]), min(first[3], second[3])
    if x1 <= x0 or y1 <= y0:
        return 0.
    intersection = (x1 - x0) * (y1 - y0)
    area = (first[2] - first[0]) * (first[3] - first[1])
    other = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (area + other - intersection)


def box_error(box, width, height, name):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return f'{name} is not a 4-element box'
    try:
        values = [float(value) for value in box]
    except (TypeError, ValueError):
        return f'{name} has non-numeric coordinates'
    x0, y0, x1, y1 = values
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        return f'{name} {values} is outside {width}x{height} or not ordered'
    if (x1 - x0) * (y1 - y0) < 4:
        return f'{name} is too small to be a target'
    return None


def normalize_boxes(stage, annotation, size):
    """Return {reference_name: box}, shape errors, and any production geometry error."""
    width, height = size
    boxes, errors = {}, []
    if stage['schema'] == 'grasp':
        key = annotation.get('key_box')
        boxes['key'] = key
        error = box_error(key, width, height, 'key_box')
        if error:
            errors.append(error)
        fingers = annotation.get('finger_boxes')
        if isinstance(fingers, list) and len(fingers) == 2:
            for index, finger in enumerate(fingers):
                boxes[f'finger_{index}'] = finger
                error = box_error(finger, width, height, f'finger_boxes[{index}]')
                if error:
                    errors.append(error)
        else:
            errors.append('finger_boxes must contain exactly two boxes')
        return boxes, errors, None

    for name in ('key', 'hole', 'base'):
        box = annotation.get(f'{name}_box')
        boxes[name] = box
        error = box_error(box, width, height, f'{name}_box')
        if error:
            errors.append(error)
    geometry_error = None
    if annotation.get('action') in ('keep', 'align', 'flip') and not errors:
        try:
            validate_annotation(annotation, size, require_base=True)
        except Exception as error:
            geometry_error = str(error)
    return boxes, errors, geometry_error


def match_scores(stage, boxes, reference):
    if not reference:
        return {}, None
    scores = {}
    if stage['schema'] == 'grasp':
        scores['key'] = iou(boxes.get('key'), reference['key'])
        predicted = [boxes.get('finger_0'), boxes.get('finger_1')]
        expected = [reference['finger_0'], reference['finger_1']]
        direct = iou(predicted[0], expected[0]) + iou(predicted[1], expected[1])
        swapped = iou(predicted[0], expected[1]) + iou(predicted[1], expected[0])
        if direct >= swapped:
            scores['finger_0'], scores['finger_1'] = iou(predicted[0], expected[0]), iou(predicted[1], expected[1])
        else:
            scores['finger_0'], scores['finger_1'] = iou(predicted[1], expected[0]), iou(predicted[0], expected[1])
    else:
        for name in ('key', 'hole', 'base'):
            scores[name] = iou(boxes.get(name), reference.get(name))
    return scores, sum(scores.values()) / len(scores)


def encode_images(stage):
    content = [{'type': 'text', 'text': f"Native image resolution: {stage['size'][0]} x {stage['size'][1]}.\n"
                + stage['instruction']}]
    request_bytes = 0
    for label, path in zip(stage['image_labels'], stage['images']):
        raw = Path(path).read_bytes()
        request_bytes += len(raw)
        content.extend([{'type': 'text', 'text': label},
                        {'type': 'image_url',
                         'image_url': {'url': 'data:image/png;base64,'
                                               + base64.b64encode(raw).decode('ascii')}}])
    return content, request_bytes


def call_model(stage, model, base_url, api_key, *, timeout, thinking):
    """One model call. Returns a record with timing, usage, raw text and parsed JSON."""
    content, image_bytes = encode_images(stage)
    payload = {'model': model, 'temperature': 0,
               'messages': [{'role': 'user', 'content': content}]}
    if thinking != 'default':
        payload['chat_template_kwargs'] = {'thinking': thinking == 'on'}
    body = json.dumps(payload).encode()
    request = Request(base_url.rstrip('/') + '/chat/completions', data=body, headers={
        'Content-Type': 'application/json',
        'Authorization': 'Bearer ' + api_key,
    })
    record = {
        'stage': stage['key'], 'model': model, 'started_at': utc_now(),
        'request_bytes': len(body), 'image_bytes': image_bytes,
        'ok': False, 'error': None, 'http_status': None,
    }
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read()
            record['http_status'] = response.status
    except HTTPError as error:
        detail = error.read().decode('utf-8', 'replace')[:800]
        record.update(elapsed_s=round(time.perf_counter() - started, 3),
                      error=f'HTTP {error.code}: {detail}')
        return record, None
    except (URLError, TimeoutError, OSError) as error:
        record.update(elapsed_s=round(time.perf_counter() - started, 3),
                      error=f'{type(error).__name__}: {error}')
        return record, None
    record['elapsed_s'] = round(time.perf_counter() - started, 3)
    record['response_bytes'] = len(raw)
    record['finished_at'] = utc_now()
    try:
        reply = json.loads(raw)
    except json.JSONDecodeError as error:
        record['error'] = f'HTTP body is not JSON: {error}'
        return record, None
    choices = reply.get('choices') or []
    if not choices:
        record['error'] = 'response has no completion choice'
        return record, reply
    message = choices[0].get('message') or {}
    text = message.get('content')
    if isinstance(text, list):
        text = ''.join(part.get('text', '') for part in text if isinstance(part, dict))
    reasoning = message.get('reasoning_content')
    record.update(usage=reply.get('usage'), finish_reason=choices[0].get('finish_reason'),
                  content=text, reasoning_content=reasoning,
                  content_source='content' if text and text.strip() else 'reasoning')
    text = text if text and text.strip() else reasoning
    if not isinstance(text, str) or not text.strip():
        record['error'] = 'empty completion content'
        return record, reply
    try:
        record['annotation'] = find_json(text)
    except ValueError as error:
        record['error'] = str(error)
        return record, reply
    return record, reply


def safe_name(text):
    return ''.join(char if char.isalnum() or char in '-_.' else '_' for char in text)


def draw_overlay(stage, record, out_path):
    image = Image.open(stage['images'][0]).convert('RGB')
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    reference = stage['reference'] or {}
    for index, (name, box) in enumerate(reference.items()):
        if box:
            draw.rectangle(box, outline='white', width=1)
            draw.text((box[0] + 2, max(box[1] - 12, 0)), f'ref:{name}', fill='white', font=font)
    colors = {'key': 'yellow', 'finger_0': 'lime', 'finger_1': 'cyan',
              'hole': 'magenta', 'base': 'orange'}
    for name, box in (record.get('boxes') or {}).items():
        if box:
            color = colors.get(name, 'red')
            draw.rectangle(box, outline=color, width=2)
            draw.text((box[0] + 2, box[1] + 2), name, fill=color, font=font)
    header = f"{stage['key']} | {record['model']} | {record.get('elapsed_s', 0):.1f}s"
    if record.get('mean_iou') is not None:
        header += f" | mIoU={record['mean_iou']:.3f}"
    draw.rectangle((0, 0, image.width, 16), fill='black')
    draw.text((4, 2), header, fill='white', font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)


def build_stages():
    insertion_dir = ROOT / 'outputs/insert_key_grasp/stage3_insert/insertion'
    standoff = json.loads((insertion_dir / '000_standoff/annotation.json').read_text())
    grasp_prompts = json.loads((ROOT / 'scripts/insert_key_grasp/prompts.json').read_text())
    grasp_objects = {obj['name']: obj['box'] for obj in grasp_prompts['objects']}
    transfer = json.loads((ROOT / 'scripts/insert_key_grasp/transfer_prompts.json').read_text())

    def transfer_boxes(camera):
        objects = transfer[camera]['objects']
        return {'key': objects[0]['box'], 'finger_0': objects[1]['box'], 'finger_1': objects[2]['box']}

    stages = [
        {
            'key': 'grasp_initial', 'title': '抓取初始化（左腕）', 'schema': 'grasp',
            'images': [ROOT / 'outputs/insert_key_left_above/cam_left_wrist.png'],
            'image_labels': ['left wrist image'], 'instruction': GRASP_INSTRUCTION,
            'size': [640, 480],
            'reference': {'key': grasp_objects['key'], 'finger_0': grasp_objects['left_finger'],
                          'finger_1': grasp_objects['right_finger']},
            'note': '生产流程复用 scripts/insert_key_grasp/prompts.json 的静态标注。',
        },
        {
            'key': 'handover_head', 'title': '交接初始化（头部）', 'schema': 'grasp',
            'images': [ROOT / 'outputs/insert_key_grasp/run33/035_handover_ready/cam_head.png'],
            'image_labels': ['head camera image'], 'instruction': HANDOVER_HEAD_INSTRUCTION,
            'size': [640, 480], 'reference': transfer_boxes('cam_head'),
            'note': '生产流程复用 transfer_prompts.json 的 cam_head 静态标注。',
        },
        {
            'key': 'handover_right_wrist', 'title': '交接初始化（右腕）', 'schema': 'grasp',
            'images': [ROOT / 'outputs/insert_key_grasp/run33/035_handover_ready/cam_right_wrist.png'],
            'image_labels': ['right wrist image'], 'instruction': HANDOVER_WRIST_INSTRUCTION,
            'size': [640, 480], 'reference': transfer_boxes('cam_right_wrist'),
            'note': '生产流程复用 transfer_prompts.json 的 cam_right_wrist 静态标注。',
        },
        {
            'key': 'insertion_standoff', 'title': '插入对位初始化（右腕）', 'schema': 'insertion',
            'images': [insertion_dir / '000_standoff/cam_right_wrist.png',
                       insertion_dir / '000_standoff/orientation_guide.png'],
            'image_labels': ['wrist_image', 'guide_image'], 'instruction': VLM_INSTRUCTION,
            'size': [640, 480],
            'reference': {name: standoff[f'{name}_box'] for name in ('key', 'hole', 'base')},
            'note': '复用生产 VLM_INSTRUCTION；参考框来自 000_standoff/annotation.json。',
        },
        {
            'key': 'insertion_rotation_review', 'title': '插入旋转复核（右腕）', 'schema': 'insertion',
            'images': [insertion_dir / '006_rotation_review/cam_right_wrist.png',
                       insertion_dir / '006_rotation_review/orientation_guide.png'],
            'image_labels': ['wrist_image', 'guide_image'], 'instruction': VLM_INSTRUCTION,
            'size': [640, 480], 'reference': None,
            'note': '同一生产指令的旋转后复核；原保存回复为 uncertain，无参考框。',
        },
    ]
    for stage in stages:
        for path in stage['images']:
            if not Path(path).is_file():
                raise FileNotFoundError(f"Stage {stage['key']} image is missing: {path}")
    return stages


def write_summary(out, results, stages, config):
    def shown(value):
        return '-' if value is None else value

    csv_path = out / 'summary.csv'
    columns = ['stage', 'model', 'ok', 'gate_ok', 'quality_ok', 'action', 'elapsed_s', 'mean_iou',
               'key_iou', 'target2_iou', 'target3_iou', 'prompt_tokens',
               'completion_tokens', 'reasoning_tokens', 'total_tokens', 'error']
    with csv_path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in results:
            scores = record.get('ious') or {}
            usage = record.get('usage') or {}
            writer.writerow({
                'stage': record['stage'], 'model': record['model'],
                'ok': record['ok'], 'gate_ok': record.get('gate_ok'),
                'quality_ok': record.get('quality_ok'),
                'action': record.get('action') or '',
                'elapsed_s': record.get('elapsed_s'),
                'mean_iou': '' if record.get('mean_iou') is None else round(record['mean_iou'], 4),
                'key_iou': '' if scores.get('key') is None else round(scores['key'], 4),
                'target2_iou': '' if scores.get('finger_0', scores.get('hole')) is None
                               else round(scores.get('finger_0', scores.get('hole')), 4),
                'target3_iou': '' if scores.get('finger_1', scores.get('base')) is None
                               else round(scores.get('finger_1', scores.get('base')), 4),
                'prompt_tokens': usage.get('prompt_tokens', ''),
                'completion_tokens': usage.get('completion_tokens', ''),
                'reasoning_tokens': (usage.get('completion_tokens_details') or {}).get('reasoning_tokens', ''),
                'total_tokens': usage.get('total_tokens', ''),
                'error': record.get('error') or record.get('geometry_error') or '',
            })

    lines = ['# insert_key_grasp 初始 bbox 模型对比', '',
             f'- 运行时间：{utc_now()}',
             f"- 模型配置：`{config['path']}`",
             f"- 模型：{', '.join(config['models'])}",
             '- 时间为串行单次 API 请求墙钟时间（含网络与推理，'
             '不含本地图片编码与落盘）；未并发。',
             '- 参考框来自现有生产标注，不是人工真值；'
             '抓取/交接阶段的指令由本脚本提供。',
             '- 交接右腕的 finger 参考框是图像左右边缘的整块手指轮廓；'
             '模型多框靠近钥匙的内侧指面，finger IoU 为 0 时以 key IoU 为准。',
             '']
    for stage in stages:
        rows = [record for record in results if record['stage'] == stage['key']]
        if not rows:
            continue
        lines += [f"## {stage['title']} (`{stage['key']}`)", '', stage['note'], '',
                  '| 模型 | 用时(s) | 平均 IoU | key IoU | 目标2 IoU | 目标3 IoU | action | '
                  '生产校验 | IoU≥0.5 | 备注 |',
                  '| :-- | --: | --: | --: | --: | --: | :-- | :-- | :-- | :-- |']
        for record in rows:
            scores = record.get('ious') or {}
            second = scores.get('finger_0', scores.get('hole'))
            third = scores.get('finger_1', scores.get('base'))
            note = record.get('error') or record.get('geometry_error') or ''
            lines.append('| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |'.format(
                record['model'], record.get('elapsed_s', ''),
                '' if record.get('mean_iou') is None else f"{record['mean_iou']:.3f}",
                '' if scores.get('key') is None else f"{scores['key']:.3f}",
                '' if second is None else f"{second:.3f}",
                '' if third is None else f"{third:.3f}",
                record.get('action') or '-', shown(record.get('gate_ok')),
                shown(record.get('quality_ok')), note))
        lines.append('')

    lines += ['## 汇总', '',
              '| 模型 | 调用数 | 生产校验通过 | IoU≥0.5 | 总用时(s) | 平均用时(s) | '
              '有参考阶段的平均 IoU |',
              '| :-- | --: | --: | --: | --: | --: | --: |']
    for model in config['models']:
        rows = [record for record in results if record['model'] == model]
        if not rows:
            continue
        elapsed = [record['elapsed_s'] for record in rows if record.get('elapsed_s') is not None]
        scored = [record['mean_iou'] for record in rows if record.get('mean_iou') is not None]
        lines.append('| {} | {} | {} | {} | {:.1f} | {:.1f} | {} |'.format(
            model, len(rows), sum(bool(record.get('gate_ok')) for record in rows),
            sum(bool(record.get('quality_ok')) for record in rows),
            sum(elapsed), sum(elapsed) / len(elapsed) if elapsed else 0,
            f'{sum(scored) / len(scored):.3f}' if scored else '-'))
    lines.append('')
    (out / 'summary.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=default_config_path(),
                        help='DSH profile patch that configures the tongji provider')
    parser.add_argument('--out', type=Path, help='Output directory (default: timestamped run folder)')
    parser.add_argument('--models', help='Comma-separated subset of configured model ids')
    parser.add_argument('--stages', help='Comma-separated subset of stage keys')
    parser.add_argument('--timeout', type=float, default=300., help='Per-request timeout in seconds')
    parser.add_argument('--thinking', choices=('default', 'on', 'off'), default='default')
    parser.add_argument('--dry-run', action='store_true', help='Print the plan without calling the endpoint')
    args = parser.parse_args()

    config_path = Path(args.config).expanduser().resolve()
    base_url, key_env, models = load_tongji_config(config_path)
    if args.models:
        wanted = [name.strip() for name in args.models.split(',') if name.strip()]
        missing = [name for name in wanted if name not in models]
        if missing:
            parser.error(f'Models not in {config_path}: {missing}; configured: {models}')
        models = wanted
    stages = build_stages()
    if args.stages:
        wanted = [name.strip() for name in args.stages.split(',') if name.strip()]
        known = [stage['key'] for stage in stages]
        missing = [name for name in wanted if name not in known]
        if missing:
            parser.error(f'Unknown stages: {missing}; known: {known}')
        stages = [stage for stage in stages if stage['key'] in wanted]

    if args.dry_run:
        print(json.dumps({'config': str(config_path), 'base_url': base_url, 'api_key_env': key_env,
                          'models': models,
                          'stages': [{'key': stage['key'], 'images': [str(path) for path in stage['images']],
                                      'size': stage['size']} for stage in stages]}, indent=2))
        return

    out = args.out or ROOT / 'outputs/insert_key_grasp/vlm_bbox_benchmark' / \
        ('run_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    raw_dir, overlay_dir = out / 'raw', out / 'annotated'
    raw_dir.mkdir()
    overlay_dir.mkdir()
    api_key = resolve_api_key(key_env)
    config = {'path': str(config_path), 'base_url': base_url, 'api_key_env': key_env,
              'models': models, 'thinking': args.thinking, 'timeout_s': args.timeout}
    results = []
    for stage in stages:
        print(f"== {stage['key']} ({stage['title']})", flush=True)
        for model in models:
            print(f'   {model} ...', end=' ', flush=True)
            record, reply = call_model(stage, model, base_url, api_key,
                                       timeout=args.timeout, thinking=args.thinking)
            if reply is not None:
                (raw_dir / f"{stage['key']}__{safe_name(model)}.json").write_text(
                    json.dumps({'request': {'model': model, 'stage': stage['key'],
                                            'images': [str(path) for path in stage['images']],
                                            'image_labels': stage['image_labels'],
                                            'thinking': args.thinking},
                                'reply': reply}, indent=2))
            if record.get('annotation') is not None:
                boxes, errors, geometry_error = normalize_boxes(stage, record['annotation'], stage['size'])
                scores, mean = match_scores(stage, boxes, stage['reference'])
                confident = (stage['schema'] != 'insertion' or
                             record['annotation'].get('action') in ('keep', 'align', 'flip'))
                record.update(boxes=boxes, box_errors=errors, geometry_error=geometry_error,
                              ious=scores, mean_iou=mean,
                              action=record['annotation'].get('action'),
                              gate_ok=not errors and not geometry_error and confident,
                              quality_ok=None if mean is None else mean >= .5)
                draw_overlay(stage, record, overlay_dir / f"{stage['key']}__{safe_name(model)}.png")
                record['ok'] = True
                summary = f"{record['elapsed_s']:.1f}s"
                if mean is not None:
                    summary += f' mIoU={mean:.3f}'
                if record['action']:
                    summary += f" action={record['action']}"
                print(summary, flush=True)
            else:
                record['ok'] = False
                print(f"FAIL {record.get('elapsed_s', '?')}s {record.get('error')}", flush=True)
            results.append(record)
            stage_meta = [{
                'key': stage['key'], 'title': stage['title'], 'schema': stage['schema'],
                'images': [str(path) for path in stage['images']],
                'image_labels': stage['image_labels'], 'size': stage['size'],
                'reference': stage['reference'], 'note': stage['note'],
            } for stage in stages]
            (out / 'results.json').write_text(json.dumps({
                'generated_at': utc_now(), 'config': config,
                'stages': stage_meta, 'runs': results}, indent=2))

    write_summary(out, results, stages, config)
    print(f'wrote {out}', flush=True)


if __name__ == '__main__':
    main()
