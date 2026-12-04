"""Annotate the insertion wrist image with DeepSeek-V4.1-Flash.

The request uses the same OpenAI-compatible interface as the DeepSeek Harness:
the Tongji ``/v1`` endpoint, the model id configured for the harness, and the
harness credential store (``TONGJI_API_KEY`` in ``$DSH_HOME/.credentials.yaml``).
"""
import argparse
import base64
import json
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_ENDPOINT = 'https://agi.tongji.edu.cn/v1'
DEFAULT_MODEL = 'DeepSeek-V4.1-Flash'
DEFAULT_KEY_ENV = 'TONGJI_API_KEY'
DEFAULT_TIMEOUT = 300.
RETRY_CODES = (429, 500, 502, 503, 504)
RETRIES = 3


def credential_path():
    home = os.environ.get('DSH_HOME')
    return Path(home).expanduser() / '.credentials.yaml' if home else Path.home() / '.dsh/.credentials.yaml'


def stored_credential(name):
    """Read one ref from the DeepSeek Harness credential store without a YAML dependency."""
    path = credential_path()
    if not path.is_file():
        return None
    in_refs = False
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        if not line.startswith(' '):
            in_refs = stripped == 'refs:'
            continue
        if not in_refs:
            continue
        key, separator, value = stripped.partition(':')
        if separator and key == name:
            return value.strip().strip('"\'') or None
    return None


def resolve_api_key(name=DEFAULT_KEY_ENV):
    value = os.environ.get(name) or stored_credential(name)
    if not value:
        raise RuntimeError(f'DeepSeek credential {name} is not set; define it in the environment '
                           f'or in {credential_path()}')
    return value


def message_text(reply):
    choices = reply.get('choices') or []
    if not choices:
        raise RuntimeError('DeepSeek returned no completion choice')
    content = (choices[0].get('message') or {}).get('content')
    if isinstance(content, list):
        content = ''.join(part.get('text', '') for part in content if isinstance(part, dict))
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError('DeepSeek returned an empty annotation')
    return content


def parse_json(text):
    """Accept bare JSON or a fenced block, which reasoning models often emit."""
    text = text.strip()
    if text.startswith('```'):
        text = text.split('\n', 1)[1] if '\n' in text else ''
        if text.rstrip().endswith('```'):
            text = text.rstrip()[:-3]
    start, end = text.find('{'), text.rfind('}')
    if start < 0 or end <= start:
        raise RuntimeError('DeepSeek reply does not contain a JSON object')
    return json.loads(text[start:end + 1])


def annotate(request, endpoint=None, *, model=None, api_key=None, key_env=DEFAULT_KEY_ENV,
             timeout=DEFAULT_TIMEOUT, thinking='default', retries=RETRIES):
    width, height = request['image_size']
    content = [{'type': 'text', 'text': f'Native wrist resolution: {width} x {height}.\n'
                + request['instruction']}]
    for name in ('wrist_image', 'guide_image'):
        encoded = base64.b64encode(Path(request[name]).read_bytes()).decode('ascii')
        content.extend([{'type': 'text', 'text': name},
                        {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{encoded}'}}])
    payload = {'model': model or DEFAULT_MODEL, 'temperature': 0,
               'messages': [{'role': 'user', 'content': content}]}
    if thinking != 'default':
        payload['chat_template_kwargs'] = {'thinking': thinking == 'on'}
    http = Request((endpoint or DEFAULT_ENDPOINT).rstrip('/') + '/chat/completions',
                   data=json.dumps(payload).encode(), headers={
                       'Content-Type': 'application/json',
                       'Authorization': 'Bearer ' + (api_key or resolve_api_key(key_env)),
                   })
    for attempt in range(retries + 1):
        try:
            with urlopen(http, timeout=timeout) as response:
                reply = json.loads(response.read())
            break
        except HTTPError as error:
            detail = error.read()[:400].decode('utf8', 'replace')
            if error.code not in RETRY_CODES or attempt == retries:
                raise RuntimeError(f'{endpoint or DEFAULT_ENDPOINT} returned HTTP {error.code}: '
                                   f'{detail}') from error
            delay = 3. * 2 ** attempt
            print(f'VLM_RETRY http {error.code} after {delay:.0f}s: {detail}',
                  file=sys.stderr, flush=True)
            time.sleep(delay)
    return parse_json(message_text(reply))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frame', type=Path, nargs='?', help='Saved standoff or rotation review folder')
    parser.add_argument('--endpoint', default=DEFAULT_ENDPOINT)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--api-key-env', default=DEFAULT_KEY_ENV,
                        help='Environment variable or harness credential ref holding the API key')
    parser.add_argument('--timeout', type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument('--thinking', choices=('default', 'on', 'off'), default='default',
                        help='Override the endpoint thinking mode (default: leave it to the server)')
    args = parser.parse_args()
    options = {'model': args.model, 'key_env': args.api_key_env,
               'timeout': args.timeout, 'thinking': args.thinking}
    if args.frame is None:
        print(json.dumps(annotate(json.load(sys.stdin), args.endpoint, **options)))
        return

    import numpy as np
    from scripts.insert_key_grasp.insertion import ray_on_z, save_annotation, validate_annotation, yaw_for_axis

    request = json.loads((args.frame / 'vlm_request.json').read_text())
    pose = json.loads((args.frame / 'pose.json').read_text())
    annotation = annotate(request, args.endpoint, **options)
    (args.frame / 'vlm_response.txt').write_text(json.dumps(annotation, indent=2))
    action, _, points = validate_annotation(annotation, request['image_size'],
                                            require_base=True, require_action=False)
    camera = np.asarray(pose['camera_to_world'])
    intrinsics = np.asarray(pose['camera_K'])
    first, second = [ray_on_z(point, intrinsics, camera, pose['surface_z']) for point in points['hole_axis']]
    # The controller takes the rotation from the tracked mask, so a model that
    # disagrees with its own slit axis is recorded rather than rejected here.
    try:
        yaw = yaw_for_axis(pose['key_axis_world'], second - first, action)
    except RuntimeError as error:
        yaw = 0.
        print(f'AXIS_WARNING {error}', file=sys.stderr)
    if action == 'uncertain':
        print('ACTION_UNCERTAIN the mask axis will decide the rotation; no end swap applied',
              file=sys.stderr)
    save_annotation(args.frame, annotation, yaw)
    print((args.frame / 'direction.json').read_text())


if __name__ == '__main__':
    main()
