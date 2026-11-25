"""Annotate the insertion wrist image using the local Astra Responses proxy."""
import argparse
import base64
import json
import os
from pathlib import Path
import sys
from urllib.request import Request, urlopen


def annotate(request, endpoint):
    width, height = request['image_size']
    content = [{'type': 'input_text', 'text': f'Native wrist resolution: {width} x {height}.\n'
                + request['instruction']}]
    for name in ('wrist_image', 'guide_image'):
        encoded = base64.b64encode(Path(request[name]).read_bytes()).decode('ascii')
        content.extend([{'type': 'input_text', 'text': name},
                        {'type': 'input_image', 'image_url': f'data:image/png;base64,{encoded}'}])
    payload = {'model': 'gpt-6-astra', 'store': False,
               'input': [{'role': 'user', 'content': content}]}
    http = Request(endpoint.rstrip('/') + '/responses', data=json.dumps(payload).encode(), headers={
        'Content-Type': 'application/json',
        'Authorization': 'Bearer ' + os.environ.get('DIRECT_EEF_PROXY_KEY', 'local-proxy'),
    })
    with urlopen(http, timeout=165) as response:
        reply = json.load(response)
    text = ''.join(part['text'] for item in reply.get('output', []) if item.get('type') == 'message'
                   for part in item.get('content', []) if part.get('type') == 'output_text')
    if not text:
        raise RuntimeError('Astra did not return a usable annotation')
    return json.loads(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frame', type=Path, nargs='?', help='Saved standoff or rotation review folder')
    parser.add_argument('--endpoint', default='http://127.0.0.1:4141/v1')
    args = parser.parse_args()
    if args.frame is None:
        print(json.dumps(annotate(json.load(sys.stdin), args.endpoint)))
        return

    import numpy as np
    from scripts.insert_key_grasp.insertion import ray_on_z, save_annotation, validate_annotation, yaw_for_axis

    request = json.loads((args.frame / 'vlm_request.json').read_text())
    pose = json.loads((args.frame / 'pose.json').read_text())
    annotation = annotate(request, args.endpoint)
    (args.frame / 'vlm_response.txt').write_text(json.dumps(annotation, indent=2))
    action, _, points = validate_annotation(annotation, request['image_size'], require_base=True)
    camera = np.asarray(pose['camera_to_world'])
    intrinsics = np.asarray(pose['camera_K'])
    first, second = [ray_on_z(point, intrinsics, camera, pose['surface_z']) for point in points['hole_axis']]
    yaw = yaw_for_axis(pose['key_axis_world'], second - first, action)
    save_annotation(args.frame, annotation, yaw)
    print((args.frame / 'direction.json').read_text())


if __name__ == '__main__':
    main()
