"""Validate base tracking on saved wrist frames without restarting physics."""
import argparse
import json
import os
from pathlib import Path
import selectors
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from scripts.insert_key_grasp.insertion import VLM_INSTRUCTION, validate_annotation
from scripts.insert_key_grasp.insertion_base import BaseTrack
from scripts.insert_key_grasp.insertion_vlm_deepseek import DEFAULT_ENDPOINT, annotate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Existing insertion directory with hole_tracking.json')
    parser.add_argument('output', type=Path, help='New diagnostic output directory')
    parser.add_argument('--endpoint', default=DEFAULT_ENDPOINT,
                        help='OpenAI-compatible endpoint shared with the DeepSeek Harness')
    parser.add_argument('--annotation', type=Path, help='Reuse a replay annotation for the identical source image')
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    output.mkdir(parents=True)
    history = json.loads((source / 'hole_tracking.json').read_text())
    first = source / next(iter(history))
    pose = json.loads((first / 'pose.json').read_text())
    request = json.loads((first / 'vlm_request.json').read_text())
    request.update(instruction=VLM_INSTRUCTION, wrist_image=str(first / 'cam_right_wrist.png'),
                   guide_image=str(first / 'orientation_guide.png'))
    request.pop('head_image', None)
    (output / 'vlm_request.json').write_text(json.dumps(request, indent=2))
    if args.annotation is None:
        annotation = annotate(request, args.endpoint)
    else:
        saved_request = json.loads((args.annotation.parent / 'vlm_request.json').read_text())
        if (Path(saved_request['wrist_image']).resolve() != Path(request['wrist_image']).resolve() or
                saved_request['image_size'] != request['image_size']):
            raise RuntimeError('Replay annotation belongs to a different source image')
        annotation = json.loads(args.annotation.read_text())
    (output / 'annotation.json').write_text(json.dumps(annotation, indent=2))
    _, boxes, points = validate_annotation(annotation, pose['image_size'], require_base=True)
    prompts = output / 'prompts.json'
    prompts.write_text(json.dumps({'image_size': pose['image_size'], 'objects': [
        {'id': 1, 'box': boxes['key'].tolist(), 'points': [points['key_anchor'].tolist()], 'labels': [1]},
        {'id': 2, 'box': boxes['hole'].tolist(), 'points': [points['hole_entry'].tolist()], 'labels': [1]},
        {'id': 3, 'box': boxes['base'].tolist(), 'points': points['base_points'].tolist(), 'labels': [1, 1]},
    ]}, indent=2))
    worker_env = os.environ.copy()
    for name in ('LD_LIBRARY_PATH', 'PYTHONPATH', 'PYTHONHOME'):
        worker_env.pop(name, None)
    worker_env['SAM2_DEVICE'] = 'cuda:0'
    records, tracker = {}, None
    with (output / 'sam2.log').open('w') as log:
        worker = subprocess.Popen([
            '/home/squirtle/Desktop/graduation_project/tracker/.venv-sam2/bin/python',
            '-u', str(Path(__file__).with_name('tracker.py'))], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=log, text=True, env=worker_env)
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(worker.stdout, selectors.EVENT_READ)
                for name, saved in history.items():
                    folder = output / name
                    folder.mkdir()
                    image_path = source / name / 'cam_right_wrist.png'
                    worker.stdin.write(json.dumps({'image': str(image_path), 'prompts': str(prompts),
                        'output': str(folder / 'sam2'), 'mode': 'masks', 'stream': 'base_replay'}) + '\n')
                    worker.stdin.flush()
                    if not selector.select(timeout=150):
                        raise TimeoutError('SAM2 replay timed out')
                    response = json.loads(worker.stdout.readline())
                    if not response['ok']:
                        raise RuntimeError(response['error'])
                    rgb = np.asarray(Image.open(image_path).convert('RGB'))
                    base, hole, key = [np.asarray(Image.open(folder / f'sam2/mask_{index}.png')) > 0
                                       for index in (3, 2, 1)]
                    camera_pose = saved.get('camera_to_world')
                    if camera_pose is None:
                        camera_pose = json.loads((source / name / 'pose.json').read_text())['camera_to_world']
                    camera = np.asarray(camera_pose)
                    if tracker is None:
                        tracker = BaseTrack(rgb, base, hole, key, points['hole_entry'], points['hole_axis'],
                                            points['base_points'], np.asarray(pose['camera_K']), camera,
                                            pose['surface_z'])
                    try:
                        record = tracker.update(rgb, base, hole, key, camera)
                    except RuntimeError as error:
                        records[name] = {'usable': False, 'reason': str(error)}
                        raise
                    records[name] = record
                    image = Image.fromarray(rgb)
                    draw = ImageDraw.Draw(image)
                    for column, row in record['base_feature_xy']:
                        draw.ellipse((column-1, row-1, column+1, row+1), fill='lime')
                    for index, (column, row) in enumerate(record['base_reference_xy']):
                        draw.ellipse((column-4, row-4, column+4, row+4), outline='yellow', width=2)
                        draw.text((column+5, row), f'B{index+1}', fill='yellow')
                    column, row = record['hole_xy']
                    draw.ellipse((column-4, row-4, column+4, row+4), outline='red', width=2)
                    draw.text((8, 8), 'REPLAY ' + record['method'], fill='white')
                    image.save(folder / 'base_tracking.png')
                    print(name, record['method'], 'hole_occluded', record['hole_occluded'],
                          'rms_px', round(record['reprojection_rms_px'], 3), flush=True)
        finally:
            (output / 'records.json').write_text(json.dumps(records, indent=2))
            worker.terminate()
            try:
                worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
    print('Replay passed; this does not verify physical insertion.', flush=True)


if __name__ == '__main__':
    main()
