"""Run saved visual prompts on the reference images, without starting physics."""
import json
import os
from pathlib import Path
import selectors
import subprocess

from PIL import Image, ImageDraw


def main():
    root = Path(__file__).resolve().parents[2]
    prompts = json.loads((Path(__file__).with_name('transfer_prompts.json')).read_text())
    out = root/'outputs/insert_key_grasp/transfer_prompt_check'
    out.mkdir(exist_ok=True)
    worker_env = os.environ.copy()
    for name in ('LD_LIBRARY_PATH', 'PYTHONPATH', 'PYTHONHOME'):
        worker_env.pop(name, None)
    with (out/'sam2.log').open('w') as log:
        worker = subprocess.Popen([
            '/home/squirtle/Desktop/graduation_project/tracker/.venv-sam2/bin/python',
            '-u', str(Path(__file__).with_name('tracker.py'))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, env=worker_env)
        try:
            selector = selectors.DefaultSelector()
            selector.register(worker.stdout, selectors.EVENT_READ)
            for camera in ('cam_head', 'cam_right_wrist'):
                folder = out/camera
                folder.mkdir(exist_ok=True)
                prompt_path = folder/'prompts.json'
                prompt_path.write_text(json.dumps(prompts[camera], indent=2))
                image = root/prompts['reference_dir']/f'{camera}.png'
                annotation = Image.open(image).convert('RGB')
                draw = ImageDraw.Draw(annotation)
                for obj, color in zip(prompts[camera]['objects'], ('yellow', 'lime', 'cyan')):
                    draw.rectangle(obj['box'], outline=color, width=2)
                    draw.text(tuple(obj['box'][:2]), str(obj['id']), fill=color)
                annotation.save(folder/'visual_annotation.png')
                worker.stdin.write(json.dumps({'image': str(image), 'prompts': str(prompt_path),
                    'output': str(folder), 'mode': 'masks', 'stream': camera})+'\n')
                worker.stdin.flush()
                if not selector.select(timeout=150):
                    raise TimeoutError('SAM2 initialization timed out; inspect sam2.log')
                response = json.loads(worker.stdout.readline())
                print(camera, response, flush=True)
                if not response['ok']:
                    raise RuntimeError(response['error'])
        finally:
            worker.terminate()
            worker.wait(timeout=10)


if __name__ == '__main__':
    main()
