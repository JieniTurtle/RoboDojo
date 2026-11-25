"""Feed the insertion RGB observations to an Ollama vision model."""
import argparse
import base64
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, help='Installed vision-capable Ollama model')
    parser.add_argument('--host', default='http://127.0.0.1:11434')
    args = parser.parse_args()
    request = json.load(sys.stdin)
    image_keys = ('wrist_image', 'guide_image')
    images = [base64.b64encode(Path(request[key]).read_bytes()).decode('ascii') for key in image_keys]
    width, height = request['image_size']
    payload = {'model': args.model, 'format': 'json', 'stream': False,
               'messages': [{'role': 'user', 'images': images,
                             'content': f'Images in order: right wrist, orientation guide. '
                                        f'Right wrist resolution: {width} x {height}.\n'
                                        + request['instruction']}]}
    call = Request(args.host.rstrip('/') + '/api/chat', data=json.dumps(payload).encode(),
                   headers={'Content-Type': 'application/json'})
    with urlopen(call, timeout=110) as response:
        print(json.dumps(json.loads(json.load(response)['message']['content'])))


if __name__ == '__main__':
    main()
