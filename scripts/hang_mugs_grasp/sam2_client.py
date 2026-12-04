"""Minimal client for the isolated SAM2 worker used by this repository."""
import json
import os
from pathlib import Path
import selectors
import subprocess

DEFAULT_PYTHON = "/home/squirtle/Desktop/graduation_project/tracker/.venv-sam2/bin/python"
DEFAULT_WORKER = "scripts/insert_key_grasp/tracker.py"


class Sam2Worker:
    def __init__(self, python=DEFAULT_PYTHON, worker=DEFAULT_WORKER, device="cuda:0", timeout=180):
        if not Path(python).is_file():
            raise FileNotFoundError(f"SAM2 interpreter not found: {python}")
        environment = os.environ.copy()
        environment["SAM2_DEVICE"] = device
        if device == "cpu":
            environment["CUDA_VISIBLE_DEVICES"] = ""
        for name in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME"):
            environment.pop(name, None)
        self.timeout = timeout
        self.process = subprocess.Popen(
            [python, "-u", worker], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, env=environment)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)

    def _read(self):
        if not self.selector.select(timeout=self.timeout):
            stderr = ""
            if self.process.poll() is not None:
                stderr = (self.process.stderr.read() or "")[-2000:]
            raise TimeoutError(f"SAM2 worker did not answer within {self.timeout}s: {stderr}")
        line = self.process.stdout.readline()
        if not line:
            stderr = (self.process.stderr.read() or "")[-2000:]
            raise RuntimeError(f"SAM2 worker exited: {stderr}")
        response = json.loads(line)
        if not response.get("ok"):
            raise RuntimeError(f"SAM2 worker error: {response.get('error')}")
        return response["result"]

    def segment(self, image, prompts, output, stream="camera", mode="masks"):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        prompts_path = output / "sam2_prompts.json"
        prompts_path.write_text(json.dumps(prompts, indent=2))
        request = {"image": str(Path(image).resolve()), "prompts": str(prompts_path),
                   "output": str(output.resolve()), "stream": stream, "mode": mode}
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        return self._read()

    def close(self):
        try:
            if self.process.poll() is None:
                self.process.stdin.close()
                self.process.wait(timeout=30)
        except Exception:
            self.process.kill()
        finally:
            self.selector.close()
