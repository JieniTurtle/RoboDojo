"""Stream synchronized camera views to a failure-tolerant MP4 during motion."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from env.camera_manager.capture.render_sync import wait_for_latest_cameras


class ExecutionRecorder:
    def __init__(self, env, output, dt, fps=25):
        self.env = env
        self.output = Path(output)
        self.dt = float(dt)
        self.fps = fps
        self.step_count = 0
        self.next_sample = 1.0 / fps
        self.frame_count = 0
        self.phase = 'initial_hover'
        self.target = None
        self.started = time.monotonic()
        self.process = None
        self.closed = False
        self.ffmpeg = shutil.which('ffmpeg')
        if self.ffmpeg is None:
            raise RuntimeError('Video recording requires ffmpeg; use --no-video to disable recording')
        self.log = (self.output/'video_ffmpeg.log').open('w')
        self.timeline = (self.output/'video_frames.jsonl').open('w')
        self.original_step = env.sim_step
        env.sim_step = self.step
        try:
            self.font = ImageFont.truetype('DejaVuSans.ttf', 15)
        except OSError:
            self.font = ImageFont.load_default()

    def set_phase(self, phase, target=None):
        self.phase = phase
        self.target = None if target is None else np.asarray(target).tolist()

    def step(self, *args, **kwargs):
        result = self.original_step(*args, **kwargs)
        self.step_count += 1
        sim_time = self.step_count * self.dt
        if sim_time + 1e-9 >= self.next_sample:
            self.capture(kind='motion')
            self.next_sample += 1.0 / self.fps
        return result

    def capture(self, phase=None, kind='event'):
        if self.closed:
            return
        if phase is not None:
            self.set_phase(phase)
        # Rendering does not advance physics. One synchronized delivery is enough
        # with the zero-delay Kit settings already installed by run.py.
        wait_for_latest_cameras(self.env, min_passes=1, max_passes=16)
        names = self.env.camera_manager.camera_names[0]
        images = []
        for name in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
            index = names.index(name)
            # Fetch RGB only; avoid copying the validation segmentation per frame.
            capture = self.env.capture_manager
            buffer = capture._output_buffers[index]['rgb']
            pixels, _ = capture.tiled_cameras[index].get_data('rgb', out=buffer)
            if hasattr(pixels, 'numpy'):
                pixels = pixels.numpy()
            images.append(Image.fromarray(np.asarray(pixels)[0, :, :, :3].copy()))
        width, height = images[0].size
        canvas = Image.new('RGB', (width*3, height+48), (20, 20, 20))
        draw = ImageDraw.Draw(canvas)
        for index, (label, image) in enumerate(zip(('Head', 'Left wrist', 'Right wrist'), images)):
            canvas.paste(image.resize((width, height)), (index*width, 48))
            draw.text((index*width+8, 26), label, fill='white', font=self.font)
        sim_time = self.step_count*self.dt
        title = f'sim {sim_time:.3f}s | {self.phase}'
        if self.target is not None:
            title += ' | target XYZ(m): ' + ', '.join(f'{v:.4f}' for v in self.target)
        draw.text((8, 3), title, fill='white', font=self.font)
        if self.process is None:
            video_env = os.environ.copy()
            for name in ('LD_LIBRARY_PATH', 'PYTHONPATH', 'PYTHONHOME'):
                video_env.pop(name, None)
            self.process = subprocess.Popen([
                self.ffmpeg, '-hide_banner', '-loglevel', 'warning', '-y',
                '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{canvas.width}x{canvas.height}',
                '-r', str(self.fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
                '-preset', 'ultrafast', '-crf', '23', '-threads', '2',
                '-pix_fmt', 'yuv420p', '-g', str(self.fps),
                # Completed fragments remain playable even after a hard process exit.
                '-movflags', '+frag_keyframe+empty_moov+default_base_moof',
                str(self.output/'execution.mp4')], stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=self.log, env=video_env)
        self.process.stdin.write(canvas.tobytes())
        self.timeline.write(json.dumps({'frame': self.frame_count, 'sim_step': self.step_count,
            'sim_seconds': sim_time, 'wall_seconds': time.monotonic()-self.started,
            'phase': self.phase, 'target': self.target, 'kind': kind})+'\n')
        self.timeline.flush()
        self.frame_count += 1

    def close(self, status):
        if self.closed:
            return
        errors = []
        try:
            self.capture(phase=status, kind='terminal')
        except Exception as exc:
            errors.append(f'Terminal frame: {exc}')
        self.closed = True
        self.env.sim_step = self.original_step
        code = None
        try:
            if self.process is not None:
                try:
                    self.process.stdin.close()
                except (BrokenPipeError, OSError) as exc:
                    errors.append(str(exc))
                try:
                    code = self.process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    code = self.process.wait(timeout=5)
                    errors.append('ffmpeg finalization timed out')
        finally:
            self.timeline.close()
            self.log.close()
            (self.output/'video_summary.json').write_text(json.dumps({
                'status': status, 'frames': self.frame_count, 'fps': self.fps,
                'sim_seconds': self.step_count*self.dt,
                'playback_seconds': self.frame_count/self.fps,
                'wall_seconds': time.monotonic()-self.started, 'encoder_exit_code': code,
                'errors': errors,
                'time_basis': 'Simulation-time samples plus stage/terminal frames; algorithm waits are not replayed in wall time.',
                'views': ['cam_head', 'cam_left_wrist', 'cam_right_wrist'],
            }, indent=2))
        if errors or code not in (0, None):
            raise RuntimeError(f'Video finalization failed; see {self.output / "video_summary.json"}')
