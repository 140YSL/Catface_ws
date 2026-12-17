"""Call a persistent model subprocess over pipes without importing PyTorch."""

from collections import deque
import importlib.util
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

import numpy as np


def default_model_python():
    """Locate the existing cat_video_process environment without conda activation."""
    return str(Path.home() / 'miniconda3' / 'envs' / 'cat_video_process' / 'bin' / 'python')


def default_model_dir():
    """Locate the pure Python diffusion sources in a workspace or installation."""
    source = Path(__file__).resolve().parents[2] / 'diffusion_model'
    if (source / 'sample.py').is_file():
        return str(source)
    spec = importlib.util.find_spec('diffusion_model')
    if spec is not None and spec.origin:
        return str(Path(spec.origin).resolve().parent)
    raise FileNotFoundError('Set model_dir to the diffusion_model directory containing sample.py')


class ModelPipeClient:
    """Provide the generator interface through a serialized JSON-lines pipe."""

    def __init__(self, python_executable=None, model_dir=None, *, checkpoint=None,
                 device=None, candidates=15, batch_size=10, torch_num_threads=2,
                 startup_timeout=120.0, request_timeout=300.0, log=None, worker_path=None):
        if (not np.isfinite([startup_timeout, request_timeout]).all()
                or min(startup_timeout, request_timeout) <= 0):
            raise ValueError('Model timeouts must be finite and positive')
        python_path = Path(python_executable or default_model_python()).expanduser().absolute()
        if not python_path.is_file():
            raise FileNotFoundError(f'Model Python not found: {python_path}; set model_python')
        worker = Path(worker_path or Path(__file__).with_name('model_pipe_worker.py')).resolve()
        model_path = Path(model_dir or default_model_dir()).expanduser().resolve()
        command = [str(python_path), '-u', str(worker),
                   '--model-dir', str(model_path),
                   '--candidates', str(candidates), '--batch-size', str(batch_size),
                   '--torch-num-threads', str(torch_num_threads)]
        if checkpoint:
            command += ['--checkpoint', str(Path(checkpoint).expanduser().resolve())]
        if device:
            command += ['--device', device]
        environment = os.environ.copy()
        # ROS exports Python 3.12 paths. The child must discover NumPy/PyTorch
        # exclusively through its own interpreter, even when ROS is sourced.
        environment.pop('PYTHONPATH', None)
        environment.pop('PYTHONHOME', None)
        environment['PYTHONNOUSERSITE'] = '1'
        environment['PYTHONDONTWRITEBYTECODE'] = '1'
        self._closed = threading.Event()
        self._requests_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._responses = queue.Queue()
        self._stderr = deque(maxlen=30)
        self._next_id = 0
        self.request_timeout = request_timeout
        self.last_report = None
        self._process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding='utf-8', bufsize=1, env=environment)
        self._reader = threading.Thread(target=self._read_results, daemon=True)
        self._diagnostics = threading.Thread(target=self._read_stderr, args=(log,), daemon=True)
        self._reader.start()
        self._diagnostics.start()
        try:
            ready = self._receive(startup_timeout)
            if ready['type'] != 'ready':
                raise RuntimeError(ready.get('message', f'Unexpected model handshake: {ready}'))
            self.info = ready
            self.au_order = tuple(ready['au_order'])
            self.fps = ready['fps']
            self.scenarios = tuple(ready['scenarios'])
        except BaseException:
            self.close()
            raise

    def _read_results(self):
        """Read responses on a thread so callers can poll timeouts and cancellation."""
        try:
            for line in self._process.stdout:
                self._responses.put(json.loads(line))
        except Exception as error:
            self._responses.put({'type': 'error', 'message': f'Model protocol error: {error}'})
        finally:
            self._responses.put(None)

    def _read_stderr(self, log):
        """Drain model diagnostics to prevent a full stderr pipe blocking sampling."""
        for line in self._process.stderr:
            line = line.rstrip()
            self._stderr.append(line)
            if log is not None:
                try:
                    log(line)
                except Exception:
                    pass

    def _send(self, request):
        """Write one complete command without interleaving shutdown or cancellation."""
        with self._write_lock:
            try:
                self._process.stdin.write(json.dumps(request, allow_nan=False) + '\n')
                self._process.stdin.flush()
            except (OSError, ValueError) as error:
                raise RuntimeError('Model process pipe is closed') from error

    def _receive(self, timeout, *, cancel=None, request_id=None):
        """Await one response, forwarding cancellation while keeping responses aligned."""
        deadline = time.monotonic() + timeout
        cancellation_sent = False
        while not self._closed.is_set():
            if cancel is not None and cancel() and not cancellation_sent:
                self._send({'op': 'cancel', 'id': request_id})
                cancellation_sent = True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f'Model process exceeded its {timeout:g}s response timeout')
            try:
                response = self._responses.get(timeout=min(0.05, remaining))
            except queue.Empty:
                continue
            if response is None:
                detail = '\n'.join(self._stderr)
                raise RuntimeError(f'Model process exited unexpectedly.\n{detail}')
            if cancellation_sent:
                raise InterruptedError('Emotion sampling cancelled')
            return response
        raise InterruptedError('Model process is closing')

    def generate_emotion_curve(self, emotion, start, end, *, cancel=None):
        """Return the best (11, T) curve and retain its candidate scoring report."""
        endpoints = np.asarray([start, end], dtype=np.float64)
        if (endpoints.shape != (2, len(self.au_order))
                or not np.isfinite(endpoints).all()
                or np.any((endpoints < 0) | (endpoints > 5))):
            raise ValueError('start/end must each contain 11 finite AU values in [0,5]')
        with self._requests_lock:
            if self._closed.is_set():
                raise RuntimeError('Model process is closed')
            if cancel is not None and cancel():
                raise InterruptedError('Emotion sampling cancelled')
            self._next_id += 1
            request_id = self._next_id
            try:
                self._send({'op': 'generate', 'id': request_id, 'emotion': emotion,
                            'start': endpoints[0].tolist(), 'end': endpoints[1].tolist()})
                response = self._receive(
                    self.request_timeout, cancel=cancel, request_id=request_id)
                if response.get('id') != request_id:
                    raise RuntimeError(f'Model response does not match request {request_id}')
                if response['type'] == 'cancelled':
                    raise InterruptedError('Emotion sampling cancelled')
                if response['type'] == 'error':
                    raise ValueError(response['message'])
                if response['type'] != 'result':
                    raise RuntimeError(f'Unexpected model response: {response}')
                curve = np.asarray(response['curve'], dtype=np.float64)
                if (curve.ndim != 2 or curve.shape[0] != len(self.au_order)
                        or curve.shape[1] < 3 or not np.isfinite(curve).all()
                        or np.any((curve < 0) | (curve > 5))
                        or not np.allclose(curve[:, [0, -1]].T, endpoints, atol=1e-5)):
                    raise RuntimeError('Model returned an invalid curve or mismatched endpoints')
                self.last_report = response['report']
                return curve
            except (TimeoutError, RuntimeError):
                self.close()
                raise

    def close(self):
        """Close the worker promptly, escalating from graceful exit to terminate/kill."""
        with self._close_lock:
            self._close()

    def _close(self):
        """Reap the process once while serializing concurrent close calls."""
        if self._closed.is_set():
            return
        self._closed.set()
        try:
            self._send({'op': 'shutdown'})
        except RuntimeError:
            pass
        try:
            self._process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self._process.terminate()
            try:
                self._process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        self._reader.join(timeout=2)
        self._diagnostics.join(timeout=2)
        for stream in (self._process.stdin, self._process.stdout, self._process.stderr):
            try:
                stream.close()
            except OSError:
                # stdin may still hold a buffered shutdown command after a crash.
                pass
