"""Exercise real subprocess pipes, cancellation, failures and environment separation."""

from pathlib import Path
import shutil
import sys
import threading
import time

from diffusion_model_ros.model_pipe_client import ModelPipeClient
import numpy as np
import pytest


@pytest.fixture
def pipe_options(tmp_path):
    """Run the real worker with a small deterministic stand-in model environment."""
    from diffusion_model_ros import model_pipe_worker

    worker = tmp_path / 'model_pipe_worker.py'
    shutil.copyfile(model_pipe_worker.__file__, worker)
    (tmp_path / 'torch.py').write_text(
        "__version__ = 'test-environment'\ndef set_num_threads(value):\n    pass\n")
    model = tmp_path / 'diffusion_model'
    model.mkdir()
    (model / '__init__.py').write_text('')
    (model / 'sample.py').write_text("""
import os
import time


class Curve:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class EmotionCurveGenerator:
    def __init__(self, **options):
        self.au_order = [f'au{i}' for i in range(11)]
        self.fps = 30
        self.scenarios = ['excited', 'slow', 'error', 'crash', 'hang', 'noisy']
        self.device = 'cpu'
        self.calls = 0

    def generate_emotion_curve(self, emotion, start, end, cancel=None):
        self.calls += 1
        if emotion == 'error':
            raise ValueError('test model failure')
        if emotion == 'crash':
            os._exit(7)
        if emotion == 'hang':
            time.sleep(10)
        if emotion == 'slow':
            for i in range(300):
                if cancel():
                    raise InterruptedError('cancelled')
                time.sleep(0.01)
        if emotion == 'noisy':
            print('Python model stdout')
            os.write(1, b'native model stdout\\n')
            print('large diagnostic ' * 10000)
        self.last_report = {'calls': self.calls, 'pid': os.getpid()}
        return Curve([[s + (e - s) * i / 4 for i in range(5)]
                      for s, e in zip(start, end)])
""")
    return {'python_executable': sys.executable, 'model_dir': str(model),
            'worker_path': str(worker), 'startup_timeout': 5.0, 'request_timeout': 5.0}


def test_reuse_diagnostics_and_model_errors(pipe_options):
    """Keep one process across calls and isolate protocol data from model output."""
    diagnostics = []
    client = ModelPipeClient(**pipe_options, log=diagnostics.append)
    try:
        assert 'torch' not in sys.modules
        start, end = np.zeros(11), np.linspace(0, 3, 11)
        curve = client.generate_emotion_curve('noisy', start, end)
        np.testing.assert_allclose(curve[:, [0, -1]].T, [start, end])
        assert client.last_report['calls'] == 1
        assert Path(client.info['python']).resolve() == Path(sys.executable).resolve()
        client.generate_emotion_curve('excited', end, start)
        assert client.last_report['calls'] == 2
        assert client.last_report['pid'] == client.info['pid']
        with pytest.raises(ValueError, match='test model failure'):
            client.generate_emotion_curve('error', start, end)
        client.generate_emotion_curve('excited', start, end)
        assert client.last_report['calls'] == 4
    finally:
        client.close()
    assert any('Python model stdout' in line for line in diagnostics)
    assert any('native model stdout' in line for line in diagnostics)
    assert client._process.poll() is not None


def test_cancel_then_reuse(pipe_options):
    """Drain a cancelled response so the next request receives its own result."""
    client = ModelPipeClient(**pipe_options)
    cancel = threading.Event()
    timer = threading.Timer(0.05, cancel.set)
    timer.start()
    try:
        with pytest.raises(InterruptedError):
            client.generate_emotion_curve('slow', np.zeros(11), np.ones(11), cancel=cancel.is_set)
        client.generate_emotion_curve('excited', np.zeros(11), np.ones(11))
        assert client.last_report['calls'] == 2
    finally:
        timer.cancel()
        client.close()


@pytest.mark.parametrize('emotion', ['crash', 'hang'])
def test_failed_process_is_reaped(pipe_options, emotion):
    """Surface crashes/timeouts and terminate an unresponsive model process."""
    client = ModelPipeClient(**{**pipe_options, 'request_timeout': 0.2})
    try:
        with pytest.raises((RuntimeError, TimeoutError)):
            client.generate_emotion_curve(emotion, np.zeros(11), np.ones(11))
        assert client._process.poll() is not None
    finally:
        client.close()


def test_close_during_generation(pipe_options):
    """Unblock a caller waiting for a model that does not respond to cancellation."""
    client = ModelPipeClient(**pipe_options)
    outcome = []

    def generate():
        try:
            client.generate_emotion_curve('hang', np.zeros(11), np.ones(11))
        except InterruptedError:
            outcome.append('closed')

    thread = threading.Thread(target=generate)
    thread.start()
    time.sleep(0.05)
    client.close()
    thread.join(timeout=3)
    assert not thread.is_alive() and outcome == ['closed']
    assert client._process.poll() is not None


def test_startup_failure(pipe_options):
    """Report a missing model directory instead of silently hanging at startup."""
    with pytest.raises(RuntimeError, match='FileNotFoundError'):
        ModelPipeClient(**{**pipe_options, 'model_dir': '/tmp/nonexistent_catface_model_package'})
