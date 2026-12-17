#!/usr/bin/env python3
"""Serve diffusion requests over stdin/stdout using the model's Python environment."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import queue
import sys
import threading
import traceback


def load_generator(model_dir, **options):
    """Import only the diffusion package, without exposing ROS site-packages."""
    model_dir = Path(model_dir).resolve()
    spec = importlib.util.spec_from_file_location(
        'diffusion_model', model_dir / '__init__.py',
        submodule_search_locations=[str(model_dir)])
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load diffusion_model from {model_dir}')
    package = importlib.util.module_from_spec(spec)
    sys.modules['diffusion_model'] = package
    spec.loader.exec_module(package)
    from diffusion_model.sample import EmotionCurveGenerator

    return EmotionCurveGenerator(**options)


def serve(generator, incoming, outgoing, stop, cancelled, lock):
    """Process requests sequentially while the reader accepts cancellation."""
    while not stop.is_set():
        request = incoming.get()
        if request is None or stop.is_set():
            return
        request_id = request['id']

        def is_cancelled():
            with lock:
                return stop.is_set() or request_id in cancelled

        try:
            curve = generator.generate_emotion_curve(
                request['emotion'], request['start'], request['end'], cancel=is_cancelled)
            if is_cancelled():
                raise InterruptedError('Emotion sampling cancelled')
            result = {'type': 'result', 'id': request_id, 'curve': curve.tolist(),
                      'report': generator.last_report}
        except InterruptedError:
            result = {'type': 'cancelled', 'id': request_id}
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            result = {'type': 'error', 'id': request_id,
                      'message': f'{type(error).__name__}: {error}'}
        finally:
            with lock:
                cancelled.discard(request_id)
        outgoing(result)


def read_requests(incoming, stop, cancelled, lock):
    """Read commands independently so cancellation works during sampling."""
    try:
        for line in sys.stdin:
            request = json.loads(line)
            operation = request.get('op')
            if operation == 'generate':
                incoming.put(request)
            elif operation == 'cancel':
                with lock:
                    cancelled.add(request['id'])
            elif operation == 'shutdown':
                break
            else:
                raise ValueError(f'Unknown pipe operation: {operation!r}')
    except Exception:
        traceback.print_exc(file=sys.stderr)
    finally:
        stop.set()
        incoming.put(None)


def main():
    """Load the model once, announce readiness, then serve until stdin closes."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', required=True)
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--device', default=None)
    parser.add_argument('--candidates', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=10)
    parser.add_argument('--torch-num-threads', type=int, default=2)
    args = parser.parse_args()
    # Reserve a private copy of stdout for the protocol. Python and native model
    # diagnostics both go to stderr, keeping the JSON pipe unambiguous.
    with os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1) as protocol:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

        def send(message):
            protocol.write(json.dumps(message, allow_nan=False) + '\n')
            protocol.flush()

        try:
            import torch

            if args.torch_num_threads < 1:
                raise ValueError('torch_num_threads must be positive')
            torch.set_num_threads(args.torch_num_threads)
            generator = load_generator(
                args.model_dir, checkpoint=args.checkpoint, device=args.device,
                candidates=args.candidates, batch_size=args.batch_size)
            send({'type': 'ready', 'au_order': generator.au_order,
                  'fps': generator.fps, 'scenarios': generator.scenarios,
                  'pid': os.getpid(), 'python': sys.executable,
                  'python_version': sys.version.split()[0], 'torch_version': torch.__version__,
                  'device': generator.device})
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            send({'type': 'error', 'message': f'{type(error).__name__}: {error}'})
            return 1
        incoming = queue.Queue()
        stop = threading.Event()
        cancelled = set()
        lock = threading.Lock()
        reader = threading.Thread(target=read_requests,
                                  args=(incoming, stop, cancelled, lock), daemon=True)
        reader.start()
        try:
            serve(generator, incoming, send, stop, cancelled, lock)
        except BrokenPipeError:
            pass
        finally:
            stop.set()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
