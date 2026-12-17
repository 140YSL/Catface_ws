#!/usr/bin/env python3
"""
Generate, smooth and play AU transitions on demand through /start_emotion.

No intermediate files are used in normal mode. DEBUG runs one cycle per request
and saves the input conditions, selected curve, smoothed curve and joint curve.
"""

from datetime import datetime
import json
from pathlib import Path
import threading

from ament_index_python.packages import get_package_share_directory
from au_player.au_player import AU_NAMES, AU_player_Node, au_values_to_joints
from au_player.au_visualization_smooth import get_smooth_npz
from diffusion_model_ros.srv import StartEmotion
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException

if __package__:
    from .joint2au_decode import (
        joint2au_decode, shutdown_joint_state_listener, start_joint_state_listener,
    )
    from .model_pipe_client import default_model_dir, default_model_python, ModelPipeClient
else:
    from joint2au_decode import (
        joint2au_decode, shutdown_joint_state_listener, start_joint_state_listener,
    )
    from model_pipe_client import default_model_dir, default_model_python, ModelPipeClient


DEBUG = True
NUM_CANDIDATES = 15
SOURCE_FPS = 30
PLAYBACK_FPS = 120


def default_endpoints_path():
    """Resolve editable workspace configuration or its installed copy."""
    source = Path(__file__).resolve().parents[1] / 'config' / 'emotion_endpoints.json'
    if source.is_file():
        return str(source)
    return str(Path(get_package_share_directory('diffusion_model_ros'))
               / 'config' / 'emotion_endpoints.json')


def load_endpoints(path):
    """Validate endpoint presets and their explicit AU channel order."""
    with Path(path).open(encoding='utf-8') as stream:
        config = json.load(stream)
    if config['au_order'] != AU_NAMES:
        raise ValueError('Endpoint au_order does not match the playback AU order')
    presets = {}
    for emotion, states in config['emotions'].items():
        states = np.asarray(states, dtype=np.float64)
        if (states.ndim != 2 or states.shape[0] < 1 or states.shape[1] != 11
                or not np.isfinite(states).all() or np.any((states < 0) | (states > 5))):
            raise ValueError(f'{emotion}: expected one or more 11-AU states in [0,5]')
        presets[emotion] = states
    return presets


class EmotionShowNode(AU_player_Node):
    """Keep ROS callbacks responsive while a worker generates each transition."""

    def __init__(self, *, generator=None, **node_kwargs):
        super().__init__(node_name='emotion_show', standalone=False,
                         playback_fps=PLAYBACK_FPS, **node_kwargs)
        self.declare_parameter('debug', DEBUG)
        self.declare_parameter('endpoints_path', default_endpoints_path())
        self.declare_parameter('checkpoint', '')
        self.declare_parameter('device', '')
        self.declare_parameter('sample_batch_size', 10)
        self.declare_parameter('torch_num_threads', 2)
        self.declare_parameter('model_python', default_model_python())
        self.declare_parameter('model_dir', default_model_dir())
        self.declare_parameter('model_startup_timeout', 120.0)
        self.declare_parameter('model_request_timeout', 300.0)
        self.declare_parameter('debug_dir', str(Path.cwd() / 'src/diffusion_model_ros/emotion_debug'))
        self.debug = self.get_parameter('debug').value
        self.endpoints = load_endpoints(self.get_parameter('endpoints_path').value)
        self.debug_dir = Path(self.get_parameter('debug_dir').value).expanduser()
        self.emotion = None
        self._revision = 0
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._rng = np.random.default_rng()
        if generator is None:
            self.get_logger().info('正在启动 Conda 模型进程并加载 EMA 权重……')
            generator = ModelPipeClient(
                python_executable=self.get_parameter('model_python').value,
                model_dir=self.get_parameter('model_dir').value,
                checkpoint=self.get_parameter('checkpoint').value or None,
                device=self.get_parameter('device').value or None,
                candidates=NUM_CANDIDATES,
                batch_size=self.get_parameter('sample_batch_size').value,
                torch_num_threads=self.get_parameter('torch_num_threads').value,
                startup_timeout=self.get_parameter('model_startup_timeout').value,
                request_timeout=self.get_parameter('model_request_timeout').value,
                log=lambda message: self.get_logger().info(f'[model] {message}'))
            self.get_logger().info(
                f'模型进程就绪：PID={generator.info["pid"]}，'
                f'Python={generator.info["python_version"]}，'
                f'设备={generator.info["device"]}')
        self.generator = generator
        if tuple(generator.au_order) != tuple(AU_NAMES) or generator.fps != SOURCE_FPS:
            self._close_generator()
            raise ValueError('This pipeline requires the canonical 11 AUs at 30 Hz')
        self.supported_emotions = sorted(set(self.endpoints) & set(generator.scenarios))
        if not self.supported_emotions:
            self._close_generator()
            raise ValueError('No emotion has both a trained label and endpoint presets')
        start_joint_state_listener(self)
        self.emotion_service = self.create_service(
            StartEmotion, '/start_emotion', self.start_emotion_callback)
        self._worker = threading.Thread(target=self._run, name='emotion_worker', daemon=True)
        self._worker.start()
        self.get_logger().info(
            f'等待 /start_emotion，支持 {self.supported_emotions}，DEBUG={self.debug}')

    def start_emotion_callback(self, request, response):
        """Set the requested emotion, or clear it with an empty string."""
        emotion = request.emotion.strip()
        if emotion and emotion not in self.supported_emotions:
            response.success = False
            response.message = (f'Unsupported emotion {emotion!r}; '
                                f'supported: {self.supported_emotions}')
            return response
        with self._condition:
            self.emotion = emotion or None
            self._revision += 1
            self._condition.notify_all()
        response.success = True
        response.message = (f'Accepted {emotion}; current playback finishes before switching.'
                            if emotion else 'Cleared emotion; current playback will finish.')
        return response

    def _cancelled(self, revision):
        """Discard a generated curve if its request was superseded or stopped."""
        with self._condition:
            return (self._stop.is_set() or not self.context.ok()
                    or revision != self._revision)

    def _clear_if_current(self, revision):
        """Clear a completed debug request without overwriting a newer request."""
        with self._condition:
            if revision == self._revision:
                self.emotion = None

    def _run(self):
        """Generate and play sequentially, always measuring a fresh start state."""
        while not self._stop.is_set() and self.context.ok():
            with self._condition:
                self._condition.wait_for(
                    lambda: self.emotion is not None or self._stop.is_set(), timeout=0.25)
                if self._stop.is_set():
                    return
                emotion, revision = self.emotion, self._revision
            if emotion is None:
                continue
            try:
                start = np.asarray(joint2au_decode(self), dtype=np.float64)
                states = self.endpoints[emotion]
                end = states[self._rng.integers(len(states))].copy()
                self.get_logger().info(f'{emotion}: 生成并评分 {NUM_CANDIDATES} 条候选曲线')
                curve = self.generator.generate_emotion_curve(
                    emotion, start, end, cancel=lambda: self._cancelled(revision))
                if self._cancelled(revision):
                    continue
                smooth = get_smooth_npz(curve, SOURCE_FPS, PLAYBACK_FPS)
                if self._cancelled(revision):
                    continue
                if self.debug:
                    self._save_debug(emotion, start, end, curve, smooth)
                # Serialize this final check/start with the service's revision update.
                with self._condition:
                    if self._stop.is_set() or revision != self._revision:
                        continue
                    done = self.play_curve_immediately(smooth, fps=PLAYBACK_FPS)
                self.get_logger().info(f'{emotion}: 开始播放 {smooth.shape[1]} 帧 / 120 Hz')
                while not done.wait(0.05):
                    if self._stop.is_set() or not self.context.ok():
                        return
                if self.debug:
                    self._clear_if_current(revision)
                self.get_logger().info(f'{emotion}: 本轮播放完成')
            except InterruptedError:
                continue
            except Exception as error:
                self._clear_if_current(revision)
                self.get_logger().error(f'{emotion}: 本轮停止：{type(error).__name__}: {error}')

    def _save_debug(self, emotion, start, end, curve, smooth):
        """Save inspectable curves, plots, conditions and all candidate scores."""
        directory = self.debug_dir / datetime.now().strftime('%m%d_%H%M')
        directory.mkdir(parents=True, exist_ok=False)
        np.savez(directory / 'conditions.npz', emotion=emotion, start=start, end=end,
                 au_order=AU_NAMES)
        for name, values, fps in [('generated_30hz', curve, SOURCE_FPS),
                                  ('smoothed_120hz', smooth, PLAYBACK_FPS)]:
            np.savez(directory / f'{name}.npz', time=np.arange(values.shape[1]) / fps,
                     **dict(zip(AU_NAMES, values)))
        joints = np.stack([au_values_to_joints(values, self.au2joint_data)
                           for values in smooth.T])
        np.savez(directory / 'joint_commands_120hz.npz',
                 time=np.arange(len(joints)) / PLAYBACK_FPS, joints=joints)
        with (directory / 'ranking.json').open('w', encoding='utf-8') as stream:
            json.dump(self.generator.last_report, stream, ensure_ascii=False,
                      indent=2, allow_nan=False)
        # Use an offscreen canvas so plotting in the worker never opens a GUI.
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        figure = Figure(figsize=(12, 9))
        FigureCanvasAgg(figure)
        axes = figure.subplots(3, 1, sharex=True)
        for axis, indices in zip(axes, [(0, 1), (2, 3, 4), tuple(range(5, 11))]):
            for index in indices:
                line, = axis.plot(np.arange(smooth.shape[1]) / PLAYBACK_FPS,
                                  smooth[index], label=AU_NAMES[index])
                axis.plot(np.arange(curve.shape[1]) / SOURCE_FPS, curve[index],
                          '--', alpha=0.35, color=line.get_color())
            axis.set_ylim(-0.1, 5.1)
            axis.legend(fontsize=8)
            axis.grid(alpha=0.3)
        axes[-1].set_xlabel('Time (s)')
        figure.suptitle(f'{emotion}: generated (dashed) / smoothed (solid)')
        figure.tight_layout()
        figure.savefig(directory / 'curves.png', dpi=120)
        self.get_logger().info(f'DEBUG 数据已保存：{directory}')

    def _close_generator(self):
        """Release the model process when using a generator with a close method."""
        close = getattr(self.generator, 'close', None)
        if close is not None:
            close()

    def stop_worker(self):
        """Stop playback, release the model process and close the state listener."""
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        self.stop_playback()
        self._close_generator()
        self._worker.join()
        shutdown_joint_state_listener(self)


def main(args=None):
    """Run the emotion service and the playback timer in the ROS executor."""
    rclpy.init(args=args)
    node = None
    try:
        node = EmotionShowNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.stop_worker()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
