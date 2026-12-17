"""Exercise the real ROS service, smoother and playback with deterministic sampling."""

import json
import threading
import time

from au_player.au_player import AU_NAMES, au_values_to_joints, JOINT_NAMES
from au_player.au_visualization_smooth import get_smooth_npz
from diffusion_model_ros.emotion_show import EmotionShowNode
from diffusion_model_ros.srv import StartEmotion
import numpy as np
import pytest
import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray


class DeterministicGenerator:
    """Replace only neural sampling, retaining all ROS and playback behavior."""

    au_order = tuple(AU_NAMES)
    fps = 30
    scenarios = ('excited',)
    last_report = {'candidates': 15}

    def __init__(self):
        self.calls = []

    def generate_emotion_curve(self, emotion, start, end, *, cancel=None):
        """Return a short, endpoint-conditioned curve for fast integration tests."""
        self.calls.append((emotion, start.copy(), end.copy()))
        fraction = np.linspace(0, 1, 13)
        return start[:, None] * (1 - fraction) + end[:, None] * fraction


def wait_for(predicate, timeout=8):
    """Wait for an observable result from the executor or worker."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError('Timed out waiting for pipeline state')


def test_smoothing_duration_bounds_and_endpoints():
    """Retain duration and conditions while respecting derivative limits."""
    fraction = np.linspace(0, 1, 128)
    curve = np.stack([i * 0.1 + 2 * fraction + 0.5 * np.sin(np.pi * fraction)
                      for i in range(11)])
    result = get_smooth_npz(curve)
    assert result.shape == (11, 509)
    np.testing.assert_array_equal(result[:, [0, -1]], curve[:, [0, -1]])
    assert result.min() >= 0 and result.max() <= 5
    assert np.abs(np.diff(result) * 120).max() <= 50 + 1e-5
    assert np.abs(np.diff(result, n=2) * 120**2).max() <= 200 + 1e-5


@pytest.mark.parametrize('debug', [True, False])
def test_service_and_playback(tmp_path, debug):
    """Check idle silence, measured start, one-shot/continuous mode and final hold."""
    context = Context()
    # Isolate fake robot traffic from every normal ROS node in the workspace.
    rclpy.init(context=context, domain_id=217)
    executor = SingleThreadedExecutor(context=context)
    helper = Node('emotion_pipeline_test', context=context)
    generator = DeterministicGenerator()
    node = None
    thread = None
    try:
        node = EmotionShowNode(
            context=context, generator=generator,
            parameter_overrides=[Parameter('debug', value=debug),
                                 Parameter('debug_dir', value=str(tmp_path))])
        measured = np.zeros(11)
        measured[4] = 1.5
        state = JointState()
        state.name = JOINT_NAMES
        state.position = au_values_to_joints(measured, node.au2joint_data).tolist()
        publisher = helper.create_publisher(JointState, '/joint_states', 10)
        helper.create_timer(0.005, lambda: publisher.publish(state))
        messages = []
        helper.create_subscription(Float64MultiArray, '/mujoco_ctrl',
                                   lambda message: messages.append(message.data), 100)
        client = helper.create_client(StartEmotion, '/start_emotion')
        executor.add_node(node)
        executor.add_node(helper)
        thread = threading.Thread(target=executor.spin, daemon=True)
        thread.start()
        assert client.wait_for_service(timeout_sec=3)
        time.sleep(0.15)
        assert node.emotion is None and not messages and not generator.calls

        def call(emotion):
            request = StartEmotion.Request()
            request.emotion = emotion
            future = client.call_async(request)
            wait_for(future.done)
            return future.result()

        assert not call('unknown_emotion').success
        assert call('excited').success
        wait_for(lambda: len(generator.calls) >= (1 if debug else 3))
        np.testing.assert_allclose(generator.calls[0][1], measured, atol=0.01)
        if debug:
            wait_for(lambda: node.emotion is None and node.playback_done.is_set())
        else:
            wait_for(lambda: len(generator.calls) >= 3 and node.playing)
            assert call('').success
            wait_for(lambda: node.playback_done.is_set())
        assert messages
        count = len(generator.calls)
        time.sleep(0.2)
        assert len(generator.calls) == count
        message_count = len(messages)
        time.sleep(0.1)
        assert len(messages) == message_count
        expected = au_values_to_joints(generator.calls[-1][2], node.au2joint_data)
        np.testing.assert_allclose(messages[-1], expected)
        if debug:
            directories = list(tmp_path.iterdir())
            assert count == 1 and len(directories) == 1
            directory = directories[0]
            with np.load(directory / 'generated_30hz.npz') as generated:
                with np.load(directory / 'smoothed_120hz.npz') as smoothed:
                    np.testing.assert_allclose(np.diff(smoothed['time']), 1 / 120)
                    np.testing.assert_allclose(generated['time'][-1], smoothed['time'][-1])
                    for name in AU_NAMES:
                        np.testing.assert_allclose(generated[name][[0, -1]],
                                                   smoothed[name][[0, -1]])
            assert (directory / 'curves.png').is_file()
            with (directory / 'ranking.json').open() as stream:
                assert json.load(stream)['candidates'] == 15
            assert call('excited').success
            wait_for(lambda: len(generator.calls) == 2)
            wait_for(lambda: node.emotion is None and node.playback_done.is_set())
        else:
            assert not list(tmp_path.iterdir())
    finally:
        if node is not None:
            node.stop_worker()
        executor.shutdown()
        if thread is not None:
            thread.join(timeout=3)
        if node is not None:
            node.destroy_node()
        helper.destroy_node()
        context.try_shutdown()
