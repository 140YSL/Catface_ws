#!/usr/bin/env python3
"""
Cache JointState messages persistently and decode 11 AU intensities on demand.

已有 ROS 节点中调用::

    from diffusion_model_ros.joint2au_decode import joint2au_decode
    au_values = joint2au_decode(self)

也可直接调用 ``joint2au_decode()``。首次调用启动后台线程和长期订阅，
后续调用复用接收端；只缓存最新一条消息，解码只在函数调用时执行。
默认缓存有效期 50 ms，没有新鲜缓存时最多等待 100 ms，超时返回全零。
可在程序启动时调用 ``start_joint_state_listener(self)`` 提前建立订阅，
避免首次读取才开始 DDS 发现；后台线程独立处理接收，无需调用方 spin。
程序退出时自动清理，也可调用 ``shutdown_joint_state_listener(self)``。
每个进程独立缓存，反复启动本文件不会保留上一次进程的订阅。
直接运行本文件会持续打印 AU 状态，按 Ctrl+C 退出。
"""

import atexit
from functools import lru_cache
from pathlib import Path
import threading
import time

import numpy as np
import rclpy
from rclpy.context import Context
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.utilities import get_default_context
from sensor_msgs.msg import JointState


AU_DESCRIPTIONS = {
    'LAU143': '左眼闭眼',
    'RAU143': '右眼闭眼',
    'AU109+110': '皱鼻+上唇提升',
    'AU118': '唇部前撅',
    'AU26': '下颌下垂',
    'LEAD101': '左耳向前',
    'LEAD104': '左耳旋转',
    'LEAD106': '左耳向后',
    'READ101': '右耳向前',
    'READ104': '右耳旋转',
    'READ106': '右耳向后',
}
AU_NAMES = tuple(AU_DESCRIPTIONS)
JOINT_NAMES = (
    'neck_pitch', 'neck_yaw', 'Head', 'Jaw',
    'left_upper_palate', 'right_upper_palate',
    'left_eye_bottom_skin', 'left_eye_upper_skin',
    'right_eye_bottom_skin', 'right_eye_upper_skin',
    'left_ear_rotate', 'left_ear', 'right_ear_rotate', 'right_ear',
)
WAIT_TIMEOUT_SEC = 0.1
MAX_STATE_AGE_SEC = 0.05
NEUTRAL_TOLERANCE_RAD = 1e-4

# 使用映射表的实际对应关系：101/106 共用 ear，104 对应 ear_rotate。
# 眼皮选择 upper_skin，避免 bottom_skin 中更长的平台段。
DECODE_GROUPS = (
    ('left_eye_upper_skin', ('LAU143',)),
    ('right_eye_upper_skin', ('RAU143',)),
    ('left_upper_palate', ('AU109+110', 'AU118')),
    ('Jaw', ('AU26',)),
    ('left_ear', ('LEAD101', 'LEAD106')),
    ('left_ear_rotate', ('LEAD104',)),
    ('right_ear', ('READ101', 'READ106')),
    ('right_ear_rotate', ('READ104',)),
)


def _default_mapping_path():
    """Resolve the mapping from workspace sources or the au_player share directory."""
    source = (Path(__file__).resolve().parents[2] / 'au_player'
              / 'config' / 'au2joint_smooth.npy')
    if source.is_file():
        return source
    from ament_index_python.packages import get_package_share_directory

    return (Path(get_package_share_directory('au_player'))
            / 'config' / 'au2joint_smooth.npy')


@lru_cache(maxsize=4)
def _load_inverse_mapping(mapping_path):
    """Cache monotonic inverse tables, keeping the smallest intensity on plateaus."""
    table = np.load(mapping_path, allow_pickle=False)
    if (table.ndim != 3 or table.shape[0] != len(AU_NAMES)
            or table.shape[1] < 2 or table.shape[2] != len(JOINT_NAMES)
            or not np.isfinite(table).all()):
        raise ValueError('Expected finite au2joint mapping of shape (11, N>=2, 14)')
    intensity = np.linspace(0.0, 5.0, table.shape[1])
    # 正向代码对所有 AU 贡献求和，因此中性位置也使用零强度贡献之和。
    neutral = table[:, 0, :].sum(axis=0)
    groups = []
    for joint_name, au_names in DECODE_GROUPS:
        joint_index = JOINT_NAMES.index(joint_name)
        branches = []
        for au_name in au_names:
            au_index = AU_NAMES.index(au_name)
            displacement = (table[au_index, :, joint_index]
                            - table[au_index, 0, joint_index])
            direction = float(np.sign(displacement[-1]))
            distance = displacement * direction
            if (direction == 0 or np.any(np.diff(distance) < -1e-12)):
                raise ValueError(f'{au_name}/{joint_name} must be monotonic')
            # 平台段不可唯一逆解，选择达到该角度的最小 AU 强度。
            distance, first = np.unique(distance, return_index=True)
            branches.append((au_index, direction, distance, intensity[first]))
        if len(branches) == 2 and branches[0][1] == branches[1][1]:
            raise ValueError(f'Mutually exclusive AUs for {joint_name} need opposite signs')
        groups.append((joint_name, float(neutral[joint_index]), branches))
    return groups


def decode_joint_state(message, mapping_path=None):
    """
    Decode one JointState into a float list ordered by AU_DESCRIPTIONS.

    按 name 匹配 position，不依赖消息关节顺序。缺失或非有限的关节只使其
    对应 AU 为零；name/position 长度不一致时整条消息返回全零。
    中性位置附近 1e-4 rad 内视为零，以抑制仿真静止时的微小浮点抖动。
    超出标定范围的角度饱和到对应方向 AU 强度 5；错误方向为零。
    """
    result = np.zeros(len(AU_NAMES), dtype=np.float64)
    if len(message.name) != len(message.position):
        return result.tolist()
    positions = dict(zip(message.name, message.position))
    path = _default_mapping_path() if mapping_path is None else Path(mapping_path)
    for joint_name, neutral, branches in _load_inverse_mapping(str(path.resolve())):
        position = positions.get(joint_name)
        if position is None or not np.isfinite(position):
            continue
        displacement = float(position) - neutral
        if abs(displacement) <= NEUTRAL_TOLERANCE_RAD:
            continue
        for au_index, direction, distance, intensity in branches:
            signed_distance = displacement * direction
            if signed_distance > 0:
                result[au_index] = np.interp(
                    signed_distance, distance, intensity, left=0.0, right=5.0)
    return np.clip(result, 0.0, 5.0).tolist()


class _JointStateReceiver:
    """Own a persistent subscription, executor thread and latest-message cache."""

    def __init__(self, context, owns_context=False):
        self.context = context
        self.owns_context = owns_context
        self.condition = threading.Condition()
        self.closed = False
        self.message = None
        self.received_at = 0.0
        self.node = None
        self.executor = None
        try:
            self.node = Node(
                'joint2au_decode_listener', context=context,
                use_global_arguments=False, enable_rosout=False,
                start_parameter_services=False,
            )
            self.subscription = self.node.create_subscription(
                JointState, '/joint_states', self._receive,
                qos_profile_sensor_data,
            )
            self.executor = SingleThreadedExecutor(context=context)
            self.executor.add_node(self.node)
            self.thread = threading.Thread(
                target=self._run, name='joint2au_listener', daemon=True)
            self.thread.start()
        except Exception:
            self._destroy()
            raise

    def _receive(self, message):
        # 不允许空消息、长度错误或非有限数据覆盖有效缓存。
        if (not message.name or len(message.name) != len(message.position)
                or not np.isfinite(message.position).all()):
            return
        with self.condition:
            self.message = message
            self.received_at = time.monotonic()
            self.condition.notify_all()

    def _run(self):
        try:
            while not self.closed and self.context.ok():
                self.executor.spin_once(timeout_sec=0.05)
        except ExternalShutdownException:
            pass
        finally:
            with self.condition:
                self.closed = True
                self.condition.notify_all()
            self._destroy()

    def _destroy(self):
        if self.executor is not None:
            self.executor.shutdown()
        if self.node is not None:
            self.node.destroy_node()
        if self.owns_context:
            self.context.try_shutdown()

    def latest(self, timeout_sec, max_age_sec):
        deadline = time.monotonic() + timeout_sec
        with self.condition:
            while not self.closed and self.context.ok():
                now = time.monotonic()
                if (self.message is not None
                        and now - self.received_at <= max_age_sec):
                    return self.message
                remaining = deadline - now
                if remaining <= 0:
                    break
                self.condition.wait(timeout=remaining)
        return None

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        # 最多一个 spin_once 周期后由接收线程统一销毁资源，避免并发销毁。
        self.thread.join()


_receivers = {}
_receivers_lock = threading.Lock()


def _get_receiver(node):
    """Reuse one listener per caller context, or one for standalone calls."""
    key = node.context if node is not None else None
    with _receivers_lock:
        receiver = _receivers.get(key)
        if receiver is not None:
            if not receiver.closed and receiver.context.ok():
                return receiver
            receiver.close()
            del _receivers[key]
        context = key if key is not None else get_default_context()
        owns_context = False
        if not context.ok():
            if node is not None:
                return None
            context = Context()
            rclpy.init(args=[], context=context)
            owns_context = True
        receiver = _JointStateReceiver(context, owns_context)
        _receivers[key] = receiver
        return receiver


def start_joint_state_listener(node=None):
    """Start the reusable background listener early, before the first AU read."""
    if _get_receiver(node) is None:
        raise RuntimeError('Cannot start listener: supplied node context is shut down')


def shutdown_joint_state_listener(node=None):
    """Stop the listener used by this node context or by standalone calls."""
    key = node.context if node is not None else None
    with _receivers_lock:
        receiver = _receivers.pop(key, None)
        if receiver is not None:
            receiver.close()


def _shutdown_all_listeners():
    """Release receivers at process exit without shutting down caller contexts."""
    with _receivers_lock:
        for receiver in _receivers.values():
            receiver.close()
        _receivers.clear()


atexit.register(_shutdown_all_listeners)


def joint2au_decode(node=None, *, mapping_path=None,
                    timeout_sec=WAIT_TIMEOUT_SEC, max_age_sec=MAX_STATE_AGE_SEC):
    """
    Decode the latest fresh JointState, waiting only when the cache is stale.

    node 可传已有 rclpy Node，仅借用 context，不 spin、不销毁调用方节点。
    同一 context 的有参调用共享一个后台接收端，无参调用复用独立的接收入口。
    使用单调时钟判断接收时间，不依赖仿真时间。缓存超过 max_age_sec 后必须
    等待新消息；timeout_sec 内仍无新鲜消息则返回 11 个 0.0，不返回过期状态。
    timeout_sec=0 表示只检查缓存、不等待；max_age_sec 必须大于零。
    首次节点初始化、映射加载等开销不计入消息等待时限。
    映射路径错误或格式错误会抛出异常，避免误报为全零关节状态。
    """
    path = _default_mapping_path() if mapping_path is None else Path(mapping_path)
    _load_inverse_mapping(str(path.resolve()))
    if (not np.isfinite(timeout_sec) or timeout_sec < 0
            or not np.isfinite(max_age_sec) or max_age_sec <= 0):
        raise ValueError('timeout_sec must be finite and >= 0; max_age_sec must be finite and > 0')
    receiver = _get_receiver(node)
    message = None if receiver is None else receiver.latest(timeout_sec, max_age_sec)
    if message is None:
        return [0.0] * len(AU_NAMES)
    return decode_joint_state(message, path)


if __name__ == '__main__':
    start_joint_state_listener()
    try:
        while True:
            print(dict(zip(AU_NAMES, joint2au_decode())))
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        shutdown_joint_state_listener()
