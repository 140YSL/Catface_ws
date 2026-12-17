"""Play file-backed or in-memory AU curves on /mujoco_ctrl."""

from pathlib import Path
import threading

from ament_index_python.packages import get_package_share_directory
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import Trigger

AU_NAMES = [
    'LAU143', 'RAU143', 'AU109+110', 'AU118', 'AU26',
    'LEAD101', 'LEAD104', 'LEAD106', 'READ101', 'READ104', 'READ106',
]
JOINT_NAMES = [
    'neck_pitch', 'neck_yaw', 'Head', 'Jaw',
    'left_upper_palate', 'right_upper_palate',
    'left_eye_bottom_skin', 'left_eye_upper_skin',
    'right_eye_bottom_skin', 'right_eye_upper_skin',
    'left_ear_rotate', 'left_ear', 'right_ear_rotate', 'right_ear',
]
AU_IDX = np.arange(len(AU_NAMES))
AU_DESCRIPTIONS = dict(zip(AU_NAMES, [
    '左眼闭眼', '右眼闭眼', '皱鼻+上唇提升', '唇部前撅', '下颌下垂',
    '左耳向前', '左耳旋转', '左耳向后', '右耳向前', '右耳旋转', '右耳向后',
]))


def _config_path(name):
    """Prefer workspace mapping files, falling back to installed package data."""
    source = Path(__file__).resolve().parents[1] / 'config' / name
    if source.is_file():
        return str(source)
    return str(Path(get_package_share_directory('au_player')) / 'config' / name)


TIME2AU_PATH = _config_path('seedance_test_manual.npz')
AU2JOINT_DATA_PATH = _config_path('au2joint_smooth.npy')
AU2JOINT_INDEX_PATH = _config_path('au2joint_smooth.npz')


def load_from_npz(npz_path):
    """Read a curve without retaining an open archive handle."""
    with np.load(npz_path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def load_from_npy(npy_path):
    """Read an AU-to-joint lookup table."""
    return np.load(npy_path, allow_pickle=False)


def au_values_to_joints(au_values, au2joint_data):
    """Interpolate each AU in the mapping and sum all 14-joint contributions."""
    values = np.asarray(au_values, dtype=np.float64)
    if values.shape != (len(AU_NAMES),) or not np.isfinite(values).all():
        raise ValueError('Expected 11 finite AU intensities')
    strength = np.clip(values, 0, 5) * (au2joint_data.shape[1] - 1) / 5
    index = np.minimum(strength.astype(int), au2joint_data.shape[1] - 2)
    weight = (strength - index)[:, None]
    lower = au2joint_data[AU_IDX, index]
    upper = au2joint_data[AU_IDX, index + 1]
    return (lower + weight * (upper - lower)).sum(axis=0)


def change_time2joint(time2au_data, au2joint_data, time):
    """Convert a file-style AU dictionary at a given time to 14 joint values."""
    values = [np.interp(time, time2au_data['time'], time2au_data[name])
              for name in AU_NAMES]
    return au_values_to_joints(values, au2joint_data)


class AU_player_Node(Node):
    """Play AU curves, optionally without the standalone demo and idle publishing."""

    def __init__(self, *, node_name='au_player_node', standalone=True,
                 playback_fps=50, mapping_path=None, **node_kwargs):
        super().__init__(node_name, **node_kwargs)
        self._play_lock = threading.Lock()
        self._standalone = standalone
        self.playback_done = threading.Event()
        self.playback_done.set()
        self.au2joint_data = load_from_npy(mapping_path or AU2JOINT_DATA_PATH)
        if (self.au2joint_data.ndim != 3 or self.au2joint_data.shape[0] != 11
                or self.au2joint_data.shape[1] < 2 or self.au2joint_data.shape[2] != 14
                or not np.isfinite(self.au2joint_data).all()):
            raise ValueError('Expected finite AU-to-joint mapping (11, N>=2, 14)')
        if not np.isfinite(playback_fps) or playback_fps <= 0:
            raise ValueError('playback_fps must be positive')
        self.joint_values = np.zeros(len(JOINT_NAMES), dtype=np.float64)
        self.playing = False
        self.start_time = None
        self.time2au_data = None
        self.total_time = 0.0
        self._reset_at_end = standalone
        if standalone:
            self.time2au_data = load_from_npz(TIME2AU_PATH)
            self.total_time = float(self.time2au_data['time'][-1])
            self.srv = self.create_service(Trigger, 'start_au_player', self.start_callback)
        self.publisher_ = self.create_publisher(Float64MultiArray, '/mujoco_ctrl', 10)
        self.timer = self.create_timer(1.0 / playback_fps, self.timer_callback)

    def start_callback(self, request, response):
        """Start the original file-backed demo."""
        with self._play_lock:
            if self.playing:
                response.success = False
                response.message = 'AU player is already playing.'
                return response
            self.start_time = self.get_clock().now().nanoseconds / 1e9
            self.playing = True
            self.playback_done.clear()
        response.success = True
        response.message = 'AU player started.'
        return response

    def play_curve_immediately(self, curve, fps=120):
        """
        Start an in-memory (11, T) curve and return its completion Event.

        Nonblocking: a ROS executor must spin this node to publish the frames.
        The endpoint is sent once and held, without returning to neutral.
        A currently playing curve cannot be replaced until it finishes.
        """
        curve = np.asarray(curve, dtype=np.float64)
        if (curve.ndim != 2 or curve.shape[0] != 11 or curve.shape[1] < 2
                or not np.isfinite(curve).all() or np.any((curve < 0) | (curve > 5))
                or not np.isfinite(fps) or fps <= 0):
            raise ValueError('Expected finite (11, T>=2) curve in [0,5] and positive fps')
        data = {name: curve[i].copy() for i, name in enumerate(AU_NAMES)}
        data['time'] = np.arange(curve.shape[1]) / fps
        with self._play_lock:
            if self.playing:
                raise RuntimeError('A curve is already playing')
            self.time2au_data = data
            self.total_time = float(data['time'][-1])
            self._reset_at_end = False
            self.start_time = self.get_clock().now().nanoseconds / 1e9
            self.playing = True
            self.playback_done.clear()
        return self.playback_done

    def stop_playback(self):
        """Stop publishing an embedded curve without sending a neutral command."""
        with self._play_lock:
            self.playing = False
            self.start_time = None
            self.playback_done.set()

    def timer_callback(self):
        """Interpolate and publish at the configured timer rate."""
        with self._play_lock:
            finished = False
            if self.playing:
                elapsed = self.get_clock().now().nanoseconds / 1e9 - self.start_time
                finished = elapsed >= self.total_time
                self.joint_values = change_time2joint(
                    self.time2au_data, self.au2joint_data, min(elapsed, self.total_time))
                if finished:
                    self.playing = False
                    self.start_time = None
                    if self._reset_at_end:
                        self.joint_values = np.zeros(len(JOINT_NAMES), dtype=np.float64)
            elif not self._standalone:
                return
            msg = Float64MultiArray()
            msg.data = self.joint_values.tolist()
            self.publisher_.publish(msg)
            if finished:
                self.playback_done.set()


def main(args=None):
    """Run the standalone file-backed player."""
    rclpy.init(args=args)
    node = None
    try:
        node = AU_player_Node()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
