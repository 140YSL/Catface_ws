#!/usr/bin/env python3
"""视频逐帧预测 52 点，计算 AU 估计值，并反查标定曲线得到 AU 强度。

直接运行本文件；所有用户参数均在下方常量区设置，不使用 argparse。
"""

from pathlib import Path
import sys

import cv2
import numpy as np

if __package__:
    from . import landmark2au_analysis as analysis
    from .realcat_landmark_generate import DEFAULT_MODEL_DIR, PROJECT_SRC, load_pipeline, predict
else:
    import landmark2au_analysis as analysis
    from realcat_landmark_generate import DEFAULT_MODEL_DIR, PROJECT_SRC, load_pipeline, predict


# ================= 用户配置（修改这里，不使用命令行参数） =================
WORKSPACE = PROJECT_SRC.parent
VIDEO_PATH = WORKSPACE / 'cat_video/organized_real/drowsy/1.mp4'
CURVES_PATH = PROJECT_SRC / 'landmark2AU/config/landmark2au_curves.npy'
# ZEROFACE_PATH = WORKSPACE / 'cat_video/test/zeroface_seedance.json'
ZEROFACE_PATH = WORKSPACE / 'src/landmark2AU/config/real_cat_kuangdang.json'
MODEL_DIR = DEFAULT_MODEL_DIR
BBOX_MODEL_PATH = MODEL_DIR / 'cat_face_localizer.tflite'
LANDMARK_MODEL_PATH = MODEL_DIR / 'cat_face_landmarks_full.tflite'
CROP_MARGIN = 0.10
EAR_PITCH_SIGN = {'left': 1, 'right': 1}  # -1 可交换对应耳的前后方向
FPS_FALLBACK = 30.0  # 视频无法提供有效 FPS 时使用
MAX_FRAMES = 0  # 0 表示完整视频；正整数可用于短片段验证
PROGRESS_EVERY = 100
OVERWRITE = True  # 是否允许覆盖输出文件
# NPY 第一维必须遵循曲线编辑器 smooth_landmark2au.py 的固定顺序。
AU_NAMES = (
    'LAU143', 'RAU143', 'LEAD104', 'READ104', 'LEAD101', 'READ101',
    'LEAD106', 'READ106', 'AU109-110', 'AU26', 'AU118',
)
# ======================================================================


def load_inverse_curves(path):
    """校验标定文件，将每条曲线转换为升序估计值 -> 强度。"""
    curves = np.load(path, allow_pickle=False)
    if not isinstance(curves, np.ndarray):
        curves.close()
        raise ValueError('标定文件必须是 NPY 数组')
    if (curves.shape != (len(AU_NAMES), 501, 2)
            or curves.dtype.kind not in 'fiu' or not np.isfinite(curves).all()):
        raise ValueError('曲线必须是有限数值数组，形状为 (11, 501, 2)')
    if not np.allclose(curves[:, :, 0], np.arange(501) / 100, rtol=0, atol=1e-6):
        raise ValueError('曲线横坐标必须为 0–5，步长 0.01')
    inverse = []
    for name, curve in zip(AU_NAMES, curves):
        x, y = curve[:, 0], curve[:, 1]
        delta = np.diff(y)
        if np.all(delta > 0):
            inverse.append((y.copy(), x.copy()))
        elif np.all(delta < 0):
            inverse.append((y[::-1].copy(), x[::-1].copy()))
        else:
            raise ValueError(f'{name}: 估计值曲线必须严格单调，否则无法唯一反查强度')
    return inverse


def map_intensities(estimates, inverse):
    """线性反插值；超出范围取对应端点，缺失估计值保持 NaN。"""
    return np.array([
        np.interp(value, y, x) if np.isfinite(value) else np.nan
        for value, (y, x) in zip(estimates, inverse)
    ], dtype=np.float64)


def calculate_estimates(points, reference):
    """逐个调用原公式；某个 AU 退化不丢弃其他有效 AU。"""
    values = np.full(len(AU_NAMES), np.nan)
    errors = []
    for i, name in enumerate(AU_NAMES):
        try:
            if name == 'AU26':
                value = analysis.AU26_estimate(points, reference)
            elif name == 'AU109-110':
                value = analysis.AU109_110_estimate(points, reference)
            elif name == 'AU118':
                value = analysis.AU118_estimate(points, reference)
            else:
                side = 'left' if name[0] == 'L' else 'right'
                if name[1:] == 'AU143':
                    value = analysis.AU143_estimate(points, reference, side)
                elif name[1:] == 'EAD104':
                    value = analysis.EAD104_estimate(points, reference, side)
                elif name[1:] == 'EAD101':
                    value = analysis.EAD101_estimate(points, reference, side, EAR_PITCH_SIGN[side])
                else:
                    value = analysis.EAD106_estimate(points, reference, side, EAR_PITCH_SIGN[side])
            if not np.isfinite(value):
                raise ValueError('计算结果不是有限数值')
            values[i] = value
        except (ValueError, FloatingPointError) as error:
            errors.append(f'{name}: {error}')
    return values, errors


# 与 au_tagger/annotation_store.py 的字段和顺序保持一致。
EXPORT_AU_NAMES = (
    'LAU143', 'RAU143', 'AU109+110', 'AU118', 'AU26',
    'LEAD101', 'LEAD104', 'LEAD106', 'READ101', 'READ104', 'READ106',
)
EXPORT_AU_DESCRIPTIONS = (
    '左眼闭眼', '右眼闭眼', '皱鼻+上唇提升', '唇部前撅', '下颌下垂',
    '左耳向前', '左耳旋转', '左耳向后', '右耳向前', '右耳旋转', '右耳向后',
)


def save_au_npz(path, times, intensities):
    """按标注工具字段格式导出，保留连续反查强度及缺失值 NaN。"""
    values = np.asarray(intensities, dtype=np.float64)
    if values.shape != (len(times), len(AU_NAMES)):
        raise ValueError('AU 强度数组形状必须为 (帧数, 11)')
    columns = {
        name: values[:, AU_NAMES.index(name.replace('+', '-'))]
        for name in EXPORT_AU_NAMES
    }
    mode = 'wb' if OVERWRITE else 'xb'
    with Path(path).open(mode) as stream:
        np.savez_compressed(
            stream, frame_indices=np.arange(len(times), dtype=np.int64),
            time=np.asarray(times, dtype=np.float64),
            au_names=np.asarray(EXPORT_AU_NAMES, dtype=np.str_),
            au_descriptions=np.asarray(EXPORT_AU_DESCRIPTIONS, dtype=np.str_),
            **columns,
        )


def run():
    """执行配置指定的视频；每个解码帧都独立调用模型。"""
    video_path = Path(VIDEO_PATH).expanduser().resolve()
    output = video_path.with_name(video_path.stem + '_auto.npz')
    curves_path = Path(CURVES_PATH).expanduser().resolve()
    reference_path = Path(ZEROFACE_PATH).expanduser().resolve()
    bbox_model = Path(BBOX_MODEL_PATH).expanduser().resolve()
    landmark_model = Path(LANDMARK_MODEL_PATH).expanduser().resolve()
    for path in (video_path, curves_path, reference_path, bbox_model, landmark_model):
        if not path.is_file():
            raise FileNotFoundError(f'文件不存在: {path}')
    if (not 0 <= CROP_MARGIN <= 1 or not np.isfinite(FPS_FALLBACK)
            or FPS_FALLBACK <= 0 or MAX_FRAMES < 0 or PROGRESS_EVERY < 1
            or any(EAR_PITCH_SIGN.get(side) not in (-1, 1) for side in ('left', 'right'))):
        raise ValueError('请检查裁剪边距、FPS、帧数、进度间隔及耳部方向配置')
    inputs = {video_path, curves_path, reference_path, bbox_model, landmark_model}
    if output in inputs:
        raise ValueError(f'输出文件不能覆盖输入: {output}')
    if output.exists() and not OVERWRITE:
        raise FileExistsError(f'输出已存在: {output}；如需覆盖请设置 OVERWRITE=True')
    inverse = load_inverse_curves(curves_path)
    _, _, reference = analysis.load_reference(reference_path)
    pipeline = load_pipeline()
    localizer = pipeline.TFLiteRunner(bbox_model)
    landmarker = pipeline.TFLiteRunner(landmark_model)
    capture = cv2.VideoCapture(str(video_path))
    all_intensities, times = [], []
    try:
        if not capture.isOpened():
            raise RuntimeError(f'无法打开视频: {video_path}')
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = FPS_FALLBACK
            print(f'视频 FPS 无效，使用 FPS_FALLBACK={fps}', flush=True)
        while MAX_FRAMES == 0 or len(times) < MAX_FRAMES:
            ok, frame = capture.read()
            if not ok:
                break
            points = np.full((52, 2), np.nan)
            estimates = np.full(len(AU_NAMES), np.nan)
            frame_errors = []
            try:
                bbox, _, landmarks = predict(frame, localizer, landmarker, pipeline, CROP_MARGIN)
                points = analysis.pack_points(landmarks, bbox)
                estimates, frame_errors = calculate_estimates(points, reference)
            except (ValueError, RuntimeError, cv2.error) as error:
                frame_errors.append(f'landmark: {error}')
            intensities = map_intensities(estimates, inverse)
            index = len(times)
            times.append(index / fps)
            all_intensities.append(intensities)
            if frame_errors:
                print(f'帧 {index}: {"; ".join(frame_errors)}', file=sys.stderr)
            if len(times) % PROGRESS_EVERY == 0:
                print(f'已处理 {len(times)} 帧', flush=True)
    finally:
        capture.release()
    if not times:
        raise ValueError('视频没有可解码帧')
    save_au_npz(output, times, all_intensities)
    print(f'完成：{len(times)} 帧，保留计算得到的连续 AU 强度\n输出：{output}')
    return output


def main():
    try:
        run()
    except (ImportError, OSError, ValueError, RuntimeError, KeyError) as error:
        print(f'处理失败: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
