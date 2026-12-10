#!/usr/bin/env python3
"""Plot 11 AU estimators against labeled AU intensity using one individual reference.

Each AU directory contains AU_NAME-INTENSITY images. All groups use the same
48 landmarks and four face-box corners from the shared zeroface.json.
Left/right and L/R always refer to image sides (not the cat's anatomical sides).
No intensity mapping, curve fitting, or per-curve rescaling is performed.
"""

from pathlib import Path
import argparse
import csv
import json

import cv2
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

if __package__:
    from .realcat_landmark_generate import DEFAULT_MODEL_DIR, PROJECT_SRC, load_pipeline, predict
else:
    from realcat_landmark_generate import DEFAULT_MODEL_DIR, PROJECT_SRC, load_pipeline, predict


SIM_DIRECTORY = PROJECT_SRC.parent / 'cat_video' / 'sim'
IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}


# Names identify AU estimators, not calibrated AU intensities.
METRICS = (
    'LAU143_estimate', 'RAU143_estimate',
    'LEAD104_estimate', 'READ104_estimate',
    'LEAD101_estimate', 'READ101_estimate',
    'LEAD106_estimate', 'READ106_estimate',
    'AU109-110_estimate', 'AU26_estimate', 'AU118_estimate',
)
DEFAULT_REFERENCE = PROJECT_SRC.parent / 'cat_video' / 'sim' / 'zeroface.json'


def pack_points(landmarks, bbox):
    """构造原图像素坐标 (52, 2)：0–47 关键点，48–51 脸框 TL/TR/BR/BL。"""
    landmarks = np.asarray(landmarks, dtype=np.float64)
    bbox = np.asarray(bbox, dtype=np.float64)
    if landmarks.shape != (48, 2) or bbox.shape != (4,):
        raise ValueError('Expected 48 landmarks and bbox [x1, y1, x2, y2]')
    x1, y1, x2, y2 = bbox
    if not np.isfinite(bbox).all() or x2 <= x1 or y2 <= y1:
        raise ValueError('Invalid face bounding box')
    result = np.concatenate((landmarks, [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]))
    if not np.isfinite(result).all():
        raise ValueError('Non-finite landmark coordinates')
    return result


def AU26_estimate(points, zeroface_points):
    """点2相对鼻点12、13中点的纵向高度差：当前减中性。

    两份输入均为原图的 (52, 2) 点集，函数内完成全部几何及相对中性计算。
    """
    measurements = []
    for raw in (points, zeroface_points):
        raw = np.asarray(raw, dtype=np.float64)
        if raw.shape != (52, 2) or not np.isfinite(raw).all():
            raise ValueError('Expected 52 finite pixel points: landmarks 0–47, box TL/TR/BR/BL 48–51')
        # 48–51 为脸框角点，保留输入供后续公式验证；当前公式不使用脸框。
        # 每个 AU 独立对当前点和中性点执行相同坐标处理，不缓存中间特征。
        # 按画面左右命名；横轴仍从画面左侧指向画面右侧。
        left = (raw[4] + raw[5]) / 2
        right = (raw[8] + raw[9]) / 2
        delta = right - left
        scale = np.linalg.norm(delta)
        if scale < 1e-6:
            raise ValueError('Degenerate interocular distance')
        horizontal = delta / scale
        vertical = np.array([-horizontal[1], horizontal[0]])
        centered = raw - (left + right) / 2
        p = np.stack((centered @ horizontal, centered @ vertical), axis=1) / scale
        nose = (p[12] + p[13]) / 2
        measurements.append(p[2, 1] - nose[1])
    current, neutral = measurements
    return float(current - neutral)


def AU109_110_estimate(points, zeroface_points):
    """双侧脸颊相对鼻部高度之和：当前减中性，取负半轴后取绝对值。

    与 AU118 使用相同几何计算：catFLW 图左33、34、43、47，图右35、36、44、48，
    鼻部13、14，代码索引均减1。两侧各求重心，相对鼻部的纵向高度相加。

    两份输入均为原图的 (52, 2) 点集，函数内完成全部几何及相对中性计算。
    """
    measurements = []
    for raw in (points, zeroface_points):
        raw = np.asarray(raw, dtype=np.float64)
        if raw.shape != (52, 2) or not np.isfinite(raw).all():
            raise ValueError('Expected 52 finite pixel points: landmarks 0–47, box TL/TR/BR/BL 48–51')
        # 48–51 为脸框角点，保留输入供后续公式验证；当前公式不使用脸框。
        # 每个 AU 独立对当前点和中性点执行相同坐标处理，不缓存中间特征。
        # 按画面左右命名；横轴仍从画面左侧指向画面右侧。
        left = (raw[4] + raw[5]) / 2
        right = (raw[8] + raw[9]) / 2
        delta = right - left
        scale = np.linalg.norm(delta)
        if scale < 1e-6:
            raise ValueError('Degenerate interocular distance')
        horizontal = delta / scale
        vertical = np.array([-horizontal[1], horizontal[0]])
        centered = raw - (left + right) / 2
        p = np.stack((centered @ horizontal, centered @ vertical), axis=1) / scale
        nose = p[[12, 13, 14, 15, 44, 45]].mean(axis=0)
        left_cheek = p[[32, 46]].mean(axis=0)
        right_cheek = p[[34, 47]].mean(axis=0)
        cheek_center = left_cheek + right_cheek
        measurements.append(cheek_center[1] - 2 * nose[1])
    current, neutral = measurements
    return float(abs(min(current - neutral, 0)))


def AU118_estimate(points, zeroface_points):
    """以双侧脸颊重心相对鼻部的下降作为候选特征，当前减中性取正半轴。

    catFLW 图左点33、34、43、47，图右点35、36、44、48；代码索引均减1。
    每侧四点求重心，相对鼻点13、14中点（代码12、13）的高度相加。
    高度沿校正后向下的纵轴，以眼间距归一化；先相加再作中性差及截零。

    两份输入均为原图的 (52, 2) 点集，函数内完成全部几何及相对中性计算。
    """
    measurements = []
    for raw in (points, zeroface_points):
        raw = np.asarray(raw, dtype=np.float64)
        if raw.shape != (52, 2) or not np.isfinite(raw).all():
            raise ValueError('Expected 52 finite pixel points: landmarks 0–47, box TL/TR/BR/BL 48–51')
        # 48–51 为脸框角点，保留输入供后续公式验证；当前公式不使用脸框。
        # 每个 AU 独立对当前点和中性点执行相同坐标处理，不缓存中间特征。
        # 按画面左右命名；横轴仍从画面左侧指向画面右侧。
        left = (raw[4] + raw[5]) / 2
        right = (raw[8] + raw[9]) / 2
        delta = right - left
        scale = np.linalg.norm(delta)
        if scale < 1e-6:
            raise ValueError('Degenerate interocular distance')
        horizontal = delta / scale
        vertical = np.array([-horizontal[1], horizontal[0]])
        centered = raw - (left + right) / 2
        p = np.stack((centered @ horizontal, centered @ vertical), axis=1) / scale
        nose = p[[12, 13]].mean(axis=0)
        left_cheek = p[[32, 33, 46]].mean(axis=0)
        right_cheek = p[[34, 35, 47]].mean(axis=0)
        cheek_center = (left_cheek + right_cheek) 
        measurements.append(cheek_center[1] - 2*nose[1])
    current, neutral = measurements
    return float(max(current - neutral, 0))


def AU143_estimate(points, zeroface_points, side):
    """左右眼局部眼睑间距/眼角宽度，返回相对中性眼开度的闭合比例。

    两份输入均为原图的 (52, 2) 点集，函数内完成全部几何及相对中性计算。
    """
    # side 为画面方向：left/L 为图片左侧，right/R 为图片右侧。
    if side not in ('left', 'right'):
        raise ValueError('side must be left or right')
    measurements = []
    for raw in (points, zeroface_points):
        raw = np.asarray(raw, dtype=np.float64)
        if raw.shape != (52, 2) or not np.isfinite(raw).all():
            raise ValueError('Expected 52 finite pixel points: landmarks 0–47, box TL/TR/BR/BL 48–51')
        # 48–51 为脸框角点，保留输入供后续公式验证；当前公式不使用脸框。
        # 每个 AU 独立对当前点和中性点执行相同坐标处理，不缓存中间特征。
        # 按画面左右命名；横轴仍从画面左侧指向画面右侧。
        left = (raw[4] + raw[5]) / 2
        right = (raw[8] + raw[9]) / 2
        delta = right - left
        scale = np.linalg.norm(delta)
        if scale < 1e-6:
            raise ValueError('Degenerate interocular distance')
        horizontal = delta / scale
        vertical = np.array([-horizontal[1], horizontal[0]])
        centered = raw - (left + right) / 2
        p = np.stack((centered @ horizontal, centered @ vertical), axis=1) / scale
        outer, inner, upper, lower = {
            'left': (4, 5, 6, 7), 'right': (8, 9, 10, 11),
        }[side]
        axis = p[inner] - p[outer]
        width = np.linalg.norm(axis)
        if width < 1e-6:
            raise ValueError('Degenerate eye width')
        normal = np.array([-axis[1], axis[0]]) / width
        measurements.append(abs(np.sum((p[lower] - p[upper]) * normal)) / width)
    current, neutral = measurements
    if neutral <= 1e-6:
        raise ValueError('Neutral reference eye must be open')
    return float((neutral - current) / neutral)


def EAD101_estimate(points, zeroface_points, side, pitch_sign=1):
    """向前俯仰：耳高相对中性缩短，默认耳尖相对耳根远离面部中轴。

    独立对齐两份原图(52, 2)点集，返回无量纲耳高缩短率，不映射0–5。
    中性耳根中点到耳尖定义纵轴；其画面内垂线近似俯仰轴。面部多点
    相似对齐仅补偿平移、缩放和面内旋转，不能恢复真实三维俯仰角。
    """
    # 左右均指画面方向；pitch_sign=-1 可交换前后方向解释。
    if side not in ('left', 'right'):
        raise ValueError('side must be left or right')
    if pitch_sign not in (-1, 1):
        raise ValueError('pitch_sign must be +1 or -1')
    current = np.asarray(points, dtype=np.float64)
    neutral = np.asarray(zeroface_points, dtype=np.float64)
    for raw in (current, neutral):
        if raw.shape != (52, 2) or not np.isfinite(raw).all():
            raise ValueError('Expected 52 finite pixel points: landmarks 0–47, box TL/TR/BR/BL 48–51')

    # 以眼角和鼻部多点最小二乘拟合保向相似变换，当前脸对齐中性脸。
    # 排除眼睑、嘴部及耳部点，避免目标耳动作影响对齐；不校正三维头姿。
    anchors = [4, 5, 8, 9, 12, 13, 14, 15, 44, 45]
    source_center = current[anchors].mean(axis=0)
    target_center = neutral[anchors].mean(axis=0)
    source = current[anchors] - source_center
    target = neutral[anchors] - target_center
    source_energy = np.sum(source * source)
    target_energy = np.sum(target * target)
    if source_energy < 1e-12 or target_energy < 1e-12:
        raise ValueError('Degenerate facial alignment landmarks')
    left, singular, right = np.linalg.svd(source.T @ target)
    if singular[1] <= 1e-8 * singular[0]:
        raise ValueError('Degenerate facial alignment geometry')
    correction = np.ones(2)
    if np.linalg.det(left @ right) < 0:
        correction[-1] = -1
    rotation = (left * correction) @ right
    scale = np.sum(singular * correction) / source_energy
    if scale <= 1e-12:
        raise ValueError('Degenerate facial alignment scale')
    aligned = (current - source_center) @ rotation * scale + target_center

    # 中性鼻轴确定内外方向，中性耳纵轴为估计俯仰轴的垂线。
    nose_upper = (neutral[12] + neutral[13]) / 2
    nose_lower = (neutral[44] + neutral[45]) / 2
    nose_axis = nose_lower - nose_upper
    nose_length = np.linalg.norm(nose_axis)
    if nose_length < 1e-6:
        raise ValueError('Degenerate neutral nasal midline')
    horizontal = np.array([nose_axis[1], -nose_axis[0]]) / nose_length
    eye_distance = np.linalg.norm((neutral[8] + neutral[9]
                                  - neutral[4] - neutral[5]) / 2)
    if eye_distance < 1e-6:
        raise ValueError('Degenerate neutral interocular distance')
    a, tip, b, inward_sign = {
        'left': (22, 24, 26, 1), 'right': (27, 29, 31, -1),
    }[side]
    neutral_vector = neutral[tip] - (neutral[a] + neutral[b]) / 2
    current_vector = aligned[tip] - (aligned[a] + aligned[b]) / 2
    neutral_height = np.linalg.norm(neutral_vector)
    if neutral_height < 1e-6:
        raise ValueError('Degenerate neutral ear axis')
    ear_axis = neutral_vector / neutral_height
    current_height = abs(current_vector @ ear_axis)
    shortening = max(1 - current_height / neutral_height, 0)
    inward = (inward_sign * pitch_sign
              * ((current_vector - neutral_vector) @ horizontal) / eye_distance)
    # 位移不超过中性眼间距5%时不判前后，减少关键点抖动造成的切换。
    direction_tolerance = 0.025
    return float(shortening if inward < -direction_tolerance else 0)


def EAD104_estimate(points, zeroface_points, side):
    """鼻部中轴校正后，耳廓点对沿中性耳轴垂线的平均相对缩短率。

    两份输入均为原图的 (52, 2) 点集，函数内完成全部几何及相对中性计算。
    鼻轴由上缘12、13中点指向下缘44、45中点；中性耳轴由耳根中点
    指向耳尖，作为三维旋转轴的二维近似。在鼻轴坐标系内固定此轴的
    位置和角度，相当于随当前鼻轴平移、旋转，并按眼间距缩放迁移。
    左耳使用23–25、22–26，右耳使用28–30、27–31；先分别计算相对
    中性投影宽度的缩短率，再平均并截零。返回无量纲比例，不是弧度，
    不恢复真实三维旋转角；对中性后先增宽的弱动作可能返回零。
    """
    # side 为画面方向：left/L 为图片左侧，right/R 为图片右侧。
    if side not in ('left', 'right'):
        raise ValueError('side must be left or right')
    normalized = []
    for raw in (points, zeroface_points):
        raw = np.asarray(raw, dtype=np.float64)
        if raw.shape != (52, 2) or not np.isfinite(raw).all():
            raise ValueError('Expected 52 finite pixel points: landmarks 0–47, box TL/TR/BR/BL 48–51')
        # 眼间距只用于尺度归一化；轴的方向完全由鼻部确定。
        left = (raw[4] + raw[5]) / 2
        right = (raw[8] + raw[9]) / 2
        delta = right - left
        scale = np.linalg.norm(delta)
        if scale < 1e-6:
            raise ValueError('Degenerate interocular distance')
        nose_upper = (raw[12] + raw[13]) / 2
        nose_lower = (raw[44] + raw[45]) / 2
        nose_axis = nose_lower - nose_upper
        nose_length = np.linalg.norm(nose_axis)
        if nose_length < 1e-6:
            raise ValueError('Degenerate nasal midline')
        vertical = nose_axis / nose_length
        horizontal = np.array([vertical[1], -vertical[0]])
        centered = raw - (nose_upper + nose_lower) / 2
        p = np.stack((centered @ horizontal, centered @ vertical), axis=1) / scale
        normalized.append(p)
    current, neutral = normalized
    a, tip, b, pairs = {
        'left': (22, 24, 26, ((23, 25), (22, 26))),
        'right': (27, 29, 31, ((28, 30), (27, 31))),
    }[side]
    # 中性鼻轴坐标系中的耳轴直线：base + t * axis。
    # 当前点也转换到各自鼻轴坐标系，故可复用同一轴位置及夹角，
    # 不随当前耳廓变形重新估计耳轴。点对宽度与轴线上原点的选择无关。
    base = (neutral[a] + neutral[b]) / 2
    axis = neutral[tip] - base
    axis_length = np.linalg.norm(axis)
    if axis_length < 1e-6:
        raise ValueError('Degenerate neutral ear axis')
    normal = np.array([-axis[1], axis[0]]) / axis_length
    current_projection = (current - base) @ normal
    neutral_projection = (neutral - base) @ normal
    shortening = []
    for i, j in pairs:
        neutral_width = abs(neutral_projection[i] - neutral_projection[j])
        if neutral_width < 1e-6:
            raise ValueError('Degenerate neutral projected ear width')
        current_width = abs(current_projection[i] - current_projection[j])
        shortening.append(1 - current_width / neutral_width)
    return float(max(np.mean(shortening), 0))


def EAD106_estimate(points, zeroface_points, side, pitch_sign=1):
    """向后俯仰：耳高相对中性缩短，默认耳尖相对耳根向面部中轴移动。

    独立对齐两份原图(52, 2)点集，返回无量纲耳高缩短率，不映射0–5。
    中性耳根中点到耳尖定义纵轴；其画面内垂线近似俯仰轴。面部多点
    相似对齐仅补偿平移、缩放和面内旋转，不能恢复真实三维俯仰角。
    """
    # 左右均指画面方向；pitch_sign=-1 可交换前后方向解释。
    if side not in ('left', 'right'):
        raise ValueError('side must be left or right')
    if pitch_sign not in (-1, 1):
        raise ValueError('pitch_sign must be +1 or -1')
    current = np.asarray(points, dtype=np.float64)
    neutral = np.asarray(zeroface_points, dtype=np.float64)
    for raw in (current, neutral):
        if raw.shape != (52, 2) or not np.isfinite(raw).all():
            raise ValueError('Expected 52 finite pixel points: landmarks 0–47, box TL/TR/BR/BL 48–51')

    # 以眼角和鼻部多点最小二乘拟合保向相似变换，当前脸对齐中性脸。
    # 排除眼睑、嘴部及耳部点，避免目标耳动作影响对齐；不校正三维头姿。
    anchors = [4, 5, 8, 9, 12, 13, 14, 15, 44, 45]
    source_center = current[anchors].mean(axis=0)
    target_center = neutral[anchors].mean(axis=0)
    source = current[anchors] - source_center
    target = neutral[anchors] - target_center
    source_energy = np.sum(source * source)
    target_energy = np.sum(target * target)
    if source_energy < 1e-12 or target_energy < 1e-12:
        raise ValueError('Degenerate facial alignment landmarks')
    left, singular, right = np.linalg.svd(source.T @ target)
    if singular[1] <= 1e-8 * singular[0]:
        raise ValueError('Degenerate facial alignment geometry')
    correction = np.ones(2)
    if np.linalg.det(left @ right) < 0:
        correction[-1] = -1
    rotation = (left * correction) @ right
    scale = np.sum(singular * correction) / source_energy
    if scale <= 1e-12:
        raise ValueError('Degenerate facial alignment scale')
    aligned = (current - source_center) @ rotation * scale + target_center

    # 中性鼻轴确定内外方向，中性耳纵轴为估计俯仰轴的垂线。
    nose_upper = (neutral[12] + neutral[13]) / 2
    nose_lower = (neutral[44] + neutral[45]) / 2
    nose_axis = nose_lower - nose_upper
    nose_length = np.linalg.norm(nose_axis)
    if nose_length < 1e-6:
        raise ValueError('Degenerate neutral nasal midline')
    horizontal = np.array([nose_axis[1], -nose_axis[0]]) / nose_length
    eye_distance = np.linalg.norm((neutral[8] + neutral[9]
                                  - neutral[4] - neutral[5]) / 2)
    if eye_distance < 1e-6:
        raise ValueError('Degenerate neutral interocular distance')
    a, tip, b, inward_sign = {
        'left': (22, 24, 26, 1), 'right': (27, 29, 31, -1),
    }[side]
    neutral_vector = neutral[tip] - (neutral[a] + neutral[b]) / 2
    current_vector = aligned[tip] - (aligned[a] + aligned[b]) / 2
    neutral_height = np.linalg.norm(neutral_vector)
    if neutral_height < 1e-6:
        raise ValueError('Degenerate neutral ear axis')
    ear_axis = neutral_vector / neutral_height
    current_height = abs(current_vector @ ear_axis)
    shortening = max(1 - current_height / neutral_height, 0)
    inward = (inward_sign * pitch_sign
              * ((current_vector - neutral_vector) @ horizontal) / eye_distance)
    # 位移不超过中性眼间距5%时不判前后，减少关键点抖动造成的切换。
    direction_tolerance = 0.05
    return float(shortening if inward > direction_tolerance else 0)


def extract_motion(points, zeroface_points, ear_pitch_sign=None):
    """逐张图片、逐个 AU 调用完整公式，不提取/缓存 geometry 或 baseline。

    points: (N, 52, 2)；zeroface_points: (52, 2)。
    """
    points = np.asarray(points, dtype=np.float64)
    zeroface_points = np.asarray(zeroface_points, dtype=np.float64)
    if points.ndim != 3 or points.shape[1:] != (52, 2):
        raise ValueError('Expected current points shape (N, 52, 2)')
    if zeroface_points.shape != (52, 2):
        raise ValueError('Expected neutral points shape (52, 2)')
    signs = {} if ear_pitch_sign is None else ear_pitch_sign
    estimates = {name: [] for name in METRICS}
    for current_points in points:
        estimates['AU26_estimate'].append(AU26_estimate(current_points, zeroface_points))
        estimates['AU109-110_estimate'].append(AU109_110_estimate(current_points, zeroface_points))
        estimates['AU118_estimate'].append(AU118_estimate(current_points, zeroface_points))
        for side, prefix in (('left', 'L'), ('right', 'R')):
            estimates[f'{prefix}AU143_estimate'].append(
                AU143_estimate(current_points, zeroface_points, side))
            estimates[f'{prefix}EAD101_estimate'].append(
                EAD101_estimate(current_points, zeroface_points, side, signs.get(side, 1)))
            estimates[f'{prefix}EAD104_estimate'].append(
                EAD104_estimate(current_points, zeroface_points, side))
            estimates[f'{prefix}EAD106_estimate'].append(
                EAD106_estimate(current_points, zeroface_points, side, signs.get(side, 1)))
    return {name: np.asarray(values, dtype=np.float64) for name, values in estimates.items()}


def load_reference(path):
    """只读取参考图 48 点和脸框；忽略 JSON 中的 baseline。"""
    path = Path(path).expanduser().resolve()
    config = json.loads(path.read_text(encoding='utf-8'))
    image = config['reference_image']
    zeroface_points = pack_points(image['landmarks_px'], image['bbox_xyxy_px'])
    return path, config, zeroface_points


def read_groups(source):
    groups = {}
    for folder in sorted(source.iterdir()):
        if not folder.is_dir():
            continue
        images = []
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            prefix, separator, label = path.stem.rpartition('-')
            if not separator or prefix != folder.name:
                raise ValueError(f'Expected {folder.name}-INTENSITY image: {path}')
            intensity = float(label)
            if not np.isfinite(intensity) or intensity < 0:
                raise ValueError(f'Invalid intensity: {path}')
            images.append((intensity, path))
        if not images:
            continue
        images.sort(key=lambda item: (item[0], item[1].name))
        labels = [item[0] for item in images]
        if len(labels) != len(set(labels)):
            raise ValueError(f'{folder}: need unique intensities')
        groups[folder.name] = images
    if not groups:
        raise ValueError(f'No AU image groups in {source}')
    return groups


def recognize_images(groups, cache_path, model_dir, crop_margin):
    """读取或生成 {AU名称: {强度字符串: [[x,y], ... 共52点]}}。"""
    cache_path = Path(cache_path).expanduser().resolve()
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding='utf-8'))
        if not isinstance(cached, dict):
            raise ValueError(f'Expected AU groups in recognition cache: {cache_path}')
        recognized = {}
        for au, images in groups.items():
            recognized[au] = {}
            # JSON 对象键只能是字符串；强度按数值匹配，兼容 0 和 0.0。
            entries = cached.get(au, {})
            if not isinstance(entries, dict):
                raise ValueError(f'Invalid cache group: {au}')
            numeric = {}
            for label, coordinates in entries.items():
                intensity = float(label)
                if not np.isfinite(intensity) or intensity in numeric:
                    raise ValueError(f'Invalid/duplicate cache intensity: {au}/{label}')
                numeric[intensity] = coordinates
            for intensity, path in images:
                if intensity not in numeric:
                    raise ValueError(f'Cache missing {au}/{intensity}: {cache_path}; '
                                     'choose a new --cache path to recognize again')
                points = np.asarray(numeric[intensity], dtype=np.float64)
                if points.shape != (52, 2) or not np.isfinite(points).all():
                    raise ValueError(f'Expected 52 finite cached points: {au}/{intensity}')
                recognized[au][str(intensity)] = points.tolist()
        print(f'Loaded recognition cache (no model inference): {cache_path}', flush=True)
        return recognized

    model_dir = Path(model_dir).expanduser().resolve()
    pipeline = load_pipeline()
    localizer = pipeline.TFLiteRunner(model_dir / 'cat_face_localizer.tflite')
    landmarker = pipeline.TFLiteRunner(model_dir / 'cat_face_landmarks_full.tflite')
    recognized = {}
    for au, images in groups.items():
        recognized[au] = {}
        for intensity, path in images:
            frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f'Cannot decode image: {path}')
            try:
                bbox, _, predicted = predict(frame, localizer, landmarker, pipeline, crop_margin)
                points = pack_points(predicted, bbox)
            except (ValueError, RuntimeError) as error:
                raise ValueError(f'{path}: {error}') from error
            recognized[au][str(intensity)] = points.tolist()
        print(f'{au}: {len(images)} images recognized', flush=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # 所有图片识别成功才写入，并原子替换，避免中断留下不完整 JSON。
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=cache_path.parent,
                                     prefix=cache_path.name+'.', suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(recognized, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    temporary.replace(cache_path)
    print(f'Saved recognition cache: {cache_path}', flush=True)
    return recognized


def plot_estimator(name, results, output):
    """一幅图固定一个 AU 估计量，各曲线对应不同实际 AU 图片分组。"""
    fig, ax = plt.subplots(figsize=(14, 7))
    colors = plt.get_cmap('tab20').colors
    markers = ('o', 's', '^', 'v', 'D', 'P', 'X', '<', '>', '*', 'h')
    for index, (au, (intensities, metrics, points)) in enumerate(results.items()):
        ax.plot(intensities, metrics[name], label=au,
                color=colors[index % len(colors)], marker=markers[index % len(markers)],
                markersize=3.5, linewidth=1.6, linestyle='--' if index % 2 else '-')
    ax.axhline(0, color='grey', linewidth=0.6, zorder=0)
    ax.set_title(f'{name}: responses across actual AU groups\n'
                 'Shared reference: zeroface.json; no intensity mapping')
    ax.set_xlabel('Actual AU activation intensity (from image filename)')
    unit = 'radians' if 'EAD104' in name else 'ratio'
    ax.set_ylabel(f'{name} ({unit})')
    ax.grid(alpha=0.25)
    ax.legend(title='Actual AU image group', loc='center left', bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(output / f'{name}.png', dpi=180)
    plt.close(fig)


def analyze(source, output, model_dir=DEFAULT_MODEL_DIR, crop_margin=0.10,
            ear_pitch_sign=None, reference=DEFAULT_REFERENCE, overwrite=True, cache=None):
    source, output = Path(source).expanduser().resolve(), Path(output).expanduser().resolve()
    if not 0 <= crop_margin <= 1:
        raise ValueError('crop_margin must be between 0 and 1')
    groups = read_groups(source)
    reference, reference_config, zeroface_points = load_reference(reference)
    # Protect earlier analysis artifacts while allowing an existing empty directory.
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f'Output directory is not empty: {output}')
    model_dir = Path(model_dir).expanduser().resolve()
    cache_path = (source.parent / (source.name + '_landmarks.json')
                  if cache is None else Path(cache).expanduser().resolve())
    if cache_path == reference:
        raise ValueError('Recognition cache and neutral reference must use different paths')
    recognized = recognize_images(groups, cache_path, model_dir, crop_margin)
    signs = {'left': 1, 'right': 1} if ear_pitch_sign is None else ear_pitch_sign
    results, rows, summaries = {}, [], {}
    for au, images in groups.items():
        points = np.asarray([recognized[au][str(intensity)] for intensity, path in images],
                            dtype=np.float64)
        metrics = extract_motion(points, zeroface_points, signs)
        if not np.isfinite(np.stack(list(metrics.values()))).all():
            raise ValueError(f'{au}: non-finite AU estimates')
        intensities = np.array([item[0] for item in images])
        results[au] = (intensities, metrics, points)
        for i, (intensity, path) in enumerate(images):
            rows.append({'au': au, 'intensity': intensity, 'image': str(path),
                         **{name: float(metrics[name][i]) for name in METRICS}})
        summaries[au] = {
            'count': len(images),
            'estimate_range': {name: float(np.ptp(metrics[name])) for name in METRICS},
        }
        print(f'{au}: {len(images)} images processed', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    for name in METRICS:
        plot_estimator(name, results, output)
    with (output / 'au_estimates.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['au', 'intensity', 'image', *METRICS])
        writer.writeheader()
        writer.writerows(rows)
    # Store source landmark predictions as well as values, so formulas can be revisited.
    np.savez_compressed(output / 'landmarks.npz',
                        **{au: result[2] for au, result in results.items()})
    metadata = {
        'source': str(source), 'metrics': list(METRICS),
        'units': {name: 'radians' if 'EAD104' in name else 'ratio' for name in METRICS},
        'recognition_cache': str(cache_path),
        'plot_layout': 'One AU estimator per figure; one actual AU folder per curve',
        'reference_config': str(reference),
        'reference_image': reference_config.get('source'),
        'zeroface_points': zeroface_points.tolist(),
        'model_dir': str(model_dir), 'crop_margin': crop_margin, 'ear_pitch_sign': signs,
        'landmark_order': 'Rows follow ascending filename intensity; each image has 52 pixel x,y points: landmarks 0-47, bbox TL/TR/BR/BL 48-51',
        'formula_notes': [
            'Each AU function independently compares current and neutral 52-point sets; baseline is not read or computed by the analysis pipeline.',
            'All geometric preprocessing, differences and half-wave operations are repeated within each AU function.',
            'Ear pitch is a signed 2D height proxy, not an identifiable 3D rotation.',
            'AU109-110 and AU118 use summed bilateral cheek heights relative to the nose midpoint: catFLW 33,34,43,47 and 35,36,44,48 (code indices minus one), nose 13,14, after interocular normalization. AU109-110 returns abs(min(current minus neutral, 0)); AU118 returns max(current minus neutral, 0).',
            'Left/right and L/R refer to image sides: left eye 4-7, right eye 8-11; left ear 22-26, right ear 27-31.',
            'Face-box corners are passed to every estimator and saved, but the current formulas use facial landmarks only.',
            'estimate_range is max minus min for reporting only; never used for normalization.',
        ],
        'groups': summaries,
    }
    (output / 'analysis.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(f'Saved {len(METRICS)} plots and {len(rows)} measurements to {output}', flush=True)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=SIM_DIRECTORY / 'simcat_video_extra')
    parser.add_argument('--output-dir', type=Path, default=SIM_DIRECTORY / 'landmark2au_analysis')
    # parser.add_argument('--input', type=Path, default=SIM_DIRECTORY / 'simcat_nofur_video_extra')
    # parser.add_argument('--output-dir', type=Path, default=SIM_DIRECTORY / 'landmark2au_nofur_analysis')
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--cache', type=Path, help='Recognition JSON; default: INPUT sibling INPUT_NAME_landmarks.json')
    parser.add_argument('--overwrite', action=argparse.BooleanOptionalAction, default=True,
                        help='Replace derived plots and tables (default: enabled; cache is reused)')
    parser.add_argument('--model-dir', type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument('--crop-margin', type=float, default=0.10)
    parser.add_argument('--left-ear-pitch-sign', type=int, choices=(-1, 1), default=1,
                        help='Pitch sign for the ear on the left side of the image')
    parser.add_argument('--right-ear-pitch-sign', type=int, choices=(-1, 1), default=1,
                        help='Pitch sign for the ear on the right side of the image')
    args = parser.parse_args(argv)
    try:
        analyze(args.input, args.output_dir, args.model_dir, args.crop_margin,
                {'left': args.left_ear_pitch_sign, 'right': args.right_ear_pitch_sign},
                args.reference, args.overwrite, args.cache)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
