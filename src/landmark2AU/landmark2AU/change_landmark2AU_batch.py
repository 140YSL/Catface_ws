#!/usr/bin/env python3
"""遍历视频文件夹，按单视频脚本的流程逐帧计算并导出 AU。

直接运行本文件，修改下方常量配置输入目录，不使用命令行参数。
模型、标定、中性脸、裁剪、耳部方向、帧数限制和覆盖策略均沿用
change_landmark2AU.py 的配置；每个视频单独输出同名 _auto.npz。
"""

from pathlib import Path
import sys

import cv2
import numpy as np

if __package__:
    from . import change_landmark2AU as single
else:
    import change_landmark2AU as single


# ================= 用户配置（修改这里，不使用命令行参数） =================
VIDEO_DIRECTORY = single.WORKSPACE / 'cat_video/organized_real/excited'
RECURSIVE = False  # True 同时遍历所有子文件夹，结果保存在各视频旁
CONTINUE_ON_ERROR = True  # 单个视频失败后继续；最终仍返回非零退出码
VIDEO_SUFFIXES = {'.mp4', '.mov', '.avi', '.mkv', '.m4v', '.webm', '.mpg', '.mpeg'}
# 其他参数直接修改 change_landmark2AU.py 顶部常量，避免两套配置不一致。
# ======================================================================


def find_videos(directory):
    """按相对路径排序收集视频，扩展名不区分大小写。"""
    paths = directory.rglob('*') if RECURSIVE else directory.iterdir()
    return sorted(
        (path for path in paths if path.is_file()
         and path.suffix.lower() in VIDEO_SUFFIXES),
        key=lambda path: path.relative_to(directory).as_posix(),
    )


def process_video(video_path, output, inverse, reference, pipeline, localizer, landmarker):
    """复用原脚本计算函数和输出格式，每个视频重新开始帧号及时间轴。"""
    capture = cv2.VideoCapture(str(video_path))
    times, all_intensities = [], []
    try:
        if not capture.isOpened():
            raise RuntimeError(f'无法打开视频: {video_path}')
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = single.FPS_FALLBACK
            print(f'视频 FPS 无效，使用 FPS_FALLBACK={fps}', flush=True)
        while single.MAX_FRAMES == 0 or len(times) < single.MAX_FRAMES:
            ok, frame = capture.read()
            if not ok:
                break
            estimates = np.full(len(single.AU_NAMES), np.nan)
            frame_errors = []
            try:
                bbox, _, landmarks = single.predict(
                    frame, localizer, landmarker, pipeline, single.CROP_MARGIN,
                )
                points = single.analysis.pack_points(landmarks, bbox)
                estimates, frame_errors = single.calculate_estimates(points, reference)
            except (ValueError, RuntimeError, cv2.error) as error:
                frame_errors.append(f'landmark: {error}')
            intensities = single.map_intensities(estimates, inverse)
            index = len(times)
            times.append(index / fps)
            all_intensities.append(intensities)
            if frame_errors:
                print(f'{video_path} 帧 {index}: {"; ".join(frame_errors)}', file=sys.stderr)
            if len(times) % single.PROGRESS_EVERY == 0:
                print(f'{video_path.name}: 已处理 {len(times)} 帧', flush=True)
    finally:
        capture.release()
    if not times:
        raise ValueError(f'视频没有可解码帧: {video_path}')
    single.save_au_npz(output, times, all_intensities)
    print(f'完成：{len(times)} 帧，保留连续 AU 强度\n输出：{output}', flush=True)
    return output


def run():
    """检查输入及输出冲突后加载一次模型，依次处理目录中的视频。"""
    directory = Path(VIDEO_DIRECTORY).expanduser().resolve()
    if not directory.is_dir():
        raise NotADirectoryError(f'视频文件夹不存在或不是目录: {directory}')
    videos = find_videos(directory)
    if not videos:
        raise ValueError(f'视频文件夹中没有支持的视频: {directory}')
    if (not 0 <= single.CROP_MARGIN <= 1 or not np.isfinite(single.FPS_FALLBACK)
            or single.FPS_FALLBACK <= 0 or single.MAX_FRAMES < 0
            or single.PROGRESS_EVERY < 1
            or any(single.EAR_PITCH_SIGN.get(side) not in (-1, 1)
                   for side in ('left', 'right'))):
        raise ValueError('请检查单视频脚本的裁剪边距、FPS、帧数、进度间隔及耳部方向配置')
    # 如 a.mp4 与 a.MOV 同时存在，两者会写入同一个 a_auto.npz；提前拒绝覆盖。
    outputs = {}
    pending, skipped = [], []
    for video in videos:
        output = video.with_name(video.stem + '_auto.npz')
        if output in outputs:
            raise ValueError(f'输出文件名冲突: {outputs[output]} 与 {video} -> {output}')
        outputs[output] = video
        if output.exists() and not single.OVERWRITE:
            print(f'跳过已有输出：{output}', flush=True)
            skipped.append(video)
        else:
            pending.append((video, output))
    print(f'找到 {len(videos)} 个视频，待处理 {len(pending)} 个，跳过 {len(skipped)} 个',
          flush=True)
    completed, failed = [], []
    if pending:
        curves_path = Path(single.CURVES_PATH).expanduser().resolve()
        reference_path = Path(single.ZEROFACE_PATH).expanduser().resolve()
        bbox_model = Path(single.BBOX_MODEL_PATH).expanduser().resolve()
        landmark_model = Path(single.LANDMARK_MODEL_PATH).expanduser().resolve()
        for path in (curves_path, reference_path, bbox_model, landmark_model):
            if not path.is_file():
                raise FileNotFoundError(f'文件不存在: {path}')
            if path in outputs:
                raise ValueError(f'输出文件不能覆盖输入: {path}')
        inverse = single.load_inverse_curves(curves_path)
        _, _, reference = single.analysis.load_reference(reference_path)
        pipeline = single.load_pipeline()
        localizer = pipeline.TFLiteRunner(bbox_model)
        landmarker = pipeline.TFLiteRunner(landmark_model)
        for index, (video, output) in enumerate(pending, start=1):
            print(f'[{index}/{len(pending)}] 开始处理：{video}', flush=True)
            try:
                completed.append(process_video(
                    video, output, inverse, reference, pipeline, localizer, landmarker,
                ))
            except (ImportError, OSError, ValueError, RuntimeError, KeyError, cv2.error) as error:
                failed.append((video, str(error)))
                print(f'处理失败：{video}: {error}', file=sys.stderr, flush=True)
                if not CONTINUE_ON_ERROR:
                    break
    print(f'批处理结束：成功 {len(completed)}，跳过 {len(skipped)}，失败 {len(failed)}，'
          f'未处理 {len(pending) - len(completed) - len(failed)}', flush=True)
    return completed, skipped, failed


def main():
    """执行批处理；存在失败时返回非零退出码。"""
    try:
        _, _, failed = run()
    except (ImportError, OSError, ValueError, RuntimeError, KeyError, cv2.error) as error:
        print(f'批处理失败: {error}', file=sys.stderr)
        return 1
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
