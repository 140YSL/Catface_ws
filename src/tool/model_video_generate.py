"""批量使用同名 txt、参考视频和参考图片生成视频。

运行前设置 ARK_API_KEY，模型 ID 在 MODEL_ID 中配置。
参考视频必须使用公网 URL 或素材 ID，不能使用 Base64：
1. 已有公网视频目录：设置 REFERENCE_VIDEO_BASE_URL，目录结构须与输入目录一致。
2. 本地视频上传 TOS：pip install tos，设置 TOS_ACCESS_KEY、TOS_SECRET_KEY、
   TOS_BUCKET；存储桶地域须与 TOS_REGION / TOS_ENDPOINT 对应，账号须有上传和读取权限。
   上传的参考视频保留在桶中，可按需为 seedance-reference/ 配置生命周期。
相对路径均以工作区根目录为基准，与启动脚本时的当前目录无关。
"""

import base64
import mimetypes
import os
import time
import uuid
from pathlib import Path
from urllib.parse import quote, urlsplit

import requests


# 批量任务配置：修改这里即可切换输入、输出和参考图片。
INPUT_DIR = "cat_video/organized_real/excited"
OUTPUT_DIR = "cat_video/organized_model/excited"
REFERENCE_IMAGE = "src/landmark2AU/config/real_cat_kuangdang.jpeg"
MODEL_ID = "doubao-seedance-2-0-260128"
BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
DURATION = -1  # 智能时长，由模型决定。
RATIO = "adaptive"
RESOLUTION = "480p"
GENERATE_AUDIO = False  # 官方默认值；不需要声音可改为 False。
WATERMARK = False  # 官方默认值；需要右下角 AI 生成水印可改为 True。
# 若视频已托管在公网，填写其目录 URL；否则自动上传本地视频到 TOS。
REFERENCE_VIDEO_BASE_URL = os.environ.get("REFERENCE_VIDEO_BASE_URL", "")
TOS_BUCKET = os.environ.get("TOS_BUCKET", "")
TOS_REGION = os.environ.get("TOS_REGION", "cn-beijing")
TOS_ENDPOINT = os.environ.get("TOS_ENDPOINT", "tos-cn-beijing.volces.com")
TOS_URL_EXPIRES = 86400
POLL_INTERVAL = 15
TASK_TIMEOUT = 1200
VIDEO_EXTENSIONS = {".mp4", ".mov"}  # 官方支持的参考视频容器格式。
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]


def workspace_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else WORKSPACE_ROOT / path


def media_data_url(path):
    mime_type, _ = mimetypes.guess_type(str(path))
    if mime_type is None:
        raise ValueError(f"无法识别媒体类型：{path}")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def create_video_uploader():
    if REFERENCE_VIDEO_BASE_URL:
        parsed = urlsplit(REFERENCE_VIDEO_BASE_URL)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.query or parsed.fragment:
            raise ValueError("REFERENCE_VIDEO_BASE_URL 必须是无查询参数的公网 HTTP(S) 目录 URL")
        return None
    access_key = os.environ.get("TOS_ACCESS_KEY", "")
    secret_key = os.environ.get("TOS_SECRET_KEY", "")
    if not TOS_BUCKET or not access_key or not secret_key:
        raise ValueError(
            "本地参考视频不能以 Base64 提交。请设置 TOS_BUCKET、TOS_ACCESS_KEY、"
            "TOS_SECRET_KEY 用于上传，或设置 REFERENCE_VIDEO_BASE_URL 指向已有公网视频目录。"
        )
    try:
        import tos
    except ImportError as exc:
        raise RuntimeError("本地视频上传需要 TOS SDK，请先执行：pip install tos") from exc
    return tos.TosClientV2(
        access_key, secret_key, TOS_ENDPOINT, TOS_REGION,
        security_token=os.environ.get("TOS_SECURITY_TOKEN") or None,
    )


def reference_video_url(video_path, uploader):
    if REFERENCE_VIDEO_BASE_URL:
        return f"{REFERENCE_VIDEO_BASE_URL.rstrip('/')}/{quote(video_path.name, safe='')}"
    from tos.enum import HttpMethodType

    key = f"seedance-reference/{uuid.uuid4().hex}/{video_path.name}"
    try:
        uploader.put_object_from_file(TOS_BUCKET, key, file_path=str(video_path))
        signed = uploader.pre_signed_url(
            HttpMethodType.Http_Method_Get, TOS_BUCKET, key, expires=TOS_URL_EXPIRES,
        )
    except Exception as exc:
        # 将 SDK 异常转成批处理能处理的异常，不影响后续视频。
        raise RuntimeError(f"上传或签名参考视频失败：{video_path.name}；{exc}") from exc
    return signed.signed_url


def generate_video(session, headers, video_path, image_url, uploader=None):
    prompt_path = video_path.with_suffix(".txt")
    prompt = prompt_path.read_text(encoding="utf-8-sig").strip()
    if not prompt:
        raise ValueError(f"提示词文件为空：{prompt_path}")
    video_url = reference_video_url(video_path, uploader)

    payload = {
        "model": MODEL_ID,
        "content": [
            {"type": "text", "text": prompt},
            {
                "type": "video_url",
                "video_url": {"url": video_url},
                "role": "reference_video",
            },
            {
                "type": "image_url",
                "image_url": {"url": image_url},
                "role": "reference_image",
            },
        ],
        "duration": DURATION,
        "resolution": RESOLUTION,
        "ratio": RATIO,
        "generate_audio": GENERATE_AUDIO,
        "watermark": WATERMARK,
    }
    print("发送请求：", prompt, payload["duration"], payload["resolution"], payload["ratio"], flush=True)
    response = session.post(
        f"{BASE_URL}/contents/generations/tasks",
        headers=headers,
        json=payload,
        timeout=180,
    )
    response.raise_for_status()
    task_id = response.json()["id"]
    print(f"[{video_path.name}] 已提交，任务 ID：{task_id}", flush=True)

    started_at = time.monotonic()
    deadline = started_at + TASK_TIMEOUT
    status_labels = {
        "queued": "排队中",
        "running": "生成中",
        "succeeded": "生成成功，准备下载",
        "failed": "生成失败",
        "cancelled": "已取消",
        "expired": "已过期",
    }
    while time.monotonic() < deadline:
        response = session.get(
            f"{BASE_URL}/contents/generations/tasks/{task_id}",
            headers=headers,
            timeout=60,
        )
        response.raise_for_status()
        task = response.json()
        status = task["status"]
        elapsed = int(time.monotonic() - started_at)
        print(
            f"[{video_path.name}] {status_labels.get(status, status)} ({status})，"
            f"已等待 {elapsed // 60} 分 {elapsed % 60} 秒，任务 ID：{task_id}",
            flush=True,
        )
        if task["status"] == "succeeded":
            return task["content"]["video_url"]
        if task["status"] in {"failed", "cancelled", "expired"}:
            raise RuntimeError(f"任务 {task_id} 生成失败：{task}")
        time.sleep(POLL_INTERVAL)
    raise TimeoutError(f"等待超时，请用任务 ID 继续查询：{task_id}")


def download_video(session, url, output_path):
    # 先写临时文件，下载完整后再替换目标文件。
    temporary_path = output_path.with_suffix(".mp4.part")
    try:
        with session.get(url, stream=True, timeout=180) as response:
            response.raise_for_status()
            with temporary_path.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        output.write(chunk)
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main():
    input_dir = workspace_path(INPUT_DIR)
    output_dir = workspace_path(OUTPUT_DIR)
    image_path = workspace_path(REFERENCE_IMAGE)
    if not input_dir.is_dir():
        raise NotADirectoryError(f"输入文件夹不存在：{input_dir}")
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("输入和输出文件夹不能相同，以免覆盖参考视频")

    videos = sorted(
        path for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        print(f"输入文件夹中没有视频：{input_dir}")
        return 0

    api_key = os.environ.get("ARK_API_KEY", "")
    if not api_key:
        raise ValueError("请设置环境变量 ARK_API_KEY")
    if not MODEL_ID:
        raise ValueError("请在文件开头配置 MODEL_ID")
    image_url = media_data_url(image_path)
    uploader = create_video_uploader()
    output_dir.mkdir(parents=True, exist_ok=True)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    failures = []
    with requests.Session() as session:
        for index, video_path in enumerate(videos, start=1):
            print(f"[{index}/{len(videos)}] 处理 {video_path.name}", flush=True)
            try:
                video_url = generate_video(session, headers, video_path, image_url, uploader)
                output_path = output_dir / f"{video_path.stem}.mp4"
                download_video(session, video_url, output_path)
                print(f"已保存：{output_path}", flush=True)
            except (OSError, ValueError, KeyError, RuntimeError, requests.RequestException) as exc:
                failures.append(video_path.name)
                print(f"[{video_path.name}] 失败：{exc}", flush=True)

    print(f"处理结束：成功 {len(videos) - len(failures)} 个，失败 {len(failures)} 个。")
    if failures:
        print("失败文件：" + "、".join(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
