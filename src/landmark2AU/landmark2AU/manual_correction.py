#!/usr/bin/env python3
"""交互修正 AU 图片的 0–47 号关键点，坐标以原图像素保存。"""

import argparse
import copy
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageTk


SIM_DIRECTORY = Path(__file__).resolve().parents[3] / 'cat_video' / 'sim'
IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}


def load_json(path):
    """读取并验证 AU、强度和 52 个像素坐标。"""
    with Path(path).open(encoding='utf-8') as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or not data:
        raise ValueError('JSON 必须是非空的 {AU名称: {强度: 点位列表}}')
    for au, frames in data.items():
        if not isinstance(frames, dict) or not frames:
            raise ValueError(f'{au}: 强度列表为空或格式错误')
        for strength, points in frames.items():
            if not math.isfinite(float(strength)):
                raise ValueError(f'{au}: 强度不是有限数值: {strength}')
            if (not isinstance(points, list) or len(points) != 52
                    or any(not isinstance(p, list) or len(p) != 2
                           or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                  or not math.isfinite(v) for v in p)
                           for p in points)):
                raise ValueError(f'{au}/{strength}: 需要 52 个有限的 [x, y] 坐标')
    return data


def image_paths(image_root, au, strengths):
    """按文件名中的强度匹配图片，兼容 0 与 0.0 等表示。"""
    folder = Path(image_root) / au
    if not folder.is_dir():
        raise FileNotFoundError(f'AU 图片文件夹不存在: {folder}')
    candidates = {}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        prefix = au + '-'
        if not path.stem.startswith(prefix):
            continue
        try:
            value = float(path.stem[len(prefix):])
        except ValueError:
            continue
        candidates.setdefault(value, []).append(path)
    result = []
    for strength in strengths:
        matches = candidates.get(float(strength), [])
        if len(matches) != 1:
            raise ValueError(f'{au}/{strength}: 需要唯一对应图片，找到 {len(matches)} 张')
        result.append(matches[0])
    return result


def save_points(path, au, strength, points):
    """仅更新当前帧的面部点，保留磁盘上其余数据和脸框。"""
    path = Path(path)
    data = load_json(path)
    data[au][strength][:48] = copy.deepcopy(points[:48])
    backup = path.with_suffix(path.suffix + '.bak')
    if not backup.exists():
        shutil.copy2(path, backup)
    # 在同目录写临时文件，再原子替换，避免写入中断破坏原文件。
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                                         dir=path.parent, delete=False,
                                         suffix='.tmp') as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, path.stat().st_mode & 0o777)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


class ManualCorrection:
    """Tk 图片画布及 AU 切换、保存和前后翻页控件。"""

    def __init__(self, root, json_path, image_root):
        self.root = root
        self.json_path = Path(json_path)
        self.image_root = Path(image_root)
        self.data = load_json(self.json_path)
        self.au = next(iter(self.data))
        self.index = 0
        self.points = []
        self.dirty = False
        self.drag_index = None
        self.scale = 1.0
        self.offset = (0, 0)
        self.photo = None
        root.title('AU 关键点人工修正')
        root.geometry('1100x850')
        root.minsize(640, 480)
        root.rowconfigure(0, weight=1)
        root.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(root, background='#202020', highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky='nsew')
        controls = ttk.Frame(root, padding=8)
        controls.grid(row=1, column=0)
        ttk.Label(controls, text='选择 AU 种类：').pack(side='left')
        self.au_var = tk.StringVar(value=self.au)
        self.au_select = ttk.Combobox(controls, textvariable=self.au_var,
                                     values=list(self.data), state='readonly', width=15)
        self.au_select.pack(side='left', padx=5)
        self.au_select.bind('<<ComboboxSelected>>', self.change_au)
        ttk.Button(controls, text='保存人工修改', command=self.save).pack(side='left', padx=5)
        self.next_button = ttk.Button(controls, text='下一张图片', command=lambda: self.move(1))
        self.next_button.pack(side='left', padx=5)
        self.prev_button = ttk.Button(controls, text='上一张图片', command=lambda: self.move(-1))
        self.prev_button.pack(side='left', padx=5)
        self.filename = tk.StringVar()
        ttk.Label(root, textvariable=self.filename).grid(row=2, column=0, pady=(0, 4))
        self.status = tk.StringVar(value='拖动黄色 0–47 号点；红色 48–51 号脸框角点固定。')
        ttk.Label(root, textvariable=self.status).grid(row=3, column=0, pady=(0, 8))
        self.canvas.bind('<Configure>', self.draw)
        self.canvas.bind('<ButtonPress-1>', self.press)
        self.canvas.bind('<B1-Motion>', self.drag)
        self.canvas.bind('<ButtonRelease-1>', self.release)
        root.bind('<Control-s>', lambda event: self.save())
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.open_frame(self.au, 0)

    def open_frame(self, au, index):
        """完整读取成功后才切换状态，打开失败时保留当前画面。"""
        strengths = sorted(self.data[au], key=float)
        paths = image_paths(self.image_root, au, strengths)
        with Image.open(paths[index]) as source:
            picture = source.convert('RGB')
        self.au, self.index = au, index
        self.strengths, self.paths = strengths, paths
        self.picture = picture
        self.points = copy.deepcopy(self.data[au][strengths[index]])
        self.original = copy.deepcopy(self.points)
        self.dirty = False
        self.drag_index = None
        self.au_var.set(au)
        self.prev_button.configure(state='normal' if index > 0 else 'disabled')
        self.next_button.configure(state='normal' if index + 1 < len(paths) else 'disabled')
        self.update_filename()
        self.draw()

    def update_filename(self):
        marker = '  *未保存' if self.dirty else ''
        self.filename.set(f'{self.paths[self.index].name}    '
                          f'({self.index + 1}/{len(self.paths)}){marker}')

    def draw(self, event=None):
        if not self.points:
            return
        width, height = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        iw, ih = self.picture.size
        # 使用实际缩放后的宽高换算坐标，消除整数取整造成的偏移。
        self.scale = min(width / iw, height / ih)
        dw, dh = max(1, round(iw * self.scale)), max(1, round(ih * self.scale))
        self.sx, self.sy = dw / iw, dh / ih
        self.offset = ((width - dw) / 2, (height - dh) / 2)
        self.photo = ImageTk.PhotoImage(self.picture.resize((dw, dh), Image.Resampling.LANCZOS))
        self.canvas.delete('all')
        self.canvas.create_image(*self.offset, image=self.photo, anchor='nw')
        self.draw_points()

    def screen_point(self, point):
        return (self.offset[0] + point[0] * self.sx,
                self.offset[1] + point[1] * self.sy)

    def draw_points(self):
        self.canvas.delete('points')
        box = [coordinate for p in self.points[48:52] for coordinate in self.screen_point(p)]
        self.canvas.create_polygon(*box, outline='#ff5050', fill='', width=2, tags='points')
        for i, point in enumerate(self.points):
            x, y = self.screen_point(point)
            color = '#ffff00' if i < 48 else '#ff5050'
            if i == self.drag_index:
                color = '#00ffff'
            self.canvas.create_oval(x - 4, y - 4, x + 4, y + 4,
                                    fill=color, outline='black', tags='points')
            self.canvas.create_text(x + 6, y - 7, text=str(i), fill=color,
                                    anchor='sw', font=('', 9, 'bold'), tags='points')

    def press(self, event):
        distances = []
        for point in self.points[:48]:
            x, y = self.screen_point(point)
            distances.append((x - event.x) ** 2 + (y - event.y) ** 2)
        nearest = min(range(48), key=distances.__getitem__)
        self.drag_index = nearest if distances[nearest] <= 12 ** 2 else None
        self.draw_points()

    def drag(self, event):
        if self.drag_index is None:
            return
        iw, ih = self.picture.size
        x = min(iw - 1, max(0.0, (event.x - self.offset[0]) / self.sx))
        y = min(ih - 1, max(0.0, (event.y - self.offset[1]) / self.sy))
        self.points[self.drag_index] = [x, y]
        self.dirty = self.points != self.original
        self.status.set(f'点 {self.drag_index}: x={x:.2f}, y={y:.2f}（原图像素）')
        self.update_filename()
        self.draw_points()

    def release(self, event):
        self.drag_index = None
        self.draw_points()

    def save(self):
        try:
            save_points(self.json_path, self.au, self.strengths[self.index], self.points)
        except (OSError, ValueError, KeyError, TypeError) as error:
            messagebox.showerror('保存失败', str(error), parent=self.root)
            return False
        self.data[self.au][self.strengths[self.index]] = copy.deepcopy(self.points)
        self.original = copy.deepcopy(self.points)
        self.dirty = False
        self.update_filename()
        self.status.set(f'已保存：{self.au} / {self.strengths[self.index]}')
        return True

    def confirm_leave(self):
        if not self.dirty:
            return True
        answer = messagebox.askyesnocancel('存在未保存修改',
                                           '是否保存当前图片的修改？\n“否”丢弃修改，“取消”继续编辑。',
                                           parent=self.root)
        return self.save() if answer else answer is False

    def navigate(self, au, index):
        if self.confirm_leave():
            try:
                self.open_frame(au, index)
            except (OSError, ValueError) as error:
                messagebox.showerror('打开图片失败', str(error), parent=self.root)
        self.au_var.set(self.au)

    def change_au(self, event=None):
        au = self.au_var.get()
        if au != self.au:
            self.navigate(au, 0)

    def move(self, step):
        index = self.index + step
        if 0 <= index < len(self.strengths):
            self.navigate(self.au, index)

    def close(self):
        if self.confirm_leave():
            self.root.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    singular = SIM_DIRECTORY / 'simcat_video_extra_landmark.json'
    default_json = singular if singular.exists() else SIM_DIRECTORY / 'simcat_video_extra_landmarks.json'
    parser.add_argument('--json', type=Path, default=default_json, help='待修改的 JSON 文件')
    parser.add_argument('--image-root', type=Path, default=SIM_DIRECTORY / 'simcat_video_extra',
                        help='包含 AU 子文件夹的图片根目录')
    args = parser.parse_args(argv)
    root = None
    try:
        root = tk.Tk()
        ManualCorrection(root, args.json.expanduser().resolve(), args.image_root.expanduser().resolve())
    except (OSError, ValueError, tk.TclError) as error:
        if root is not None:
            root.destroy()
        parser.exit(1, f'无法启动人工修正界面: {error}\n')
    root.mainloop()


if __name__ == '__main__':
    main()
