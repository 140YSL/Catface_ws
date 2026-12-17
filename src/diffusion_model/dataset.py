"""数据集模块：加载 *_smooth.npz AU 曲线，重采样 120fps -> 30fps，
归一化到 [-1, 1]，并以滑动窗口切出定长样本作为数据增强。

每个样本包含：
    x        : (NUM_AUS, SEQ_LEN) float32，归一化后的 AU 曲线窗口
    scenario : int，情景文件夹对应的条件标签索引
    x_start  : (NUM_AUS,)，窗口起始时刻的归一化 AU 状态
    x_end    : (NUM_AUS,)，窗口结束时刻的归一化 AU 状态
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

if __package__:
    from . import config as cfg
else:
    import config as cfg


def list_scenarios(data_roots=cfg.DATA_ROOTS):
    """情景标签 = 任一数据根目录下含有 *_smooth.npz 文件的子文件夹名。
    不同根目录下的同名文件夹合并为同一个标签。"""
    scenarios = set()
    for root in data_roots:
        if not root.is_dir():
            continue
        for d in root.iterdir():
            if d.is_dir() and list(d.glob("*_smooth.npz")):
                scenarios.add(d.name)
    scenarios = sorted(scenarios)
    if not scenarios:
        raise FileNotFoundError(
            f"No scenario folders with *_smooth.npz under {data_roots}")
    return scenarios


def load_curve(npz_path: Path) -> np.ndarray:
    """返回形状为 (NUM_AUS, T_raw) 的数组，采样率为 SOURCE_FPS。"""
    data = np.load(npz_path)
    return np.stack([data[au] for au in cfg.AU_ORDER], axis=0).astype(np.float32)


def resample_curve(curve: np.ndarray) -> np.ndarray:
    """120fps -> 30fps：每 4 帧做盒式平均（低通 + 抽取，防止混叠），
    末尾不足 4 帧的零头被截掉。"""
    factor = int(round(cfg.SOURCE_FPS / cfg.TARGET_FPS))
    usable = (curve.shape[1] // factor) * factor
    curve = curve[:, :usable]
    return curve.reshape(curve.shape[0], -1, factor).mean(axis=2)


def normalize(x: np.ndarray) -> np.ndarray:
    return x / (cfg.AU_MAX / 2.0) - 1.0


def denormalize(x: np.ndarray) -> np.ndarray:
    return np.clip((x + 1.0) * (cfg.AU_MAX / 2.0), 0.0, cfg.AU_MAX)


class AUWindowDataset(Dataset):
    """对每个数据根目录下每个情景文件夹中的每条 *_smooth.npz 曲线
    做滑窗切分（真实数据与生成数据按标签池化）。"""

    def __init__(self, data_roots=cfg.DATA_ROOTS):
        self.scenarios = list_scenarios(data_roots)
        self.label_of = {name: i for i, name in enumerate(self.scenarios)}
        self.windows = []  # 元素为 (曲线 (NUM_AUS, T30), 情景索引, 起点, 终点)

        npz_paths = []
        for root in data_roots:
            if not root.is_dir():
                continue
            npz_paths.extend(sorted(root.glob("*/*_smooth.npz")))

        for npz_path in npz_paths:
            name = npz_path.parent.name
            if name not in self.label_of:
                continue
            curve = resample_curve(load_curve(npz_path))
            length = curve.shape[1]
            if length >= cfg.SEQ_LEN:
                for s in range(0, length - cfg.SEQ_LEN + 1, cfg.WINDOW_STRIDE):
                    self.windows.append((curve, self.label_of[name], s, s + cfg.SEQ_LEN))
                # 始终补一个对齐到曲线末尾的窗口，保证结尾动作被学到
                if (length - cfg.SEQ_LEN) % cfg.WINDOW_STRIDE != 0:
                    self.windows.append(
                        (curve, self.label_of[name], length - cfg.SEQ_LEN, length))
            else:
                # 短曲线：保留一个窗口，用最后一帧边缘填充到 SEQ_LEN
                pad = cfg.SEQ_LEN - length
                padded = np.pad(curve, ((0, 0), (0, pad)), mode="edge")
                self.windows.append((padded, self.label_of[name], 0, cfg.SEQ_LEN))

        counts = {n: 0 for n in self.scenarios}
        for _, idx, _, _ in self.windows:
            counts[self.scenarios[idx]] += 1
        per_root = {str(r): len(list(r.glob("*/*_smooth.npz"))) if r.is_dir() else 0
                    for r in data_roots}
        print(f"[dataset] smooth files per root: {per_root}")
        print(f"[dataset] windows per scenario: {counts} (total {len(self)})")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        curve, scenario, s, e = self.windows[i]
        x = normalize(curve[:, s:e])
        return {
            "x": torch.from_numpy(x),                          # (NUM_AUS, SEQ_LEN)
            "scenario": torch.tensor(scenario, dtype=torch.long),
            "x_start": torch.from_numpy(x[:, 0].copy()),       # (NUM_AUS,)
            "x_end": torch.from_numpy(x[:, -1].copy()),        # (NUM_AUS,)
        }


if __name__ == "__main__":
    ds = AUWindowDataset()
    sample = ds[0]
    print("x:", sample["x"].shape, "scenario:", sample["scenario"].item(),
          ds.scenarios[sample["scenario"].item()])
    print("x_start:", sample["x_start"])
    print("x_end:", sample["x_end"])
