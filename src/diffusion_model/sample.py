"""采样入口：为指定情景生成 AU 过渡曲线。

用法:
    cd src/diffusion_model
    python sample.py --scenario excited --num 4

在下方“宏定义”处指定要加载的模型（时间文件夹 + checkpoint 名）。
生成的曲线（反归一化回 0-5 强度，30fps）保存为 npz 文件，
每个 npz 单独输出一张 4 行 1 列的动作分组 PNG 图，
均放在模型所在的时间文件夹下，命名为 {模型名称}_{数字}.npz/.png。
"""

import argparse
from pathlib import Path

import numpy as np
import torch

import config as cfg
from dataset import denormalize
from diffusion import GaussianDiffusion
from model import UNet1D

# ---------------------------------------------------------------- 宏定义
# 要加载的模型：checkpoints/<RUN_DIR>/<CKPT_NAME>
RUN_DIR = "12-16-20-58"
CKPT_NAME = "epoch4000_loss01220.pt"


# 各子图绘制的动作分组（按 AU_ORDER 中的通道名引用）
PLOT_GROUPS = [
    ("Eye closure", ["LAU143", "RAU143"]),                      # 左右眼闭眼
    ("Nose/Lip/Jaw", ["AU109+110", "AU118", "AU26"]),           # 皱鼻+上唇抬升 / 唇部前撅 / 下颚下垂
    ("Ear rotation", ["LEAD101", "READ101"]),                   # 左右耳旋转
    ("Ear fwd/back", ["LEAD104", "LEAD106", "READ104", "READ106"]),  # 左右耳向前/向后
]


def plot_sample(npz_path):
    """将一个 npz 的动作曲线绘制成 4 行 1 列的大图并保存。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = np.load(npz_path)
    time_axis = data["time"]
    fig, axes = plt.subplots(len(PLOT_GROUPS), 1, figsize=(10, 10),
                             sharex=True)
    for ax, (title, aus) in zip(axes, PLOT_GROUPS):
        for au in aus:
            ax.plot(time_axis, data[au], label=au, alpha=0.85)
        ax.set_ylabel("intensity", fontsize=8)
        ax.set_ylim(0, cfg.AU_MAX)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(npz_path.stem)
    fig.tight_layout()
    fig.savefig(npz_path.with_suffix(".png"), dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", type=str, default="excited")
    parser.add_argument("--num", type=int, default=4)
    parser.add_argument("--guidance", type=float, default=cfg.GUIDANCE_SCALE)
    parser.add_argument("--steps", type=int, default=cfg.DDIM_STEPS)
    parser.add_argument("--checkpoint", type=str,
                        default=str(cfg.CKPT_DIR / RUN_DIR / CKPT_NAME))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved_config = ckpt.get("config")
    if saved_config is None:
        raise ValueError(
            "该检查点未保存训练配置，无法确保采样配置与训练一致。"
            "请使用更新后的 train.py 重新训练/保存检查点。")
    # 模型和扩散实现均从 config 模块读取超参数；先恢复检查点配置，再构造两者。
    for name, value in saved_config.items():
        if hasattr(cfg, name):
            setattr(cfg, name, value)
    scenarios = ckpt["scenarios"]
    assert args.scenario in scenarios, \
        f"unknown scenario '{args.scenario}', trained: {scenarios}"

    model = UNet1D(num_scenarios=len(scenarios)).to(device)
    # model.load_state_dict(ckpt["ema_model"])  # EMA 权重采样效果通常更好
    model.load_state_dict(ckpt["model"])  # EMA 权重采样效果通常更好
    model.eval()

    # demo 条件：起止均为中性脸（所有 AU = 0，归一化后为 -1）
    neutral = -torch.ones(args.num, cfg.NUM_AUS, device=device)
    cond = {
        "scenario": torch.full((args.num,), scenarios.index(args.scenario),
                               device=device, dtype=torch.long),
        "x_start": neutral,
        "x_end": neutral.clone(),
    }

    diffusion = GaussianDiffusion(device)
    x = diffusion.ddim_sample(model, cond, num_steps=args.steps,
                              guidance_scale=args.guidance)
    curves = denormalize(x.cpu().numpy())  # (B, NUM_AUS, T)，范围 [0, 5]

    out_dir = Path(args.checkpoint).parent  # 与模型同一文件夹
    stem = Path(args.checkpoint).stem       # 模型名称（不含 .pt）
    time_axis = np.arange(cfg.SEQ_LEN) / cfg.TARGET_FPS
    for i, curve in enumerate(curves):
        np.savez(out_dir / f"{stem}_{i + 1}.npz",
                 time=time_axis,
                 **{au: curve[j] for j, au in enumerate(cfg.AU_ORDER)})
        plot_sample(out_dir / f"{stem}_{i + 1}.npz")
    print(f"[sample] saved {args.num} curves + plots to {out_dir}")


if __name__ == "__main__":
    main()
