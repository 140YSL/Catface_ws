"""训练入口。

用法:
    cd src/diffusion_model
    python train.py

用噪声 MSE + 高频超额能量损失训练 U-Net，并维护 EMA 权重。
每次运行创建 CKPT_DIR/<月-日-时-分>/ 文件夹，检查点按
epoch{轮数}_loss{五位数字}.pt 命名保存在其中；训练结束后将
train/val loss 曲线图保存到同一文件夹。有 GPU 时自动使用 GPU。
"""

import copy
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

import config as cfg
from dataset import AUWindowDataset
from diffusion import GaussianDiffusion
from model import UNet1D, count_parameters


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] device: {device}")
    start_time = datetime.now().strftime("%m-%d-%H-%M")
    run_dir = cfg.CKPT_DIR / start_time
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[train] run dir: {run_dir}")

    dataset = AUWindowDataset()
    n_val = max(1, int(cfg.VAL_RATE * len(dataset)))
    train_set, val_set = random_split(dataset, [len(dataset) - n_val, n_val])
    train_loader = DataLoader(train_set, batch_size=cfg.BATCH_SIZE,
                              shuffle=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=cfg.BATCH_SIZE)

    model = UNet1D(num_scenarios=len(dataset.scenarios)).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    print(f"[train] parameters: {count_parameters(model):,}")
    print(f"[train] scenarios: {dataset.scenarios}")

    diffusion = GaussianDiffusion(device)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.LR)
    print(f"[train] loss weights (noise/high_freq): "
          f"{cfg.LOSS_NOISE_WEIGHT}/{cfg.LOSS_HIGH_FREQ_WEIGHT}; "
          f"aux max amplification: {cfg.LOSS_AUX_MAX_AMPLIFICATION}")
    print(f"[train] high-frequency cutoff: {cfg.HIGH_FREQ_CUTOFF_HZ} Hz; "
          f"transition: {cfg.HIGH_FREQ_TRANSITION_HZ} Hz")

    history = {"epoch": [], "train": [], "val": []}
    component_history = {split: {k: [] for k in ("noise", "high_freq")}
                         for split in ("train", "val")}
    for epoch in range(1, cfg.EPOCHS + 1):
        model.train()
        losses = []
        component_losses = []
        for batch in train_loader:
            loss, components = diffusion.training_loss(model, batch, return_components=True)
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            optim.step()
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(cfg.EMA_DECAY).add_(p, alpha=1 - cfg.EMA_DECAY)
            losses.append(loss.item())
            component_losses.append(components)

        do_save = epoch % cfg.SAVE_EVERY == 0 or epoch == cfg.EPOCHS
        model.eval()
        train_loss = float(np.mean(losses))
        train_components = {k: float(np.mean([c[k] for c in component_losses]))
                            for k in ("noise", "high_freq")}
        val_loss, val_components = evaluate_val(model, diffusion, val_loader,
                                               return_components=True)
        history["epoch"].append(epoch)
        history["train"].append(train_loss)
        history["val"].append(val_loss)
        for split, components in (("train", train_components), ("val", val_components)):
            for k, value in components.items():
                component_history[split][k].append(value)
        if epoch % cfg.LOG_EVERY == 0 or epoch == 1:
            print(f"[train] epoch {epoch:5d}  "
                  f"train {train_loss:.4f}  val {val_loss:.4f}")
            for split, components in (("train", train_components), ("val", val_components)):
                print(f"[train] {split} weighted contributions: "
                      f"noise={cfg.LOSS_NOISE_WEIGHT * components['noise']:.6f}  "
                      f"high_freq={cfg.LOSS_HIGH_FREQ_WEIGHT * components['high_freq']:.6f}")

        if do_save:
            total_loss = (1 - cfg.VAL_RATE) * train_loss + cfg.VAL_RATE * val_loss
            loss_tag = f"{total_loss:.4f}".replace(".", "")
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "scenarios": dataset.scenarios,
                "history": history,
                "loss_components": component_history,
                "config": {k: v for k, v in vars(cfg).items()
                           if k.isupper() and isinstance(v, (int, float, str, bool, tuple, list))},
            }, run_dir / f"epoch{epoch}_loss{loss_tag}.pt")
            print(f"[train] saved checkpoint epoch{epoch}_loss{loss_tag}.pt")

    plot_loss_curve(history, run_dir / "loss_curve.png")
    print(f"[train] loss curve saved to {run_dir / 'loss_curve.png'}")


@torch.no_grad()
def evaluate_val(model, diffusion, val_loader, return_components=False):
    """每轮重新分层随机抽样 (t, noise)，不复用固定题目。

    将 [0, NUM_TIMESTEPS) 划分为 VAL_MC_SAMPLES 个连续区间，
    每个窗口在各区间独立均匀抽取一个 t，并配一份新的高斯噪声。
    例如 1000 步、2 组时，区间为 [0, 500) 和 [500, 1000)。
    按窗口数和区间宽度加权，避免末批较小或区间不等宽带来偏差。
    """
    num_samples = cfg.VAL_MC_SAMPLES
    num_timesteps = cfg.NUM_TIMESTEPS
    if not 1 <= num_samples <= num_timesteps:
        raise ValueError("VAL_MC_SAMPLES must be between 1 and NUM_TIMESTEPS")

    total_loss = 0.0
    total_components = {k: 0.0 for k in ("noise", "high_freq")}
    total_weight = 0
    for batch in val_loader:
        batch_size = batch["x"].shape[0]
        for k in range(num_samples):
            low = k * num_timesteps // num_samples
            high = (k + 1) * num_timesteps // num_samples
            t = torch.randint(low, high, (batch_size,))
            noise = torch.randn_like(batch["x"])
            weight = batch_size * (high - low)
            loss, components = diffusion.fixed_loss(model, batch, t, noise,
                                                     return_components=True)
            total_loss += loss * weight
            for name, value in components.items():
                total_components[name] += value * weight
            total_weight += weight
    if total_weight == 0:
        raise ValueError("Validation loader contains no samples")
    if return_components:
        return total_loss / total_weight, {k: v / total_weight
                                           for k, v in total_components.items()}
    return total_loss / total_weight


def plot_loss_curve(history, out_path):
    """绘制 train/val 的原始 loss 与滑动平均曲线。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    epochs = np.asarray(history["epoch"])
    window = min(cfg.LOSS_SMOOTH_WINDOW, len(epochs))
    for name, color in (("train", "tab:blue"), ("val", "tab:orange")):
        losses = np.asarray(history[name], dtype=float)
        if window > 1:
            # 边缘复制后做居中滑动平均，保持与 epoch 等长并避免两端缺值。
            left = (window - 1) // 2
            right = window // 2
            padded = np.pad(losses, (left, right), mode="edge")
            smoothed = np.convolve(padded, np.ones(window) / window, mode="valid")
        else:
            smoothed = losses

        ax.plot(epochs, losses, color=color, label=f"{name} (raw)",
                alpha=0.22, linewidth=0.8)
        ax.plot(epochs, smoothed, color=color,
                label=f"{name} (moving avg, {window} epochs)", linewidth=1.8)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
