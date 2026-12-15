"""训练入口。

用法:
    cd src/diffusion_model
    python train.py

用 DDPM 损失训练 U-Net，并维护一份 EMA（指数滑动平均）权重。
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
    n_val = max(1, int(0.1 * len(dataset)))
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

    history = {"epoch": [], "train": [], "val": []}
    for epoch in range(1, cfg.EPOCHS + 1):
        model.train()
        losses = []
        for batch in train_loader:
            loss = diffusion.training_loss(model, batch)
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            optim.step()
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(cfg.EMA_DECAY).add_(p, alpha=1 - cfg.EMA_DECAY)
            losses.append(loss.item())

        do_save = epoch % cfg.SAVE_EVERY == 0 or epoch == cfg.EPOCHS
        model.eval()
        val_losses = [diffusion.training_loss(model, b).item()
                      for b in val_loader]
        train_loss = float(np.mean(losses))
        val_loss = float(np.mean(val_losses))
        history["epoch"].append(epoch)
        history["train"].append(train_loss)
        history["val"].append(val_loss)
        if epoch % cfg.LOG_EVERY == 0 or epoch == 1:
            print(f"[train] epoch {epoch:5d}  "
                  f"train {train_loss:.4f}  val {val_loss:.4f}")

        if do_save:
            total_loss = 0.9 * train_loss + 0.1 * val_loss
            loss_tag = f"{total_loss:.4f}".replace(".", "")
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "scenarios": dataset.scenarios,
            }, run_dir / f"epoch{epoch}_loss{loss_tag}.pt")
            print(f"[train] saved checkpoint epoch{epoch}_loss{loss_tag}.pt")

    plot_loss_curve(history, run_dir / "loss_curve.png")
    print(f"[train] loss curve saved to {run_dir / 'loss_curve.png'}")


def plot_loss_curve(history, out_path):
    """将训练过程中的 train/val loss 曲线绘制到同一张图上。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(history["epoch"], history["train"], label="train", alpha=0.85)
    ax.plot(history["epoch"], history["val"], label="val", alpha=0.85)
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
