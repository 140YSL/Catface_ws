"""DDPM 前向加噪过程（训练用）与 DDIM 反向去噪过程（采样用）。

前向:  x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps
损失:  真实噪声 eps 与模型预测噪声之间的 MSE。
采样:  确定性 DDIM + classifier-free guidance：
       eps = eps_uncond + w * (eps_cond - eps_uncond)
"""

import torch

import config as cfg


class GaussianDiffusion:
    def __init__(self, device):
        self.device = device
        betas = torch.linspace(cfg.BETA_START, cfg.BETA_END,
                               cfg.NUM_TIMESTEPS, device=device)
        alphas = 1.0 - betas
        self.alpha_bars = torch.cumprod(alphas, dim=0)          # (T,)

    def q_sample(self, x0, t, noise):
        """对 x0 在扩散时间步 t 加噪（前向过程）。"""
        a_bar = self.alpha_bars[t][:, None, None]
        return a_bar.sqrt() * x0 + (1 - a_bar).sqrt() * noise

    def training_loss(self, model, batch, mc_samples=cfg.TRAIN_MC_SAMPLES):
        """每个窗口独立采样多组 (t, noise)，平均损失后一次反传。"""
        x0 = batch["x"].to(self.device)
        b = x0.shape[0]
        cond = {k: v.to(self.device) for k, v in batch.items() if k != "x"}
        losses = []
        for _ in range(mc_samples):
            t = torch.randint(0, cfg.NUM_TIMESTEPS, (b,), device=self.device)
            noise = torch.randn_like(x0)
            x_t = self.q_sample(x0, t, noise)
            drop_mask = torch.rand(b, device=self.device) < cfg.COND_DROPOUT_PROB
            pred = model(x_t, t, cond, drop_mask)
            losses.append(torch.nn.functional.mse_loss(pred, noise))
        return torch.stack(losses).mean()

    def fixed_loss(self, model, batch, t, noise):
        """用给定的 (t, noise) 计算条件 MSE，不做条件 dropout。

        t 可为标量，或形状 (B,) 的张量，为每个窗口指定不同时间步。
        """
        x0 = batch["x"].to(self.device)
        noise = noise.to(self.device)
        t_batch = torch.as_tensor(t, device=self.device, dtype=torch.long)
        if t_batch.ndim == 0:
            t_batch = t_batch.expand(x0.shape[0])
        elif t_batch.shape != (x0.shape[0],):
            raise ValueError("t must be a scalar or have shape (batch_size,)")
        x_t = self.q_sample(x0, t_batch, noise)
        cond = {k: v.to(self.device) for k, v in batch.items() if k != "x"}
        pred = model(x_t, t_batch, cond)
        return torch.nn.functional.mse_loss(pred, noise).item()

    @torch.no_grad()
    def ddim_sample(self, model, cond, num_steps=cfg.DDIM_STEPS,
                    guidance_scale=cfg.GUIDANCE_SCALE, device=None):
        """DDIM 采样，并在每一步将首尾帧替换为对应的前向噪声状态。"""
        device = device or self.device
        b = cond["scenario"].shape[0]
        x = torch.randn(b, cfg.NUM_AUS, cfg.SEQ_LEN, device=device)
        cond = {k: v.to(device) for k, v in cond.items()}
        x_start = cond["x_start"]
        x_end = cond["x_end"]
        # 固定随机轨迹使边界在整个反向链中遵循同一条 q(x_t|x_0)。
        endpoint_noise = torch.randn(b, cfg.NUM_AUS, 2, device=device)

        times = torch.linspace(cfg.NUM_TIMESTEPS - 1, 0, num_steps,
                               device=device).long()
        for i, t_cur in enumerate(times):
            t_batch = torch.full((b,), t_cur, device=device, dtype=torch.long)
            a_bar = self.alpha_bars[t_cur]
            a_bar_prev = (self.alpha_bars[times[i + 1]] if i + 1 < num_steps
                          else torch.tensor(1.0, device=device))

            endpoint_x0 = torch.stack([x_start, x_end], dim=-1)
            endpoint_xt = a_bar.sqrt() * endpoint_x0 + (1 - a_bar).sqrt() * endpoint_noise
            x = x.clone()
            x[:, :, 0] = endpoint_xt[:, :, 0]
            x[:, :, -1] = endpoint_xt[:, :, 1]

            eps_cond = model(x, t_batch, cond)
            if guidance_scale != 1.0:
                eps_uncond = model(x, t_batch, None)
                eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
            else:
                eps = eps_cond

            x0_pred = (x - (1 - a_bar).sqrt() * eps) / a_bar.sqrt()
            x = a_bar_prev.sqrt() * x0_pred + (1 - a_bar_prev).sqrt() * eps
        # t=-1 对应干净端点，确保浮点误差也不会破坏严格等值。
        x[:, :, 0] = x_start
        x[:, :, -1] = x_end
        return x
