"""DDPM 前向加噪过程（训练用）与 DDIM 反向去噪过程（采样用）。

前向:  x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps
损失:  噪声 MSE + 按时间步加权的高频超额能量惩罚。
       高频项只惩罚超过真实曲线的功率，不匹配逐帧曲线或差分。
采样:  确定性 DDIM + classifier-free guidance：
       eps = eps_uncond + w * (eps_cond - eps_uncond)
"""

import torch

if __package__:
    from . import config as cfg
else:
    import config as cfg


class GaussianDiffusion:
    def __init__(self, device):
        self.device = device
        betas = torch.linspace(cfg.BETA_START, cfg.BETA_END,
                               cfg.NUM_TIMESTEPS, device=device)
        alphas = 1.0 - betas
        self.alpha_bars = torch.cumprod(alphas, dim=0)          # (T,)
        nyquist = cfg.TARGET_FPS / 2.0
        if not 0 <= cfg.HIGH_FREQ_CUTOFF_HZ < nyquist:
            raise ValueError("HIGH_FREQ_CUTOFF_HZ must be in [0, TARGET_FPS / 2)")
        if not 0 < cfg.HIGH_FREQ_TRANSITION_HZ <= nyquist - cfg.HIGH_FREQ_CUTOFF_HZ:
            raise ValueError("High-frequency transition must fit below Nyquist")

    def q_sample(self, x0, t, noise):
        """对 x0 在扩散时间步 t 加噪（前向过程）。"""
        a_bar = self.alpha_bars[t][:, None, None]
        return a_bar.sqrt() * x0 + (1 - a_bar).sqrt() * noise

    def high_frequency_excess(self, x0_pred, x0):
        """每个窗口的高频超额能量，返回 (B,)，使用 [-1, 1] 固定强度尺度。

        两条曲线减去同一条真实首尾插值基线，分别去均值后乘对称 Hann 窗。
        单边功率按 Parseval 定理补齐负频率，再除以 Hann 窗平方和，
        保持为均方强度单位，避免频点数随序列长度变化而改变损失尺度。
        每个 AU、每个频点仅惩罚 relu(P_pred - P_true)，不比较复数相位，
        不使用预测曲线的总功率作分母，也不裁剪 x0_pred。
        """
        length = x0.shape[-1]
        if length < 3:
            raise ValueError("High-frequency loss needs at least 3 frames")
        # 半精度 FFT 对长度存在限制；功率与归一化统一在 float32 中计算。
        x0_pred = x0_pred.float()
        x0 = x0.float()
        tau = torch.linspace(0, 1, length, device=x0.device)
        baseline = x0[..., :1] * (1 - tau) + x0[..., -1:] * tau
        window = torch.hann_window(length, periodic=False, device=x0.device)
        one_sided = torch.full((length // 2 + 1,), 2.0, device=x0.device)
        one_sided[0] = 1.0
        if length % 2 == 0:
            one_sided[-1] = 1.0  # 偶数长度的 Nyquist 频点没有独立负频率

        def power(curve):
            residual = curve - baseline
            residual = residual - residual.mean(dim=-1, keepdim=True)
            spectrum = torch.fft.rfft(residual * window, dim=-1, norm="ortho")
            return spectrum.abs().square() * one_sided / window.square().sum()

        freqs = torch.fft.rfftfreq(length, d=1.0 / cfg.TARGET_FPS, device=x0.device)
        ramp = ((freqs - cfg.HIGH_FREQ_CUTOFF_HZ)
                / cfg.HIGH_FREQ_TRANSITION_HZ).clamp(0, 1)
        frequency_weight = ramp.square() * (3 - 2 * ramp)  # smoothstep
        excess = (power(x0_pred) - power(x0)).clamp_min(0)
        return (excess * frequency_weight).sum(dim=-1).mean(dim=1)

    def loss_terms(self, x0, x_t, t, noise, pred):
        """返回可反传的总损失和分量；high_freq 已乘时间步权重。

        所有曲线使用 [-1, 1] 归一化空间，不裁剪还原值。
        w(t) = min(1, A * alpha_bar / (1-alpha_bar))，其中 A 为
        LOSS_AUX_MAX_AMPLIFICATION，抑制高噪声下还原曲线误差的放大。
        """
        a_bar = self.alpha_bars[t][:, None, None]
        x0_pred = (x_t - (1 - a_bar).sqrt() * pred) / a_bar.sqrt()
        aux_weight = (cfg.LOSS_AUX_MAX_AMPLIFICATION * a_bar / (1 - a_bar)).clamp(max=1)

        noise_loss = (pred - noise).square().mean()
        high_freq_per_window = self.high_frequency_excess(x0_pred, x0)
        high_freq_loss = (aux_weight[:, 0, 0] * high_freq_per_window).mean()
        total = (cfg.LOSS_NOISE_WEIGHT * noise_loss
                 + cfg.LOSS_HIGH_FREQ_WEIGHT * high_freq_loss)
        return {"total": total, "noise": noise_loss, "high_freq": high_freq_loss}

    def training_loss(self, model, batch, mc_samples=cfg.TRAIN_MC_SAMPLES,
                      return_components=False):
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
            losses.append(self.loss_terms(x0, x_t, t, noise, pred))
        averaged = {k: torch.stack([loss[k] for loss in losses]).mean()
                    for k in losses[0]}
        if return_components:
            return averaged["total"], {k: averaged[k].detach().item()
                                       for k in ("noise", "high_freq")}
        return averaged["total"]

    def fixed_loss(self, model, batch, t, noise, return_components=False):
        """用给定的 (t, noise) 计算条件组合损失，不做条件 dropout。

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
        terms = self.loss_terms(x0, x_t, t_batch, noise, pred)
        if return_components:
            return terms["total"].item(), {k: terms[k].item()
                                            for k in ("noise", "high_freq")}
        return terms["total"].item()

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
