"""条件 1D U-Net 噪声预测网络。

输入 : x_t (B, NUM_AUS, T)  - 扩散步 t 时刻的加噪 AU 曲线
       t   (B,)             - 整数扩散时间步
       cond                 - 字典，含 'scenario' (B,)、'x_start' (B, NUM_AUS)、
                              'x_end' (B, NUM_AUS)；为 None 时表示无条件
输出 : eps (B, NUM_AUS, T)  - 预测的噪声，形状与输入相同

整体结构（时间轴相当于图像中的"空间轴"）：
    输入卷积 11 -> C
    编码器：若干阶段，每阶段多个 ResBlock，末尾 stride-2 下采样
    中间层：ResBlock + 自注意力 + ResBlock
    解码器：与编码器镜像，通过跳跃连接融合编码器特征
    输出卷积 C -> 11
时间步向量和条件向量在每个 ResBlock 内以 scale-shift（FiLM 风格）
方式注入到归一化之后的特征上。
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__:
    from . import config as cfg
else:
    import config as cfg


class SinusoidalTimeEmbedding(nn.Module):
    """扩散时间步的标准正弦位置编码（与 Transformer 位置编码同原理）。"""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device) / half
        )
        args = t.float()[:, None] * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ResBlock(nn.Module):
    """残差块：两个 1D 卷积 + GroupNorm + SiLU + 残差连接，
    时间步/条件向量在此注入（归一化后做 scale-shift）。"""

    def __init__(self, in_ch, out_ch, emb_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, out_ch * 2)  # 输出 scale 和 shift
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, padding=1)
        self.dropout = nn.Dropout(cfg.DROPOUT)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb_proj(F.silu(emb)).chunk(2, dim=-1)
        h = self.norm2(h) * (1 + scale[:, :, None]) + shift[:, :, None]
        h = self.conv2(self.dropout(F.silu(h)))
        return h + self.skip(x)


class SelfAttention1d(nn.Module):
    """沿时间轴的自注意力：让相距很远的帧直接交互，捕捉长程依赖。"""

    def __init__(self, ch):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.attn = nn.MultiheadAttention(ch, num_heads=4, batch_first=True)

    def forward(self, x):
        h = self.norm(x).permute(0, 2, 1)          # (B, T, C)
        h, _ = self.attn(h, h, h)
        return x + h.permute(0, 2, 1)


class Downsample(nn.Module):
    """时间轴长度减半（stride-2 卷积），通道数不变。"""

    def __init__(self, ch):
        super().__init__()
        self.op = nn.Conv1d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Upsample(nn.Module):
    """时间轴长度翻倍（转置卷积），通道数不变。"""

    def __init__(self, ch):
        super().__init__()
        self.op = nn.ConvTranspose1d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class ConditionEmbedding(nn.Module):
    """把情景标签 + 起始/目标 AU 状态融合成一个条件向量。

    内置可学习的"空条件"（null token），classifier-free guidance
    训练时按概率把真实条件替换为空条件。
    """

    def __init__(self, num_scenarios):
        super().__init__()
        self.scenario_emb = nn.Embedding(num_scenarios + 1, cfg.COND_EMB_DIM)
        self.null_scenario = num_scenarios  # “无条件”标签的索引
        self.state_proj = nn.Sequential(
            nn.Linear(cfg.NUM_AUS * 2, cfg.COND_EMB_DIM),
            nn.SiLU(),
            nn.Linear(cfg.COND_EMB_DIM, cfg.COND_EMB_DIM),
        )
        self.null_state = nn.Parameter(torch.zeros(cfg.NUM_AUS * 2))

    def forward(self, cond, drop_mask=None):
        """cond：条件字典或 None。drop_mask：(B,) bool，True 表示丢弃条件。"""
        if cond is None:
            scenario = torch.full((self._batch_size,), self.null_scenario,
                                  device=self.null_state.device, dtype=torch.long)
            states = self.null_state.expand(self._batch_size, -1)
        else:
            scenario = cond["scenario"]
            states = torch.cat([cond["x_start"], cond["x_end"]], dim=-1)
            if drop_mask is not None:
                scenario = torch.where(
                    drop_mask, torch.full_like(scenario, self.null_scenario), scenario)
                null = self.null_state.to(states.dtype)
                states = torch.where(drop_mask[:, None], null.expand_as(states), states)
        return self.scenario_emb(scenario) + self.state_proj(states)

    def embed_batch(self, batch_size, device, cond=None, drop_mask=None):
        self._batch_size = batch_size
        self.null_state.data = self.null_state.data.to(device)
        return self.forward(cond, drop_mask)


class UNet1D(nn.Module):
    """完整的条件 1D U-Net：编码器-中间层-解码器 + 跳跃连接。"""

    def __init__(self, num_scenarios):
        super().__init__()
        base = cfg.BASE_CHANNELS
        chs = [base * m for m in cfg.CHANNEL_MULTS]   # 例如 [64, 128, 256]
        emb_dim = cfg.TIME_EMB_DIM + cfg.COND_EMB_DIM

        # 时间步编码：正弦编码 + MLP
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(cfg.TIME_EMB_DIM),
            nn.Linear(cfg.TIME_EMB_DIM, cfg.TIME_EMB_DIM),
            nn.SiLU(),
            nn.Linear(cfg.TIME_EMB_DIM, cfg.TIME_EMB_DIM),
        )
        self.cond_emb = ConditionEmbedding(num_scenarios)

        self.input_conv = nn.Conv1d(cfg.NUM_AUS, base, 3, padding=1)

        # ---------------- 编码器（下采样路径）
        self.enc_blocks = nn.ModuleList()
        self.enc_attns = nn.ModuleList()
        self.downs = nn.ModuleList()
        in_ch = base
        for stage, out_ch in enumerate(chs):
            blocks = nn.ModuleList([
                ResBlock(in_ch if i == 0 else out_ch, out_ch, emb_dim)
                for i in range(cfg.NUM_RES_BLOCKS)
            ])
            attns = nn.ModuleList([
                SelfAttention1d(out_ch) if stage in cfg.ATTENTION_STAGES else nn.Identity()
                for _ in range(cfg.NUM_RES_BLOCKS)
            ])
            self.enc_blocks.append(blocks)
            self.enc_attns.append(attns)
            self.downs.append(Downsample(out_ch) if stage < len(chs) - 1 else nn.Identity())
            in_ch = out_ch

        # ---------------- 中间瓶颈层
        self.mid1 = ResBlock(chs[-1], chs[-1], emb_dim)
        self.mid_attn = SelfAttention1d(chs[-1])
        self.mid2 = ResBlock(chs[-1], chs[-1], emb_dim)

        # ---------------- 解码器（上采样路径，与编码器镜像）
        self.dec_blocks = nn.ModuleList()
        self.dec_attns = nn.ModuleList()
        self.ups = nn.ModuleList()
        for stage in reversed(range(len(chs))):
            out_ch = chs[stage]
            skip_ch = chs[stage]
            # 本阶段第一个 ResBlock 的输入 = 上一级特征（prev_ch）+ 跳跃连接
            prev_ch = chs[stage + 1] if stage < len(chs) - 1 else out_ch
            blocks = nn.ModuleList()
            attns = nn.ModuleList()
            for i in range(cfg.NUM_RES_BLOCKS):
                in_c = (prev_ch if i == 0 else out_ch) + skip_ch
                blocks.append(ResBlock(in_c, out_ch, emb_dim))
                attns.append(SelfAttention1d(out_ch)
                             if stage in cfg.ATTENTION_STAGES else nn.Identity())
            self.dec_blocks.append(blocks)
            self.dec_attns.append(attns)
            self.ups.append(Upsample(out_ch) if stage > 0 else nn.Identity())

        self.out_norm = nn.GroupNorm(8, base)
        self.output_conv = nn.Conv1d(base, cfg.NUM_AUS, 3, padding=1)

    def forward(self, x, t, cond=None, drop_mask=None):
        # 时间步向量与条件向量拼接，供所有 ResBlock 注入使用
        emb = torch.cat([
            self.time_mlp(t),
            self.cond_emb.embed_batch(x.shape[0], x.device, cond, drop_mask),
        ], dim=-1)

        h = self.input_conv(x)
        skips = []
        for blocks, attns, down in zip(self.enc_blocks, self.enc_attns, self.downs):
            for block, attn in zip(blocks, attns):
                h = attn(block(h, emb))
                skips.append(h)
            h = down(h)

        h = self.mid2(self.mid_attn(self.mid1(h, emb)), emb)

        for blocks, attns, up in zip(self.dec_blocks, self.dec_attns, self.ups):
            for block, attn in zip(blocks, attns):
                h = attn(block(torch.cat([h, skips.pop()], dim=1), emb))
            h = up(h)

        return self.output_conv(F.silu(self.out_norm(h)))


def count_parameters(model):
    """统计可训练参数总量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    net = UNet1D(num_scenarios=1)
    x = torch.randn(2, cfg.NUM_AUS, cfg.SEQ_LEN)
    t = torch.randint(0, cfg.NUM_TIMESTEPS, (2,))
    cond = {
        "scenario": torch.zeros(2, dtype=torch.long),
        "x_start": torch.zeros(2, cfg.NUM_AUS),
        "x_end": torch.zeros(2, cfg.NUM_AUS),
    }
    out = net(x, t, cond)
    print("out:", out.shape, "params:", f"{count_parameters(net):,}")
