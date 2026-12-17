"""批量生成 AU 过渡曲线，按平滑性和动作幅度评分，保存得分最高的曲线。

用法:
    cd src/diffusion_model
    python sample.py --scenario excited               # 50 条候选，保存前 4 条
    python sample.py --candidates 50 --num 4 --seed 42 # 固定批大小时可复现
    python sample.py --score-cutoff 3.0               # 自定义高低频分界（Hz）

在下方“宏定义”处指定要加载的模型（时间文件夹 + checkpoint 名）。
默认分批生成 50 条曲线，在最终反归一化、裁剪后的 0–5 曲线上评分。
评分 = 100 * (偏离首尾直线的 RMS / AU_MAX) * 低频占比 ** 4。
频谱先扣除首尾直线基线、去均值、加 Hann 窗，DC 不计入频率占比。
高低频分界默认使用检查点的 HIGH_FREQ_CUTOFF_HZ，可由 --score-cutoff 覆盖。
这是平滑性和动作幅度的启发式评分，不评价情境语义或 AU 协调性。
结果保存到检查点目录/ranked_samples/<时间>/，包含前 4 条 NPZ、带评分 PNG，
以及记录所有候选评分和实际采样参数的 ranking.json，避免覆盖已有参考曲线。
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import threading
from zoneinfo import ZoneInfo

import numpy as np
import torch

if __package__:
    from . import config as cfg
    from .dataset import denormalize
    from .diffusion import GaussianDiffusion
    from .model import UNet1D
else:
    import config as cfg
    from dataset import denormalize
    from diffusion import GaussianDiffusion
    from model import UNet1D

# ---------------------------------------------------------------- 宏定义
# 要加载的模型：checkpoints/<RUN_DIR>/<CKPT_NAME>
RUN_DIR = "12-16-22-23"
CKPT_NAME = "epoch3500_loss00127.pt"
NUM_CANDIDATES = 15
NUM_SELECTED = 1
SAMPLE_BATCH_SIZE = 10
SMOOTHNESS_POWER = 4.0           # 越大，评分越偏向低抖动


# 各子图绘制的动作分组（按 AU_ORDER 中的通道名引用）
PLOT_GROUPS = [
    ("Eye closure", ["LAU143", "RAU143"]),                      # 左右眼闭眼
    ("Nose/Lip/Jaw", ["AU109+110", "AU118", "AU26"]),           # 皱鼻+上唇抬升 / 唇部前撅 / 下颚下垂
    ("Ear rotation", ["LEAD101", "READ101"]),                   # 左右耳旋转
    ("Ear fwd/back", ["LEAD104", "LEAD106", "READ104", "READ106"]),  # 左右耳向前/向后
]


def score_curve(curve, fps, cutoff_hz, smoothness_power=SMOOTHNESS_POWER):
    """评价一条 (AU, T) 曲线；评分越高，动作幅度与低频占比的组合越好。

    动作幅度在完整曲线上计算，频谱在去基线、去均值的残差上计算。
    汇总各 AU 的功率后求占比，避免几乎静止通道的微小噪声主导评分。
    使用固定 AU_MAX 归一化幅度，不对当前候选做 min-max 相对归一化。
    """
    curve = np.asarray(curve, dtype=np.float64)
    if curve.ndim != 2 or curve.shape[-1] < 3 or not np.isfinite(curve).all():
        raise ValueError("curve must be a finite (AU, T) array with at least 3 frames")
    if not 0 < cutoff_hz < fps / 2 or not np.isfinite(smoothness_power) or smoothness_power <= 0:
        raise ValueError("Require 0 < cutoff_hz < fps / 2 and positive smoothness_power")

    length = curve.shape[-1]
    tau = np.linspace(0, 1, length)
    baseline = curve[:, :1] * (1 - tau) + curve[:, -1:] * tau
    residual = curve - baseline
    action_rms = float(np.sqrt(np.mean(residual ** 2)))

    centered = residual - residual.mean(axis=-1, keepdims=True)
    spectrum = np.fft.rfft(centered * np.hanning(length), axis=-1, norm="ortho")
    power = np.abs(spectrum) ** 2
    # 补齐负频率的能量；偶数长度的 Nyquist 频点不翻倍。
    power[:, 1:] *= 2
    if length % 2 == 0:
        power[:, -1] *= 0.5
    freqs = np.fft.rfftfreq(length, d=1.0 / fps)
    dynamic_power = float(power[:, freqs > 0].sum())  # 排除 DC，避免常量偏移稀释抖动
    high_power = float(power[:, freqs > cutoff_hz].sum())
    high_ratio = float(np.clip(high_power / dynamic_power, 0, 1)) if dynamic_power > 0 else 0.0
    low_ratio = 1.0 - high_ratio
    score = 100.0 * (action_rms / cfg.AU_MAX) * low_ratio ** smoothness_power
    return {"score": float(score), "action_rms": action_rms,
            "high_freq_ratio": high_ratio, "low_freq_ratio": low_ratio}


class EmotionCurveGenerator:
    """Load EMA weights once and select the best of multiple in-memory curves.

    All arrays use (11, T), intensities 0..5, and cfg.AU_ORDER channel order.
    Use one generator per process: the existing model uses module-level config.
    """

    def __init__(self, checkpoint=None, *, device=None, candidates=15,
                 batch_size=SAMPLE_BATCH_SIZE, steps=None, guidance=None):
        self.lock = threading.Lock()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint = Path(checkpoint or cfg.CKPT_DIR / RUN_DIR / CKPT_NAME)
        ckpt = torch.load(self.checkpoint, map_location=self.device, weights_only=False)
        if not ckpt.get("config"):
            raise ValueError("Checkpoint must contain its training config")
        for name, value in ckpt["config"].items():
            if name.isupper() and hasattr(cfg, name):
                setattr(cfg, name, value)
        self.au_order = tuple(cfg.AU_ORDER)
        self.fps = cfg.TARGET_FPS
        self.scenarios = tuple(ckpt["scenarios"])
        self.steps = cfg.DDIM_STEPS if steps is None else steps
        self.guidance = cfg.GUIDANCE_SCALE if guidance is None else guidance
        self.cutoff = cfg.HIGH_FREQ_CUTOFF_HZ
        if (candidates < 1 or batch_size < 1 or not 1 <= self.steps <= cfg.NUM_TIMESTEPS
                or not np.isfinite(self.guidance) or not 0 < self.cutoff < self.fps / 2):
            raise ValueError("Invalid sampling parameters")
        self.candidates = candidates
        self.batch_size = batch_size
        self.model = UNet1D(num_scenarios=len(self.scenarios)).to(self.device)
        self.model.load_state_dict(ckpt["ema_model"])
        self.model.eval()
        self.diffusion = GaussianDiffusion(self.device)
        self.last_report = None

    @torch.inference_mode()
    def generate_emotion_curve(self, emotion, start, end, *, cancel=None):
        """Return the highest scoring curve without writing files.

        cancel, when provided, is a callable checked between sampling batches.
        last_report contains all candidate scores from the most recent call.
        """
        if emotion not in self.scenarios:
            raise ValueError(f"Unknown emotion {emotion!r}; trained: {self.scenarios}")
        endpoints = np.asarray([start, end], dtype=np.float32)
        if (endpoints.shape != (2, len(self.au_order))
                or not np.isfinite(endpoints).all()
                or np.any((endpoints < 0) | (endpoints > cfg.AU_MAX))):
            raise ValueError("start/end must each contain 11 finite AU values in [0, 5]")
        with self.lock:
            condition = torch.as_tensor(
                endpoints / (cfg.AU_MAX / 2) - 1, device=self.device)
            best, best_score, evaluations = None, -np.inf, []
            for offset in range(0, self.candidates, self.batch_size):
                if cancel is not None and cancel():
                    raise InterruptedError("Emotion sampling cancelled")
                count = min(self.batch_size, self.candidates - offset)
                cond = {
                    "scenario": torch.full((count,), self.scenarios.index(emotion),
                                           device=self.device, dtype=torch.long),
                    "x_start": condition[0].expand(count, -1),
                    "x_end": condition[1].expand(count, -1),
                }
                raw = self.diffusion.ddim_sample(
                    self.model, cond, num_steps=self.steps,
                    guidance_scale=self.guidance).cpu().numpy()
                for index, curve in enumerate(denormalize(raw)):
                    row = {"candidate_id": offset + index + 1,
                           "valid": bool(np.isfinite(raw[index]).all())}
                    if row["valid"]:
                        # Preserve the exact physical endpoint values after float conversion.
                        curve[:, 0], curve[:, -1] = endpoints
                        row.update(score_curve(curve, self.fps, self.cutoff))
                        if row["score"] > best_score:
                            best, best_score = curve.copy(), row["score"]
                    evaluations.append(row)
            if best is None:
                raise RuntimeError("No finite diffusion candidates")
            winner = max((row for row in evaluations if row["valid"]),
                         key=lambda row: row["score"])
            self.last_report = {
                "emotion": emotion, "checkpoint": str(self.checkpoint), "weights": "ema_model",
                "fps": self.fps, "steps": self.steps, "guidance": self.guidance,
                "score_cutoff_hz": self.cutoff, "candidates": self.candidates,
                "selected_candidate_id": winner["candidate_id"], "ranking": evaluations,
            }
            return best


_default_generator = None
_generator_lock = threading.Lock()


def generate_emotion_curve(emotion, start, end):
    """Generate with a lazily cached default model; return an (11, T) array."""
    global _default_generator
    with _generator_lock:
        if _default_generator is None:
            _default_generator = EmotionCurveGenerator()
    return _default_generator.generate_emotion_curve(emotion, start, end)


def plot_sample(npz_path):
    """将一个 npz 的动作曲线绘制成 4 行 1 列的大图并保存。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(npz_path) as archive:
        data = {key: archive[key] for key in archive.files}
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
    title = npz_path.stem
    if "score" in data:
        title += (f" | rank {int(data['rank'])} | candidate {int(data['candidate_id'])}\n"
                  f"score={float(data['score']):.3f} | "
                  f"HF (>{float(data['score_cutoff_hz']):g} Hz)="
                  f"{100 * float(data['high_freq_ratio']):.2f}% | "
                  f"action RMS={float(data['action_rms']):.3f}")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(npz_path.with_suffix(".png"), dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", type=str, default="excited")
    parser.add_argument("--num", type=int, default=NUM_SELECTED, help="保存评分最高的条数")
    parser.add_argument("--candidates", type=int, default=NUM_CANDIDATES, help="随机生成的候选总数")
    parser.add_argument("--batch-size", type=int, default=SAMPLE_BATCH_SIZE, help="采样批大小，显存不足时降低")
    parser.add_argument("--seed", type=int, default=None, help="可选随机种子；默认每次随机")
    parser.add_argument("--score-cutoff", type=float, default=None, help="高低频分界（Hz），默认检查点配置")
    parser.add_argument("--smoothness-power", type=float, default=SMOOTHNESS_POWER, help="低频占比的指数")
    # 在恢复检查点配置后解析默认值，避免使用当前 config 中不同的采样参数。
    parser.add_argument("--guidance", type=float, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--checkpoint", type=str,
                        default=str(cfg.CKPT_DIR / RUN_DIR / CKPT_NAME))
    args = parser.parse_args()
    if not 1 <= args.num <= args.candidates or args.batch_size < 1:
        parser.error("Require 1 <= --num <= --candidates and --batch-size >= 1")
    if args.seed is not None and not 0 <= args.seed < 2 ** 63:
        parser.error("--seed must be in [0, 2**63)")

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
    guidance = cfg.GUIDANCE_SCALE if args.guidance is None else args.guidance
    steps = cfg.DDIM_STEPS if args.steps is None else args.steps
    cutoff = cfg.HIGH_FREQ_CUTOFF_HZ if args.score_cutoff is None else args.score_cutoff
    if not 1 <= steps <= cfg.NUM_TIMESTEPS:
        parser.error("--steps must be between 1 and NUM_TIMESTEPS")
    if (not 0 < cutoff < cfg.TARGET_FPS / 2
            or not np.isfinite(args.smoothness_power) or args.smoothness_power <= 0):
        parser.error("Require 0 < --score-cutoff < TARGET_FPS / 2 and positive --smoothness-power")
    if not np.isfinite(guidance):
        parser.error("--guidance must be finite")
    scenarios = ckpt["scenarios"]
    assert args.scenario in scenarios, \
        f"unknown scenario '{args.scenario}', trained: {scenarios}"

    model = UNet1D(num_scenarios=len(scenarios)).to(device)
    model.load_state_dict(ckpt["ema_model"])  # EMA 权重采样效果通常更好
    # model.load_state_dict(ckpt["model"])  # EMA 权重采样效果通常更好
    model.eval()

    # 固定种子及批大小可复现；不指定种子时从系统随机源抽取，并记入结果。
    seed = args.seed if args.seed is not None else torch.seed() % (2 ** 63)
    torch.manual_seed(seed)
    print(f"[sample] seed={seed}; candidates={args.candidates}; "
          f"keep={args.num}; score cutoff={cutoff:g} Hz")
    diffusion = GaussianDiffusion(device)
    curves = []
    evaluations = []
    for offset in range(0, args.candidates, args.batch_size):
        batch_size = min(args.batch_size, args.candidates - offset)
        # demo 条件：起止均为中性脸（所有 AU = 0，归一化后为 -1）
        neutral = -torch.ones(batch_size, cfg.NUM_AUS, device=device)
        cond = {
            "scenario": torch.full((batch_size,), scenarios.index(args.scenario),
                                   device=device, dtype=torch.long),
            "x_start": neutral,
            "x_end": neutral.clone(),
        }
        x = diffusion.ddim_sample(model, cond, num_steps=steps,
                                  guidance_scale=guidance)
        raw = x.cpu().numpy()
        batch_curves = denormalize(raw)  # 评价最终保存的 [0, 5] 曲线
        for j, curve in enumerate(batch_curves):
            candidate_id = offset + j + 1
            curves.append(curve)
            if not np.isfinite(raw[j]).all():
                evaluations.append({"candidate_id": candidate_id, "valid": False,
                                    "score": None, "reason": "non-finite model output"})
                continue
            metrics = score_curve(curve, cfg.TARGET_FPS, cutoff, args.smoothness_power)
            evaluations.append({"candidate_id": candidate_id, "valid": True, **metrics})
        print(f"[sample] generated and scored {offset + batch_size}/{args.candidates}")

    ranked = sorted((row for row in evaluations if row["valid"]),
                    key=lambda row: row["score"], reverse=True)
    if len(ranked) < args.num:
        raise RuntimeError(f"Only {len(ranked)} finite candidates; cannot save top {args.num}")
    stem = Path(args.checkpoint).stem
    run_name = datetime.now(ZoneInfo("Asia/Manila")).strftime("sample-curve_%m-%d-%H-%M")
    out_dir = Path(args.checkpoint).parent / run_name
    out_dir.mkdir(parents=True, exist_ok=False)
    time_axis = np.arange(cfg.SEQ_LEN) / cfg.TARGET_FPS
    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank
        row["selected"] = rank <= args.num
        if not row["selected"]:
            continue
        curve = curves[row["candidate_id"] - 1]
        npz_path = out_dir / f"{stem}_top{rank}.npz"
        row["npz"] = npz_path.name
        row["png"] = npz_path.with_suffix(".png").name
        np.savez(npz_path, time=time_axis, rank=rank,
                 candidate_id=row["candidate_id"], score=row["score"],
                 high_freq_ratio=row["high_freq_ratio"], low_freq_ratio=row["low_freq_ratio"],
                 action_rms=row["action_rms"], score_cutoff_hz=cutoff,
                 **{au: curve[j] for j, au in enumerate(cfg.AU_ORDER)})
        plot_sample(npz_path)
        print(f"[sample] top {rank}: candidate {row['candidate_id']}, "
              f"score={row['score']:.3f}, HF={100 * row['high_freq_ratio']:.2f}%, "
              f"action RMS={row['action_rms']:.3f}")
    report = {
        "checkpoint": str(Path(args.checkpoint).resolve()), "weights": "ema_model",
        "scenario": args.scenario, "seed": seed, "batch_size": args.batch_size,
        "num_candidates": args.candidates, "num_selected": args.num,
        "steps": steps, "guidance_scale": guidance,
        "target_fps": cfg.TARGET_FPS, "seq_len": cfg.SEQ_LEN, "au_max": cfg.AU_MAX,
        "score_cutoff_hz": cutoff, "smoothness_power": args.smoothness_power,
        "score_formula": "100 * (action_rms / au_max) * low_freq_ratio ** smoothness_power",
        "ranking": ranked + [row for row in evaluations if not row["valid"]],
    }
    with (out_dir / "ranking.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"[sample] saved top {args.num}/{args.candidates} curves + plots + ranking.json to {out_dir}")


if __name__ == "__main__":
    main()
