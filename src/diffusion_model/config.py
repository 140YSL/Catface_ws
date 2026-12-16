"""AU 曲线扩散模型 demo 的全局配置。

数据目录结构（多个根目录会被合并扫描）：
    DATA_ROOTS[i]/
        enjoy/               <- 情景文件夹名 = 条件标签
            1_auto_smooth.npz
            ...
        excited/
            ...

organized_real 存放真实猫视频数据，organized_model 存放 seedance
生成视频数据。不同根目录下同名的情景文件夹映射为同一个条件标签，
其样本窗口会池化到一起训练。

每个 npz 文件包含：'time'（秒，120 fps）以及每个 AU 对应的浮点数组，
强度范围 [0, 5]。AU 的顺序由下方 AU_ORDER 固定。
"""

from pathlib import Path

# ---------------------------------------------------------------- data
_DATA_BASE = Path(__file__).resolve().parent.parent.parent / "cat_video"
DATA_ROOTS = [
    _DATA_BASE / "organized_real",
    _DATA_BASE / "organized_model",
]

AU_ORDER = [
    "LAU143", "RAU143", "AU109+110", "AU118", "AU26",
    "LEAD101", "LEAD104", "LEAD106", "READ101", "READ104", "READ106",
]
NUM_AUS = len(AU_ORDER)          # 11 个 AU 通道
AU_MAX = 5.0                     # 强度范围 [0, 5]，归一化到 [-1, 1]

SOURCE_FPS = 120.0               # _smooth.npz 文件的采样率
TARGET_FPS = 30.0                # 模型使用的重采样率
SEQ_LEN = 128                    # 模型时间步长度（30fps 下 6.4 秒）
WINDOW_STRIDE = 64               # 滑窗步长（数据增强）

# ---------------------------------------------------------------- 模型
BASE_CHANNELS = 64               # demo 规模的通道宽度；正式模型升到 128-256
CHANNEL_MULTS = (1, 2, 4)        # U-Net 各下采样阶段的通道倍数
NUM_RES_BLOCKS = 2               # 每个阶段的 ResBlock 数量
ATTENTION_STAGES = (1, 2)        # 启用自注意力的阶段索引
TIME_EMB_DIM = 128                # 扩散时间步嵌入向量维度
COND_EMB_DIM = 256               # 情景 + 起止状态的条件向量维度
DROPOUT = 0.1
COND_DROPOUT_PROB = 0.10         # classifier-free guidance 训练时的条件丢弃概率

# ---------------------------------------------------------------- 扩散过程
NUM_TIMESTEPS = 1000             # 训练用扩散步数
BETA_START = 1e-4
BETA_END = 0.02
DDIM_STEPS = 200                  # 采样步数
GUIDANCE_SCALE = 3.5             # 采样时的 classifier-free guidance 引导强度

# ---------------------------------------------------------------- 训练
VAL_RATE = 0.1                   # 验证集占比
BATCH_SIZE = 16
LR = 2e-5
EPOCHS = 5000
GRAD_CLIP = 1.0
EMA_DECAY = 0.999
LOSS_NOISE_WEIGHT = 1.0          # 噪声预测 MSE 的系数
LOSS_HIGH_FREQ_WEIGHT = 1.0      # 高频超额能量损失的系数（乘时间步权重后）
HIGH_FREQ_CUTOFF_HZ = 1.0        # 此频率及以下不惩罚；按 TARGET_FPS 换算频点
HIGH_FREQ_TRANSITION_HZ = 1.0    # 3–4 Hz 平滑增强惩罚，4 Hz 及以上使用完整权重
LOSS_AUX_MAX_AMPLIFICATION = 3.0 # 用于时间步权重，抑制高噪声下 x0 还原的误差放大
VAL_MC_SAMPLES = 4               # val 每窗口分层随机采样组数，每轮重抽 t 和 noise
TRAIN_MC_SAMPLES = 4             # 每个训练窗口的独立 (t, noise) 组数
LOG_EVERY = 25
LOSS_SMOOTH_WINDOW = 25          # loss 图中 train/val 曲线的滑动平均窗口（epoch）
SAVE_EVERY = 500
CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"
