# AU 过渡曲线扩散模型 Demo

条件扩散模型，用于生成机器猫脸部的 AU（动作单元）时间序列曲线。
条件输入为：情景标签 + 起始/目标脸部状态；模型学习的是
"从起始状态过渡到目标状态"的中间过程在不同情景下的表现模式。
Demo 范围：单一情景（excited），中性脸 -> 中性脸，
中间过渡模式完全从数据集中学习。

## 文件说明

- `config.py` — 全部超参数（数据、模型、扩散过程、训练）
- `dataset.py` — 加载 `*_smooth.npz`（120fps），重采样到 30fps，
  归一化到 [-1, 1]，以滑动窗口切出 192 步（6.4 秒）的训练样本；
  不足 192 帧的短曲线用最后一帧边缘填充
- `model.py` — 条件 1D U-Net（ResBlock + 时间轴自注意力，
  FiLM 方式注入时间步/条件，支持 classifier-free guidance）
- `diffusion.py` — DDPM 前向加噪与训练损失 + DDIM 采样（含引导强度）
- `train.py` — 训练循环（EMA 权重、梯度裁剪、验证集），
  检查点保存到 `checkpoints/latest.pt`
- `sample.py` — 按情景生成曲线，输出 npz + 对比图 PNG
  到 `checkpoints/samples/`

## 输入数据格式

同时扫描两个数据根目录（同名情景文件夹合并为同一个条件标签，
窗口池化到一起训练）：

- `cat_video/organized_real/<情景>/*_smooth.npz`（真实猫视频）
- `cat_video/organized_model/<情景>/*_smooth.npz`（seedance 生成视频）

每个 npz 包含：`time`（120fps 秒）+ 11 个 AU 强度数组（范围 [0, 5]）：
`LAU143, RAU143, AU109+110, AU118, AU26, LEAD101, LEAD104, LEAD106,
READ101, READ104, READ106`

预处理流程：4 帧盒式平均抽取（120fps -> 30fps，抗混叠）->
归一化 `x/2.5 - 1` 到 [-1, 1] -> 滑窗切 192 帧（步长 64，
末尾不足一步长时补一个对齐结尾的窗口）。

## 使用方法

```bash
cd src/diffusion_model
python dataset.py        # 检查数据：各根目录文件数、各情景窗口数
python model.py          # 检查模型：前向传播 + 参数量
python train.py          # 训练（检查点 -> checkpoints/latest.pt）
python sample.py --scenario excited --num 4   # 生成 4 条曲线
```

采样时的条件默认为中性脸（全部 AU = 0，归一化后为 -1）作为起止状态。

## 关键超参数（config.py）

- `SEQ_LEN = 192` — 模型时间步长度（6.4 秒 @ 30fps）
- `WINDOW_STRIDE = 64` — 滑窗步长，数据增强的主要来源
- `BASE_CHANNELS = 64` — demo 模型宽度（约数百万参数）
- `COND_DROPOUT_PROB = 0.15` — classifier-free guidance 训练时的条件丢弃概率
- `GUIDANCE_SCALE = 2.0` — 采样时的条件引导强度

## 组合损失

训练和验证使用同一个总损失：噪声预测 MSE + 高频超额能量惩罚。
原来的逐帧曲线重建 MSE 和一阶差分匹配 MSE 已删除。

```text
x0_pred = (x_t - sqrt(1-alpha_bar_t) * pred) / sqrt(alpha_bar_t)
w(t) = min(1, LOSS_AUX_MAX_AMPLIFICATION * alpha_bar_t / (1-alpha_bar_t))
L_noise = mean((pred - noise)^2)
L_high_freq = mean_over_windows(w(t) * mean_over_AUs(
    sum_over_frequencies(h(f) * relu(P_pred(f) - P_true(f)))))
L_total = LOSS_NOISE_WEIGHT * L_noise + LOSS_HIGH_FREQ_WEIGHT * L_high_freq
```

计算 `P_pred`、`P_true` 时，两条曲线先减去**同一条真实首尾状态的线性插值基线**，
再分别去均值、乘对称 Hann 窗、计算正交归一化的实数 FFT。单边功率补齐负频率
能量（DC 和偶数长度的 Nyquist 频点不翻倍），除以 Hann 窗平方和，保持为均方
强度单位。损失在归一化的 `[-1, 1]` 强度空间计算，还原值不裁剪，保留梯度。

对每个 AU 的每个频点，只惩罚预测功率**超过真实曲线**的部分；没有逐帧或复数
相位匹配，也没有用预测总能量作为分母，因此不能通过抬高 DC 或低频能量来
稀释高频惩罚。Hann 窗减轻有限窗口的频谱泄漏，但也降低了端点附近的权重；
该频谱项不保证严格时间平移不变性，也不能单独约束动作幅度或情境语义。
噪声 MSE 继续承担扩散训练的主要监督。

`config.py` 中的默认参数：

- `LOSS_NOISE_WEIGHT = 1.0`：噪声预测损失权重。
- `LOSS_HIGH_FREQ_WEIGHT = 1.0`：高频超额损失权重，作为训练起点。
- `HIGH_FREQ_CUTOFF_HZ = 3.0`：3 Hz 及以下的频率权重为零。
- `HIGH_FREQ_TRANSITION_HZ = 1.0`：3–4 Hz 使用 smoothstep 平滑过渡，
  4 Hz 及以上的频率权重为一。频率按 `TARGET_FPS` 换算，最高为 Nyquist 频率。
- `LOSS_AUX_MAX_AMPLIFICATION = 3.0`：用于 `w(t)`，抑制高噪声时间步下
  还原曲线误差对频谱项的放大。

日志中的 `weighted contributions` 显示 `noise`、`high_freq` 两项乘上系数后的
贡献，其和等于对应的 train/val 总损失。检查点保存总损失历史 `history`、
分项历史 `loss_components` 和上述配置；其中 `high_freq` 已乘 `w(t)`，
尚未乘 `LOSS_HIGH_FREQ_WEIGHT`。loss 图绘制总损失及其滑动平均。

使用 `python train.py` 重新训练才能学到新约束，旧检查点的权重不会因修改损失
自动改善。频率阈值和系数需要结合新采样曲线、动作幅度与多样性调整。

## 扩展到完整模型（11 种情景，每种 50+ 段视频）

1. 将新情景文件夹放入任一数据根目录即可，无需改代码，
   情景标签会自动发现。
2. 在 `config.py` 中将 `BASE_CHANNELS` 提高到 128–256，
   可选地给 `CHANNEL_MULTS` 增加一级（参数量约 2000 万–6000 万）。
3. 用更大超参从头重新训练（推荐，而不是在 demo 权重上续训）。
