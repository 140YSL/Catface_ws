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

## 扩展到完整模型（11 种情景，每种 50+ 段视频）

1. 将新情景文件夹放入任一数据根目录即可，无需改代码，
   情景标签会自动发现。
2. 在 `config.py` 中将 `BASE_CHANNELS` 提高到 128–256，
   可选地给 `CHANNEL_MULTS` 增加一级（参数量约 2000 万–6000 万）。
3. 用更大超参从头重新训练（推荐，而不是在 demo 权重上续训）。
