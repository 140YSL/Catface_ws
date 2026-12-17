# ROS 情绪曲线生成与播放

`emotion_show` 等待 `/start_emotion` 服务，以实测 AU 为起点，从配置随机选择
终态，调用扩散模型生成并评分 **15** 条 30 Hz 曲线，取最高分曲线做约束样条
平滑，再通过 `/mujoco_ctrl` 以 **120 Hz** 发布 14 维关节目标。

情绪初始为 `None`，此时不生成、不发布控制指令。正常模式每次播放结束重新
读取 `/joint_states` 并开始下一轮。ROS 节点自动启动长期存在的 Conda 模型子进程，
通过 stdin/stdout 管道交换情绪、起终点、最佳曲线和评分。模型只在子进程启动时加载
一次，后续请求复用同一进程；不使用 NPZ 作为通信媒介。ROS 工作线程等待生成结果并
完成平滑，executor 持续处理服务和播放定时器，关节订阅者长期存在。

## Python 环境与构建

两个进程分别使用已有环境，**系统 Python 不需要安装 PyTorch，Conda 不需要安装 ROS**：

| 进程 | Python 与依赖 | 工作 |
| --- | --- | --- |
| ROS 节点 | 系统 Python 3.12：rclpy、NumPy、SciPy、Matplotlib | 服务、AU 解码、平滑、播放、DEBUG 保存 |
| 模型子进程 | `cat_video_process` 的 Python 3.10：PyTorch、NumPy | 扩散采样与候选评分 |

默认直接调用 `~/miniconda3/envs/cat_video_process/bin/python`，无需激活 Conda，
也无需另外手动启动模型脚本。可先分别检查依赖：

```bash
source /opt/ros/jazzy/setup.bash
/usr/bin/python3 -c 'import rclpy, numpy, scipy, matplotlib'
~/miniconda3/envs/cat_video_process/bin/python -c 'import torch, numpy; print(torch.__version__)'
cd /home/ysl/Desktop/CatFace/Catface_ws
colcon build --packages-up-to diffusion_model_ros --symlink-install \
  --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
source install/setup.bash
```

zsh 用户将 `setup.bash` 换成 `setup.zsh`。服务定义位于本包的
`srv/StartEmotion.srv`，由 `diffusion_model_ros` 自己生成接口。该包使用
`ament_cmake` 同时安装 Python 节点和生成服务接口；构建也会包含可导入的
`diffusion_model` 采样包。
原来的 `python sample.py` 训练目录用法继续保留。

## 启动与调用

先启动提供 `/joint_states` 并订阅 `/mujoco_ctrl` 的仿真/控制节点。
本节点已经包含播放器，不需要另开一个 `au_player` 发布同一控制话题。

```bash
ros2 run diffusion_model_ros emotion_show
ros2 service call /start_emotion diffusion_model_ros/srv/StartEmotion \
  "{emotion: excited}"
```

默认 `emotion_show.py` 中 **`DEBUG = True`**：每次服务请求只完成一轮，播放
结束后将情绪置回 `None`。默认在运行目录的 `emotion_debug/时间戳/` 保存：

- `conditions.npz`：情绪、实测起点、随机终点、AU 顺序。
- `generated_30hz.npz`：15 选 1 的原始曲线。
- `smoothed_120hz.npz`：平滑曲线；包含 `time` 和 11 个 AU 名称键。
- `joint_commands_120hz.npz`：平滑曲线对应的关节目标，`joints` 形状为 `(T,14)`。
- `ranking.json`：15 个候选的评分、胜出编号、模型与采样设置。
- `curves.png`：原始曲线与平滑曲线的叠加图。

以连续模式运行，不写中间文件：

```bash
ros2 run diffusion_model_ros emotion_show --ros-args -p debug:=false
```

改为 `DEBUG = False` 也可。`debug` 等参数在启动时读取；修改后重启节点。
清空情绪、在当前播放结束后停止循环：

```bash
ros2 service call /start_emotion diffusion_model_ros/srv/StartEmotion \
  "{emotion: ''}"
```

新请求会取代旧请求：生成阶段通过管道发送取消命令，模型在当前采样批次结束后检查
并丢弃过期结果；随后继续使用同一模型进程处理新请求。
正在播放的曲线会完整播完，然后使用最新情绪开始下一轮。DEBUG 模式不会清除
播放期间新收到的请求。服务的 `success` 代表请求被接受，运行错误由节点日志报告，
出错的请求会停止循环。

## 配置

`config/emotion_endpoints.json` 明确写出 11 个 AU 的顺序，`emotions` 下每个
情绪对应若干个 0–5 的终态。当前默认模型只训练了 `excited`，因此先提供此情绪
的三组示例，取自 `organized_real/excited` 中 `10_auto_smooth.npz` 第 290 帧、
`13_auto_smooth.npz` 第 1237 帧、`14_auto_smooth.npz` 第 302 帧（索引从 0 开始，
强度保留三位小数）。可以根据效果直接替换或增加终态。
服务仅接受**同时有训练标签和终态配置**的情绪，其他标签返回 `success: false`。

默认使用 `sample.py` 的 `RUN_DIR` / `CKPT_NAME`，当前为
`12-16-22-23/epoch3500_loss00127.pt`，使用 EMA 权重和原有低频/动作幅度评分。
支持的启动参数：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `debug` | `DEBUG` | 单轮并保存调试数据 |
| `checkpoint` | 空字符串 | 空值沿用 sample 默认；可填写 checkpoint 的绝对路径 |
| `device` | 空字符串 | 自动选择 CUDA/CPU；可设 `cpu`、`cuda:0` |
| `endpoints_path` | 包内配置 | 终态 JSON 路径 |
| `sample_batch_size` | 10 | 15 个候选的采样批大小，显存不足可减小 |
| `torch_num_threads` | 2 | 模型子进程的 PyTorch CPU 线程数 |
| `model_python` | ~/miniconda3/envs/cat_video_process/bin/python | 模型进程的 Python 解释器绝对路径 |
| `model_dir` | 自动查找 diffusion_model | 包含 sample.py 和 __init__.py 的模型源码目录 |
| `model_startup_timeout` | 120.0 | 启动模型并加载权重的超时秒数 |
| `model_request_timeout` | 300.0 | 每次采样请求的超时秒数 |
| `debug_dir` | 当前目录/emotion_debug | 调试输出位置 |

如果 Conda 安装位置不同，可在启动时指定：

```bash
ros2 run diffusion_model_ros emotion_show --ros-args \
  -p model_python:=/absolute/path/to/conda/envs/cat_video_process/bin/python
```

启动日志会显示模型进程 PID、Python 版本和设备。子进程不会继承 ROS 的
`PYTHONPATH`/`PYTHONHOME`，避免 Python 3.10 误加载 Python 3.12 的二进制库。
Python/native 模型日志均重定向到 stderr，由 ROS 侧持续读取；stdout 仅用于逐行
JSON 协议，曲线数组通过列表跨进程传输，随后恢复为 NumPy 数组。
模型异常会返回具体错误；超时或进程崩溃会停止该请求并回收进程，需要重启节点后恢复。
正常退出会发送 shutdown；对无响应的子进程依次 terminate/kill，避免遗留模型进程。

使用 `--symlink-install` 时默认直接读取工作区原始检查点；检查点不随代码复制
安装，独立部署时请显式设置 `checkpoint`。没有新鲜 `/joint_states` 时沿用
`joint2au_decode` 的约定：最多等待 0.1 秒，超时以 11 个零为起点。

## 内存接口

所有 AU 数组统一为 **`(11,T)`、0–5 强度**，通道顺序与终态配置一致：

```python
from diffusion_model_ros.model_pipe_client import ModelPipeClient
from au_player.au_visualization_smooth import get_smooth_npz

generator = ModelPipeClient()  # 启动 Conda 子进程，只加载一次模型
try:
    curve = generator.generate_emotion_curve('excited', start, end)
    smooth = get_smooth_npz(curve)  # 返回 ndarray，不写 NPZ
    done = player.play_curve_immediately(smooth, fps=120)
finally:
    generator.close()
```

`player` 应为持续由 executor spin 的 `AU_player_Node(standalone=False,
playback_fps=120)`。`done.wait()` 只能在工作线程调用，不能阻塞负责播放的 ROS
executor。播放完成发送最终状态并保持，不回零；空闲时不继续发布。平滑使用
原有 constrained 算法，额外约束首尾值保持不变，防止连接点漂移；128 帧、30 Hz
输入变成 509 帧、120 Hz 输出，保持 `(128-1)/30` 秒时长。

## 测试

构建并 source 后运行：

```bash
colcon test --packages-select diffusion_model_ros
colcon test-result --test-result-base build/diffusion_model_ros
```

该集成测试在独立 ROS domain 217 中使用确定性曲线生成器，验证真实服务、
关节状态解码、平滑、控制发布、DEBUG 单轮与连续循环，不调用机器人所在的默认
domain。`test_model_pipes.py` 还通过真实管道和确定性模型验证进程复用、日志隔离、
取消后再次采样、错误回传、超时、崩溃以及退出清理，不依赖系统安装 PyTorch。
