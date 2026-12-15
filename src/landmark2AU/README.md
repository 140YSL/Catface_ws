# Landmark AU 估计量实验

## 视频逐帧转换为 AU 强度

编辑 `landmark2AU/change_landmark2AU.py` 顶部常量区的 `VIDEO_PATH`、
`CURVES_PATH`、`ZEROFACE_PATH` 及模型路径，然后运行：

```bash
/home/ubuntu/miniconda3/envs/cat_video_process/bin/python src/landmark2AU/landmark2AU/change_landmark2AU.py
```

不使用命令行参数。每帧复用 `realcat_landmark_generate.py` 模型管道获得原图
48 点与脸框 4 点，直接调用 `landmark2au_analysis.py` 中的估计公式，再反查
`config/landmark2au_curves.npy`。曲线须严格递增或递减，使用分段线性反插值；
估计值超出标定范围时取端点强度。AU 顺序与曲线编辑器一致，不重新拟合或平滑。

仅在视频同目录生成同名 `.npz`（例如 `seedance_test.mp4` 对应
`seedance_test.npz`），不创建输出目录、CSV 或图片。格式与 `au_tagger` 一致：
`frame_indices`、`time`、`au_names`、`au_descriptions` 及以各 AU 名称为键的
一维强度数组，其中使用 `AU109+110`。保存计算得到的连续强度，不做量化；
缺失预测保留为 NaN，不阻止导出。时间轴使用帧号/FPS，
不对变帧率视频做时间重采样。默认不覆盖结果，可设置 `OVERWRITE=True`。
`MAX_FRAMES=0` 处理完整视频，正整数可用于短片段检查。

## 视频文件夹批量转换为 AU 强度

编辑 `landmark2AU/change_landmark2AU_batch.py` 顶部的 `VIDEO_DIRECTORY`，然后运行：

```bash
/home/ubuntu/miniconda3/envs/cat_video_process/bin/python src/landmark2AU/landmark2AU/change_landmark2AU_batch.py
```

默认处理目录直属视频，扩展名不区分大小写；`RECURSIVE=True` 可包含全部子目录。
每个视频旁保存 `<视频名>_auto.npz`，例如 `4.mp4` 对应 `4_auto.npz`，
每个视频的帧号和时间从零开始。整批只加载一次模型、中性脸和标定曲线，
逐帧预测、AU 计算、反插值、NaN 保留及 NPZ 字段均复用单视频脚本的流程。
模型路径、裁剪、耳部方向、FPS 回退、`MAX_FRAMES`、进度间隔及 `OVERWRITE`
沿用 `change_landmark2AU.py` 的顶部配置；`MAX_FRAMES` 分别作用于每个视频。
`OVERWRITE=False` 时跳过已有输出；同目录中同名不同扩展名视频导致输出名冲突时，
在推理前报错。默认单个视频失败后继续处理其余视频，并在末尾汇总结果，
有失败时退出码为 1；`CONTINUE_ON_ERROR=False` 可在首次视频失败时停止。

## 关键点人工修正

```bash
python3 src/landmark2AU/landmark2AU/manual_correction.py
```

依赖 Tkinter 和 Pillow。默认读取 `cat_video/sim/simcat_video_extra` 中的原图，
以及同级的 `simcat_video_extra_landmarks.json`；若存在单数文件名
`simcat_video_extra_landmark.json`，优先读取该文件。
可用 `--json PATH --image-root PATH` 指定其他 JSON 和图片根目录。

底部选择 AU，下方显示图片名称和当前进度，上一张/下一张按强度数值排序。
拖动黄色编号 0–47 的关键点进行修改；红色编号 48–51 是固定脸框角点。
窗口缩放后仍按原图像素坐标保存。点击“保存人工修改”（或 Ctrl+S）只更新当前
图片的面部点；首次保存会在原 JSON 旁创建 `.json.bak` 备份。
切换 AU、翻页或关闭时，会提示保存、丢弃或取消未保存的修改。
重新构建并 source 工作空间后也可使用 `ros2 run landmark2AU manual_correction`。

## AU 曲线可视化编辑器

```bash
/home/ubuntu/miniconda3/envs/cat_video_process/bin/python src/landmark2AU/landmark2AU/smooth_landmark2au.py
```

依赖 NumPy、SciPy、Matplotlib 和 Tk。默认只读加载
`cat_video/sim/landmark2au_analysis/au_estimates.csv`，每个 AU 取自身动作组
及对应的 `*_estimate` 列，得到强度 0–5、步长 0.2 的 26 个控制点。
脚本不导入模型，也不修改 CSV；灰线显示原始 CSV，橙色控制点可上下拖动，
横坐标固定。切换底部 11 个 AU 按钮会保留各自临时编辑。

“插值”使用带正幅度、正斜率的 Logistic S 型曲线做鲁棒最小二乘拟合，
曲线在整个 0–5 区间严格单调、斜率连续且只有一个主要转折区域；不强制穿过控制点，
允许控制点与拟合曲线存在距离。蓝色拟合曲线不可拖动；改变控制点后需先插值再保存。
拟合限制 S 型增长陡峭程度，避免阶跃式变化，并使用鲁棒损失减弱个别控制点的牵引。
可用 `--monotonic decreasing` 将规则改为严格单调递减。

默认维护 `src/landmark2AU/config/landmark2au_curves.npy`，数组形状为
`(11, 501, 2)`，不是二维矩阵：`data[i, :, 0]` 是 0–5、步长 0.01
的实际 AU 强度，`data[i, :, 1]` 是对应估计值。第一维固定顺序为：

```text
LAU143, RAU143, LEAD104, READ104, LEAD101, READ101,
LEAD106, READ106, AU109-110, AU26, AU118
```

已有 NPY 时，蓝线初始值直接从 NPY 加载，控制点仍来自 CSV；
没有 NPY 时，先在内存中从 CSV 初始化所有曲线，首次保存才创建文件。
“保存”只更新当前 AU，其他 AU 保留各自已保存曲线；首次保存会同时写入
其他 AU 的默认初始化曲线，其他尚未保存的编辑不会被写入。

“由对称获得”复制另一侧同动作的当前拟合曲线，并从该曲线同步采样控制点，
不会自动保存。支持 143、104、101、106 的左右互拷；其余三个 AU 无对称项。
关闭窗口会丢弃未保存的编辑。可用 `--csv PATH --npy PATH` 指定其他数据文件；
例如无毛模型数据应使用单独的 NPY。重新构建并 source 工作空间后也可运行
`ros2 run landmark2AU smooth_landmark2au`。

## AU 估计公式验证：直接比较两份点集

```bash
python src/landmark2AU/landmark2AU/landmark2au_analysis.py
```

默认读取 `cat_video/sim/simcat_video_extra/<AU>/<AU>-<强度>.png`，统一使用
`cat_video/sim/zeroface.json` 中iiiiiiiince_image.landmarks_px` 和
`reference_image.bbox_xyxy_px` 构建中性脸点集。不读取 JSON 中的 `baseline`，
也不从各分组的强度 0 图片生成参考值。`--reference` 可指定另一份参考文件。

每份点集均为原图像素坐标 `(52, 2)`：

- 0–47：48 个面部关键点。
- 48–51：脸框左上、右上、右下、左下角。

`AU26_estimate(points, zeroface_points)`、`AU109_110_estimate(...)`、
`AU118_estimate(...)` 接收两份完整点集，直接返回最终标量估计值。
`AU143_estimate`、`EAD101_estimate`、`EAD104_estimate`、`EAD106_estimate`
另外接收 `side`（`left` 或 `right`），两个耳前后函数还接收 `pitch_sign`。
各函数独立执行当前点及中性点的坐标处理、特征计算、参考差值和正负半轴处理，
不缓存或共用中间几何特征。脸框角点传入各函数；当前公式仍只使用面部关键点，
未引入脸框归一化。此阶段保留重复计算，以便逐个阅读和验证公式。

`extract_motion(points, zeroface_points, ...)` 接收 `(N, 52, 2)` 当前点集和
`(52, 2)` 中性点集，逐张、逐 AU 调用上述函数，汇总 11 列结果。输出不映射到
0–5，不按曲线极值或范围缩放。Python 标识符不能包含连字符，因此函数名使用
`AU109_110_estimate`，结果列名为 `AU109-110_estimate`。

识别结果默认缓存到 `cat_video/sim/simcat_video_extra_landmarks.json`，
可通过 `--cache /path/results.json` 指定其他路径。缓存存在时直接读取，不加载模型；
不存在时识别全部图片，成功后保存 JSON。结构为 `{AU名称: {强度字符串: 52个[x,y]}}`，
JSON 对象键使用字符串，如 `"0.0"`、`"0.2"`。缓存校验点数、有限值及所需强度是否齐全；
无效/缺失条目会明确报错。更换图片、模型或裁剪参数后需指定新的缓存路径重新识别，
修改估计公式不需要重复识别。

结果保存至 `cat_video/sim/landmark2au_analysis`：

- `<AU名称_estimate>.png`：每幅图固定一个 AU 估计量；11 条曲线分别来自不同实际 AU 文件夹。横轴为各文件名标注强度，纵轴为该估计量，图例标注实际 AU 文件夹名称。
- `au_estimates.csv`：全部数值及图片路径。
- `landmarks.npz`：各组按文件名强度排序的 `(N, 52, 2)` 原图坐标，包含脸框角点。
- `analysis.json`：参考文件路径、中性脸 52 点、单位及各曲线的变化范围；不输出 baseline。

耳外转估计量单位为弧度，其余为无量纲比例。AU109–110 和 AU118 使用相同的双侧脸颊相对鼻部高度：
catFLW 图左点 33、34、43、47 和图右点 35、36、44、48（代码索引均减 1），
分别求重心，以鼻点 13、14（代码 12、13）的中点为参考，将两侧相对高度相加。
沿用眼间距归一化及面内旋转校正，纵轴向下为正，令 `d = 当前相对高度之和 - 中性相对高度之和`。
AU109–110 返回 `abs(min(d, 0))` 表示上提；AU118 返回 `max(d, 0)` 表示下降。
耳前后仍使用二维投影高度代理。当前阶段用于
验证公式，不宣称已经恢复准确 AU 强度。左右统一按画面命名：left/L 为图左，right/R 为图右。
图左眼使用点 4、5、6、7，图右眼使用点 8、9、10、11；图左耳使用点 22–26，
图右耳使用点 27–31。耳方向符号参数同样按画面左右解释。

可用 `--input`、`--output-dir`、`--model-dir`、`--crop-margin` 更换输入输出及
推理配置；耳前后方向符号通过 `--left-ear-pitch-sign`、`--right-ear-pitch-sign`
指定（默认 +1）。默认重绘同名估计量图片、CSV 和分析元数据，并复用识别缓存；
`--no-overwrite` 可禁止覆盖非空输出目录。

## 中性脸参考生成

`calculate_zeroface.py` 直接复用模型管道，不再依赖分析脚本或计算 `baseline`。
生成与 `zeroface.json` 一致的嵌套结构，在 `reference_image` 中保存
`landmarks_px`（48 点）、`bbox_xyxy_px` 和 `bbox_corners_px`（左上、右上、
右下、左下），全部为原图像素坐标，同时保留图片、裁剪和模型来源信息。
输出为输入图片同名的 `.json`，已有文件不会覆盖；通过顶部
`NEUTRAL_IMAGE_PATH` 或 `--image` 指定图片。

## 运行环境与视频关键点

批量标注仿真图片：

```bash
/home/ubuntu/miniconda3/envs/cat_video_process/bin/python src/landmark2AU/landmark2AU/simcat_landmark_show.py
```

递归读取 `cat_video/sim/simcat_video_extra` 的全部图片，将红色脸框、黄色裁剪框及
编号 0–47 的关键点画在原图上，输出至 `cat_video/sim/simcat_video_extra_landmark`。
保留子目录、图片文件名和像素尺寸。可用 `--input`、`--output-dir`、`--model-dir`、
`--crop-margin` 覆盖默认设置；不覆盖已有目标图片。

需要包含 TensorFlow、OpenCV、NumPy、Pillow、Matplotlib 的 Python 3.10/3.11 环境，
无需 ROS。当前工作空间可使用：

```bash
/home/ubuntu/miniconda3/envs/cat_video_process/bin/python src/landmark2AU/landmark2AU/landmark2au_analysis.py
```

视频关键点提取器仍可独立运行：

```bash
python src/landmark2AU/landmark2AU/realcat_landmark_generate.py --input /path/video.mp4 --output /path/video_landmarks.mp4 --stride 1
```

输出标注视频及同名结构化 NPY，包含帧号、时间、有效性、预测来源帧、脸框、裁剪框
及 `landmark_00_x_px` 至 `landmark_47_y_px`。该步骤不计算 AU 强度。
