# PiPER 双臂交接 · π0.5 × MuJoCo

## 真机闭环

[![π0.5 真机闭环。右臂抓起蓝色方块，双臂在空中交接，左臂把方块放入盘中。点击查看视频。](docs/real_robot.jpg)](docs/real_robot.mp4)

[**▶ 真机视频 · 46 秒 · 1 倍速**](docs/real_robot.mp4)。同一 checkpoint 9999 在双臂 PiPER 上闭环运行：右臂抓起蓝块，交给左臂，左臂放入盘中。每次推理执行 25 步，推理期间手臂停住。参数见[参数汇总](docs/parameters.md)。这是一次运行的录像，不代表成功率。

## 仿真闭环

[**▶ 完整演示 · 720p**](docs/handover.mp4)　[侧面全景](docs/overview_3x.mp4)　[策略输入的三路画面](docs/policy.mp4)　[示教回放](docs/replay.mp4)

[![π0.5 仿真闭环记录。右臂抓取蓝色方块，双臂在空中交接，左臂把方块放入盘中。点击查看完整视频。](docs/handover.gif)](docs/handover.mp4)

正面视角下，画面左侧是机器人的右臂。动画按 **3 倍速** 重绘[原始闭环轨迹](examples/episode0_c25)，截取前 10 秒。演示相机和灯光仅用于展示。模型实际接收头部、左右腕部图像及双臂状态。

## 从真机示教到仿真验证

- **采集与对齐**　用主从臂遥操作采集取块、交接、放盘轨迹。以头部相机帧为基准，分别从左右腕部相机和主从臂状态缓存中匹配时间戳最近的样本。
- **策略微调**　[OpenPI 配置](inference/piper_config.py)采用 π0.5 和 LoRA。双臂状态共 14 维，先左后右，每侧 6 个关节角和 1 个夹爪总开度，单位为弧度和米。
- **闭环执行**　策略每次读取新的三路图像和状态，预测 50 步动作。MuJoCo 每个控制步推进 20 个物理步，控制频率为 30 Hz，物理频率为 600 Hz。推理期间仿真暂停。
- **真机部署**　同一 checkpoint 在双臂 PiPER 上以 30 Hz 闭环运行，每次执行 25 步后重新推理。数据、训练、推理服务和真机执行的完整参数见[参数汇总](docs/parameters.md)。

## 每次执行多少步再重新预测？

| 每次执行 | 模型调用 | 双手同时接触方块 | 关节 Jerk RMS | 最终距盘心 | 结果 |
|---:|---:|---:|---:|---:|---|
| [10 步](examples/episode0_c10) | 120 次 | 0 帧 | 82.45 rad/s³ | 542.67 mm | 右臂抓起，交接失败 |
| [25 步](examples/episode0_c25) | 48 次 | 51 帧 | 52.23 rad/s³ | 8.43 mm | 左臂接住并放入盘中 |

两次实验使用同一初始布局、checkpoint 9999、随机种子 0、10 次流匹配积分和 1200 个控制步。上表统计的是原始 [calibrated.xml](sim/calibrated.xml) 场景的结果。

[平滑度计算](sim/compare_runs.py)对 12 个关节的实际仿真角度做三阶时间差分，再跨关节和时间求均方根，排除夹爪。25 步实验的该指标低约 **36.6%**。两次运动路径不同，每种设置只运行一次，无法估计成功率或确定最优步数。

## 接触模型

![夹指碰撞轮廓对照和盘底分区。蓝灰色为原厂 STL 投影，橙色为原模型，绿色为细化模型。](docs/contacts.png)

[细化场景](sim/refined.xml)沿用原场景的相机、关节限位、运动部件质量和惯量。以下检查比较仿真几何与设计文件，实机精度仍需独立测量。

| 部件 | 建模与核查 |
|---|---|
| 四根夹指 | 原碰撞盒在夹指最宽处每侧少覆盖 11 mm。沿原厂 STL 距指尖 10 mm、45 mm 处切分三段，保留三角面与切面的交点，分别构造凸包。凹槽仍有简化。 |
| 盘底 | 用内接正方形与四块弓形拼成直径 170 mm 的 96 边形。在 1536 个方向上检查，边界相对理想圆的最大支撑距离偏差约为 0.046 mm。 |
| 运动学 | 抽取 61 组示教姿态，按 URDF 关节原点、旋转轴和位移独立计算正运动学，逐一对照 MuJoCo 中双臂 16 个活动连杆的坐标系。 |

**新版回放**　在细化场景中重新执行 908 条示教指令，核对右手接触、双手接触、左手接触和松爪后静止，方块最终距盘心约 **25.9 mm**。这是示教指令的物理回放，尚未用新场景重新运行 π0.5 闭环推理。

## 本地复现

在仓库根目录执行。回放和数据分析无需 GPU、模型权重或完整训练集。推荐 Python 3.11 或 3.13。Linux 无显示器环境需安装 `libosmesa6`，生成视频需安装带 libx264 的 FFmpeg。

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell 使用 .\.venv\Scripts\Activate.ps1
python -m pip install -r sim/requirements.txt

# 读取已保存的实验轨迹
python sim/compare_runs.py
python sim/inspect_run.py --render
python sim/inspect_run.py --chunk 10

# 校验模型，重新计算示教过程中的接触与运动
python sim/validate_model.py
python sim/replay.py --scene refined
```

- `python sim/render_demo.py` 从保存的姿态重新生成主页视频和动图。`python sim/replay.py --scene refined --video` 则按新版物理模型回放示教并生成 `sim/replay.mp4`。
- 需要运行新一轮策略推理时，参见[权重与推理环境](inference/README.md)。推理默认使用原始相机场景，可加 `--scene refined` 选择新版。所有控制代码仅作用于仿真。

<details>
<summary>场景尺寸、相机参数和重新建模</summary>

坐标原点取双臂安装面中点，X 向右、Y 向桌面远侧、Z 向上。基座间距 598 mm，蓝块边长 54 mm，紫柱直径 40 mm、高 60 mm，盘沿外径约 200 mm。盘子固定，蓝块与紫柱为自由刚体。同一臂内部碰撞已过滤。场景尺寸、摩擦、驱动响应和相机支架均为近似值。

[相机参数](sim/cameras.json)由第 0 条示教的标记点和从臂关节正解拟合。头部相机相对世界固定，腕部相机随各自夹爪基座运动。图像为 RGB、640 × 480。头部、左腕、右腕的留出点平均投影误差分别约为 5.8、15.2、12.8 像素，每路仅 4 个点，均来自同一条示教。尚未做实机手眼标定。

| 命令 | 生成内容 |
|---|---|
| `python sim/build.py` | 基准示教场景 `scene.xml` 和桌布纹理 |
| `python sim/calibrate.py` | 可选，需 SciPy，使用原示教标记点重新拟合 `cameras.json` |
| `python sim/install_cameras.py` | 原策略相机场景 `calibrated.xml` |
| `python sim/refine.py` | 从相机场景及 STL 生成 `refined.xml` |

以上命令会重写相应文件。直接在 MuJoCo 中加载任一场景后，请重置到第 0 个 keyframe。修改布局后也要同步调整拟合脚本中的对应标记点。

</details>

## 文件来源

- [AgileX piper_ros](https://github.com/agilexrobotics/piper_ros/tree/ac41fcbcdda598f01b51cf6175ed9a24d0dacadc/src/piper_description) 提供 URDF 和 STL，见 [MIT 许可](sim/LICENSE-Piper)。
- [OpenPI](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) 提供策略接口和配置模板，见 [Apache 2.0 许可](inference/LICENSE-OpenPI)。
- [示教样本](sim/episode0.npz)仅包含一条轨迹的关节状态与指令。[实验记录](examples)包含两次推理的轨迹、参数与结果。仓库不含训练集视频、模型权重或优化器状态。
