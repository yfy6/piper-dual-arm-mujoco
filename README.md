# PiPER 双臂交接 · MuJoCo × π0.5

右臂拾起蓝块，交给左臂，左臂将蓝块放入盘子。场景包含两台松灵 PiPER、平行夹爪、固定头部相机、两台随动腕部相机和一个紫色圆柱干扰物。所有代码只控制仿真。

![双臂交接瞬间](docs/view_423.jpg)

[自主推理 · 3 倍速](docs/overview_3x.mp4) · [模型实际看到的三路画面](docs/policy.mp4) · [示教动作回放](docs/replay.mp4)

## 快速复现

在仓库根目录运行。仅回放无需 GPU、模型权重或完整训练集。建议使用 Python 3.11 或 3.13。无显示器的 Ubuntu 服务器需安装 `libosmesa6`，生成视频还需 `ffmpeg`。

```bash
python -m venv .venv
# Linux
source .venv/bin/activate
# Windows PowerShell 请改用 .\.venv\Scripts\Activate.ps1
python -m pip install -r sim/requirements.txt
python sim/inspect_run.py --render
python sim/inspect_run.py --chunk 10
python sim/replay.py
```

- **查看 π0.5 已保存的结果**。第一条检查命令从成功轮的物理状态记录重绘六个时刻，生成 `run_25.png`，应显示盘心距离约 8.43 mm。第二条读取失败轮。两条命令都不调用模型。
- **重新计算接触和运动**。`sim/replay.py` 在 MuJoCo 中逐步执行 908 条示教指令，检查左右手接触、落点和静止速度。参考盘心距离约 25.8 mm。加 `--video` 可生成 `sim/replay.mp4`。
- **运行新一轮闭环推理**。需要单独提供相同结构的微调权重和分词器，见 [推理安装与运行](inference/README.md)。本仓库不含训练集视频、模型权重或优化器状态。

## 同一初始布局下的两次闭环实验

| 每轮预测后执行的步数 | 调用次数 | 双手同时接触采样数 | 最终水平盘心距离 | 结果 |
|---:|---:|---:|---:|---|
| 10 | 120 | 0 | 542.67 mm | 右臂抓起，交接失败 |
| 25 | 48 | 51 | 8.43 mm | 左臂接住并放入盘中 |

两次均使用 checkpoint 9999、随机种子 0、50 步预测窗口、10 次流匹配积分和 1200 个仿真控制步。每次预测都读取新的图像与状态。每种设置仅有一次实验，无法据此判断通用成功率或最佳执行长度。

![成功轮最终位置](docs/final.png)

## 场景和相机

- `sim/scene.xml` 是示教回放基准场景，`sim/calibrated.xml` 是策略采用的相机场景。直接使用 MuJoCo 加载时重置到第 0 个 keyframe。
- 坐标原点取双臂安装面中点，X 向右，Y 向桌面远侧，Z 向上。基座间距 598 mm，蓝块边长 54 mm，紫柱直径 40 mm、高 60 mm，盘子外径约 200 mm。尺寸、摩擦、夹爪指垫和相机支架均为近似值。盘子固定，蓝块与紫柱为自由刚体，同一臂内部碰撞已过滤。
- 控制频率 30 Hz，物理频率 600 Hz。状态与动作均为左臂 6 个关节角和总开度，再接右臂 6 个关节角和总开度，单位为弧度和米。输入图像为 RGB CHW，640 × 480。
- [相机参数](sim/cameras.json) 由第 0 条示教的标记点和从臂关节正解拟合。头部相机相对世界，腕部相机相对各自夹爪基座。检查点投影误差约为 5.8、15.2、12.8 像素，每路 4 个点，均来自同一示教。未做真实手眼标定。
- 修改布局后依次运行 `python sim/build.py`、`python sim/install_cameras.py`。如需重新拟合相机，先安装 SciPy，在这两步之间运行 `python sim/calibrate.py`。使用 `python sim/camera_test.py` 检查相机跟随和落点。重新生成会写入相应的场景文件。

## 文件来源

- [AgileX piper_ros](https://github.com/agilexrobotics/piper_ros/tree/ac41fcbcdda598f01b51cf6175ed9a24d0dacadc/src/piper_description) 提供 URDF 和 STL，见 [MIT 许可](sim/LICENSE-Piper)。
- [OpenPI](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) 提供策略接口和配置模板，见 [Apache 2.0 许可](inference/LICENSE-OpenPI)。
- `sim/episode0.npz` 仅包含单条示教的关节状态与指令。两次实际推理的轨迹、参数和结果保存在 [examples](examples)。
