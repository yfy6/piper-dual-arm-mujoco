# 用自己的 checkpoint 运行 π0.5

以下命令从仓库根目录开始，面向 Linux、NVIDIA CUDA 12、Python 3.11、uv、Git、FFmpeg 和 OSMesa。单独安装推理环境，避免覆盖基础回放环境的 NumPy。建议选择有 22 GiB 以上空闲显存的 GPU。

```bash
cd inference
git clone https://github.com/Physical-Intelligence/openpi.git openpi
cd openpi
git checkout 215abfb217dbac7d5f1273282331b9b1866c0479
GIT_LFS_SKIP_SMUDGE=1 uv sync --python 3.11 --frozen --no-dev
cd ..
uv pip install --python openpi/.venv/bin/python --target simdeps --no-deps mujoco==3.3.7 glfw==2.9.0 PyOpenGL==3.1.9
```

如果系统的 OpenGL 库不完整，可按已验证的服务器配置在 uv sync 时排除 opencv-python，保留 opencv-python-headless。仿真无需连接 ROS 或真实机器人。

## 外部文件

```text
inference/
  9999/
    params/                                  # Orbax 参数目录，包含 _METADATA 和数据分片
    assets/blue_cube_handover_lerobot/norm_stats.json
  models/big_vision/paligemma_tokenizer.model
```

需使用与 [PiPER 配置](piper_config.py) 匹配的 JAX π0.5 LoRA 权重和训练归一化参数。可从训练时的 OpenPI 缓存复制分词器，或设置 OPENPI_DATA_HOME 指向已有缓存。模型分词器和权重的使用须遵守其各自条款。

## 新建实验

```bash
GPU=0 CHECKPOINT="$PWD/9999" bash run_policy.sh --chunk 25 --steps 1200 --seed 0
```

默认使用 `sim/calibrated.xml`，与已存档的两轮实验一致。要用 STL 分段夹指和圆形盘底进行**新的闭环实验**，执行以下命令。场景选择会写入本轮的 `config.json`，不同接触模型的结果应分别报告。

```bash
GPU=0 CHECKPOINT="$PWD/9999" bash run_policy.sh --scene refined --chunk 25 --steps 1200 --seed 0
```

每次运行新建 `runs/c25_日期_时间/`。可以用 `--run my_test` 指定未使用过的名称。运行脚本使用本目录下的 openpi 环境，也可用 POLICY_PYTHON 指定已有推理环境的 Python。若需重跑 10 步对照，改用 `--chunk 10`。默认英文任务由 ../sim/sim.py 定义。

`policy.mp4` 按决策频率记录图像，左为主相机，右上左腕，右下右腕。每次模型调用时仿真暂停。trace.npz 包含完整预测 plans、发送目标 targets、执行前观测 state、执行后物理状态 qpos、指垫接触 contact（左、右）及策略调用耗时 seconds。控制器会将目标限制在仿真关节范围内。

```bash
openpi/.venv/bin/python review.py ../examples/episode0_c25
```

示例的成功条件为最终蓝块中心距盘心小于 45 mm、高度在 75–81 mm 之间且指垫已松开。判断是否完成双臂交接还需查看指垫接触顺序。不同环境可能改变接触动力学与随机策略输出。
