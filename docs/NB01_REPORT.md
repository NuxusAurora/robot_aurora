# Unitree G1 首次仿真（NB-01 测试报告）

2026-12-04，Ubuntu 本地桌面。**NB-01 通过验收。** 官方 G1 在 MuJoCo 原生 Viewer 中正确显示，完成 4,000 个物理步。两次验收实验均能读取关节、骨盆姿态、IMU 和左右足底接触，全部 652 条观测均已回读校验。站姿使用模型自带的 `stand` 关节目标，本阶段没有训练。[自动测试原始输出](../artifacts/reports/nb01/tests.log) · [日志实测汇总](../artifacts/reports/nb01/measurements.json)

## 验收结果

| 检查 | 桌面站姿 | 无窗口落地 |
| --- | --- | --- |
| 初始条件 | 上游 `stand`，平地，骨盆高 0.790 m | 相同关节目标，整体抬高 0.100 m 后从静止释放 |
| 物理步进 | 4,000 步 × 2 ms = 8.000 s | 250 步 × 2 ms = 0.500 s |
| 遥测 | 每 10 步记录，含首尾共 401 帧 | 每步记录，含首尾共 251 帧 |
| 骨盆高度 | 采样范围 0.790000–0.791615 m，末帧 0.791614 m | 从 0.890000 m 降至最低 0.782022 m，末帧 0.791615 m |
| 足底接触 | 401 帧均为双脚受力 | 前 71 帧双脚离地，0.142 s 双脚首次受力，随后 180 帧双脚着地 |
| 末帧法向力（左 / 右） | 163.655 N / 163.421 N | 163.658 N / 163.423 N |
| 引擎健康 | 7 类警告计数均为 0，逐步数值检查通过 | 7 类警告计数均为 0，逐步数值检查通过 |

**Viewer。** 在 X11 显示器 `:1` 上按进程 ID 定位到已映射的 MuJoCo 窗口，截取 2133 × 1333 像素原生画面，图中可见完整 G1 和地面。窗口同步 501 次，按实时节奏运行的步进循环用时 8.0001 秒，进程退出码为 0。[窗口截图](../data/episodes/20261204T142342Z-7c4536807b/viewer.png) · [窗口属性与退出码](../data/episodes/20261204T142342Z-7c4536807b/viewer-window.json)

**关节和身体姿态。** 模型含一个浮动基座和 29 个受驱铰链。每帧写入全部 29 个关节角与角速度、骨盆单位四元数、世界系角速度和线速度，以及骨盆与躯干两处 IMU 的三轴陀螺仪和加速度计读数。站姿末帧右肘为 1.280087 rad，骨盆四元数按 w、x、y、z 排列，约为 `[0.999999865, -0.000000701, -0.000519875, 0.000000558]`。另用已知 90° 转姿、肘角和速度检查了坐标系与关节索引。[关节顺序、单位和模型参数](../data/episodes/20261204T142342Z-7c4536807b/run.json) · [传感器测试](../tests/test_sensors.py)

**足底接触。** 每足使用模型自带的 4 个碰撞球。读取地面与足底接触约束的法向力，按脚求和，超过 0.000001 N 记为受力。站姿末帧左右合力 327.077 N，与模型质量 33.341142 kg 在 9.81 m/s² 重力下的重量相符。另设四种已知姿态，均正确区分双脚着地、双脚离地、仅左脚和仅右脚。单侧用例中，悬空侧均读到 0 N。[四种接触姿态实测](../artifacts/reports/nb01/contact-fixtures.json) · [MuJoCo 接触力接口](https://mujoco.readthedocs.io/en/4.1.0/APIreference/APIfunctions.html#mj-contactforce)

## 原始日志

| 实验 | 每帧状态 | 参数、关节映射与 SHA-256 | 进程输出 |
| --- | --- | --- | --- |
| 桌面站姿 | [401 帧 JSONL](../data/episodes/20261204T142342Z-7c4536807b/states.jsonl) | [run.json](../data/episodes/20261204T142342Z-7c4536807b/run.json) | [Viewer 输出](../artifacts/reports/nb01/viewer-cli.log) |
| 抬高后落地 | [251 帧 JSONL](../data/episodes/20261204T142112Z-7fa7fb3c5b/states.jsonl) | [run.json](../data/episodes/20261204T142112Z-7fa7fb3c5b/run.json) | [落地输出](../artifacts/reports/nb01/drop-cli.log) |

每行 JSON 对应一个仿真时间点。计时从复位开始，以秒为单位。实验的 UTC 起止时间另记在 `run.json`。回读程序验证了每条记录的协议、样本序列、关节维度、左右接触标志、实验编号及整份日志的 SHA-256，并核对了窗口截图的 SHA-256。[日志回读程序](../tests/audit_episodes.py) · [字段、单位与坐标系](ARCHITECTURE.md)

## 环境与模型

- 使用项目所在的 ext4 根分区 `/dev/nvme0n1p7`。系统为 Ubuntu 24.04.5 LTS，桌面使用 X11，GPU 为 RTX 5060 Laptop，驱动版本 580.178.04。物理仿真在 CPU 执行。项目的 Python 3.11.16 虚拟环境约占 116 MiB，G1 模型约 19 MiB。[前期环境审计](ENVIRONMENT_AUDIT.md)
- 从官方 MuJoCo Menagerie 提交 `98a70c569c4c1b6da467a20012f766ee1f8dc521` 取用标准场景。原始场景、机器人 XML、35 个 STL、说明和 BSD-3-Clause 许可证共 39 个文件。获取时核对上游 Git 对象，离线复测逐文件核对 SHA-256 并加载 MJCF。[固定版本上游说明](https://github.com/google-deepmind/mujoco_menagerie/tree/98a70c569c4c1b6da467a20012f766ee1f8dc521/unitree_g1) · [本地来源清单](../assets/robots/unitree_g1/SOURCE.json) · [模型许可证](../assets/robots/unitree_g1/LICENSE)

| 虚拟环境依赖 | 用途 |
| --- | --- |
| `mujoco-core[rendering] 4.1.0`、`numpy 2.4.6` | MuJoCo 引擎、Python 绑定、Viewer，以及仿真状态数组 |
| `glfw 2.11.0`、`PyOpenGL 3.1.10` | 桌面窗口、图形上下文及 Python OpenGL 绑定 |
| `pydantic 2.14.4`、`pydantic-core 2.50.5` | 运行参数、统一机器人状态与逐帧日志的校验和序列化 |
| `annotated-types 0.8.0`、`typing-extensions 4.16.0`、`typing-inspection 0.4.5` | Pydantic 依赖的约束标注、类型兼容与解析 |

## 复测命令

在项目根目录执行。以下第一组校验现有安装和两份交付日志，第二组复现实验并写入新目录。

```bash
uv lock --check --offline
uv pip check --python .venv/bin/python
NB01_TEST_VIEWER=1 .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tests/audit_episodes.py \
  data/episodes/20261204T142342Z-7c4536807b \
  data/episodes/20261204T142112Z-7fa7fb3c5b
```

```bash
.venv/bin/python tests/capture_viewer.py
.venv/bin/python scripts/run_simulation.py --steps 250 --log-every 1 --lift-m 0.10
```

带桌面的自动测试共 **12 项，全部通过**，用时 6.993 秒。覆盖模型完整性、关节映射、姿态与 IMU、四种接触组合、承重、下落、复位、参数校验、日志回读，以及独立 Viewer 进程的正常关闭和显示器不可用时的失败处理。依赖锁与安装一致性均已通过校验。[逐项测试输出](../artifacts/reports/nb01/tests.log)

## 文件变更与阶段边界

- 仿真代码包括[环境与步进](../simulation/mujoco_env.py)、[模型映射](../simulation/robot.py)、[传感器](../simulation/sensors.py)、[状态协议](../core/interfaces/robot_state.py)和[命令行入口](../scripts/run_simulation.py)。
- 工程新增独立环境的[依赖声明](../pyproject.toml)和[锁文件](../uv.lock)、模型资源、[测试与采证程序](../tests/)、实验数据与本报告。在现有目录初始化了本地 Git 仓库，补齐[运行说明](../README.md)、[架构](ARCHITECTURE.md)、[安全边界](SAFETY_POLICY.md)和[实施记录](IMPLEMENTATION_AUDIT.md)。
- **已处理的问题。** 第一次运行写完 4,000 步后，Viewer 进程在退出时收到 SIGSEGV（退出码 −11）。现有入口在关闭窗口后等待原生渲染线程结束。修复后重新完成了 8 秒验收，另有三个独立短进程均正常退出。线程识别依赖当前固定的 MuJoCo 版本，升级时应重跑桌面回归测试。[首次失败日志](../artifacts/reports/nb01/viewer-first-attempt.log) · [MuJoCo 4.1.0 Viewer 实现](https://raw.githubusercontent.com/google-deepmind/mujoco/4.1.0/python/mujoco/viewer.py)
- **阶段范围。** NB-01 的验收项已完成。本轮验证限于固定关节目标与标准平地场景。按操作册，下一阶段是固定执行层与 Guardian 的独立安全测试。小脑训练留在后续阶段。
