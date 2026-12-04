# 架构与 NB-01 数据流

操作册将 Brain 的任务规划、Cerebellum 的神经网络运动协调和 Spinal Cord 的固定执行分层。Guardian 持有独立否决权。Evolver 生成隔离候选，Evaluator 独立评估，Memory 保存经验及版本。NB-01 实现的是这些模块将共同使用的仿真和观测基础。[项目操作册](../CODEX_MANUAL.md)

| 已实现的组件 | 职责 |
| --- | --- |
| 模型映射 | 从固定版本 MJCF 解析骨盆、自由关节、地面、29 个执行器及其关节地址、两组足底碰撞体。[robot.py](../simulation/robot.py) |
| 仿真环境 | 复位到上游 `stand` 关键帧，逐步积分重力与碰撞。每次积分后刷新派生量，使姿态、IMU、接触与日志中的时间一致。[mujoco_env.py](../simulation/mujoco_env.py) |
| 传感器读取 | 从同一份 `MjData` 读取世界系基座状态、关节状态、传感器本地系 IMU 读数和左右脚载荷。[sensors.py](../simulation/sensors.py) |
| 状态协议 | `RobotState` 和外层 `TelemetrySample` 由 Pydantic 校验，拒绝非有限数、错误维度或非单位姿态。每条记录都带整数步号、仿真时间、实验编号。[robot_state.py](../core/interfaces/robot_state.py) |
| 实验入口 | 运行本地物理循环，按指定步数采样，使用独立实验目录保存 JSONL 与元数据。可选原生 Viewer 按墙钟时间显示进度。[run_simulation.py](../scripts/run_simulation.py) |

## 日志约定

| 字段 | 参考点、坐标系与单位 |
| --- | --- |
| `state.timestamp`、`step` | 从关键帧复位起算的仿真秒数、物理步号，首帧均为 0。UTC 起止时间单独记录在 `run.json`。 |
| `orientation`、`base_height` | 骨盆坐标系相对于世界坐标系的单位四元数，顺序 w、x、y、z。高度为骨盆原点的世界 z 坐标，单位 m。 |
| `angular_velocity`、`linear_velocity` | 骨盆原点的空间速度，沿世界轴表示，单位分别为 rad/s、m/s。 |
| `joint_position`、`joint_velocity` | 29 个受驱铰链的 rad 和 rad/s，顺序由每次实验的 `model.joints_in_log_order` 给出。浮动基座单独记录。 |
| `terrain_normal` | 标准场景地面平面法线，沿世界轴表示。 |
| `pelvis_imu`、`torso_imu` | 骨盆及躯干的陀螺仪和加速度计输出。三轴分别沿各自 IMU 安装坐标系表示，单位 rad/s、m/s²。静止时加速度计读数包含支撑所产生的比力。 |
| `foot_normal_force_n`、`state.foot_contact` | 每只脚有 4 个足底碰撞球。筛选这些几何体与地面组成、已进入约束求解的接触对，累加 `mj_contactForce` 的法向分量。单脚合力大于 0.000001 N 时记为着地。 |

当前坐标和协议对应官方常规 G1 平地场景。模型的网格、XML、许可证和校验清单位于同一目录。[模型出处与 SHA-256 清单](../assets/robots/unitree_g1/SOURCE.json)
