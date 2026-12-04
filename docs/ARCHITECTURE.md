# 架构与仿真数据流

操作册将 Brain 的任务规划、Cerebellum 的神经网络运动协调和 Spinal Cord 的固定执行分层。Guardian 持有独立否决权。Evolver 生成隔离候选，Evaluator 独立评估，Memory 保存经验及版本。NB-01 实现的是这些模块将共同使用的仿真和观测基础。[项目操作册](../CODEX_MANUAL.md)

| 已实现的组件 | 职责 |
| --- | --- |
| 模型映射 | 从固定版本 MJCF 解析骨盆、自由关节、地面、29 个执行器及其关节地址、两组足底碰撞体。[robot.py](../simulation/robot.py) |
| 仿真环境 | 复位到上游 `stand` 关键帧，逐步积分重力与碰撞。每次积分后刷新派生量，使姿态、IMU、接触与日志中的时间一致。[mujoco_env.py](../simulation/mujoco_env.py) |
| 传感器读取 | 从同一份 `MjData` 读取世界系基座状态、关节状态、传感器本地系 IMU 读数和左右脚载荷。[sensors.py](../simulation/sensors.py) |
| 状态协议 | `RobotState` 和外层 `TelemetrySample` 由 Pydantic 校验，拒绝非有限数、错误维度或非单位姿态。每条记录都带整数步号、仿真时间、实验编号。[robot_state.py](../core/interfaces/robot_state.py) |
| 实验入口 | 运行本地物理循环，按指定步数采样，使用独立实验目录保存 JSONL 与元数据。可选原生 Viewer 按墙钟时间显示进度。[run_simulation.py](../scripts/run_simulation.py) |

## NB-02 固定执行层

运行入口按物理步向 `MujocoEnv.submit` 提交动作。Pydantic 校验动作、专属参数和序号。Spinal Cord 维护固定动作状态机并产生 29 个位置目标，Guardian 独立检查这些目标、当前 `RobotState`、执行器力矩和动作截止步。环境只在检查通过后写入 `MjData.ctrl` 并积分一次，然后复查新状态。命令、物理步和复位在同一把锁下执行。[命令协议](../core/interfaces/spinal_command.py) · [脊髓状态机](../core/spinal_cord/controller.py) · [Guardian](../core/guardian/safety.py) · [仿真环境](../simulation/mujoco_env.py)

复位时状态机处于 `stop`，持有上游站姿关键帧的目标。之后的 `stop` 命令锁定当时测得的关节位置，`stand` 将目标移回关键帧。两者均限制单步目标变化。急停和安全否决会锁存原因、禁用 MuJoCo 执行器并停止推进。动作接口只接收三个固定动作。核心状态机和安全参数由本地代码持有。[安全边界](SAFETY_POLICY.md)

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

NB-02 在 `run.json` 中保存输入动作表、接令记录 `control_events` 和最终控制状态 `control`。其中 `steps_completed` 表示已经积分的步数，`last_sample_step` 表示最后通过检查并写入日志的观测步号。如果积分后的反馈触发否决，日志保留上一个通过检查的观测。
