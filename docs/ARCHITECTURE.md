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

## NB-03 站立小脑

站立时，运行时每 10 个物理步将最新的 `TelemetrySample` 和上次修正编码为 `StandObservation`。`g1-standing-v1` 的 92 个标量依次为骨盆姿态、角速度、线速度、相对站姿高度、29 轴角度和角速度、两处 IMU、双脚接触与载荷、三维目标速度、四个历史踝关节偏移。关节顺序沿用 NB-01。站立的目标速度为零。[观测与动作协议](../core/cerebellum/protocol.py)

PPO 的 actor 和 critic 各有两层宽度为 48 的 Tanh 隐藏层。独立推理仅加载 actor 权重，输出左右脚的踝俯仰、侧倾四个 `joint_offset`。固定站立技能将相对偏移叠加到站姿目标，再按脊髓的既有速率限制产生提案。所有轴仍由同一个 `Guardian.authorize` 在写入执行器前检查。停止或切换指令会清除缓存的修正。此技能保持固定落脚点，独立姿态修正、落脚偏移和置信度字段均留空。[推理](../core/cerebellum/policy.py) · [固定技能](../core/spinal_cord/standing.py) · [运行入口](../scripts/run_simulation.py)

Gymnasium 每个决策推进 10 个受保护的物理步。观测噪声只加到网络输入，奖励使用真实姿态反馈。训练将已验证可重载的 actor 和完整检查点发布到新的候选目录。离线试验在独立进程显式加载候选，与零修正的固定站姿逐种子对照。本阶段评估产生实验记录，模型晋级由后续独立评估机制负责。[训练环境](../evolution/training/standing_env.py) · [PPO 训练](../evolution/training/ppo.py) · [配对试验](../evolution/training/standing_trials.py)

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

## NB-04 隔离认知边界

`apps/brain_service` 只读取统一状态及摘要，输出 `core/interfaces/brain.py` 的目标和缺陷报告。`apps/runtime/goals.py` 将已校验目标编译为既有固定动作。Brain 不参与物理步循环；断网不影响本地执行。真实 Astra 部署尚待配置与验收，见 [Brain 协议](BRAIN_PROTOCOL.md)。

## NB-05 至 NB-07 进化与版本闭环

`apps/evolution_service` 接收 Brain 的严格缺陷报告，独立规划一个受预算限制的 PPO 实验。`evolution/experiments` 提供课程/种子变异接口。训练仍使用 NB-03 的真实神经网络、物理环境和 Guardian。

`core/memory` 保存模型快照、SQLite 事件、正式版本指针和调用预算。`core/evaluator` 独立执行固定/保留试验及旧版本回归，决定通过或淘汰。激活以事务检查当前正式基线是否仍匹配评估；版本切换只在任务之间发生。`scripts/run_robot.py` 在物理循环开始前调用 Sol，`apps/runtime/tasks.py` 只执行严格目标和已接受的模型快照。[模块契约](MODULE_CONTRACTS.md) · [进化协议](EVOLUTION_PROTOCOL.md)

目前只实现原站立协议，没有改变四踝输出为全身步态，也没有扩大 Guardian 安全边界。行走、转向与复杂地形仍需独立阶段设计与验收。

## NB-08 隔离运动实验（尚未晋级）

用户要求继续完成运动能力后，新增 `core/locomotion` 与 `simulation/motion_env.py`。使用独立 `g1-locomotion-v1` 神经协议，12 个腿部目标偏移经固定技能限幅/速率限制，再由未改动的 Guardian 在每个物理步授权。旧站立执行路径和权重格式保持原样。运动技能的真实名称单独保留；限时监控仅复用已有 watchdog 信封。

离线运动学参考是公开标注的训练教师；运行时网络通过 PyTorch 输出修正。未通过独立物理验收的运动模型不进入 Brain 的正式技能白名单。地形在内存构建，足部接触包含所有地形碰撞体。[进行中报告](NB08_REPORT.md)。

NB-08 追加隔离反馈协议 `g1-locomotion-feedback-v2`：125 维观测在 v1 的 108 维基础上增加仿真状态估计的 XY 位移、双脚相对位置和九点地形高度。神经输出仍为原 12 轴有界修正，经原固定执行和 Guardian 授权。新协议不兼容旧权重，且尚无合格部署模型；独立 Evaluator 对两种协议使用相同踏步判据。

NB-08 精细相位研究使用独立 `g1-locomotion-feedback-v3`（135 维）：在 v2 后追加 4–8 次谐波的正弦/余弦时钟特征，帮助神经网络拟合短时抬脚和落地过渡。追加特征不包含控制算法；执行仍由纯神经网络输出原有 12 轴有界修正。旧权重可显式复制到新网络的前 125 列、额外列初始化为零，经测试初始输出一致；加载仍按 v2/v3 严格隔离。该协议仅用于尚未晋级的候选研究。

### 踏步中的普通停步

在 NB-08 的隔离仿真中，`settle_from_step` 只能从有效的 `step_in_place` 动作接入。接令时取脊髓实际施加的 12 轴相对目标。独立的 `g1-step-stop-v1` 小脑每 20 ms 读入这 12 个起始值、过渡进度和当前骨盆的四个姿态及角速度分量，输出新的有界腿部修正。停步权重绑定踏步权重的 SHA-256。固定技能限制目标变化，Guardian 对每个物理步授权。新动作有独立时限，过期的踏步指令进入原超时保护。[小脑协议](../core/locomotion/stopping.py) · [仿真过渡](../simulation/step_stop.py)

神经修正运行 1.60 秒，随后执行固定站姿 0.40 秒。最后连续 100 ms 的双脚接触、基座姿态与速度、关节速度均满足交接条件时，原生 `stop` 捕获当前关节位置。条件不足或推理失败会触发保护停机。原生急停在过渡期间可立即锁存。该技能的验收范围是两种摩擦系数下的平地踏步，入口位于隔离运动实验。[独立 Evaluator](../scripts/evaluate_step_stop.py) · [实验报告](../artifacts/reports/nb08/step-stop-P7UDyoOc/REPORT.md)

## NB-09 正式仿真中的踏步任务

Brain 在物理循环开始前读取主机提供的已接受技能列表。它只产生零目标速度的 `step_in_place` 和时长。运行时取得运动发布版本的共享锁，核对独立评估和两个权重的 SHA-256，从核对过的字节加载网络，并在同一 MuJoCo 环境执行踏步、神经制动、固定站姿和固定停止。运动版本激活与回滚持有独占锁。站立和运动分别登记。[运行编排](../apps/runtime/tasks.py) · [运动注册表](../core/memory/motion_registry.py)

普通停止可以由时长到期或操作员提前请求。急停直接锁存。运行日志包含神经推理的物理步号、请求与捕获姿态的间隔，以及停止后 2 秒的接触和漂移。受监督任务按物理步节奏运行，主机调度延迟时不会集中补发控制。Guardian 的既有超时按仿真步号执行。[正式踏步执行](../apps/runtime/stepping.py) · [阶段验收](NB09_REPORT.md)

## NB-10 独立仿真中的前迈单步

单步实验从安静的固定站姿开始，复用运动脊髓的有时限 `walk_forward` 接口。冻结小脑根据进度、骨盆姿态、相对双脚的横向位置和速度，每 20 毫秒生成 12 个有界腿部修正。落脚并重新分配重心后，连续 100 毫秒满足双脚接触和静稳条件才交给固定 `stop`。Evaluator 在标准平地用实际足底轨迹检查离地次数、落点和支撑脚移动，并验证停止后的连续双脚支撑。该候选使用独立入口和版本化权重。[单步执行](../simulation/single_step.py) · [独立验收](NB10_REPORT.md)

## NB-11 自然语言任务与可复用脚步

大脑输出包含原文、动作种类、脚步数、起步侧、步幅、时长、地面和未表达约束的 `Objective`。运行时冻结目标，并从注册表读取已接受的能力。小脑的 `StepSequence` 选择 `step_left` 或 `step_right`。两个神经网络分别根据当前步进度、起始脚距、拟落脚处与支撑面的高差、骨盆位置、姿态和速度，每 20 毫秒产生一次有界修正。固定脊髓处理目标变化，Guardian 每 2 毫秒授权一次物理步。只有摆动脚发生持续离地、前移并在支撑脚仍着地时恢复安静双支撑，小脑才计数并换侧。[任务协议](../core/interfaces/mission.py) · [小脑](../core/locomotion/footsteps.py) · [连续仿真](../simulation/walking.py)

运行时在整段运动中固定同一组配套权重，物理环境保持连续。任务验收器检查逐脚的离地、前移、领先距离、支撑脚滑移、骨盆前进、能耗与末尾保持。未达标时，进化者接收失败相位和证据，选择有界课程并写入隔离候选。独立 Evaluator 运行多种步数、起步侧和预留初态，通过后只能在任务之间切换版本。切换之后须重跑被冻结的任务，任务记录保存在注册表根目录的 `missions/<编号>/`。[任务监督](../apps/runtime/missions.py) · [独立资格试验](../core/evaluator/footstep_release.py) · [冻结与回滚](../core/memory/footstep_registry.py)

## NB-12 标准平地连续步态候选

独立仿真入口冻结一份 16 厘米步幅的小脑权重，在同一个限时 `walk_forward` 动作中连续行走。小脑每 20 毫秒读取相位、骨盆相对位置、姿态和速度，用训练得到的径向基函数网络与反馈层输出 12 轴有界修正。已测得摆动脚持续离地、向前落脚并恢复双脚接触后，才能进入下一步。末步连续静稳 100 毫秒后交接给固定 `stop`，再测量 2 秒。脊髓执行速率限制，Guardian 每 2 毫秒授权物理积分。候选训练、独立资格试验和回放各有入口；正式任务仍从既有注册表加载已登记技能。[神经小脑](../core/locomotion/level_gait.py) · [连续执行](../simulation/level_gait.py) · [独立验收](../core/evaluator/level_gait.py)

## NB-13 速度与骨盆运动的配对验收

NB-13 在隔离的标准平地仿真中复用连续步态执行器。小脑将骨盆航向角、世界坐标下的俯仰角速度和偏航角速度加入原七项身体观测。冻结权重携带传感器顺序及步时，每步 70 次决策，步长目标 16 厘米。每次实际腾空、落脚、支撑与末尾静稳仍由物理遥测确认。收窄双脚落点的逆运动学参考仅用于离线生成训练样本。运行时由神经网络生成 12 轴修正，固定脊髓和 Guardian 逐物理步执行。[神经小脑](../core/locomotion/brisk_gait.py) · [离线示范](../evolution/experiments/brisk_gait_teacher.py) · [候选回放](../scripts/evaluate_brisk_gait.py)

独立 Evaluator 用完全相同的地面、初始姿态和起步脚分别运行 NB-12 与 NB-13。它从实际落脚计算速度，并在每个行走物理步记录骨盆姿态和横向位置。每组均须满足接触、步幅、能耗、停稳和预先固定的相对改善门槛。[验收判据](../artifacts/reports/nb13/policy.json) · [Evaluator](../core/evaluator/brisk_gait.py) · [阶段报告](NB13_REPORT.md)

## NB-14 转身后沿新朝向迈步

大脑保存有符号的目标转角和随后的前进步数。进化者在本机训练根据相位、角度和身体反馈输出十二轴修正的径向基神经网络，将其与两个脚步网络作为同一候选提交。缺少脚步权重时同时训练左右脚。运行时在同一物理环境内执行受保护的转身，测量累计航向，确认安静双支撑，然后在转后坐标系中执行脚步。独立 Evaluator 根据航向轨迹、世界坐标落脚和停止后的遥测作出发布决定。[训练](../evolution/training/pivot.py) · [实测判据](../core/evaluator/turning.py) · [阶段报告](NB14_REPORT.md)

## 行走小脑的坡面残差实验

实验入口加载经过 NB-11 验收的两份脚步权重，校验模型摘要后冻结父网络。一个左右脚镜像共享的小型神经网络根据原始落脚高差、步态相位和身体状态生成额外修正。组合输出经既有运动脊髓及 Guardian 执行。进化者只在独立实验目录搜索残差权重。Evaluator 从复位状态重跑平地和坡地的十步试验，第一种坡通过后才允许其权重成为第二种坡的学习起点。实验保存候选、父版本摘要和每次完整的验收决定。[网络](../core/locomotion/residual_footsteps.py) · [实验入口](../scripts/run_slope_transfer.py) · [阶段报告](../artifacts/reports/slope-transfer-r1/REPORT.md)

第二轮隔离实验允许小脑根据实测落脚高差缩短一步的相位周期。每步仍按实测抬脚、落脚和安静支撑交接。进化者可以继承旧坡的配对扰动记录，据此调整候选的探索方向和幅度。Evaluator 分别测量 2° 目标与平地、1° 的保留情况。研究候选以独立的模型格式绑定平地父权重，实验日志记录每次筛选和资格试验的物理步成本。[三组对照入口](../scripts/run_slope_memory.py) · [实验与复查](../artifacts/reports/slope-memory-r1/REPORT.md)
