当前部署说明：用户已批准使用本机 Codex 的 GPT-6.2 Sol 承担 Brain 与 Evolver 推理。以下 Astra 选型保留为原始设计记录；职责和权限边界不变。

版本：0.2
项目状态：分阶段实施；当前验收范围见 docs/IMPLEMENTATION_AUDIT.md
开发环境：Ubuntu 原生系统
仿真引擎：MuJoCo
机器人：Unitree G1 双足人形机器人
大脑：Codex CLI / GPT-6.2 Sol（用户指定，2026-12-04）
小脑：纯神经网络
脊髓：固定程序
进化者：大模型 + 自动化进化算法
NeuroBot 是一个仿生分层智能机器人系统。

项目希望研究一种能够自主完成任务、适应环境、学习新技能，并通过独立进化机制不断改善自身能力的机器人架构。

系统不采用单一大模型控制所有行为，而是将认知、进化、运动控制、固定执行和安全监督分离。

核心研究问题：
1. 大模型能否承担机器人的高级认知和规划？
2. 小型神经网络能否独立承担平衡、预测和运动协调？
3. 固定程序能否承担稳定、可验证的动作执行？
4. 独立进化者能否根据失败经验改善小脑和动作技能？
5. 新能力能否在不破坏旧能力的情况下持续积累？
最终目标不是制作机器人动画，而是建立一套可以重复实验、量化评估、持续进化的智能机器人系统。
项目	方案
操作系统	Ubuntu 原生
仿真平台	MuJoCo
机器人	Unitree G1
大脑	Astra API
小脑	PyTorch 神经网络
初期训练	PPO
脊髓	固定程序
进化者	Astra + PPO + 遗传搜索
感知	传感器融合与状态估计
安全	Guardian 确定性程序
评估	独立 Evaluator
数据库	SQLite
版本管理	Git + 模型注册表
开发语言	Python + C++
注意：以上是项目技术选型，不代表所有模块已经实现或通过测试。
技术：Astra API。

职责：
- 理解人类指令。
- 制定任务计划。
- 选择已有技能。
- 观察机器人状态。
- 发现能力缺陷。
- 生成结构化错误报告。
- 向 Evolver 提交改进需求。
大脑不直接控制电机。

大脑没有直接修改小脑权重、脊髓代码或安全规则的权限。
技术：Astra 推理 + 自动化训练和进化算法。

职责：
- 接收大脑提交的问题。
- 分析失败原因。
- 提出进化假设。
- 设计训练任务。
- 生成候选小脑模型。
- 创建候选脊髓技能。
- 组织候选版本竞争。
- 提交候选版本进行评估。
进化者不直接控制机器人。

进化者不能自行批准自己的进化成果。
技术：纯神经网络，初期采用 Actor-Critic + PPO。

职责：
- 身体姿态预测。
- 重心调整。
- 动态平衡。
- 步态协调。
- 运动误差修正。
- 运动技能学习。
输入：
- IMU 数据。
- 关节位置。
- 关节速度。
- 足底接触状态。
- 身体姿态。
- 目标运动参数。
- 历史动作状态。
输出：
- 有界姿态修正量。
- 关节目标偏移。
- 落脚位置偏移。
- 动作协调参数。
小脑不负责理解语言、规划长期任务或直接操作操作系统。

小脑运行时的运动协调策略必须由神经网络提供，不能在正式实验中偷偷使用传统 PID 代替小脑的学习能力。
技术：固定程序。

职责：
- 固定动作状态机。
- 步态动作序列。
- 关节控制。
- 电机驱动接口。
- 动作切换。
- 超时保护。
初始动作库：
- stand()
- stop()
- walk_forward()
- walk_backward()
- turn_left()
- turn_right()
- step_in_place()
- emergency_stop()
脊髓分成两个部分：

A. 核心控制程序

永久保护，不允许大模型或进化者直接修改。

B. 技能程序库

允许进化者提交候选新动作，但必须经过代码审查、沙箱测试和独立评估。
技术：确定性程序。

职责：
- 关节位置限制。
- 关节速度限制。
- 扭矩限制。
- 动作范围检查。
- NaN 和异常数值检测。
- 超时检测。
- 紧急停止。
- 故障隔离。
Guardian 具有最高安全否决权。

不能依赖大模型或小模型保证安全。
职责：
- IMU 数据处理。
- 关节状态采集。
- 足底接触检测。
- 身体姿态估计。
- 环境信息采集。
- 统一 RobotState。
记录：
- 历史任务。
- 成功技能。
- 失败经验。
- 实验数据。
- 模型版本。
- 技能版本。
- 训练参数。
- 适用环境。
- 进化历史。
必须区分未经验证的经验与正式验证的技能。
职责：
- 候选模型测试。
- 旧版本回归测试。
- 新地形泛化测试。
- 安全性评估。
- 能耗评估。
- 成功率评估。
- 晋级和淘汰。
Evaluator 与 Evolver 分离。

Evolver 不得修改正式验收标准。
技术：MuJoCo。

机器人：Unitree G1。

负责：
- 物理动力学。
- 重力。
- 关节。
- 执行器。
- 碰撞。
- 摩擦。
- 传感器模拟。
- 地形。
以下权限不可随意改变。
模块	读取状态	下发目标	修改小脑	修改脊髓
Brain	是	是	否	否
Evolver	是	否	生成候选	生成候选技能
Cerebellum	是	输出修正	仅训练流程	否
Spinal Cord	是	执行动作	否	不允许自修改
Guardian	是	否决或停止	否	否
Evaluator	是	否	审核	审核
任何候选版本必须先进入隔离目录。

禁止直接覆盖当前生产版本。

核心安全代码永远不能自动修改。
- Ubuntu 24.04 LTS。
- Python 3.11。
- PyTorch。
- MuJoCo。
- Gymnasium。
- Stable-Baselines3。
- NumPy。
- SciPy。
- Pydantic。
- SQLite。
- Git。
- VS Code / Codex。
具体依赖版本应先检查官方兼容性，再锁定到 requirements 或 lockfile，不得随意安装不兼容版本。
开发设备：
- RTX 5060。
- 32GB RAM。
- Lenovo ThinkBook 16 G7 IAH。
第一阶段先使用本地设备，不要求额外购买硬件。
建议为 NeuroBot 预留约 200GB。

参考：
项目	预留
Ubuntu 系统	50GB
工程及依赖	50GB
模型与训练数据	50GB
实验日志及缓存	50GB
Codex 开始安装前必须检查：
- Ubuntu 版本。
- CPU 架构。
- GPU 型号。
- NVIDIA 驱动。
- CUDA 可用情况。
- 内存。
- 磁盘空间。
禁止在没有检查现有环境的情况下直接覆盖驱动或 CUDA。

禁止擅自重新分区或格式化磁盘。
项目根目录：

NeuroBot/

建议目录：

apps/
- runtime/
- brain_service/
- evolution_service/
- dashboard/
core/
- perception/
- cerebellum/
- spinal_cord/
- guardian/
- memory/
- evaluator/
- interfaces/
simulation/
- mujoco_env.py
- robot.py
- sensors.py
- terrains/
evolution/
- diagnosis/
- experiments/
- training/
- candidates/
- promotion/
assets/
- robots/
- unitree_g1/
configs/
- robot.yaml
- simulation.yaml
- control.yaml
- brain.yaml
- evolution.yaml
data/
- episodes/
- telemetry/
- memory/
artifacts/
- cerebellum/
- spinal_skills/
- reports/
tests/
- unit/
- integration/
- safety/
- regression/
scripts/
- run_simulation.py
- train_cerebellum.py
- run_evolution.py
- evaluate_candidate.py
docs/
- ARCHITECTURE.md
- MODULE_CONTRACTS.md
- EVOLUTION_PROTOCOL.md
- SAFETY_POLICY.md
- IMPLEMENTATION_AUDIT.md
项目根目录：
- pyproject.toml
- README.md
- .env.example
- .gitignore
Codex 必须按照这个逻辑组织项目。允许提出必要的工程改进，但必须先说明理由，并更新架构文档。
所有模块通过统一的数据协议通信。

禁止各模块自行创建互不兼容的状态格式。
统一机器人状态：
- timestamp
- orientation
- angular_velocity
- linear_velocity
- joint_position
- joint_velocity
- foot_contact
- base_height
- terrain_normal
- episode_id
大脑下发：
- goal
- skill
- target_velocity
- max_duration
- intervention_level
小脑输出：
- joint_offset
- posture_correction
- foot_placement_offset
- confidence
脊髓执行：
- action
- parameters
- sequence_id
大脑向进化者提交：
- target
- problem
- evidence
- priority
- expected_improvement
- regression_requirements
所有接口使用 Pydantic 进行校验。

禁止将未验证的任意 JSON 直接转换为机器人动作。
第一版参考频率：
模块	初始目标
MuJoCo 物理步进	500Hz
Spinal Cord	500Hz
Cerebellum	50Hz
Brain	事件触发
Evolver	后台运行
Evaluator	测试任务触发
这些是初始设计参数，不是已经验证的性能指标。

实际频率根据仿真性能测试调整。

实时控制不依赖 Astra API。

Astra 网络断开时，机器人必须能够保持本地安全运行，或进入安全停止状态。
目标：
- 机器人保持直立。
- 初始姿态随机变化。
- 传感器存在少量噪声。
参考验收：
- 连续站立 30 秒。
- 100 个随机初始状态中至少 95 个成功。
- 无 NaN。
- 无危险动作。
目标：
- 前后扰动。
- 左右扰动。
- 随机扰动。
- 记录恢复时间。
目标：
- 验证固定动作程序与小脑神经网络协调。
- 验证左右腿交替。
- 验证重心转移。
目标：
- 前进。
- 停止。
- 转向。
- 目标距离控制。
目标：
- 5°、10°、15°坡度。
- 不同摩擦系数。
- 台阶。
- 不规则地面。
- 未见过的地形。
目标：
1. Brain 发现缺陷。
2. Brain 提交异常报告。
3. Evolver 分析问题。
4. Evolver 生成候选模型。
5. Evaluator 进行测试。
6. Guardian 检查安全约束。
7. 通过后晋级。
8. 失败则淘汰并保留旧版本。
重要要求：

Codex 不得一次性生成整个项目并声称完成。

必须按照阶段执行，每阶段完成测试、更新文档和提交审计结果后才能继续。
目标：确认 Ubuntu 开发环境。

Codex 任务：
1. 检查 Ubuntu 版本。
2. 检查 CPU 架构。
3. 检查 NVIDIA GPU 和驱动。
4. 检查 CUDA 环境。
5. 检查 Python。
6. 检查内存。
7. 检查磁盘空间。
8. 检查 Git。
9. 检查 MuJoCo 安装条件。
禁止：
- 擅自重装 NVIDIA 驱动。
- 擅自修改系统 CUDA。
- 格式化磁盘。
- 删除现有环境。
- 将 API Key 写入源码。
交付：
docs/ENVIRONMENT_AUDIT.md

验收：
给出实际检测结果和安装建议，等待环境确认。
目标：加载 Unitree G1。

任务：
1. 建立项目目录。
2. 创建 Python 虚拟环境。
3. 安装 MuJoCo。
4. 获取官方 MuJoCo Menagerie。
5. 检查 G1 模型和许可。
6. 加载 MJCF。
7. 启动 Viewer。
8. 验证物理步进。
9. 读取关节信息。
10. 读取传感器状态。
11. 保存实验日志。
建议模型来源：

https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1

交付：
- simulation/mujoco_env.py
- simulation/robot.py
- simulation/sensors.py
- scripts/run_simulation.py
- docs/NB01_REPORT.md
验收：
- G1 正确显示。
- 物理仿真正常。
- 能读取关节和身体姿态。
- 能记录数据。
- 不出现物理模型加载错误。
此阶段禁止训练小脑。
目标：建立固定执行层。

任务：
1. 实现固定动作状态机。
2. 实现 stand。
3. 实现 stop。
4. 实现 emergency_stop。
5. 实现关节限制。
6. 实现动作参数检查。
7. 实现异常数值检测。
8. 实现超时处理。
9. 实现自动化安全测试。
交付：
- core/spinal_cord/
- core/guardian/
- tests/safety/
验收：
- 非法动作被拒绝。
- 越界参数被拒绝。
- 异常数值被拦截。
- Guardian 能独立阻止危险指令。
- 安全测试全部通过。
禁止进化者修改核心安全代码。
目标：训练纯神经网络小脑。

任务：
1. 定义 Observation。
2. 定义 Action。
3. 建立 Gymnasium 环境。
4. 使用 PPO 建立 Actor-Critic。
5. 建立训练流程。
6. 建立模型保存和加载。
7. 建立独立推理接口。
8. 训练静态站立。
9. 测试动态平衡。
交付：
- core/cerebellum/
- evolution/training/
- scripts/train_cerebellum.py
- tests/test_cerebellum.py
验收：
- 模型可以独立推理。
- 输出满足动作边界。
- 站立实验有量化记录。
- 小脑不依赖 Astra。
- 不能用固定 PID 假冒神经网络学习成果。
目标：接入 Astra。

任务：
1. 创建独立 Brain Service。
2. 配置 API 环境变量。
3. 建立任务输入接口。
4. 建立 RobotState 摘要。
5. 建立异常报告。
6. 建立结构化输出。
7. 建立超时和断网处理。
8. 建立任务规划。
交付：
- apps/brain_service/
- core/interfaces/
- docs/BRAIN_PROTOCOL.md
验收：
- 能读取实验报告。
- 能理解机器人当前目标。
- 能提交结构化能力缺陷报告。
- 断网不影响 Runtime。
API 模型必须通过配置管理，不得未经验证硬编码模型名称。
目标：建立自主进化系统。

任务：
1. 建立 Evolution Planner。
2. 建立失败数据读取。
3. 建立训练任务生成。
4. 建立候选模型隔离目录。
5. 接入 PPO 训练。
6. 建立遗传搜索实验接口。
7. 建立模型版本注册表。
8. 建立候选版本晋级请求。
交付：
- apps/evolution_service/
- evolution/diagnosis/
- evolution/experiments/
- evolution/candidates/
- evolution/promotion/
验收：
- Evolver 可以接收 Brain 报告。
- 能产生训练方案。
- 能生成独立候选模型。
- 不覆盖当前模型。
- 不修改 Guardian。
目标：建立独立评估与记忆机制。

任务：
1. 建立实验数据库。
2. 建立历史模型记录。
3. 建立固定测试集。
4. 建立隐藏测试集。
5. 建立回归测试。
6. 建立性能比较。
7. 建立候选淘汰。
8. 建立晋级审批。
9. 建立回滚。
验收：
- 新模型无法跳过评估。
- 安全违规直接淘汰。
- 旧能力退化可以被发现。
- 所有版本可以追溯。
- 失败模型可以回滚。
目标：完成一次完整的自主进化闭环。

测试流程：
1. 机器人执行任务。
2. 小脑出现能力不足。
3. Brain 生成异常报告。
4. Evolver 生成训练方案。
5. 训练出候选模型。
6. Evaluator 进行对照测试。
7. Guardian 检查安全。
8. 通过后切换版本。
9. Memory 记录进化历史。
10. 再次执行原任务和新任务。
验收：
- 完整流程可重复。
- 旧模型可恢复。
- 新模型没有明显损害旧能力。
- 进化效果有量化证据。
以下规则必须写入项目根目录 AGENTS.md。
1. 每次开发前先阅读 README、ARCHITECTURE、SAFETY_POLICY 和 IMPLEMENTATION_AUDIT。
2. 不得擅自改变已批准的三层控制架构及进化者职责。
3. 不得将传统控制算法冒充小脑神经网络。
4. 不得让大脑直接操作电机。
5. 不得让大脑直接修改小脑权重。
6. 不得让进化者绕过 Evaluator。
7. 不得修改 Guardian 的安全边界。
8. 不得直接覆盖正式模型。
9. 不得将未测试的代码标记为完成。
10. 每个模块必须具有独立测试。
11. 每个阶段必须产生可审计报告。
12. 遇到架构冲突，先说明问题并提出方案，不得自行大幅重构。
13. 未经用户批准，不得进行不可逆操作。
14. 所有新依赖必须说明用途和版本。
15. 不得在代码、日志和 Git 中泄露 API Key。
每个阶段结束时必须输出：
- 已完成内容。
- 修改的文件。
- 测试命令。
- 测试结果。
- 未完成内容。
- 已知问题。
- 下一阶段建议。
NB-01 完成的标准：
1. Ubuntu 环境经过检查。
2. MuJoCo 安装成功。
3. G1 模型正确加载。
4. Viewer 正常显示。
5. 物理仿真可以运行。
6. 关节状态可以读取。
7. 身体姿态可以读取。
8. 足底接触状态可以读取或通过合法传感器方案获得。
9. 实验数据可以保存。
10. 文档和测试报告齐全。
在 NB-01 验收之前，不允许进入 PPO 训练阶段。
NeuroBot 最终应该具备：
- 自主理解目标。
- 自主规划行动。
- 自主运动控制。
- 自主发现能力缺陷。
- 自主设计学习任务。
- 自主生成候选能力。
- 独立验证能力。
- 保留历史技能。
- 持续扩展能力边界。
核心架构原则：

Brain 负责思考。

Evolver 负责进化。

Cerebellum 负责适应性控制。

Spinal Cord 负责固定执行。

Guardian 负责安全。

Evaluator 负责选择。

Memory 负责积累。

最终目标：

建立一个不依赖大脑直接修改身体控制程序，却能够通过独立进化机制持续获得新能力的人工智能机器人。
