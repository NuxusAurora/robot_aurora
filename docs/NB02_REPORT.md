# NB-02 固定执行层与 Guardian 验收报告

2026-12-04，在本机 Unitree G1 MuJoCo 仿真中通过第 3 步验收。独立运行的 25 项安全测试全部通过，带桌面 Viewer 的完整回归共 37 项，全部通过。验收基线为本地 Git 提交 `420db9a`。[逐项测试输出](../artifacts/reports/nb02/tests.log)

## 验收结果

| 操作册要求 | 实测结果 |
| --- | --- |
| 固定状态机、站立和普通停止 | `stand` 恢复关键帧目标，`stop` 捕获当时的关节位置并保持。G1 上已验证停止后重新站立，以及旧指令被拒绝后原动作仍按原期限到期。[状态机测试](../tests/safety/test_spinal_cord.py) · [仿真集成测试](../tests/safety/test_guarded_env.py) |
| 非法动作与越界参数 | 协议拒绝未知动作、原始关节目标、额外参数、非正序号、非整数时限和超出 1 至 15,000 步的时限。命令行预检还覆盖重复步号和急停后的指令。[协议测试](../tests/safety/test_commands.py) · [入口测试](../tests/safety/test_command_line.py) |
| 独立否决与异常检测 | 在模型中替换脊髓输出，分别注入 NaN、越界位置和过快的目标变化。Guardian 均在写入前否决，关节目标、姿态和物理步号保持在故障前的值。另测了传感器非有限数、速度越限、力矩需求超限、已测力矩异常、引擎限制被关闭和外部改写控制输入。[Guardian 单元测试](../tests/safety/test_guardian.py) · [故障注入测试](../tests/safety/test_guarded_env.py) |
| 急停、超时和故障隔离 | 急停请求可抢占旧序号，超时会阻止下一次积分和续期。两种路径均禁用执行器并清零力矩。锁存后重复急停、普通动作和步进均无法重新启动。显式复位在关键帧校验通过后恢复可执行状态。[仿真集成测试](../tests/safety/test_guarded_env.py) |

### 两次命令行实验

| 实验 | 实际行为 | 原始记录 |
| --- | --- | --- |
| 动作切换与主动急停 | 在步号 0、90、150 依次接收站立、停止、站立。在第 197 步收到急停，终止于 0.394 仿真秒，共 9 帧，退出码 0。 | [指令](../artifacts/reports/nb02/commands.json) · [运行记录](../data/episodes/20261204T145950Z-f9ca6b1acf/run.json) · [遥测](../data/episodes/20261204T145950Z-f9ca6b1acf/states.jsonl) |
| 动作超时 | 第 10 步接收有效期为 3 步的站立指令。第 13 步到期，终止于 0.026 仿真秒，共 3 帧。此负向实验按预期返回退出码 1，原因为 `stand timeout at step 13`。 | [指令](../artifacts/reports/nb02/timeout.json) · [运行记录](../data/episodes/20261204T145950Z-32ee871f26/run.json) · [遥测](../data/episodes/20261204T145950Z-32ee871f26/states.jsonl) |

两次实验最后记录的执行器均已禁用，29 轴最大绝对执行器力矩均为 0 N·m，引擎警告计数均为零。已按状态协议回读全部 12 帧，核对了实际指令顺序、步号、仿真时间、实验编号和两份 JSONL 的 SHA-256。

### NB-01 兼容性

同一入口在默认保持模式下复跑了 4,000 步平地站姿和 250 步抬高落地。按同样间隔采样，逐帧去除每次新生成的实验编号后，401 帧站姿及 251 帧落地遥测的全部字段均与 NB-01 存档一致。桌面回归另外启动并正常关闭了三个原生 Viewer 进程。[NB-01 验收依据](NB01_REPORT.md) · [本轮回归输出](../artifacts/reports/nb02/tests.log)

## 复测

在项目根目录执行。每次命令行实验使用新的输出目录。

```bash
.venv/bin/python -m unittest discover -s tests/safety -v
NB01_TEST_VIEWER=1 .venv/bin/python -m unittest discover -s tests -v
uv lock --check --offline
uv pip check --python .venv/bin/python

.venv/bin/python scripts/run_simulation.py --steps 300 --log-every 25 \
  --commands artifacts/reports/nb02/commands.json
.venv/bin/python scripts/run_simulation.py --steps 30 --log-every 10 \
  --commands artifacts/reports/nb02/timeout.json
```

## 文件与阶段边界

- 新增了[固定动作协议](../core/interfaces/spinal_command.py)、[脊髓状态机](../core/spinal_cord/controller.py)、[Guardian](../core/guardian/safety.py) 和[独立安全测试](../tests/safety/)。
- [G1 映射](../simulation/robot.py) 从模型读取每轴角度、力矩及伺服参数。[仿真环境](../simulation/mujoco_env.py) 在执行器写入前检查目标，积分后复查反馈。[命令行入口](../scripts/run_simulation.py) 保存指令、停机原因和最终通过校验的观测。
- 更新了[运行说明](../README.md)、[架构](ARCHITECTURE.md)、[安全边界](SAFETY_POLICY.md) 和[实施记录](IMPLEMENTATION_AUDIT.md)。本阶段沿用 NB-01 的虚拟环境与依赖版本，依赖锁与安装一致性检查均通过。
- 验收范围为固定版本 G1 在本机标准平地场景中的三个动作。关节速度 2 rad/s、目标变化率 1 rad/s 和单次站立的上限 30 仿真秒是本阶段选择的仿真运行参数。超时按物理步计时，急停在物理步边界冻结仿真。实机急停响应和墙钟时延仍需独立验证。
- 当前交付截至第 3 步。按操作册，第 4 步从神经网络小脑的观测与动作接口开始，随后才进入 PPO 训练。
