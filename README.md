# NeuroBot v0.2

本仓库提供 Unitree G1 的本地 MuJoCo 仿真、实验权重和验收记录。首次使用请先按[安装步骤](#运行)准备环境。演示可用原生 Viewer 回放，仓库不含视频或本机模型注册表。[发布范围与复测记录](docs/PUBLICATION_AUDIT.md)

本机 MuJoCo 中的 G1 可以站立、受推恢复、原地踏步后安全停稳，也可以在标准平地交替向前迈步。大脑使用本机 Codex 的 GPT-6.2 Sol 把自然语言翻译成任务；小脑负责选择动作、读取反馈并执行。标准平地已验收 7 厘米和 8 厘米两组步幅。[按步数前进与自我改进验收](docs/NB11_REPORT.md)

标准平地的 16 厘米连续步态已有速度更快、摆胯更小的 NB-13 候选。24 组配对十步仿真中，前进速度从 0.0991 提高到 0.1129 m/s，骨盆水平扭转从 1.54° 减到 0.49°，左右摆幅从 23.8 厘米减到 17.5 厘米。每次走完均双脚停稳 2 秒。以下命令在原生 Viewer 中回放新步态。自然语言入口当前使用已登记的 7 厘米和 8 厘米版本。[新旧步态实测对比](artifacts/reports/nb13/summary.json) · [NB-13 报告](docs/NB13_REPORT.md) · [NB-12 原版本](docs/NB12_REPORT.md)

```bash
.venv/bin/python scripts/evaluate_brisk_gait.py evolution/candidates/nb13-brisk-r1 --viewer
```

## 启动桌面工作台

在本机图形桌面打开工作台。

```bash
.venv/bin/python scripts/run_workbench.py
```

点击左侧「用户指令」，可用桌面中文输入法选词，再点击「发送指令」或按 Ctrl+Enter。鼠标放在左侧「大脑」或右侧「进化者」上，按住 Ctrl 向上滚动可放大该侧文字，向下滚动可缩小。松开 Ctrl 后，滚轮照常翻阅日志。

中间在启动和等待首帧时显示 G1 的默认站姿，执行指令时切换为实时仿真画面。任务结束后保留本次仿真的末帧，直到发送下一条指令。点击右上角的「全屏」可展开画面，点击「收起」或按 Esc 可返回。下方小脑显示实际推理次数、最近调用的技能和姿态反馈，脊椎显示当前动作、物理步和执行器状态。

大脑发现能力缺口后，右侧从任务日志显示上报原因、进化者提案和验收目标。在右侧下拉框选中历史任务，可逐轮查看所选课程、选课依据和独立验收结果。例如，迈步任务会列出未通过的用例数，以及首个失败用例记录的步数或落脚偏差。执行时点击「中断」会向本次任务发送原运行时的中断请求。工作台使用与命令行相同的大脑配置、模型注册表和任务记录。[桌面验收记录](artifacts/reports/workbench/desktop.md) · [历史任务的逐轮日志实拍](artifacts/reports/workbench/diagnostics.md)

在工作台中输入 `jump` 或「原地跳一下」，运行时会从本机任务记录中加载已验收的标准平地原地跳跃小脑，直接执行一次。右侧显示执行结果和训练轮数。[工作台直接调用实测](artifacts/reports/jump-direct-workbench/REPORT.md)

指令指定高度时，工作台按双脚最低足底离地的峰值验收。例如「下一轮训练跳跃高度至少要有0.25米」的一轮仿真已完成，原指令初态实测 5.72 毫米，3 个独立预留初态均未达到 25 厘米。[25 厘米训练报告与工作台记录](artifacts/reports/jump-025m-20261205/REPORT.md)

本机尚无可用能力或本次实测未达标时，进化者提出实验方案，工作台右侧显示「批准」「拒绝」。批准后，进化者在本机 MuJoCo 训练候选，交给独立 Evaluator 验收，并在通过后重试原指令。从批准时起最多运行一小时，期间可点击「中断」。拒绝后该任务进入静默，历史记录仍可查看。[审批与实验记录](artifacts/reports/workbench/approval.md)

标准平地原地跳跃已有通过独立验收的实验权重。原指令重放中，G1 双脚离地 58 毫秒，峰值间隙 5.29 毫米，落地后连续站稳 2 秒。可在项目根目录运行以下命令观看。新的跳跃提案也可在批准时通过 `--jump-parent` 从这份权重续训。[跳跃训练、验收与恢复记录](artifacts/reports/jump-resume-20261205T1128Z/REPORT.md)

```bash
.venv/bin/python artifacts/reports/jump-resume-20261205T1128Z/verify.py --viewer
```

## 给大脑下达行走指令

```bash
.venv/bin/python scripts/run_robot.py "向前走十步，然后停稳" --viewer
.venv/bin/python scripts/run_robot.py "左脚先迈，每步七厘米，向前走三步，然后停稳"
.venv/bin/python scripts/run_robot.py "向左转半圈，然后前进一步。" --viewer
```

一步对应一次实际落脚。十步由左右脚交替五次组成，奇数步在指定数量处停稳。同一步幅的不同步数使用相同的左右脚权重。步幅按摆动脚落地时领先支撑脚的距离计。省略步幅和起步脚时，当前默认 8 厘米、右脚先行。每一步在同一次仿真中接续前一步的身体状态，十步加初始站稳和末尾保持共 123 个仿真秒。

标准平地支持先转身、再沿新朝向迈步。任务中缺少转向权重时，进化者会在本机 MuJoCo 训练小脑，绑定左右脚模型并送交独立验收。通过后，运行时重新执行整句。用 `scripts/model_registry.py turn-status` 可查看当前配套版本。旧版上报为待开发的转向任务可用原编号恢复。[半圈转身、前进一步的验收记录](docs/NB14_REPORT.md)

运行时保存原指令，并先尝试当前地面上已接受的能力。缺少能力或实测结果不达标时，进化者接收缺陷、拟定训练方案并生成隔离候选。Evaluator 独立验收通过后，运行时用新版本重新执行原指令。末尾的固定停止需保持双脚连续着地 2 秒。退出码 0 表示原任务完成，退出码 2 可在打印的 `state.json` 中查看未完成原因。

```bash
# 使用结构化指令和本地课程规划器，直接运行相同任务
.venv/bin/python scripts/run_robot.py --objective configs/walk_objective.json --planner local
# 读取精确步幅的已接受版本
.venv/bin/python scripts/model_registry.py footstep-status --surface standard --stride-cm 8
# 进程意外退出后，使用该任务首次打印的编号恢复
.venv/bin/python scripts/run_robot.py --resume "$MISSION_ID"
# 原任务用完训练轮数后，再给它一轮
.venv/bin/python scripts/run_robot.py --resume "$MISSION_ID" --additional-rounds 1
```

默认每个任务最多训练 3 轮，可用 `--max-rounds` 调整，0 表示只尝试现有能力。加 `--until-complete` 可让进化者在前台连续尝试不同实验，直至原任务通过、操作员中断、认知服务暂停或现有课程耗尽。已暂停的轮数预算也可用 `--resume "$MISSION_ID" --until-complete` 转为持续训练。显式 `--planner local` 使用本地规则规划训练，自然语言翻译仍使用配置的大脑。新动作没有适用课程时，进化者保存能力提案，任务进入 `capability_pending`。行走时 `SIGUSR1` 请求在当前脚落稳后停止；`SIGUSR2`、前台 `Ctrl+C` 或关闭 Viewer 会急停。操作员中断的任务保持中断状态。[架构与安全边界](docs/ARCHITECTURE.md)

## 自然语言运行与版本管理

```bash
# 使用 configs/brain.json 中已登录的本机 Codex，规划一次任务后执行
.venv/bin/python scripts/run_robot.py "请原地站立两秒" --viewer
# 不调用 Sol，直接执行受限 JSON 目标
.venv/bin/python scripts/run_task.py configs/stand_goal.json
# 查看版本历史、项目侧 Sol 调用计数，或恢复上一接受版本
.venv/bin/python scripts/model_registry.py status
.venv/bin/python scripts/model_registry.py usage
.venv/bin/python scripts/model_registry.py rollback
```

首次在新机器上使用时，需在 `configs/brain.json` 设置已登录的 Codex 可执行文件路径和可用模型。大脑与进化者调用 Sol 的次数每日不限（`"daily_call_limit": null`）。项目按 UTC 日记录每次调用尝试和服务返回的 token 用量，可用 `scripts/model_registry.py usage` 查询。本地 PPO、仿真和小脑推理使用本机计算资源。自然语言解释服务不可用时，入口执行安全停止，任务记为 `brain_unavailable`。恢复服务后可用任务编号重新解释原指令。

新注册表没有正式模型时，先独立验收一个已有候选。下列命令执行两组各 125 对完整物理试验，耗时取决于 CPU。只有通过才激活，旧文件始终保留。

```bash
.venv/bin/python scripts/evaluate_candidate.py \
  evolution/candidates/nb03-20261204T152921Z-c6eb03ec --workers 8 --activate
```

## 原地踏步后停稳

本机已登记并验收一对踏步、停步小脑。可通过正式入口运行以下任务。默认使用标准平地，低摩擦平地可用 `--surface low-friction` 选择。

```bash
.venv/bin/python scripts/run_robot.py "原地踏步 8 秒，然后停稳" --viewer
.venv/bin/python scripts/run_task.py configs/step_goal.json --surface low-friction
.venv/bin/python scripts/model_registry.py motion-status
```

8 秒指踏步时长。运行时随后用 2 个仿真秒转入固定停止，再观察双脚连续着地 2 秒。终端打印本次踏步进程的 PID。在该进程运行时，向它发送 `SIGUSR1` 可提前普通停步，`SIGUSR2` 或前台 `Ctrl+C` 可在物理步边界急停。每次任务记录权重校验值、接令与落稳步号、动作切换和最终控制状态。[阶段报告与运行记录](docs/NB09_REPORT.md)

在新的本机注册表中，使用下列命令重新登记并验收。Evaluator 从实际快照运行 36 次连续踏步和 72 次停步试验。通过后，正式运行时可从此注册表加载配套模型执行 `step_in_place`。

```bash
.venv/bin/python scripts/evaluate_motion_pair.py \
  evolution/candidates/low-friction-9rlw94My/rate/update-24000/actor.pt \
  evolution/candidates/step-stop-P7UDyoOc/actor.pt --workers 6 --activate
```

`scripts/model_registry.py motion-rollback` 在踏步任务结束后恢复上一运动版本。回滚首个版本会关闭踏步能力，站立模型继续可用。恢复首版时，使用 `motion-activate --evaluation <通过的评估编号>`。两个操作都保留模型快照。

## 标准平地向前迈一步

G1 已在独立仿真中学会右脚向前迈约 8 厘米并停稳。36 个预留初态全部通过，左脚持续支撑，落脚后固定停止保持双脚着地 2 秒。可在原生 Viewer 中观看这一候选技能。[阶段报告与复测命令](docs/NB10_REPORT.md) · [仿真记录](artifacts/reports/nb10/demo-r4/run.json)

```bash
.venv/bin/python scripts/evaluate_single_step.py evolution/candidates/nb10-forward-step-r4/actor.pt --viewer
```

## 训练和进化闭环

在独立的坡面行走实验中，平地小脑通过训练残差学会了在 1° 上坡走十步并停稳，同一组权重在预留的 1.5° 坡面也通过了两次。2° 的两组候选均因支撑脚漂移未获验收。实验入口支持从头进行配对训练，或对已冻结的候选单独复测。[实验报告、权重和运行命令](artifacts/reports/slope-transfer-r1/REPORT.md)

第二轮让进化者根据落脚高差搜索步时。三个种子从平地学习 2° 上坡分别需要 10、18、26 次训练，继承已验收的 1° 权重后三次都只需 10 次，训练到独立验收通过的合计物理步数减少 16.5%。再用四对旧扰动记录指导关节搜索，三个种子都选中与只继承权重相同的模型。九次训练的冻结模型在平地、1° 和预留的 1.75° 坡面均完成十步并停稳。[三组实验报告、步时对照与复查命令](artifacts/reports/slope-memory-r1/REPORT.md)

```bash
# Sol 分析真实失败证据，输出 defect.json 路径
.venv/bin/python scripts/diagnose_experiment.py \
  artifacts/reports/nb03/trials-20261204T151711Z-2adfe875
# 将上一条输出的路径填入：独立 Sol Evolver 规划 -> PPO -> Evaluator -> 合格后切换
.venv/bin/python scripts/run_evolution.py --defect /path/to/defect.json \
  --timesteps 32760 --envs 4 --workers 8 --activate
```

也可使用 `--failed-trials <目录> --planner local` 完全离线执行确定性证据提取和课程规划。它不冒充大模型分析。每次都产生新候选和评估目录；失败模型留存但不能激活。`--model-id <登记编号>` 可重新评估已有快照。评估拒绝时 CLI 退出码为 2，执行异常为非零，不能把退出码 2 当作训练成功晋级。

[模块契约](docs/MODULE_CONTRACTS.md) · [Brain 配置与用量](docs/BRAIN_PROTOCOL.md) · [进化协议和验收范围](docs/EVOLUTION_PROTOCOL.md)


NeuroBot 在 Ubuntu 本地运行 Unitree G1 的 MuJoCo 仿真。NB-01 建立了桌面 Viewer 和关节、IMU、足底载荷遥测。第 3 步 NB-02 增加了固定动作 `stand`、`stop`、`emergency_stop`，每个物理步由 Guardian 检查后执行。[NB-01 测试报告](docs/NB01_REPORT.md) · [NB-02 验收报告](docs/NB02_REPORT.md)

第 4 步 NB-03 提供了经过 PPO 训练的站立小脑。站立时，PyTorch 网络每 20 ms 为左右踝各输出俯仰和侧倾修正。第三轮候选在 100 个预留仿真初态全部站满 30 秒，保护停机 0 次。25 次受推试验全部恢复，零修正对照恢复 20 次。三轮候选均保存在独立目录。[NB-03 实验报告](docs/NB03_REPORT.md)

## 运行

在项目根目录使用 Python 3.11 和 uv。G1 模型和许可证随工程提供。首次安装使用 PyPI 和 PyTorch 官方 CPU 轮子源，之后可以离线运行。

```bash
uv sync --frozen --no-build --python 3.11
.venv/bin/python scripts/run_simulation.py --viewer --steps 4000 --log-every 10
.venv/bin/python scripts/run_simulation.py --lift-m 0.10 --steps 250 --log-every 1
```

第一条仿真命令在本地桌面运行 8 个仿真秒后关闭窗口。第二条在无窗口模式下将初始骨盆抬高 10 cm，以 2 ms 间隔采集落地过程。每次运行都打印独立的 `data/episodes/<episode_id>/` 路径。其中 `states.jsonl` 每行一帧，`run.json` 给出关节顺序、版本、参数、警告计数、结束状态和日志校验值。

## 固定动作

默认复位到 `stop`，保持模型的初始站姿目标。以下命令依次执行站立、保持当前关节姿态、恢复站姿和急停。实验在第 197 步正常结束。

```bash
.venv/bin/python scripts/run_simulation.py --steps 300 --log-every 25 \
  --commands artifacts/reports/nb02/commands.json
```

动作文件是 JSON 数组。每项的 `step` 表示已完成的物理步数，`command` 包含动作名、参数和序号。也可在 Python 中调用 `env.submit({"action": "stand", "parameters": {"timeout_steps": 100}, "sequence_id": 1})`，再用 `env.step()` 推进。普通停止会保持接令时的关节位置，急停会关闭执行器并锁住仿真。每次接令的步号、截止步和终止原因写入 `run.json`。[示例指令](artifacts/reports/nb02/commands.json) · [动作协议及限值](docs/SAFETY_POLICY.md)

## 神经网络小脑

以下命令在 Viewer 中运行第三轮接触训练候选，并在预留种子上复测 100 对静态站立和 25 对扰动试验。每对试验使用相同的初态和观测噪声。

```bash
actor=evolution/candidates/nb03-20261204T152921Z-c6eb03ec/actor.pt
.venv/bin/python scripts/run_simulation.py --actor "$actor" --viewer --steps 1500
.venv/bin/python scripts/evaluate_cerebellum.py "$actor" --workers 8 --seed-base 90000
```

`--actor` 单独使用时，入口为本次实验建立一条有截止步的站立指令。与 `--commands` 合用时，只有站姿区间运行神经修正。实验记录包含候选校验值、实际推理次数和最大请求偏移。

以下命令从归档的第二轮检查点继续训练。每次运行均生成独立候选目录，包含 `actor.pt`、完整 PPO 检查点 `ppo.zip`、训练曲线数据和训练清单。

```bash
.venv/bin/python scripts/train_cerebellum.py --curriculum contact --envs 6 --timesteps 128520 --seed 1987 \
  --initialize-from evolution/candidates/nb03-20261204T152055Z-4ff28dbe/ppo.zip
```

## 复测

```bash
.venv/bin/python -m unittest discover -s tests -v
NB01_TEST_VIEWER=1 .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tests/capture_viewer.py
```

第一条适合无桌面环境。第二条还会连续打开和关闭三个短时 Viewer。第三条使用本机 X11 的 `xdotool`、`xprop`、`xwininfo`、`xwd` 和 `ffmpeg`，将实际窗口截图、窗口属性和进程退出码写入该次实验目录。

## 项目约定

- [操作册](CODEX_MANUAL.md) 和 [项目规则](AGENTS.md)
- [架构与状态协议](docs/ARCHITECTURE.md)
- [安全边界](docs/SAFETY_POLICY.md)
- [阶段实施记录](docs/IMPLEMENTATION_AUDIT.md)

PPO 候选退化时，可以生成幅度较小的神经权重重组候选再独立评估。以下操作需要已有正式父版本，仍不会覆盖任何旧权重：

```bash
.venv/bin/python scripts/recombine_candidate.py /path/to/challenger_directory \
  --fraction 0.2 --workers 8 --activate
```

[本轮站立版闭环报告](docs/NB07_REPORT.md) · [尚未完成的目标](docs/REMAINING_WORK.md) · [踏步接口提案与实施状态](docs/LOCOMOTION_PROPOSAL.md)

## 踏步训练与验收记录

NB-08 的神经小脑已在 MuJoCo 低摩擦平地（摩擦系数 0.40）通过 30 秒原地交替踏步验收。固定初态 16/16 通过，冻结后另选的 16 个初态也全部通过，Guardian 停机 0 次。同一权重在标准平地（0.60）的固定验收通过 20/20。直接切换固定站姿的早期诊断在两种地面各触发 12 次保护。行走和复杂地形运动待验收。[本轮实验与复测命令](artifacts/reports/nb08/low-friction-9rlw94My/REPORT.md) · [NB-08 阶段报告](docs/NB08_REPORT.md)

停步小脑已通过两种平地共 72 次独立验收。它在接到普通停步请求后的 1.60 秒内逐步收回踏步动作，经过 0.40 秒固定站姿，在双脚着地且速度达标后进入固定停止。72 次均保持双脚着地 2 秒，Guardian 停机 0 次。这组隔离验收之后，NB-09 将同一对权重接入了正式仿真入口。[停步实验报告和复测命令](artifacts/reports/nb08/step-stop-P7UDyoOc/REPORT.md)
