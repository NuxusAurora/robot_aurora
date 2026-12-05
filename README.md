# NeuroBot v0.2

目前可运行的范围是 **G1 平地站立与受推恢复、Codex/Sol 任务规划、PPO 候选训练、独立评估与版本回滚**。行走、转向、坡地和台阶尚未实现，不能将本工程标为完整人形机器人项目。用户已指定认知后端使用本机 Codex 的 GPT-6.2 Sol。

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

首次在新机器上使用时，需在 `configs/brain.json` 设置已登录的 Codex 可执行文件路径和可用模型。该文件不含密钥。每个 UTC 日 Brain/Evolver 合计最多 12 次调用；本地 PPO、仿真、推理和评估不消耗 Sol 额度。当前开发对话不受这个项目内上限控制。网络不可用、输出非法或预算用完时，Brain 返回安全停止目标。

新注册表没有正式模型时，先独立验收一个已有候选。下列命令执行两组各 125 对完整物理试验，耗时取决于 CPU。只有通过才激活，旧文件始终保留。

```bash
.venv/bin/python scripts/evaluate_candidate.py \
  evolution/candidates/nb03-20261204T152921Z-c6eb03ec --workers 8 --activate
```

## 训练和进化闭环

```bash
# Sol 分析真实失败证据，输出 defect.json 路径
.venv/bin/python scripts/diagnose_experiment.py \
  artifacts/reports/nb03/trials-20261204T151711Z-2adfe875
# 将上一条输出的路径填入：独立 Sol Evolver 规划 -> PPO -> Evaluator -> 合格后切换
.venv/bin/python scripts/run_evolution.py --defect /path/to/defect.json \
  --timesteps 32760 --envs 4 --workers 8 --activate
```

也可使用 `--failed-trials <目录> --planner local` 完全离线执行确定性证据提取和课程规划。它不冒充大模型分析。每次都产生新候选和评估目录；失败模型留存但不能激活。`--model-id <登记编号>` 可重新评估已有快照。评估拒绝时 CLI 退出码为 2，执行异常为非零，不能把退出码 2 当作训练成功晋级。

[模块契约](docs/MODULE_CONTRACTS.md) · [Brain 配置与限额](docs/BRAIN_PROTOCOL.md) · [进化协议和验收范围](docs/EVOLUTION_PROTOCOL.md)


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

[本轮站立版闭环报告](docs/NB07_REPORT.md) · [尚未完成的目标](docs/REMAINING_WORK.md) · [踏步接口设计提案（未实施）](docs/LOCOMOTION_PROPOSAL.md)

## 未晋级的运动研究

NB-08 正在研究连续交替踏步。运动网络、仿真地形、独立验收和训练检查点已有实现，但目前没有合格的行走模型；正式运行入口仍只开放已验收能力。实验进度与失败证据见 [NB-08 报告](docs/NB08_REPORT.md)。训练使用独立候选目录，不能用训练奖励或存活时长代替踏步验收。
