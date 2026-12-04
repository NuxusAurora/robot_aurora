# NeuroBot v0.2

NeuroBot 在 Ubuntu 本地运行 Unitree G1 的 MuJoCo 仿真。NB-01 建立了桌面 Viewer 和关节、IMU、足底载荷遥测。第 3 步 NB-02 增加了固定动作 `stand`、`stop`、`emergency_stop`，每个物理步由 Guardian 检查后执行。[NB-01 测试报告](docs/NB01_REPORT.md) · [NB-02 验收报告](docs/NB02_REPORT.md)

## 运行

在项目根目录使用 Python 3.11 和 uv。模型和许可证随工程提供。首次安装需要访问 PyPI，之后可以离线运行。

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
