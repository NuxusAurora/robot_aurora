# NeuroBot v0.2

NB-01 在 Ubuntu 本地运行 Unitree G1 的 MuJoCo 仿真。当前入口可以打开桌面 Viewer、按物理步采集关节和传感器数据，并记录左右脚承受的地面法向力。验收使用上游模型自带的固定关节目标。[NB-01 测试报告](docs/NB01_REPORT.md)

## 运行

在项目根目录使用 Python 3.11 和 uv。模型和许可证随工程提供。首次安装需要访问 PyPI，之后可以离线运行。

```bash
uv sync --frozen --no-build --python 3.11
.venv/bin/python scripts/run_simulation.py --viewer --steps 4000 --log-every 10
.venv/bin/python scripts/run_simulation.py --lift-m 0.10 --steps 250 --log-every 1
```

第一条仿真命令在本地桌面运行 8 个仿真秒后关闭窗口。第二条在无窗口模式下将初始骨盆抬高 10 cm，以 2 ms 间隔采集落地过程。每次运行都打印独立的 `data/episodes/<episode_id>/` 路径。其中 `states.jsonl` 每行一帧，`run.json` 给出关节顺序、版本、参数、警告计数、结束状态和日志校验值。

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
