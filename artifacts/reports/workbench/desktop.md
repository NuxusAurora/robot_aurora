# NeuroBot 桌面工作台验收

2026-12-05，在本机 Ubuntu 图形桌面通过工作台输入三条自然语言指令，使用项目配置的大脑和进化者。试验使用独立的注册表副本。站立和转身测试从已接受的模型启动，训练预算设为零。

| 输入 | 实测结果 |
| --- | --- |
| 抬手转一转 | 大脑识别出上肢动作缺口。进化者给出开发提案和可观测的验收目标，右侧面板显示了任务日志中的原文。任务进入「能力待开发」，运行画面数和训练轮数均为零。 |
| 请原地站立两秒 | 同一次 MuJoCo 仿真推进 1,000 个物理步。小脑面板记录 100 次站立网络推理，与独立的运行日志一致。收尾画面的步号与任务末步一致。 |
| 向左转半圈，然后前进一步。 | 实测转角 180.10°，摆动脚落地时领先支撑脚 8.06 厘米，末尾双脚连续着地 2 秒。画面在转身期间全屏展开并用 Esc 收起，同一任务继续至第 56,750 个物理步，整段共 5,500 次神经推理。 |

站立时的窗口实拍中，右侧下拉框选中了前一条抬手指令的历史提案。验收记录保存了任务编号、大脑目标、提案原文，以及画面和运行日志的核对结果。[窗口实拍](desktop/workbench.png) · [验收数据](desktop/acceptance.json)

## 运行与复核

在项目根目录使用下列命令。最后一行会调用配置的大脑和进化者，结果写入指定的新目录。

```bash
.venv/bin/python scripts/run_workbench.py
.venv/bin/python -m unittest discover -s tests -p test_workbench.py -v
NB01_TEST_VIEWER=1 .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tests/capture_workbench.py --output /tmp/neurobot-workbench-audit
```

桌面进程通过私有管道读取任务进程发送的最新画面和遥测。图像来自当前环境的 `MjData`。小脑计数取自神经网络成功返回的推理调用。缺陷、候选方案和验收结果来自当前任务的原子检查点，历史记录按任务编号读取。窗口的中断操作交给同一任务进程已有的中断处理器。

使用项目现有的 Python 3.11.16、Tk 9.0.4、MuJoCo 4.1.0 和 NumPy 2.4.6。窗口截图复用了本机的 xwd 1.0.9 和 FFmpeg 6.1.1。[工作台独立测试](desktop-ui-tests.log) · [项目回归](desktop-regression.log)
