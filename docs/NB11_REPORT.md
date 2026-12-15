# NB-11 按自然语言任务自我改进

本机 Unitree G1 在 MuJoCo 中完成了“向前走十步，然后停稳”。实际调用的 GPT-6.2 Sol 将原文翻译为十次落脚；当时没有已接受的前进脚步，独立的一次 Sol Evolver 调用选择了支撑转移课程。训练产生左右脚各一个神经网络，Evaluator 在 12 个固定与预留条件下全部通过。运行时激活了这个配套版本并重新执行原指令。十次落脚左右交替，骨盆前移 0.766 米，固定停止后双脚连续着地 2 秒。[真实入口日志](../artifacts/reports/nb11/live-brain.log) · [独立资格决定与原始逐步试验](../artifacts/reports/nb11/standard-acceptance/) · [任务执行证据](../artifacts/reports/nb11/evidence/live-brain/attempt-2.json)

## 已验证的分支

| 任务 | 实际尝试 | 结果 |
| --- | --- | --- |
| 标准平地，默认步幅，十步 | 缺少能力；训练、独立验收并重跑 | 10 次落脚领先支撑脚 7.99–8.06 厘米，末尾静稳。 |
| 标准平地，左脚先走五步 | 直接加载上行同一对权重，训练 0 轮 | 左、右、左、右、左，骨盆前移 0.362 米，末尾静稳。[记录](../artifacts/reports/nb11/evidence/odd-steps/attempt-1.json) |
| 标准平地，左脚先走三步，每步 7 厘米 | 8 厘米版本走完并停稳，三次落点为 8.07、7.99、8.01 厘米，原任务失败。进化者据此选择落点课程 | 新候选独立验收 12/12，再执行同一指令，落点为 7.08、6.99、7.05 厘米，固定停止 2 秒。原 8 厘米版本继续可用。[失败证据](../artifacts/reports/nb11/evidence/seven-cm/attempt-1.json) · [重试证据](../artifacts/reports/nb11/evidence/seven-cm/attempt-2.json) |
| 1–3 毫米起伏地面，十步 | 支撑转移、反馈修正、落点课程三轮，分别通过 9/12、6/12、9/12。第三轮从同一任务编号恢复 | 多次触地或落点偏差导致拒绝，训练预算用尽，地形版本未发布。[缺陷与三份独立决定](../artifacts/reports/nb11/evidence/uneven-resumed/state.json) |
| 走到桌边再拿起杯子 | 保存缺少识别、接近和抓取原语的缺陷，进化者生成待开发提案 | 任务进入 `capability_pending`。[能力提案](../artifacts/reports/nb11/evidence/unmodeled/state.json) |

第一项使用真实 Sol 大脑和独立 Sol 进化者。五步、7 厘米和起伏地面任务使用显式结构化原目标；需要选择课程的试验显式指定本地规划器。本阶段两次真实推理之后，项目的 2026-12-05 UTC 日共享调用数为 12/12。物理仿真、神经网络训练和独立资格试验均在本机运行。[调用与结果汇总](../artifacts/reports/nb11/summary.json)

## 小脑如何组合动作

同一次行走只在开始时复位一次。小脑根据脚步数和起步侧选择 `step_left` 或 `step_right`；每个动作由实测抬脚、支撑脚接触、向前落地和安静双支撑确认，再进入另一侧。普通停止在当前脚落稳后交接；急停在物理步边界锁存。每步约 12 个仿真秒，适用于本阶段慢速 G1 实验。独立资格覆盖 1、2、3、4、5、10 步和两种起步侧。执行器支持 1–20 步，各次任务另行实测确认。[小脑](../core/locomotion/footsteps.py) · [连续仿真](../simulation/walking.py)

左右脚网络各用 10,800 个监督样本拟合。离线教师使用逆运动学与逆动力学构造训练示例，训练上下文包含 3 种初始脚距和 3 种落脚高差。运行时每 20 毫秒由 PyTorch 网络读取相位、实测脚距、地形高差、骨盆位置、姿态及速度，输出 12 轴有界修正；固定脊髓和 Guardian 每 2 毫秒执行一次受保护的物理步。标准 8 厘米模型的左、右 SHA-256 分别为 `9362dba5eb37e0b48b6833a6c63f9cf99ebf28440265fd1e285dd54256c12a50` 和 `31375ca536f84224f0d867994ec77a742167e88decf6aa2c5e7cccee9284d1f0`。[训练清单](../evolution/candidates/nb11-development-d/training.json) · [首次连续运动失败与调整后的实测](../artifacts/reports/nb11/development-d.jsonl)

起伏地面的五步诊断使用同一组冻结网络，实际走过最高 2.83 毫米的地面。逐决策回放表明，985 次输出随地形读数改变，最大关节目标差 0.0297 rad。保留和屏蔽地形输入的这两次五步试验均通过；十步的独立结果见上表。地形输入来自仿真地面高度查询，未验证真实传感器或硬件。[同条件感知试验](../artifacts/reports/nb11/sensory-comparison.json)

## 验收、恢复与复测

单次执行的独立判据包含摆动脚至少连续 100 毫秒高于地面 5 毫米，空中前移至少 4 厘米，落点领先距离误差至多 7 毫米，支撑脚保持接触且滑移至多 1.5 厘米。验收还检查全程骨盆前进量、姿态、机械功、末尾静稳速度和 1,000 个固定停止物理步。资格试验与任务重放分别保存测量。正式站立与踏步回归分别完成 2 秒站立、8 秒踏步接续制动并停稳；踏步期遥测有 117 个单脚支撑样本。[判据](../core/evaluator/walking.py) · [站立与踏步回归](../artifacts/reports/nb11/legacy-regression.json)

```bash
.venv/bin/python scripts/run_robot.py "向前走十步，然后停稳" --viewer
.venv/bin/python scripts/run_robot.py --objective configs/walk_objective.json --planner local --until-complete
.venv/bin/python scripts/evaluate_footsteps.py evolution/candidates/nb11-development-d --workers 4
NB01_TEST_VIEWER=1 .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python artifacts/reports/nb11/verify.py
```

每次任务打印编号和报告路径。默认最多 3 轮，前台持续模式在可用课程中尝试不同候选；操作员中断、服务不可用和课程耗尽均有单独状态。权重只读入独立快照，晋级需要完整的独立通过证据及匹配的基线。SQLite 检查点支持恢复，按地面和步幅可以回滚。保护边界、正式站立与踏步权重均按基线 SHA-256 复核。本次实现复用现有依赖。175 项全量测试全部通过，包含桌面 Viewer 测试。用空注册表另行运行前台持续模式，执行了一轮本地训练、12/12 独立资格试验及十步原任务重放。[汇总与校验结果](../artifacts/reports/nb11/summary.json) · [全量测试输出](../artifacts/reports/nb11/final-tests.log) · [受保护文件基线](../artifacts/reports/nb11/baseline.json)

每个任务的原始请求、逐次观测、隔离候选与独立决定另有可移交的归档。开发期物理探针单独保存，可复查连续第二步触地及地形反馈实验。[完整任务证据包](../artifacts/reports/nb11/mission-evidence.zip) · [开发探针](../artifacts/reports/nb11/development-probes.zip) · [源码与证据摘要](../artifacts/reports/nb11/checksums.json)
