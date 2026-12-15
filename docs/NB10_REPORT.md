# NB-10 标准平地向前迈一步并停稳

Unitree G1 在摩擦系数 0.60 的 MuJoCo 平地上，从静止双脚支撑起步，左脚持续支撑，右脚向前迈一步，随后以双脚前后错开的姿势停稳。冻结模型在 20 个固定初态和 16 个独立复核初态全部通过，Guardian 停机 0 次。此技能由独立仿真入口运行。[独立验收决定](../artifacts/reports/nb10/evaluation-20261205T060815Z-5a5d23d3/summary.json)

## 实际步长和停稳

位移从起步前的安静双脚支撑状态量起，前方为世界坐标 +X。足底位置取每只脚四个碰撞球中心的平均水平坐标，离地高度取最低球面到地面的距离。接触由 MuJoCo 求解的足底法向载荷判定，每 2 毫秒采一次。一次接触中断到恢复记为一次离地，短暂的重复离地也计数。[训练前固定的标准与种子](../artifacts/reports/nb10/protocol-v1.json) · [独立测量代码](../core/evaluator/single_step.py)

| 验收项目 | 预定要求 | 36 次实测 |
| --- | --- | --- |
| 右脚离地 | 恰好一次，至少连续 0.10 秒高于或等于 5 毫米 | 每次一次，连续 2.578–2.590 秒，最高离地 2.01–2.05 厘米 |
| 右脚向前落地 | 空中前移至少 5 厘米，落点前移 6–12 厘米 | 空中前移 8.06–8.10 厘米，落点前移 8.04–8.08 厘米 |
| 左脚支撑 | 连续接触，水平移动最多 1.5 厘米 | 零失去接触，最大移动 2.71 毫米 |
| 最终位移 | 右脚前移 6–12 厘米，骨盆前移 2–9 厘米，最终侧移最多 3 厘米 | 右脚前移 8.18–8.20 厘米，骨盆前移 3.65–4.02 厘米，骨盆侧移最多 2.13 毫米 |
| 固定停止 | 双脚连续着地 2 秒，骨盆水平漂移最多 1.5 厘米 | 全部保持 1,000 个物理步，最大漂移 3.47 毫米 |
| 最后一秒的速度 | 基座线速度 ≤0.03 米/秒、角速度 ≤0.10 弧度/秒、最大关节角速度 ≤0.15 弧度/秒 | 各自最大值 0.00494 米/秒、0.01052 弧度/秒、0.00599 弧度/秒 |
| 全程机械功 | 执行器绝对机械功合计 ≤100 焦耳 | 24.04–24.32 焦耳 |

每次仿真先站立 1 秒。在第 5.546–5.548 秒右脚离地，第 8.536–8.564 秒落脚。右脚落地后，小脑继续将重心移回双脚之间。第 13 秒由脊髓捕获当前关节姿势，固定停止一直保持到第 15 秒。捕获前最后连续 100 毫秒须满足既有的双脚接触和速度判据。[36 对逐次物理记录](../artifacts/reports/nb10/evaluation-20261205T060815Z-5a5d23d3/trials.jsonl) · [指标范围与校验值](../artifacts/reports/nb10/audit.json)

## 训练和独立复核

右脚先迈、目标步长 8 厘米是本阶段选取的训练设置。训练教师通过离线逆运动学和逆动力学生成参考，再根据实际姿态给出示范。10 条完整轨迹提供了 6,000 次策略决策，另有 2 条完整轨迹用于验证。最终候选以 PyTorch 训练相位网络和传感器输入权重，并用径向基神经元进一步拟合抬脚和落脚期间的输出。实际试验每 20 毫秒只调用冻结网络一次，12 个腿部修正经固定脊髓技能限幅，每个物理步均由 Guardian 授权。[训练代码](../scripts/train_single_step.py) · [训练清单与数据校验值](../evolution/candidates/nb10-forward-step-r4/training.json) · [神经网络](../core/locomotion/single_step.py) · [仿真执行](../simulation/single_step.py)

首轮候选在 4 个开发初态都能前移并最终站稳，但抬脚前出现了重复的短暂接触中断。第二轮调整卸重和抬脚时序，第三轮改为拟合限幅前的教师输出，两轮均有额外离地。第四轮提高了网络在短时间区间内的拟合精度，通过全部 13 次开发检查后冻结。四轮均保留各自权重。开发过程沿用最初的离地计数和位移门槛。[首轮原始记录](../artifacts/reports/nb10/development-r1.json) · [卸重时序试验](../artifacts/reports/nb10/takeoff-probes.jsonl) · [第二轮](../artifacts/reports/nb10/development-r2.jsonl) · [第三轮](../artifacts/reports/nb10/development-r3/summary.json) · [第四轮冻结记录](../artifacts/reports/nb10/development-r4/summary.json)

Evaluator 在独立进程加载冻结权重，按预留种子分别扰动初始横滚角和俯仰角。20 个固定初态使用 ±0.003 弧度，16 个复核初态使用 ±0.005 弧度。相同初态下，零输出对照也全部完成 15 秒仿真并最终站稳，36 次均未抬起右脚。冻结模型的 SHA-256 为 `5199222524e1c35d8d790389061a6817f52680f36085d9a3eaac7af7a78ad46b`。[冻结权重](../evolution/candidates/nb10-forward-step-r4/actor.pt) · [评估入口](../scripts/evaluate_single_step.py)

## 复现

在项目根目录运行以下命令。第一条在原生 Viewer 以正常速度运行一次单步。第二条执行完整配对验收，并将逐次结果写入新的报告目录。第三条从头训练到新的候选目录。

```bash
.venv/bin/python scripts/evaluate_single_step.py evolution/candidates/nb10-forward-step-r4/actor.pt --viewer
.venv/bin/python scripts/evaluate_single_step.py evolution/candidates/nb10-forward-step-r4/actor.pt --workers 8
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/train_single_step.py evolution/candidates/nb10-forward-step-repro --workers 6
```

项目回归 149 项全部通过，包含单步的独立模块测试和原生 Viewer 测试。正式入口另行完成 30 秒站立和 8 秒原地踏步后停稳。16 份受保护源码、模型和安全策略通过了训练前后的 SHA-256 核对。当前 Brain 使用的正式运动发布序号为 2，前迈单步使用上述候选入口。本阶段使用项目现有依赖，录像由本机已有的 FFmpeg 6.1.1 编码。[回归日志](../artifacts/reports/nb10/regression-v2.log) · [站立回放记录](../data/episodes/20261205T060246Z-86123c389a/run.json) · [原地踏步回放记录](../data/episodes/20261205T060255Z-45e6ec045d/run.json) · [单步 Viewer 记录](../artifacts/reports/nb10/viewer-20261205T060842Z-cf074bb4/summary.json)
