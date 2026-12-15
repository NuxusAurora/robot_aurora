# NB-12 标准平地连续十步

G1 在本机 MuJoCo 标准平地上以约 16 厘米步幅连续前进十步，然后双脚停稳 2 秒。第四版神经小脑完成独立验收 16/16，冻结后在另外 4 个初始姿态上分别用左右脚起步，复核 8/8。24 次试验均无 Guardian 停机。可观看固定机位的全身视图和跟随脚步的近景，两者来自同一次原速回放。[录像对应的逐步记录](../artifacts/reports/nb12/demo-r4/run.json)

| 同为标准平地十步 | 原 8 厘米正式版本，右脚起步复测一次 | 第四版 16 厘米候选，16 次独立验收均值 |
| --- | ---: | ---: |
| 摆动脚落地时领先支撑脚的距离 | 8.01 cm | 16.01 cm |
| 相邻两次实际落脚间隔 | 12.00 s | 1.593 s |
| 步频 | 5.00 步/分钟 | 37.66 步/分钟 |
| 第一次至第十次落脚之间的骨盆前进速度 | 0.00712 m/s | 0.09913 m/s |
| 整次任务骨盆前移 | 0.766 m | 1.512 m |
| 含起步准备和末尾保持的仿真用时 | 123.0 s | 22.1 s |

主验收共计 160 次有效落脚，落点领先 15.36–16.16 厘米。144 个实测落脚间隔为 1.568–1.600 秒。每次最后均在固定停止中保持双脚着地 1,000 个物理步。单次试验内最大的支撑脚滑移为 2.83 毫米。速度取同一段九个落脚间隔内的骨盆位移除以仿真时间。[原版本复测](../artifacts/reports/nb12/slow-baseline.json) · [独立决定与逐例指标](../artifacts/reports/nb12/qualification-8030a62b7a27/decision.json) · [原始遥测](../artifacts/reports/nb12/qualification-8030a62b7a27/trials.json)

## 从示范到小脑

已归档原四步探针的源码、全部 16 组参数及结果。第 8 和第 14 组成功示范各自扩展为左右脚起步、四步和六步的训练样本。每套课程包含 8 段受保护的物理轨迹和 4,440 帧实际观测与动作。另存理想状态及同一帧受扰后的教师标签，用来学习反馈。十步轨迹只用于探查和测试。训练教师使用逆运动学、逆动力学和反馈构造示范。[原始归档与 SHA-256](../artifacts/reports/nb12/demonstrations/manifest.json) · [初始样本](../artifacts/reports/nb12/demonstrations/samples/samples.json) · [末步落点课程](../artifacts/reports/nb12/demonstrations/landing-samples/samples.json)

运行时加载一个 PyTorch 网络。左右腿的起步、过渡、连续换脚和收步共用同一份冻结权重，中段重复使用同一组神经元。网络每 20 毫秒读取相位和七个身体观测量，输出 12 轴修正。脊髓和 Guardian 每 2 毫秒处理一次物理步。在独立诊断中，仅将内存副本的已学习反馈层置零，同一右脚起步任务在确认第一步前触发姿态保护。相同样本重新训练得到逐字节相同的第四版权重。[小脑实现](../core/locomotion/level_gait.py) · [反馈对照](../artifacts/reports/nb12/feedback-check.json) · [重训校验](../artifacts/reports/nb12/retraining-check.json)

| 候选 | 本轮变化 | 实测决定 |
| --- | --- | --- |
| 第一版 | 两组示范逐帧平均 | 开发试验可走十步。六步诊断末尾的 50 个物理步只有 38 个满足静稳条件，停止交接失败。[诊断](../artifacts/reports/nb12/stop-diagnosis-r1.json) |
| 第二版 | 步态相位沿用单一示范的时序，两组示范共同训练反馈 | 收步末端仍有输出波动，六次开发试验均未达到停止交接要求。[相同观测下的输出误差](../artifacts/reports/nb12/label-diagnosis-r2.json) |
| 第三版 | 对径向基函数活动归一化，使恒定目标在收步边界保持恒定 | 独立验收 15/16。唯一失败的第十步领先约 15.29 厘米，低于原门槛 15.30 厘米。[拒绝决定](../artifacts/reports/nb12/qualification-6b4c22fe5c56/decision.json) |
| 第四版 | 根据训练示范末步约 15.5 厘米的落点，将教师的末步摆动目标向前移 4 毫米并重训 | 原套件 16/16，同一权重在新初态上另过 8/8。[训练清单](../evolution/candidates/nb12-level-r4/training.json) · [新初态决定](../artifacts/reports/nb12/confirmation-r4/decision.json) |

开发期还发现一次落脚后短暂无载，脚底最高仅离地 0.45 毫米。小脑沿用原项目的物理判据，摆动脚连续至少 100 毫秒离地 5 毫米，并恢复接触，才计一次落脚。独立测试保留了这个六步用例。[执行与训练回归](../tests/test_level_gait.py)

## 验收范围与复测

验收在训练前固定。Evaluator 在摩擦系数 0.60 的平地使用 4 个固定和 4 个预留初态，每个初态左右脚各起步一次。逐脚沿用原有接触、腾空前移、步幅误差最多 7 毫米、支撑脚滑移、姿态、能耗及末尾静稳要求。额外要求每个实际落脚间隔在 1.44–1.76 秒，九个间隔均值在 1.52–1.68 秒，落脚之间的平均前进速度至少为 0.085 m/s。训练只读取四步和六步样本。[判据与初态](../core/evaluator/level_gait.py) · [训练前校验清单](../artifacts/reports/nb12/baseline.json)

第四版适用于独立的快步仿真入口。自然语言任务继续使用已登记的平地版本。7 厘米左脚三步和 8 厘米右脚十步均重新执行通过。项目全量 186 项测试通过，包含桌面 Viewer 及 10 项本阶段测试。24 个保护文件、既有权重和判据文件通过基线校验。本阶段复用项目锁定的依赖；原速 H.264 录像使用本机已有的 FFmpeg 6.1.1。[全量测试](../artifacts/reports/nb12/tests.log) · [7 厘米回归](../artifacts/reports/nb12/seven-cm-regression.json) · [汇总及校验](../artifacts/reports/nb12/summary.json)

```bash
# 在原生 Viewer 中看右脚起步，或在无窗口模式下回放左脚起步
.venv/bin/python scripts/evaluate_level_gait.py evolution/candidates/nb12-level-r4 --viewer
.venv/bin/python scripts/evaluate_level_gait.py evolution/candidates/nb12-level-r4 --replay --first left
# 重新训练默认课程，生成新候选；再复测本报告的冻结模型
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/train_level_gait.py
.venv/bin/python scripts/evaluate_level_gait.py evolution/candidates/nb12-level-r4 --workers 4
# 核对存档、原始验收决定、回归和录像
.venv/bin/python artifacts/reports/nb12/verify.py
NB01_TEST_VIEWER=1 .venv/bin/python -m unittest discover -s tests -v
```

从原始示范重建第四版训练样本，可运行 `.venv/bin/python artifacts/reports/nb12/demonstrations/collect.py <新目录> --terminal-bias-mm 4`，随后通过 `scripts/train_level_gait.py --samples <新目录>` 训练。小脑、仿真执行、训练和独立 Evaluator 均有独立测试。按步频选择正式模型、更高行走速度和其他地面仍待验证。[仿真执行](../simulation/level_gait.py) · [训练模块](../evolution/training/level_gait.py) · [评估器测试](../tests/test_level_gait_evaluation.py)
