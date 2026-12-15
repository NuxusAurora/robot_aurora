# NB-14 左转半圈后前进一步

在本机 Unitree G1 的 MuJoCo 标准平地仿真中，正式入口收到“向左转半圈，然后前进一步。”后，自动上报缺少配套模型，进化者训练了一轮。独立 Evaluator 通过全部 8 个试验后，运行时重新执行原话。实测骨盆向左转 **180.10°**，机器人站稳后用右脚沿新朝向向前落脚一次，落点领先支撑脚 **8.06 厘米**。末尾固定停止，双脚连续着地 **2 秒**。整次任务共 56,750 个物理步，即 113.5 个仿真秒。[正式入口日志](../artifacts/reports/nb14/mission.log) · [重跑的物理记录](../artifacts/reports/nb14/mission/attempt-2.json)

## 三次任务的结果

| 任务起点 | 实际经过 | 训练轮数 |
| --- | --- | --- |
| 正式注册表已有前进脚步，缺少转向 | 大脑把半圈解释为左转 180°，进化者训练转向网络并绑定已有左右脚权重，独立通过后重跑成功 | 1 |
| 上一次对话中已上报待开发的原任务，隔离注册表中没有任何运动权重 | 使用原编号恢复，保留原文和旧缺陷。本机从训练示范生成左右脚和转向三个网络，独立通过后完成同一请求 | 1 |
| 正式注册表已有接受版本 | 同一句原话在训练预算为零时直接执行成功 | 0 |

两次训练得到相同的三份权重。各自重新运行的 8 个固定和预留试验使用同样的条件，原始试验文件的 SHA-256 相同。另用一个独立初态检查了“右转 60° 再前进一步”，实测右转 60.16°，组合判据通过。[首次任务](../artifacts/reports/nb14/mission/state.json) · [旧任务恢复状态](../artifacts/reports/nb14/resumed/state.json) · [从头训练左右脚的记录](../artifacts/reports/nb14/resumed/forward/training.json) · [零轮复用](../artifacts/reports/nb14/reuse/state.json) · [额外组合实测](../artifacts/reports/nb14/additional-trial.json)

## 训练与交接

先前的任务协议只能记录一个行走动作，缺少转角和转后行走顺序。进化者收到缺陷后能提出如何开发和测量转向，却没有可以运行的对应课程。现在 `turn_then_walk` 保存有符号的角度和转后的落脚数。大脑负责目标，进化者负责创建隔离候选，小脑读取身体反馈，固定脊髓和 Guardian 执行每个物理步。[任务协议](../core/interfaces/mission.py) · [任务监督](../apps/runtime/missions.py)

本地教师用 G1 模型的逆运动学与逆动力学生成示范。每个候选用 6,000 个标称和扰动样本拟合径向基神经网络的相位和反馈权重。运行时每 20 毫秒从冻结网络读取 12 个腿部修正，依据实测剩余转角选择下一次转动幅度，并根据落脚和支撑确认每次换脚。转身与前进在同一仿真实例内接续。[训练清单](../artifacts/reports/nb14/candidate/training.json) · [神经网络](../core/locomotion/pivot.py) · [转身执行](../simulation/turning.py)

开发试验中，早期候选在转身周期交接时出现过一个 2 毫秒物理步的支撑中断。将相邻周期的离线示范对齐到同一个承重姿态后，正式验收中的全部转身摆动均保持了支撑。前进前捕获双脚姿态，再在新朝向启动脚步网络的静止阶段。原任务开始前进一步时，机器人已连续安静双支撑 502 个物理步。[早期实测](../artifacts/reports/nb14/development-trial.json) · [正式试验](../artifacts/reports/nb14/qualification/trials.json)

## 独立验收与范围

Evaluator 在四个固定初态和四个预留初态测试左右转、不同角度、两种起步脚以及 1–3 步组合。它展开带符号的骨盆航向轨迹以区分向左和向右的半圈，要求交接角度误差不超过 4°，前进和停止期间保持在目标的 6° 范围内。它还检查转身时双脚中心漂移、每次摆动的连续离地与支撑、机械功、前进脚的世界坐标起落点以及末尾双脚支撑。8 组共观察到 86 次转身换脚和 12 次前进落脚，交接转角的最大绝对误差为 0.624°。原任务的右脚从世界 X 约 −4.02 厘米前移到 −12.10 厘米，与转身后的前向一致。[独立决定](../artifacts/reports/nb14/qualification/decision.json) · [判据](../core/evaluator/turning.py)

当前课程参数覆盖标准平地的左转或右转 15° 至 180°，之后按指定数量前进。正式使用的本轮版本为 8 厘米步幅。新的落脚组合在候选资格试验中单独核验，每次执行还要通过原任务判据。本阶段复用已有软件依赖。本机实测归档了原正式模型及受保护源码共 17 份文件的校验值，以及站立、踏步和直行的发布指针。[基线](../artifacts/reports/nb14/baseline.json) · [归档复核](../artifacts/reports/nb14/verification.log)

## 运行与复查

```bash
.venv/bin/python scripts/run_robot.py "向左转半圈，然后前进一步。" --viewer
.venv/bin/python scripts/model_registry.py turn-status --surface standard --stride-cm 8
.venv/bin/python artifacts/reports/nb14/verify.py
```

第一条通过大脑下达任务。使用新的本地注册表可以重现从缺少权重开始的训练。第三条从归档权重、资格决定、逐案遥测和任务日志重新核对结果。

全量回归共 206 项，全部通过，包含桌面 Viewer 测试。新增测试覆盖神经权重拟合与镜像、指令漏译或顺序颠倒、能力缺陷转入实训、旧任务恢复、指定组合缺失时拒绝晋级、暂停或急停、版本证据和权重完整性。[全量输出](../artifacts/reports/nb14/tests-final.log)

正式入口使用原生 Viewer 再次完成同一指令，训练 0 轮，实际同步画面 7,093 次。[Viewer 物理记录](../artifacts/reports/nb14/viewer/attempt-1.json)
