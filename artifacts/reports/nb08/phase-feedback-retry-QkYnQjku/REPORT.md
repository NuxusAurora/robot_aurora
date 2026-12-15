# NB-08 平地原地踏步复训

18,000 次更新的神经候选通过了原 Evaluator 的全部 20 个固定初态。每次都在 MuJoCo 中完成了 30 秒交替踏步，Guardian 停机 0 次。对冻结权重另测 16 个预留初态，13 个达到踏步要求。踏步转停止的单独诊断通过 8/12。正式运行仍使用已登记的站立模型。[汇总](summary.json) · [独立验收](../evaluation-20261205T024029Z-93f0f645/summary.json) · [候选权重](../../../../evolution/candidates/phase-feedback-retry-QkYnQjku/update-18000/actor.pt)

| 试验 | 第 14 轮父模型 | 冻结候选 |
| --- | ---: | ---: |
| 固定 20 初态通过数 | 18/20 | 20/20 |
| 预留 16 初态通过数 | 12/16 | 13/16 |
| 预留初态的 Guardian 停机数 | 1 | 0 |

固定验收种子沿用项目标准，此前多轮实验已使用。预留的 16 个初态在本次训练前确定，选择检查点后才运行。逐初态配对显示，候选修复了父模型的 3 个失败初态，也在父模型通过的 2 个初态失手。这 16 次里候选全部站满了 30 秒，3 次缺少持续、交替的抬脚。[实验设计](plan.json) · [权重冻结记录](frozen.json) · [父模型预留试验](parent-unseen.json) · [候选预留试验](candidate-unseen.json)

## 训练与选择

持续训练第 15 至 31 轮共保存了当前父模型的 136 次新初态试验。32 次失败中有 26 次跑满了 30 秒，另 6 次触发左踝俯仰速度保护。此次用 14 条归档教师轨迹训练 v3 小脑，同时学习双腿的动作。在离线样本中扰动姿态、角速度、线速度及足部相对位置，由原有离线教师重新给出动作标签。原始教师动作在未扰动轨迹上逐帧校验，另有 2 条整轨留作拟合验证。部署格式仍是标准 135 维输入、12 轴输出的 PyTorch PhaseActor。训练使用现有依赖。[原始故障统计](integrity.json) · [训练入口](../../../../scripts/train_counterfactual_phase.py) · [训练数据和源码校验值](../../../../evolution/candidates/phase-feedback-retry-QkYnQjku/training.json)

2,000、6,500、18,000 次更新的检查点在相同 6 个开发初态上分别通过 2、4、5 个，父模型通过 4 个。另一次实验分别拟合步态相位与反馈修正，再导出同一结构的神经网络，初版通过 0/6。重点拟合屈膝误差较大的时段后通过 4/6。按开发仿真选择 5/6 的候选，并在任何预留结果出炉前保存 SHA-256。[训练曲线检查点](training.log) · [分开拟合的试验](components-development.json) · [改进相位拟合的试验](refined-development.json)

可在项目根目录用新的输出目录复训冻结候选：

```bash
.venv/bin/python scripts/train_counterfactual_phase.py \
  evolution/candidates/continuous-DCfjwN8V-round-000014-e2cfc0/actor.pt \
  artifacts/reports/nb08/reference_shallow_crouch.npz \
  evolution/candidates/phase-feedback-reproduction \
  artifacts/reports/nb08/teacher-demonstrations-v1 \
  artifacts/reports/nb08/landing-round-h6RXInpA/demonstrations --holdout 1007 23007
```

## 离地余量与停止过渡

开发初态 4726103 的左脚在 13.66 秒时离地 5.03 mm，13.68 秒时仍无接触，但高度降至 4.95 mm，到 13.70 秒又升至 5.30 mm。按固定判据，这一摆动形成了两次连续的左脚离地事件。[回放事件](development-clearance.json) · [接触和高度逐帧记录](development-clearance.npz)

据此训练了三个增加摆动末段屈膝的神经候选。在另一组预先确定的 6 个初态上，冻结候选通过 6/6，增加 0.025、0.065、0.115 rad 的三个候选分别通过 1/6、0/6、0/6，均未进入复核。单独增加屈膝幅度在这组选定的时段和初态上使表现退化。[预定方案](clearance-plan.json) · [汇总](summary.json)

停止诊断在 2 个新初态、6 个起始时点切换至固定站姿 2 秒，再停止保持 2 秒。12 次中有 8 次完整结束并保持双脚接触。两种初态均在 3.6 秒发起过渡时触发左髋俯仰速度保护，在 19.0 秒发起过渡时触发右踝俯仰速度保护。因此固定踏步验收和运动中停稳分别记录。[停止诊断明细](stop-diagnostics.json)

全量回归 111 项中 110 项通过、1 项桌面测试跳过。另有 4 项独立实验测试通过，覆盖神经权重导出、双腿相位拟合及屈膝修正的关节和单位。Evaluator 与仓库原版本一致，Guardian、受保护执行链和正式站立权重已逐项核对。[全量回归](regression.log) · [拟合与导出测试](experiment-tests.log) · [屈膝修正测试](clearance-tests.log) · [完整性记录](integrity.json)
