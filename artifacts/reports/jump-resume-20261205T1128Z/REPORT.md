# G1 标准平地原地跳跃续训

2026-12-05，G1 在本机 MuJoCo 完成一次原地双脚跳跃。在原指令的初态上，双脚连续离地 58 毫秒，最低足底的峰值间隙为 5.294 毫米，骨盆和足底的最大水平偏移为 4.693 厘米。落地后无补步，固定停止后双脚连续站稳 2 秒。工作台任务 `79a2cc7806e94130a929358f9cd8bdcc` 已完成。[原指令重放](original-replay.json) · [工作台任务](mission/state.json) · [末次执行](mission/attempt-2.json)

## 冻结后的独立验收

Evaluator 检查整段 2250 个物理步。单次腾空须持续至少 20 毫秒，峰值间隙至少 5 毫米，水平偏移至多 5 厘米，落地后须连续站稳 1000 个物理步并保持双脚着地。下列四次均测到一次腾空，Guardian 停机 0 次。[验收代码](../../../core/evaluator/jump.py) · [逐例决定](candidate-3/evaluations/decision.json)

| 初态 | 峰值间隙（毫米） | 连续离地（毫秒） | 最大水平偏移（厘米） | 停稳（秒） |
| --- | ---: | ---: | ---: | ---: |
| 预留 4359 | 5.306 | 58 | 4.700 | 2.00 |
| 预留 7681 | 5.317 | 58 | 4.704 | 2.00 |
| 预留 9653 | 5.347 | 58 | 4.723 | 2.00 |
| 原任务 73109 | 5.294 | 58 | 4.693 | 2.00 |

冻结后又预先写下 16 个新种子，用相同判据复测，16/16 通过。间隙为 5.294–5.346 毫米，最大水平偏移为 4.693–4.722 厘米。每次均无补步、无 Guardian 停机，并连续站稳 2 秒。工况为标准平地和原跳跃试验定义的微小初始俯仰扰动。[复测种子](verification/cases.json) · [复测数据](verification/results.json)

## 续训与候选

续训从上一批搜索保存的相位动作权重开始。该批次最后报告的最高间隙为 4.511 毫米，落地时触发膝关节速度保护。本次选用其中已记录落地状态的一组权重作为搜索起点，分别优化起跳、落地制动和固定停止的交接。搜索使用受 Guardian 保护的仿真，从相同的已通过检查的前缀分支。最终资格试验均从初始站姿重新运行。[恢复起点](search/best-1.json) · [落地搜索检查点](search/covariance/prefix-pass.json) · [最终训练检查点](search/robust/full.json)

小脑采用 100 个高斯径向基函数及四项实时身体反馈。离线拟合使用受保护轨迹的相位、水平与竖直速度、俯仰四元数分量和俯仰角速度。冻结网络每 20 毫秒推理一次，输出对称的髋俯仰、膝和踝俯仰修正，再由运动脊髓与 Guardian 逐个物理步执行。离线约束求解使用单独安装的 SciPy 1.17.1，项目运行依赖沿用原锁文件。[神经推理](../../../simulation/jump.py) · [拟合与冻结脚本](search/freeze.py) · [训练清单](candidate-3/training.json)

| 候选 | 独立验收 | 物理结果 |
| --- | ---: | --- |
| 第一版 | 0/3 | 腾空高度约 2 毫米，两例触发关节速度保护。[决定](candidate-1/evaluations/decision.json) |
| 第二版 | 2/3 | 三例均超过 5 毫米，其中一例在固定停止后连续稳定 982 步。[决定](candidate-2/evaluations/decision.json) |
| 第三版 | 3/3 | 用训练初态微调固定停止的交接，三例均稳定 1000 步。[决定](candidate-3/evaluations/decision.json) |

第三版权重的 SHA-256 为 `43239afce000b98534d55c21706e764ea94037bd222f20d7e1f3036acf647473`。为保留原录屏任务的历史，工作台用保存的同一条结构化 `jump` 指令和原种子建立了新的续训记录。批准时封存父权重，一轮六次训练试验后保留了通过训练目标的父权重，独立验收后重试原任务成功。模型仍按项目的任务级实验协议使用。[冻结权重](candidate-3/actor.npy) · [工作台训练](mission/training.json) · [工作台独立决定](mission/decision.json) · [证据校验值](evidence.json)

## 中断排查

上一次会话在 11:23:26 UTC 记录了 `turn_aborted`，原因为 `interrupted`，事件没有标明触发来源。随后启动的搜索进程实际跑完了预设的 130 代。查询当时可见的内核和用户日志，10:45–11:28 UTC 未查到内存不足杀进程的记录。[中断事件与最后一代日志](interruption-evidence.json)

录屏任务的停止原因可以复现。录制脚本等到至少四轮独立验收并经过至少 30 秒后点击「中断」，工作台记在第五轮训练阶段。更早的一次审批测试则主动把一小时时限缩短为 30 秒，第四轮验收时到期。[录屏时间线](../workbench/jump-recording-20261205T110646Z/recording.json) · [超时试验](../workbench/approval.md)

本次长搜索通过 systemd 用户服务运行，代际参数、随机数状态和候选保存在项目目录。一个约束搜索进程曾因模块导入顺序启动失败，修正后恢复运行。项目任务入口现在支持在批准单次原地跳跃时封存指定检查点。如果进程在训练清单写完、任务状态提交前退出，恢复时会核对本轮种子、权重及父权重摘要，再继续独立验收。[停止交接检查点](search/robust/checkpoint.json) · [恢复实现](../../../apps/runtime/missions.py) · [审批与恢复测试](../../../tests/test_experiment_review.py)

## 重放

从项目根目录运行以下命令可在原生 Viewer 重放已验收权重。省略 `--viewer` 可进行无窗口核验。[原生 Viewer 实测](viewer-replay.json)

```bash
.venv/bin/python artifacts/reports/jump-resume-20261205T1128Z/verify.py --viewer
```

在另一个等待批准的原地跳跃任务中，以下命令可从这份权重继续训练。入口会建立任务级快照并执行独立验收和原指令重试。

```bash
.venv/bin/python scripts/run_robot.py --resume "$MISSION_ID" --decision approve \
  --jump-parent artifacts/reports/jump-resume-20261205T1128Z/candidate-3/actor.npy
```

## 项目回归

跳跃网络、父权重恢复和审批专项测试 13/13 通过。启用原生 Viewer 的全量发现共 244 项，全部通过。新用例覆盖两种神经权重格式、训练父权重校验、任务级快照、完整训练清单的恢复、损坏文件的拒绝及审批范围检查。[专项测试输出](resume-tests.log) · [全量测试输出](regression.log)
