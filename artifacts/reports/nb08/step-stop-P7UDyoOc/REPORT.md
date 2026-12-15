# NB-08 原地踏步中的安全停稳

Unitree G1 在摩擦系数 0.40、0.60 的 MuJoCo 平地上通过了全部 72 次普通停步验收。每次都在接令后 2 秒进入固定停止，随后双脚连续着地 2 秒。另在 12 个新场景将保持时间延长至 30 秒，全部站稳。两组均未出现跌倒或 Guardian 停机。停步小脑保存在隔离候选目录，正式运行使用已登记的站立模型。[候选权重](../../../../evolution/candidates/step-stop-P7UDyoOc/actor.pt) · [冻结记录](frozen.json) · [独立验收](stop-evaluation-20261205T051000Z-fb12cc07/summary.json) · [30 秒保持记录](long-hold-trials.jsonl)

## 从哪一步开始停

| MuJoCo 平地 | 原时点直接转站 | 原时点采用停步小脑 | 新初态与时点组合 | 另测 30 秒停止保持 |
| --- | ---: | ---: | ---: | ---: |
| 低摩擦，0.40 | 0/12 | 12/12 | 24/24 | 6/6 |
| 标准，0.60 | 0/12 | 12/12 | 24/24 | 6/6 |

原时点为 3.6、5.5、7.4、8.2、19.0、24.2 秒，每个时点在两个初态分别接令。重新运行历史直接转站诊断，24 次全部在转站期间触发速度保护，逐次结果与归档一致。两种方法使用同一踏步权重，从请求到固定停止的预算均为 2 秒。新验收还检查整个停止保持过程中的速度和位移。[直接转站回放](direct-replay.jsonl) · [原始停止记录](../low-friction-9rlw94My/final-stops.json) · [独立验收逐次记录](stop-evaluation-20261205T051000Z-fb12cc07/trials.jsonl)

48 个新场景使用 4 个预留种子，每个种子 6 个请求时点，在两种地面分别运行。骨盆初始横滚和俯仰各在 ±0.003 rad 内采样。请求覆盖承重转移、左右脚摆动、策略更新之间及踏步超时前最后一个物理步。每种地面上都有 7 次右脚悬空、5 次左脚悬空时接令，悬空按无接触且足底高于或等于 5 mm 计。其余为双脚着地或离地不足 5 mm 的过渡时点。[预定工况和判据](plan.json) · [逐次足底接触及离地高度](stop-evaluation-20261205T051000Z-fb12cc07/trials.jsonl)

## 怎样判定停稳

接令时记录脊髓实际施加的腿部目标。独立的 PyTorch 停步小脑在接下来的 1.60 秒每 20 ms 产生一次 12 轴修正，再执行 0.40 秒固定站姿。捕获固定停止姿态前，双脚接触、骨盆姿态和速度、关节速度须连续 100 ms 达标。推理异常或交接条件不足会锁存保护停机。训练和验收均经固定技能与 Guardian 按 2 ms 物理步执行。[小脑实现](../../../../core/locomotion/stopping.py) · [动作交接](../../../../simulation/step_stop.py)

72 次主验收中，停止保持阶段的骨盆水平漂移最大为 **3.10 mm**，预定上限为 15 mm。最后 1 秒内骨盆线速度最大为 **0.00490 m/s**，上限为 0.03 m/s。完整试验还检查跌倒、动作时限、关节速度、角速度和姿态。12 次延长试验各保持双脚着地 15,000 个物理步，全程最大水平漂移为 **2.96 mm**，末 29 秒均满足静稳速度和姿态门槛。[独立判据](../../../../scripts/evaluate_step_stop.py) · [延长保持试验](long_hold.py) · [延长保持逐次记录](long-hold-trials.jsonl)

## 如何训练与复核

先用开发初态检验从当前动作平滑回到站姿的离线示范。训练教师再加入有界的骨盆姿态与角速度反馈。在真实的仿真踏步轨迹上采集 48 条训练过渡、12 条独立验证过渡，分别包含 3,840 和 960 帧。对训练集施加扰动并重新计算教师标签，共得到 19,200 个训练样本。两层各 64 单元的 Tanh 网络进行了 10,000 次梯度更新。仿真执行时直接从网络获得动作。[离线探测](initial-teachers.jsonl) · [示范逐次清单](../../../../evolution/candidates/step-stop-P7UDyoOc/rollouts.jsonl) · [训练清单](../../../../evolution/candidates/step-stop-P7UDyoOc/training.json)

权重在 12 次神经开发试验通过后冻结，随后独立运行 72 次主验收。原 30 秒交替踏步在低摩擦固定集通过 16/16，标准平地通过 20/20，两份逐次数据的 SHA-256 均与此前归档相同。127 项项目测试和 2 项本轮诊断测试全部通过，包括推理故障、急停抢占、过期命令及交接时短暂失去支撑。原 Guardian、固定脊髓、底层仿真和正式站立权重的校验值均与项目基线一致。[开发试验](neural-development.jsonl) · [低摩擦踏步回归](../evaluation-20261205T050914Z-ea9ad3e4/summary.json) · [标准踏步回归](../evaluation-20261205T050914Z-6d68d1a6/summary.json) · [全量测试](regression.log) · [诊断测试](diagnostics-tests.log) · [完整性核验](summary.json)

## 复测

在项目根目录可直接加载已冻结的两个网络。每次验收都会生成新的报告目录，并对未通过的候选返回退出码 2。

```bash
gait=evolution/candidates/low-friction-9rlw94My/rate/update-24000/actor.pt
stop=evolution/candidates/step-stop-P7UDyoOc/actor.pt
.venv/bin/python scripts/evaluate_step_stop.py "$gait" "$stop" --workers 4
```

已使用最终源码在新目录完整复训一次。重新采集的 60 条轨迹、示范数组和训练得到的权重文件，其 SHA-256 均与原候选逐项一致。以下命令使用项目已有依赖，输出目录须为新目录。[复训校验值](reproducibility.json)

```bash
.venv/bin/python scripts/train_step_stop.py "$gait" evolution/candidates/step-stop-reproduction --workers 4
```
